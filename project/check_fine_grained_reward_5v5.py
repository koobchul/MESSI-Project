"""Compare baseline and fine-grained rewards on the same 5v5 transitions."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.constants import NO_PLAYER, NO_TEAM, RK_NONE
from footballworld.core.contact import (
    INTENT_CONTROL, INTENT_PASS, INTENT_SHOT, OUTCOME_INTERCEPTION, OUTCOME_RELEASE, OUTCOME_TRAP,
)
from footballworld.policies import make_rule_based_policy
from project.check_pass_reward_reception import placed_state, transition
from project.check_reward_tuning_11v11_batch import write_json
from project.envs.messi_5v5 import make_5v5_env
from project.envs.reward_baseline import BaselineWeights, compute_baseline_reward
from project.envs.reward_baseline_adapter import BaselineRewardAdapter
from project.envs.reward_fine_grained import (
    FineGrainedRewardAdapter, FineGrainedWeights, compute_fine_grained_reward,
)
from project.pass_match_record import write_line


BASELINE_WEIGHTS = BaselineWeights()
FINE_WEIGHTS = FineGrainedWeights()


class RewardCheck:
    def __init__(self, env, team):
        self.baseline = BaselineRewardAdapter(env, team)
        self.fine = FineGrainedRewardAdapter(env, team)

    def reset(self):
        self.baseline.reset()
        self.fine.reset()

    def compare(self, before, result):
        base = self.baseline.signals(before, result)
        fine = self.fine.signals(before, result)
        base_reward = compute_baseline_reward(base, BASELINE_WEIGHTS)
        fine_reward = compute_fine_grained_reward(fine, BASELINE_WEIGHTS, FINE_WEIGHTS)
        delta = fine_reward.total - base_reward.total
        forward, interception = fine_reward.forward_pass_bonus, fine_reward.interception_bonus
        if base != fine.baseline or base_reward != fine_reward.baseline:
            raise RuntimeError(f"baseline differs at tick {int(before.control_tick)}, team {self.baseline.team}")
        if not math.isclose(delta, forward + interception, abs_tol=1e-12):
            raise RuntimeError(f"reward difference does not match bonuses at tick {int(before.control_tick)}")
        return {
            "open_play": base.open_play_transition, "completed_pass": base.completed_pass,
            "forward_pass": fine.forward_pass, "interception": fine.interception,
            "baseline": base_reward.total, "fine_grained": fine_reward.total, "difference": delta,
            "forward_pass_bonus": forward, "interception_bonus": interception,
        }


def controlled_cases(env, reset, check):
    """Inject known contact receipts into 5v5 states to check exact payouts."""
    initial = reset.rollout.state
    teams = np.asarray(initial.players.team_id)
    keepers = np.asarray(initial.players.is_goalkeeper)
    home_passer, receiver = np.flatnonzero((teams == 0) & ~keepers)[:2].tolist()
    away_passer = int(np.flatnonzero((teams == 1) & ~keepers)[0])
    direction = int(initial.attack_direction[0])
    cases = (
        ("forward_pass_after_first_touch", home_passer, INTENT_PASS, (3. * direction, 0.), (True, False)),
        ("sideways_pass", home_passer, INTENT_PASS, (0., 3.), (False, False)),
        ("backward_pass", home_passer, INTENT_PASS, (-3. * direction, 0.), (False, False)),
        ("opponent_pass_interception", away_passer, INTENT_PASS, (3. * direction, 0.), (False, True)),
        ("opponent_shot_control", away_passer, INTENT_SHOT, (3. * direction, 0.), (False, False)),
    )
    report = {}
    for name, passer, kick_intent, target, expected in cases:
        check.reset()
        origin = (0., 0.)
        positions = initial.players.position.at[passer].set(jnp.array(origin)).at[receiver].set(jnp.array(target))
        base = initial._replace(players=initial.players._replace(position=positions), restart=initial.restart._replace(
            kind=jnp.int32(RK_NONE), team=jnp.int32(NO_TEAM), taker=jnp.int32(NO_PLAYER),
            substeps_remaining=jnp.int32(0),
        ))
        before = placed_state(env, base, 0, origin, passer)
        before = before._replace(possession=before.possession._replace(team=initial.players.team_id[passer]))
        flight = placed_state(env, base, 1, origin, NO_PLAYER)
        touch = placed_state(env, base, 2, target, NO_PLAYER)
        control = placed_state(env, base, 3, target, receiver)
        retained = placed_state(env, base, 4, target, receiver)
        receipt_outcome = OUTCOME_TRAP if passer == home_passer else OUTCOME_INTERCEPTION
        frames = (
            ("kick", transition(reset, flight, passer, intent=kick_intent, outcome=OUTCOME_RELEASE, kick=True)),
            ("touch_without_control", transition(reset, touch, receiver, intent=INTENT_CONTROL, outcome=receipt_outcome)),
            ("control_confirmed", transition(reset, control)),
            ("control_retained", transition(reset, retained)),
        )
        rows = []
        for stage, result in frames:
            row = check.compare(before, result)
            confirmed = stage == "control_confirmed"
            if ((row["forward_pass"], row["interception"]) != (expected if confirmed else (False, False))
                    or row["completed_pass"] != (confirmed and passer == home_passer)):
                raise RuntimeError(f"unexpected reward flags in {name}/{stage}: {row}")
            rows.append({"stage": stage, "tick": int(result.rollout.state.control_tick), **row})
            before = result.rollout.state
        report[name] = {"passer_id": int(initial.players.player_id[passer]),
                        "receiver_id": int(initial.players.player_id[receiver]), "frames": rows}
    check.reset()
    return report


def run_match(env, reset, checks, seed, max_steps, event_file):
    policy = make_rule_based_policy(env)
    roster = env.roster_metadata_si(reset.rollout)
    rollout = reset.rollout
    memory = policy.initialize(env.observe_all_si(rollout), roster)
    rule_key, physics_key = jax.random.split(jax.random.key(seed))
    choose = jax.jit(lambda r, p: policy.step(env.observe_all_si(r), roster, p, rule_key))
    advance = jax.jit(lambda r, a, k: env.step_with_events(r, reset.setup, a, k))
    counts = [Counter() for _ in checks]
    totals = [Counter() for _ in checks]
    teams = np.asarray(roster.team_id)
    ids = np.asarray(roster.player_id)
    steps = 0
    done = False
    print("Starting 5v5 rule-based match. The first step compiles the policy and environment.", flush=True)
    while not done and (not max_steps or steps < max_steps):
        decision = choose(rollout, memory)
        memory = decision.state
        result = advance(rollout, decision.action, jax.random.fold_in(physics_key, steps))
        before, receipt = jax.device_get((rollout.state, result))
        after = receipt.rollout.state
        contact = receipt.events.deliberate_contact
        releases = contact.kick_applied & (contact.intent == INTENT_PASS) & (contact.outcome == OUTCOME_RELEASE)
        interception_contacts = contact.outcome == OUTCOME_INTERCEPTION
        events = [
            {"substep": i, "team": int(teams[slot]), "player_id": int(ids[slot]),
             "kind": "pass_release" if releases[i] else "engine_interception_contact"}
            for i in np.flatnonzero(releases | interception_contacts).tolist() if (slot := int(contact.actor[i])) >= 0
        ]
        rows = []
        for team, check in enumerate(checks):
            row = check.compare(before, receipt)
            rows.append({"team": team, **row})
            for key in ("open_play", "completed_pass", "forward_pass", "interception"):
                counts[team][key] += int(row[key])
            for event in events:
                if event["team"] == team:
                    counts[team][event["kind"]] += 1
            for key in ("baseline", "fine_grained", "difference", "forward_pass_bonus", "interception_bonus"):
                totals[team][key] += row[key]
        if events or any(row["completed_pass"] or row["interception"] for row in rows):
            write_line(event_file, {
                "tick": int(before.control_tick), "next_tick": int(after.control_tick),
                "ball_xyz_m": after.ball.position.tolist(), "score": after.score.tolist(),
                "stored_carrier_slot": int(after.possession.player), "events": events, "rewards": rows,
                "physical_contacts": [slots[occurred].tolist() for slots, occurred in
                                      zip(receipt.events.contacts.actor, receipt.events.contacts.occurred, strict=True)],
                "baseline_pass_trace": [check.fine.baseline.pass_trace for check in checks],
            })
        rollout = result.rollout
        steps += 1
        done = bool(receipt.done)
        if steps % 1024 == 0:
            event_file.flush()
            print(f"{steps} steps checked; score={after.score.tolist()}", flush=True)
    return {"mode": "rule_vs_rule", "steps": steps, "step_limit": max_steps or None, "done": done,
            "terminated": bool(receipt.terminated), "truncated": bool(receipt.truncated),
            "score": after.score.tolist(), "policy_configuration": repr(policy.config),
            "team_results": [{"team": team, "counts": dict(counts[team]), "reward_sums": dict(totals[team])}
                             for team in range(len(checks))]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--steps", type=int, default=4096, help="rule match step limit; 0 runs to the end")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixtures-only", action="store_true", help="skip the rule match")
    args = parser.parse_args()
    if args.steps < 0 or args.seed < 0:
        parser.error("--steps and --seed must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    env, reset = make_5v5_env(args.seed)
    roster = env.roster_metadata_si(reset.rollout)
    checks = [RewardCheck(env, team) for team in (0, 1)]
    root = Path(__file__).resolve().parents[1]
    sources = ("project/check_fine_grained_reward_5v5.py", "project/check_pass_reward_reception.py",
               "project/envs/reward_baseline.py", "project/envs/reward_baseline_adapter.py",
               "project/envs/reward_fine_grained.py", "project/envs/messi_5v5.py", "src/footballworld/environment/api.py")
    report = {"status": "running", "seed": args.seed, "backend": jax.default_backend(),
              "devices": [str(device) for device in jax.devices()], "control_dt_seconds": env.timebase.control_dt,
              "configuration": repr(env), "player_ids": roster.player_id.tolist(), "team_ids": roster.team_id.tolist(),
              "baseline_weights": asdict(BASELINE_WEIGHTS), "fine_grained_weights": asdict(FINE_WEIGHTS),
              "source_sha256": {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in sources}}
    summary_path = args.output / "summary.json"
    write_json(summary_path, report)
    try:
        report["controlled_cases"] = {"mode": "synthetic_contact_receipts", "cases": controlled_cases(env, reset, checks[0])}
        write_json(summary_path, report)
        print(f"Controlled cases passed: {len(report['controlled_cases']['cases'])}", flush=True)
        if not args.fixtures_only:
            with (args.output / "events.jsonl").open("x") as event_file:
                report["match"] = run_match(env, reset, checks, args.seed, args.steps, event_file)
            for team in report["match"]["team_results"]:
                print(f"Team {team['team']}: {team['counts']}", flush=True)
    except Exception as error:
        report.update(status="failed", error=str(error))
        write_json(summary_path, report)
        raise
    report["status"] = "complete"
    write_json(summary_path, report)
    print(f"Results: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
