"""Compare reward candidates across five 11v11 tactical opponents in one JAX batch."""

import argparse
import json
import math
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.contact import INTENT_PASS, INTENT_SHOT, OUTCOME_RELEASE, OUTCOME_TACKLE_WON
from footballworld.policies import TacticalPlan, make_rule_based_policy, tactical_plan_code
from project.check_baseline_reward_11v11 import (
    ROOT,
    hash_match_sources,
    initialize_actor,
    load_environment_module,
    match_keys,
)
from project.envs.reward_baseline import BaselineWeights, compute_goalkeeper_reward
from project.envs.reward_baseline_adapter import BaselineRewardAdapter
from project.reward_tuning_11v11 import DEFAULT_GK, RewardCandidate, parse_candidates
from project.utils.team_action import combine_team_actions


def stack_matches(matches):
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *matches)


def build_batch_step(env, setup, roster, si_roster, opponent, sample_actor, seed, mode):
    # The fixed 4-4-2 rosters and seeded streams are shared across opponents.
    _, _, actor_key, rule_key, physics_key = match_keys(seed)

    def rule_action(current, memory):
        return opponent.step(env.observe_all_si(current), si_roster, memory, rule_key)

    @jax.jit
    def choose(current, memory):
        rules = (
            jax.vmap(rule_action)(current, memory)
            if mode == "vectorized"
            else jax.lax.map(lambda inputs: rule_action(*inputs), (current, memory))
        )
        if sample_actor is None:
            return rules.action, rules.state
        sampled = jax.vmap(sample_actor, in_axes=(0, None, None))(current, roster, actor_key)
        action = jax.vmap(combine_team_actions, in_axes=(0, 0, None, None))(
            sampled, rules.action, roster.team_id, 0
        )
        return action, rules.state

    @jax.jit
    def advance(current, action, tick):
        key = jax.random.fold_in(physics_key, tick)
        if mode == "vectorized":
            return jax.vmap(env.step_with_events, in_axes=(0, None, 0, None))(
                current, setup, action, key
            )
        return env.step_with_events(
            current, setup, action, jnp.broadcast_to(key, (len(TacticalPlan),))
        )

    return choose, advance


def count_home_contact_events(contact, teams):
    actors = np.asarray(contact.actor)
    home = (actors >= 0) & (actors < len(teams)) & (teams[actors.clip(0, len(teams) - 1)] == 0)
    release = home & contact.kick_applied & (contact.outcome == OUTCOME_RELEASE)
    return {
        "pass_releases": int(np.count_nonzero(release & (contact.intent == INTENT_PASS))),
        "shot_releases": int(np.count_nonzero(release & (contact.intent == INTENT_SHOT))),
        "tackle_won_receipts": int(np.count_nonzero(home & (contact.outcome == OUTCOME_TACKLE_WON))),
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--minutes", type=float, help="simulated control time (default 45 minutes)")
    duration.add_argument("--steps", type=int, help="positive control-step budget, for short runs")
    parser.add_argument("--seed", type=int, default=0, help="shared match seed across tactical plans")
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--home-policy", choices=("actor", "rule"), default="actor")
    parser.add_argument("--batch-mode", choices=("vectorized", "bounded"), default="vectorized")
    parser.add_argument("--reward-config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    minutes = 45. if args.minutes is None and args.steps is None else args.minutes
    if minutes is not None and (not math.isfinite(minutes) or minutes <= 0):
        parser.error("--minutes must be finite and positive")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    try:
        raw = args.reward_config.read_bytes() if args.reward_config is not None else None
        _, tuning = parse_candidates(raw)
    except (OSError, ValueError, TypeError, OverflowError) as error:
        parser.error(f"--reward-config: {error}")

    plans = tuple(TacticalPlan)
    module = load_environment_module()
    env, reset = module.make_env(seed=args.seed)
    budget = args.steps if minutes is None else env.timebase.control_steps_for(minutes * 60, minimum=1)
    initial = reset.rollout
    roster = env.roster_metadata(initial)
    si_roster = env.roster_metadata_si(initial)
    teams = np.asarray(roster.team_id)
    if np.bincount(teams, minlength=2).tolist() != [11, 11]:
        raise ValueError("expected exactly 11 players on each team")

    sample_actor = None
    if args.home_policy == "actor":
        obs, params, sample_actor = initialize_actor(env, initial, roster, args.model_seed)
    opponent = make_rule_based_policy(env)
    memory = opponent.initialize(env.observe_all_si(initial), si_roster)
    memories = stack_matches([
        memory._replace(team_tactical_plan=memory.team_tactical_plan.at[1].set(tactical_plan_code(plan)))
        for plan in plans
    ])
    rollouts = stack_matches([initial] * len(plans))
    choose, advance = build_batch_step(
        env, reset.setup, roster, si_roster, opponent, sample_actor, args.seed, args.batch_mode
    )
    # Causal pass memories and reward accumulators are allocated separately for each match.
    adapters = [BaselineRewardAdapter(env, team=0) for _ in plans]
    candidates = [
        [RewardCandidate("baseline", "baseline", BaselineWeights(), DEFAULT_GK), *parse_candidates(raw)[0]]
        for _ in plans
    ]
    matches = [
        dict(opponent_plan=plan.value, steps=0, terminated=False, truncated=False,
             score=np.asarray(initial.state.score).tolist(),
             completed_passes=0, rewarded_shots=0, tackles=0)
        for plan in plans
    ]
    if args.home_policy == "rule":
        for match in matches:
            match["home_contact_events"] = dict(pass_releases=0, shot_releases=0, tackle_won_receipts=0)
    active = [True] * len(plans)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    if raw is not None:
        (output / "reward_config.json").write_bytes(raw)
    source_paths = [
        Path(__file__).resolve(), ROOT / "project/reward_tuning_11v11.py",
        *[ROOT / f"src/footballworld/policies/rule_based/{name}.py"
          for name in ("policy", "state", "tactical_plan")],
    ]
    write_json(output / "configuration.json", {
        "diagnostic_only": True, "opponent_plans": [plan.value for plan in plans],
        "seed": args.seed, "model_seed": args.model_seed if sample_actor is not None else None,
        "seed_strategy": "shared_across_plans",
        "requested_minutes": minutes, "requested_steps": budget, "batch_mode": args.batch_mode,
        "control_dt_seconds": env.timebase.control_dt, "backend": jax.default_backend(),
        "jax_version": jax.__version__, "devices": [str(device) for device in jax.devices()],
        "threefry_partitionable": bool(jax.config.jax_threefry_partitionable),
        "home_policy": ("fresh_random_MLP_frozen_no_updates_including_GK"
                        if sample_actor is not None else "environment_rule_based"),
        "home_plan": opponent.config.team_tactical_plans[0].value if sample_actor is None else None,
        "actor_input_dim": int(obs.shape[-1]) if sample_actor is not None else None,
        "configuration": repr(env),
        "opponent_base_configuration": repr(opponent.config), "formation": module.POSITIONS,
        "player_ids": roster.player_id.tolist(), "team_ids": roster.team_id.tolist(),
        "adapter": {"pressure_scale_m": 10., "pass_timeout_seconds": 5.},
        "field_baseline_weights": vars(BaselineWeights()), "goalkeeper_baseline_weights": vars(DEFAULT_GK),
        "reward_tuning": tuning, "source_sha256": hash_match_sources(source_paths),
    })
    if sample_actor is not None:
        with (output / "initial_actor.pkl").open("wb") as file:
            pickle.dump({"kind": "fresh_actor_inference_only", "input_dim": int(obs.shape[-1]),
                         "actor_params": jax.device_get(params)}, file)

    def record_progress(status):
        write_json(output / "summary.json", {
            "status": status, "diagnostic_only": True, "requested_steps": budget,
            "home_policy": args.home_policy,
            "matches": [
                {**match, "reward_comparison": [candidate.summary() for candidate in variants]}
                for match, variants in zip(matches, candidates, strict=True)
            ],
        })

    print(f"{len(plans)} matches, {budget} steps per match, {args.batch_mode}, {jax.devices()}", flush=True)
    record_progress("running")
    for tick in range(budget):
        action, memories = choose(rollouts, memories)
        result = advance(rollouts, action, np.uint32(tick))
        previous, receipt = jax.device_get((rollouts.state, result))
        for index, match in enumerate(matches):
            if not active[index]:
                continue
            state, transition = jax.tree.map(lambda leaf: leaf[index], (previous, receipt))
            signals = adapters[index].signals(state, transition)
            gk = compute_goalkeeper_reward(env, state, transition)
            for candidate in candidates[index]:
                candidate.observe(signals, env, state, transition, gk)
            match.update(steps=tick + 1, terminated=bool(transition.terminated),
                         truncated=bool(transition.truncated), score=transition.rollout.state.score.tolist())
            match["completed_passes"] += int(signals.completed_pass)
            match["rewarded_shots"] += int(signals.shot)
            match["tackles"] += int(signals.tackle)
            if args.home_policy == "rule":
                observed = count_home_contact_events(transition.events.deliberate_contact, teams)
                for name, count in observed.items():
                    match["home_contact_events"][name] += count
            active[index] = not bool(transition.done)
        rollouts = result.rollout
        if (tick + 1) % 256 == 0:
            record_progress("running")
            print(f"steps={tick + 1}/{budget} scores={[match['score'] for match in matches]}", flush=True)
        if not any(active):
            break
    record_progress("complete")
    print(f"Results: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
