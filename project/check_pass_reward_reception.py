"""Run controlled 11v11 pass-reward receipt cases from before the kick."""

import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.constants import NO_PLAYER, NO_TEAM, RK_NONE
from footballworld.core.contact import (
    INTENT_CONTROL, INTENT_PASS, INTENT_SOURCE_POLICY, MECHANISM_FOOT,
    MECHANISM_PASSIVE_BODY, OUTCOME_RELEASE, OUTCOME_TRAP,
)
from footballworld.environment.transition import _empty_substep_events
from project.check_baseline_reward_11v11 import hash_match_sources, load_environment_module
from project.check_reward_tuning_11v11_batch import write_json
from project.envs.reward_baseline import BaselineWeights, compute_baseline_reward
from project.envs.reward_baseline_adapter import BaselineRewardAdapter


def placed_state(env, state, tick, xy, carrier):
    """Build an explicit open-play state for the adapter's physical carrier check."""
    return state._replace(
        control_tick=jnp.int32(tick),
        ball=state.ball._replace(
            position=jnp.array([*xy, env.ball.radius], dtype=jnp.float32), live=jnp.bool_(True),
        ),
        possession=state.possession._replace(
            player=jnp.int32(carrier), team=jnp.int32(0 if carrier >= 0 else NO_TEAM),
            control_ticks=jnp.int32(2 if carrier >= 0 else 0),
        ),
    )


def transition(reset, state, touch_slot=NO_PLAYER, *, intent=None, outcome=None, kick=False):
    """Supply controlled contact receipts in the representation used by step_with_events."""
    events = jax.tree.map(lambda x: x[None, ...], _empty_substep_events(jnp.float32))
    if touch_slot >= 0:
        mechanism = MECHANISM_PASSIVE_BODY if intent is None else MECHANISM_FOOT
        contacts = events.contacts
        events = events._replace(contacts=contacts._replace(
            occurred=contacts.occurred.at[0, 0].set(True),
            actor=contacts.actor.at[0, 0].set(touch_slot),
            position=contacts.position.at[0, 0].set(state.ball.position),
            mechanism=contacts.mechanism.at[0, 0].set(mechanism),
        ))
        if intent is not None:
            contact = events.deliberate_contact
            events = events._replace(deliberate_contact=contact._replace(
                actor=contact.actor.at[0].set(touch_slot), mechanism=contact.mechanism.at[0].set(mechanism),
                intent=contact.intent.at[0].set(intent), outcome=contact.outcome.at[0].set(outcome),
                kick_applied=contact.kick_applied.at[0].set(kick),
                intent_source=contact.intent_source.at[0].set(INTENT_SOURCE_POLICY),
            ))
    return SimpleNamespace(
        rollout=reset.rollout._replace(state=state), reward=jnp.zeros(2, dtype=jnp.float32),
        terminal_frozen=False, restart_opened=False, halftime_reset=False,
        event_budget_exhausted=False, contest_override_valid=True, events=events,
    )


def compare(seed):
    env, reset = load_environment_module().make_env(seed=seed)
    state = reset.rollout.state
    player_ids = np.asarray(state.players.player_id)
    passer, receiver = (int(np.flatnonzero(player_ids == player_id)[0]) for player_id in (3, 10))
    if (len(player_ids) != 22 or any(int(state.players.team_id[slot]) != 0
                                    or bool(state.players.is_goalkeeper[slot]) for slot in (passer, receiver))):
        raise ValueError("expected home outfield players 3 and 10 in the 11v11 roster")
    attack = int(state.attack_direction[0])
    origin = (-12. * attack, 0.)
    target = (-9. * attack, 0.)
    players = state.players._replace(position=state.players.position.at[passer].set(jnp.array(origin))
                                    .at[receiver].set(jnp.array(target)))
    base = state._replace(
        players=players,
        restart=state.restart._replace(kind=jnp.int32(RK_NONE), team=jnp.int32(NO_TEAM),
                                       taker=jnp.int32(NO_PLAYER), substeps_remaining=jnp.int32(0)),
    )
    before = placed_state(env, base, 0, origin, passer)
    loose = placed_state(env, base, 1, (origin[0] + 0.8 * attack, 0.), NO_PLAYER)
    release = transition(reset, loose, passer, intent=INTENT_PASS, outcome=OUTCOME_RELEASE, kick=True)
    adapter = BaselineRewardAdapter(env, team=0, trace_pass=True)
    weights = BaselineWeights()
    cases = {}
    for name, delay, early_touch in (
        ("immediate_control", False, False),
        ("delayed_control_without_touch", True, False),
        ("delayed_control_after_receiver_touch", True, True),
    ):
        adapter.reset()
        receive_tick = 3 if delay else 2
        received = placed_state(env, base, receive_tick, target, receiver)
        frames = [("kick", release)]
        if delay:
            near_receiver = placed_state(env, base, 2, target, NO_PLAYER)
            frames.append(("touch_without_control" if early_touch else "loose_ball",
                           transition(reset, near_receiver, receiver if early_touch else NO_PLAYER)))
        frames.extend((
            ("receiver_control", transition(reset, received, receiver, intent=INTENT_CONTROL, outcome=OUTCOME_TRAP)),
            ("retained_control", transition(reset, received._replace(control_tick=jnp.int32(receive_tick + 1)))),
        ))
        prior = before
        rows = []
        for stage, result in frames:
            signals = adapter.signals(prior, result)
            reward = compute_baseline_reward(signals, weights)
            after = result.rollout.state
            rows.append({
                "stage": stage, "tick": int(prior.control_tick), "next_tick": int(after.control_tick),
                "post_carrier_slot": int(after.possession.player),
                "contact_slots_by_substep": [
                    actors[occurred].tolist() for actors, occurred in
                    zip(np.asarray(result.events.contacts.actor), np.asarray(result.events.contacts.occurred), strict=True)
                ],
                "pass_trace": list(adapter.pass_trace), "completed_pass": signals.completed_pass,
                "pending_passer_slot": adapter.memory.actor, "field_reward": asdict(reward),
                "pass_reward": weights.attack * weights.completed_pass * signals.completed_pass,
            })
            prior = after
        cases[name] = {"completed_pass_events": sum(row["completed_pass"] for row in rows),
                       "pass_reward_total": sum(row["pass_reward"] for row in rows), "frames": rows}

    return {
        "mode": "synthetic_transition_fixture", "seed": seed,
        "passer_player_id": int(player_ids[passer]), "receiver_player_id": int(player_ids[receiver]),
        "before_kick": {"phase": "open_play", "passer_slot": passer, "receiver_slot": receiver,
                        "ball_xyz_m": before.ball.position.tolist(), "receiver_xy_m": players.position[receiver].tolist()},
        "control_dt_seconds": float(env.timebase.control_dt), "field_weights": asdict(weights),
        "source_sha256": hash_match_sources([Path(__file__).resolve()]), "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new result directory")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    report = compare(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "summary.json", report)
    for name, case in report["cases"].items():
        print(f"{name}: completed={case['completed_pass_events']}, pass_reward={case['pass_reward_total']:.4f}")
    print(f"Results: {args.output / 'summary.json'}")


if __name__ == "__main__":
    main()
