"""Paired 11v11 field-player PPO pilot with a fixed rule-based goalkeeper."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.action import IntentAction
from footballworld.core.action_mapping import linf_radial_encode
from footballworld.core.constants import NO_PLAYER, NO_TEAM, RK_NONE
from footballworld.core.contact import ACTION_INTENT_COUNT, INTENT_CONTROL, INTENT_MOVE, INTENT_PASS
from footballworld.dynamics.contact_predicates import verified_controlled_carrier
from footballworld.environment.action_availability import intent_availability_hint
from footballworld.policies import make_rule_based_policy
from project.algorithms.buffer import Transition, stack_transitions
from project.algorithms.gae import compute_gae
from project.algorithms.optim import make_optimizer
from project.algorithms.update import ppo_update_epochs
from project.check_baseline_reward_11v11 import ROOT, hash_match_sources, load_environment_module, match_keys
from project.check_reward_tuning_11v11_batch import write_json
from project.envs.critic_encoder import encode_critic_state
from project.envs.obs_encoder import PLAYER_FEATURE_DIM, encode_mlp_observation
from project.envs.reward_baseline import BaselineWeights, compute_baseline_reward
from project.envs.reward_baseline_adapter import BaselineRewardAdapter
from project.models.action_head import HybridActionHead
from project.models.action_sampling import action_log_prob, sample_action
from project.models.critic import CentralizedCritic
from project.models.intent_guard import RELEASE_11V11_OBS_DIM, apply_retouch_guard
from project.models.mlp_actor import MLPActorBackbone
from project.pass_match_record import snapshot, write_frame, write_line
from project.pass_reward_diagnostic import PassDiagnostic
from project.utils.team_action import combine_team_actions


CHECKPOINT = ROOT / "project/releases/messi11_candidate_1059401/checkpoint.pkl"
# Deliberate diagnostic inputs for a short, low pass.
SHORT_PASS_DISTANCE_M = 3.0
SHORT_PASS_POWER = 0.30
SHORT_PASS_LAUNCH = -1.0
DEFAULT_LEARNING_RATE = 3e-4


def encode_release_observation(env, current, roster, si_obs, si_roster, roles, player_slots=None):
    obs = encode_mlp_observation(env.observe_all(current), roster)
    if player_slots is not None:
        count = obs.shape[0]
        player_end = count * PLAYER_FEATURE_DIM
        players = obs[:, :player_end].reshape(count, count, PLAYER_FEATURE_DIM)
        padded = jnp.zeros((count, 22, PLAYER_FEATURE_DIM), dtype=obs.dtype)
        padded = padded.at[:, player_slots, :].set(players)
        obs = jnp.concatenate((padded.reshape(count, -1), obs[:, player_end:]), axis=-1)
    availability = intent_availability_hint(
        si_obs, si_roster, ball=env.ball, stadium=env.stadium, reach=env.reach,
        scale=env.action_scale, body=env.body,
    )
    return jnp.concatenate((obs, roles, availability.astype(jnp.float32)), axis=-1)


def prepare_controlled_start(env, reset, slot, advance, seed):
    """Place a loose ball nearby, then obtain possession through a real CONTROL."""
    state = reset.rollout.state
    xy = state.players.position[slot] + jnp.asarray([0.3, 0.]) * state.attack_direction[0]
    state = state._replace(
        ball=state.ball._replace(
            position=jnp.concatenate((xy, jnp.asarray([env.ball.radius], dtype=xy.dtype))),
            velocity=jnp.zeros_like(state.ball.velocity), spin=jnp.zeros_like(state.ball.spin),
            live=jnp.bool_(True),
        ),
        restart=state.restart._replace(
            kind=jnp.int32(RK_NONE), team=jnp.int32(NO_TEAM), taker=jnp.int32(NO_PLAYER),
            substeps_remaining=jnp.int32(0), opened_control_tick=jnp.int32(-1),
        ),
        restart_layout_ready=jnp.bool_(False),
    )
    current = reset.rollout._replace(state=state)
    n = len(state.players.team_id)
    action = IntentAction.from_array(jnp.zeros(n, dtype=jnp.int32).at[slot].set(INTENT_CONTROL),
                                     jnp.zeros((n, 7), dtype=jnp.float32))
    key = jax.random.fold_in(jax.random.key(seed), 0x4354524C)
    for step in range(1, 5):
        result = advance(current, reset.setup, action, key)
        current = result.rollout
        if int(verified_controlled_carrier(current.state, env.ball, env.reach, env.action_scale)) == slot:
            return reset._replace(rollout=current), step
        if bool(result.done) or int(current.state.restart.kind) != RK_NONE:
            break
    raise RuntimeError(f"could not establish verified possession for slot {slot}")


def first_pass_controls(state, target, power):
    delta = state.players.position[target] - state.ball.position[:2]
    distance = float(jnp.linalg.norm(delta))
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("first-pass target must have a finite, nonzero distance from the ball")
    direction = delta * state.attack_direction[0]
    force = linf_radial_encode(direction, jnp.float32(power))
    return force, distance


def place_short_pass_receiver(env, reset, passer, target):
    state = reset.rollout.state
    origin = np.asarray(state.players.position[passer])
    sign = -1. if origin[1] >= 0 else 1.
    destination = origin + np.array([0.3 * float(state.attack_direction[0]),
                                     sign * SHORT_PASS_DISTANCE_M], dtype=origin.dtype)
    others = np.delete(np.asarray(state.players.position), target, axis=0)
    if (np.any(np.abs(destination) >= [env.stadium.half_length, env.stadium.half_width])
            or np.any(np.linalg.norm(others - destination, axis=1) < 1.)):
        raise ValueError("short-pass receiver placement is obstructed or outside the pitch")
    players = state.players._replace(position=state.players.position.at[target].set(destination))
    return reset._replace(rollout=reset.rollout._replace(state=state._replace(players=players)))


def field_reward_terms(signals, reward, weights):
    """Expose signed contributions to the existing learner reward."""
    active = signals.valid and signals.open_play_transition and signals.goal_reward == 0
    return {
        "goal": reward.goal,
        "progress": weights.attack * weights.progress * signals.progress if active else 0.,
        "pass": weights.attack * weights.completed_pass * signals.completed_pass if active else 0.,
        "shot": weights.attack * weights.shot * signals.shot if active else 0.,
        "pressure": weights.defense * weights.pressure * signals.pressure_change if active else 0.,
        "tackle": weights.defense * weights.tackle * signals.tackle if active else 0.,
        "opponent_progress": -weights.defense * weights.opponent_progress * signals.opponent_progress if active else 0.,
    }


def tally_reward_terms(totals, terms):
    for name, value in terms.items():
        term = totals.setdefault(name, {"sum": 0., "absolute_sum": 0., "nonzero_frames": 0})
        term["sum"] += value
        term["absolute_sum"] += abs(value)
        term["nonzero_frames"] += int(value != 0)


def run(args):
    env_module = load_environment_module()
    env, initial = env_module.make_env(seed=args.seed)
    roster = env.roster_metadata(initial.rollout)
    si_roster = env.roster_metadata_si(initial.rollout)
    slots = np.flatnonzero((np.asarray(roster.team_id) == 0) & ~np.asarray(roster.is_goalkeeper))
    if len(slots) != 10 or len(roster.team_id) != 22:
        raise ValueError("expected 10 home outfield slots in an 11v11 roster")
    action_teams = jnp.where(roster.is_goalkeeper, 1, roster.team_id)
    opponent = make_rule_based_policy(env)
    backbone, head, critic = MLPActorBackbone(hidden_dim=256), HybridActionHead(), CentralizedCritic()
    actor_optimizer = make_optimizer(learning_rate=args.actor_learning_rate)
    critic_optimizer = make_optimizer(learning_rate=DEFAULT_LEARNING_RATE)
    first_pass = None
    train_steps = args.train_steps or (27_000 if args.baseline_only else args.chunks * args.chunk_steps)
    eval_steps = args.eval_steps or (27_000 if args.baseline_only or args.evaluate_only else 2048)
    eval_seeds = args.eval_seeds or ([101] if args.baseline_only else [101, 102, 103])
    training_chunks = math.ceil(train_steps / args.chunk_steps)

    # Use the same trusted repository checkpoint and newly initialized critic in both arms.
    raw = CHECKPOINT.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    receipt = CHECKPOINT.with_name("inference_check.json")
    if digest != json.loads(receipt.read_text())["checkpoint_sha256"]:
        raise ValueError("released actor checkpoint differs from its inference receipt")
    initial_actor = jax.device_put(pickle.loads(raw)["actor_params"]["field"])
    roles = jax.nn.one_hot(jnp.asarray(env_module.ROLES * 2), 4)

    def policy_observation(current, si_obs):
        return encode_release_observation(env, current, roster, si_obs, si_roster, roles)

    def policy_distribution(actor, obs):
        latent = backbone.apply({"params": actor["backbone"]}, obs)
        return apply_retouch_guard(head.apply({"params": actor["head"]}, latent), obs)

    initial_si = env.observe_all_si(initial.rollout)
    initial_obs = policy_observation(initial.rollout, initial_si)
    if initial_obs.shape != (22, RELEASE_11V11_OBS_DIM):
        raise ValueError(f"unexpected release observation shape {initial_obs.shape}")
    jax.block_until_ready(policy_distribution(initial_actor, initial_obs))

    def critic_obs(current):
        return encode_critic_state(env.global_state_view(current), controlled_team=0)

    @jax.jit
    def choose(current, memory, actor, actor_key, rule_key):
        si_obs = env.observe_all_si(current)
        obs = policy_observation(current, si_obs)
        distribution = policy_distribution(actor, obs)
        sampled = sample_action(distribution, jax.random.fold_in(actor_key, current.state.control_tick))
        rule = opponent.step(si_obs, si_roster, memory, rule_key)
        action = combine_team_actions(sampled.action, rule.action, action_teams)
        log_prob = action_log_prob(distribution, sampled.action.intent, sampled.pre_tanh_continuous)
        return (action, rule.state, obs[slots], sampled.action.intent[slots],
                sampled.pre_tanh_continuous[slots], log_prob[slots])

    @jax.jit
    def advance(current, setup, action, physics_key):
        return env.step_with_events(current, setup, action,
                                    jax.random.fold_in(physics_key, current.state.control_tick))

    @jax.jit
    def observe_value(current, params):
        obs = critic_obs(current)
        return obs, critic.apply({"params": params}, obs[None, :])[0]

    def play(reset, seed, actor, value_params, weights, chunks, length, arm_dir=None,
             pass_probe=False, record=None, step_limit=None, updates_file=None):
        current = reset.rollout
        memory = opponent.initialize(env.observe_all_si(current), si_roster)
        _, _, actor_key, rule_key, physics_key = match_keys(seed)
        adapter = BaselineRewardAdapter(env, team=0)
        diagnostic = PassDiagnostic(env, roster.team_id, slots, adapter.pass_timeout) if pass_probe else None
        training = arm_dir is not None
        if training:
            actor_opt = actor_optimizer.init(actor)
            value_opt = critic_optimizer.init(value_params)
        stats = dict(steps=0, completed_passes=0, rewarded_shots=0, tackles=0,
                     score=[0, 0], reward_total=0.)
        if args.baseline_only or args.evaluate_only:
            stats["reward_terms"] = {}
        receive_pending = pass_probe and args.short_pass_fixture
        for index in range(chunks):
            transitions = []
            done = False
            chunk_terms = {}
            start_step = stats["steps"]
            chunk_reward = 0.
            chunk_budget = length if step_limit is None else min(length, step_limit - start_step)
            for _ in range(chunk_budget):
                action, memory, obs, intent, continuous, log_prob = choose(
                    current, memory, actor, actor_key, rule_key
                )
                if first_pass is not None and pass_probe and stats["steps"] == 0:
                    passer, force, launch = first_pass
                    stats["first_pass_replaced_intent"] = int(action.intent[passer])
                    action = action._replace(
                        intent=action.intent.at[passer].set(INTENT_PASS),
                        move=action.move.at[passer].set(0.),
                        force_to_ball=action.force_to_ball.at[passer].set(force),
                        launch=action.launch.at[passer].set(launch),
                        spin=action.spin.at[passer].set(0.),
                    )
                if receive_pending:
                    target = args.first_pass_target_slot
                    if stats["steps"] > 0:
                        passer = args.controlled_start_slot
                        action = action._replace(
                            intent=action.intent.at[passer].set(INTENT_MOVE),
                            move=action.move.at[passer].set(0.),
                        )
                    row = int(np.searchsorted(slots, target))
                    can_receive = stats["steps"] > 0 and bool(obs[row, -ACTION_INTENT_COUNT + INTENT_CONTROL])
                    action = action._replace(
                        intent=action.intent.at[target].set(INTENT_CONTROL if can_receive else INTENT_MOVE),
                        move=action.move.at[target].set(0.), force_to_ball=action.force_to_ball.at[target].set(0.),
                        spin=action.spin.at[target].set(0.),
                    )
                    if can_receive:
                        stats["scripted_receive_tick"] = int(current.state.control_tick)
                        receive_pending = False
                result = advance(current, reset.setup, action, physics_key)
                state, receipt = jax.device_get((current.state, result))
                signals = adapter.signals(state, receipt)
                if diagnostic is not None:
                    chosen, available = jax.device_get((action.intent[slots], obs[:, -ACTION_INTENT_COUNT + INTENT_PASS]))
                    diagnostic.observe(int(state.control_tick), chosen, available, receipt, signals)
                if receive_pending and not signals.open_play_transition:
                    receive_pending = False
                reward = compute_baseline_reward(signals, weights)
                if "reward_terms" in stats:
                    terms = field_reward_terms(signals, reward, weights)
                    if not math.isclose(sum(terms.values()), reward.total, rel_tol=1e-9, abs_tol=1e-12):
                        raise RuntimeError(f"field reward breakdown differs at step {stats['steps']}")
                    tally_reward_terms(stats["reward_terms"], terms)
                    tally_reward_terms(chunk_terms, terms)
                    chunk_reward += reward.total
                if record is not None:
                    write_frame(record, int(state.control_tick), jax.device_get(action), receipt, signals, reward)
                    if (stats["steps"] + 1) % 256 == 0:
                        record.flush()
                        print(f"Recorded {stats['steps'] + 1}/{length} control steps", flush=True)
                if training:
                    encoded, value = observe_value(current, value_params)
                    transitions.append(Transition(
                        actor_obs=obs, critic_obs=encoded, intent=intent, pre_tanh_continuous=continuous,
                        log_prob=log_prob, value=value, reward=jnp.float32(reward.total),
                        terminated=result.terminated, truncated=result.truncated, done=result.done,
                        base_reward=jnp.float32(reward.goal),
                        shaping_reward=jnp.float32(reward.total - reward.goal),
                        retouch_guard_enabled=jnp.bool_(True),
                    ))
                stats["steps"] += 1
                stats["completed_passes"] += signals.completed_pass
                stats["rewarded_shots"] += signals.shot
                stats["tackles"] += signals.tackle
                stats["reward_total"] += reward.total
                if args.evaluate_only and stats["steps"] % 4096 == 0:
                    print(f"Evaluation seed={seed}: {stats['steps']}/{length}, "
                          f"score={receipt.rollout.state.score.tolist()}", flush=True)
                current = result.rollout
                done = bool(receipt.done)
                if done:
                    break
            stats["score"] = np.asarray(current.state.score).tolist()
            if training:
                batch = stack_transitions(transitions)
                _, bootstrap = observe_value(current, value_params)
                advantages, returns = compute_gae(
                    batch.reward, batch.value, bootstrap, batch.terminated, batch.truncated
                )
                actor, value_params, actor_opt, value_opt, metrics = ppo_update_epochs(
                    actor, value_params, actor_opt, value_opt, actor_optimizer, critic_optimizer,
                    backbone, head, critic, batch, advantages, returns, num_epochs=2,
                )
                if not metrics or not all(np.isfinite(float(v)) for row in metrics for v in row):
                    raise RuntimeError("PPO produced missing or nonfinite metrics")
                progress = dict(**stats, updates=index + 1, last_metrics=metrics[-1]._asdict())
                progress["last_metrics"] = {k: float(v) for k, v in progress["last_metrics"].items()}
                if updates_file is not None:
                    write_line(updates_file, {
                        "update": index + 1, "start_step": start_step, "end_step": stats["steps"],
                        "score_after": stats["score"], "reward_total": chunk_reward,
                        "reward_terms": chunk_terms, "target_kl": 0.02,
                        "epochs": [{k: float(v) for k, v in row._asdict().items()} for row in metrics],
                    })
                    updates_file.flush()
                write_json(arm_dir / "training.json", progress)
                print(arm_dir.name, progress, flush=True)
            if done:
                break
        if diagnostic is not None:
            stats["pass_diagnostic"] = diagnostic.counts
            stats["pass_request_receipts"] = diagnostic.requests
        return actor, value_params, stats

    args.output.mkdir(parents=True, exist_ok=False)
    mode = ("frozen_pass_diagnostic" if args.diagnose_pass else
            "evaluation_only" if args.evaluate_only else "baseline_ppo" if args.baseline_only else "paired_ppo")
    report = {
        "status": "running", "diagnostic_only": True, "seed": args.seed,
        "mode": mode,
        "eval_seeds": eval_seeds, "chunks": training_chunks, "chunk_steps": args.chunk_steps,
        "train_step_budget": None if args.evaluate_only else train_steps, "eval_steps": eval_steps,
        "actor_learning_rate": args.actor_learning_rate, "critic_learning_rate": DEFAULT_LEARNING_RATE,
        "fixed_rule_goalkeeper": True, "opponent": repr(opponent.config),
        "checkpoint_sha256": digest, "actor_observation_dim": RELEASE_11V11_OBS_DIM,
        "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
        "jax_version": jax.__version__, "formation": env_module.POSITIONS, "arms": {},
        "source_sha256": hash_match_sources([
            Path(__file__).resolve(), *[ROOT / path for path in (
                "project/algorithms/gae.py", "project/algorithms/update.py", "project/algorithms/ppo.py",
                "project/algorithms/optim.py", "project/envs/critic_encoder.py", "project/models/intent_guard.py",
                "project/pass_reward_diagnostic.py", "project/pass_match_record.py",
            )],
        ]),
    }
    write_json(args.output / "summary.json", report)
    baseline = BaselineWeights()
    if args.evaluate_only:
        actors = [("initial", CHECKPOINT, digest, initial_actor)]
        for name, path in args.evaluation_actor:
            checkpoint = path.read_bytes()
            params = jax.device_put(pickle.loads(checkpoint)["actor_params"])
            jax.block_until_ready(policy_distribution(params, initial_obs))
            actors.append((name, path, hashlib.sha256(checkpoint).hexdigest(), params))
        for seed in eval_seeds:
            reset = env_module.reset_env(env, seed)
            for name, path, model_digest, params in actors:
                print(f"Evaluating {name}, seed={seed}, step budget={eval_steps}", flush=True)
                model = report["arms"].setdefault(name, {
                    "checkpoint": str(path), "checkpoint_sha256": model_digest, "evaluation": [],
                })
                _, _, stats = play(reset, seed, params, None, baseline, 1, eval_steps)
                model["evaluation"].append({"seed": seed, **stats})
                write_json(args.output / "summary.json", report)
                print(f"Finished {name}, seed={seed}, score={stats['score']}", flush=True)
        report["status"] = "complete"
        write_json(args.output / "summary.json", report)
        print(f"Results: {args.output / 'summary.json'}", flush=True)
        return
    if args.diagnose_pass:
        if args.controlled_start_slot is not None:
            slot = args.controlled_start_slot
            if slot not in slots:
                raise ValueError("--controlled-start-slot must select a home outfield slot")
            target = args.first_pass_target_slot
            if target is not None and (target == slot or target not in slots):
                raise ValueError("--first-pass-target-slot must select a different home outfield slot")
            if args.short_pass_fixture:
                initial = place_short_pass_receiver(env, initial, slot, target)
            initial, setup_steps = prepare_controlled_start(env, initial, slot, advance, args.seed)
            current = initial.rollout
            obs = policy_observation(current, env.observe_all_si(current))
            logits = policy_distribution(initial_actor, obs).intent_logits[slot]
            report["controlled_start"] = {
                "kick_setup_steps": setup_steps, "carrier_slot": slot, "initial_tick": int(current.state.control_tick),
                "pass_available": bool(obs[slot, -ACTION_INTENT_COUNT + INTENT_PASS]),
                "pass_probability": float(jax.nn.softmax(logits)[INTENT_PASS]),
                "scenario": "nearby loose ball followed by verified environment CONTROL",
            }
            if target is not None:
                power = SHORT_PASS_POWER if args.short_pass_fixture else opponent.config.pass_power
                launch = SHORT_PASS_LAUNCH if args.short_pass_fixture else opponent.config.pass_launch
                force, distance = first_pass_controls(current.state, target, power)
                first_pass = (slot, force, launch)
                report["first_pass_override"] = {
                    "tick": int(current.state.control_tick), "passer_slot": slot,
                    "target_slot": target, "distance_m": distance,
                    "power": power, "launch": launch,
                    "control_provenance": ("short-pass diagnostic inputs" if args.short_pass_fixture
                                           else "FootballWorld rule-policy default pass power and launch"),
                }
                if args.short_pass_fixture:
                    report["short_pass_fixture"] = True
            write_json(args.output / "summary.json", report)
        print(f"Frozen pass diagnostic on {jax.devices()}, seed={args.seed}, steps={args.diagnostic_steps}", flush=True)
        if args.record_match:
            trace = args.output / "match.jsonl"
            report["match_record"] = trace.name
            write_json(args.output / "summary.json", report)
            state = jax.device_get(initial.rollout.state)
            with trace.open("x") as file:
                write_line(file, {
                    "type": "initial", "schema": "messi.control-frame-match/1",
                    "control_dt_seconds": float(env.timebase.control_dt),
                    "player_ids": state.players.player_id.tolist(), "team_ids": state.players.team_id.tolist(),
                    "pitch_length_m": float(env.stadium.length), "pitch_width_m": float(env.stadium.width),
                    "state": snapshot(state),
                })
                _, _, stats = play(initial, args.seed, initial_actor, None, baseline, 1, args.diagnostic_steps,
                                   pass_probe=True, record=file)
        else:
            _, _, stats = play(initial, args.seed, initial_actor, None, baseline, 1, args.diagnostic_steps,
                               pass_probe=True)
        report.update(status="complete", diagnostic_steps=args.diagnostic_steps, rollout=stats)
        write_json(args.output / "summary.json", report)
        print(f"Results: {args.output / 'summary.json'}", flush=True)
        return
    initial_critic = critic.init(jax.random.fold_in(jax.random.key(args.seed), 31),
                                 critic_obs(initial.rollout)[None, :])["params"]
    variants = [("baseline", baseline)]
    if not args.baseline_only:
        variants.append(("half_pass_reward", replace(baseline, completed_pass=baseline.completed_pass / 2)))
    for name, weights in variants:
        arm_dir = args.output / name
        arm_dir.mkdir()
        print(f"Training {name} on {jax.devices()}", flush=True)
        with (arm_dir / "updates.jsonl").open("x") if args.baseline_only else nullcontext() as updates_file:
            actor, value_params, stats = play(
                initial, args.seed, initial_actor, initial_critic, weights, training_chunks,
                args.chunk_steps, arm_dir, step_limit=train_steps, updates_file=updates_file,
            )
        with (arm_dir / "checkpoint.pkl").open("wb") as file:
            pickle.dump(jax.device_get({"actor_params": actor, "critic_params": value_params}), file)
        parameter_delta = max(float(np.max(np.abs(np.asarray(new) - np.asarray(old))))
                              for new, old in zip(jax.tree.leaves(actor), jax.tree.leaves(initial_actor), strict=True))
        if not np.isfinite(parameter_delta) or parameter_delta <= 0:
            raise RuntimeError(f"{name} did not produce a finite actor parameter change")
        arm = {"weights": vars(weights), "training": stats,
               "max_actor_parameter_delta": parameter_delta, "evaluation": []}
        report["arms"][name] = arm
        write_json(args.output / "summary.json", report)
        if args.baseline_only:
            arm["initial_evaluation"] = []
        for seed in eval_seeds:
            reset = env_module.reset_env(env, seed)
            if args.baseline_only:
                _, _, before = play(reset, seed, initial_actor, initial_critic, baseline, 1, eval_steps)
                arm["initial_evaluation"].append({"seed": seed, **before})
                write_json(args.output / "summary.json", report)
            _, _, score = play(reset, seed, actor, value_params, baseline, 1, eval_steps)
            arm["evaluation"].append({"seed": seed, **score})
            write_json(args.output / "summary.json", report)
            print(f"Evaluation {name}, seed {seed}: {score}", flush=True)
    report["status"] = "complete"
    write_json(args.output / "summary.json", report)
    print(f"Results: {args.output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--diagnose-pass", action="store_true", help="run a frozen rollout without PPO")
    modes.add_argument("--baseline-only", action="store_true", help="train the baseline only and evaluate before/after")
    modes.add_argument("--evaluate-only", action="store_true", help="evaluate the initial and supplied actors without PPO")
    parser.add_argument("--evaluation-actor", nargs=2, action="append", default=[], metavar=("NAME", "CHECKPOINT"),
                        help="evaluate an additional locally trusted PPO checkpoint")
    parser.add_argument("--diagnostic-steps", type=int, default=2048)
    parser.add_argument("--record-match", action="store_true", help="write control frames during pass diagnosis")
    parser.add_argument("--controlled-start-slot", type=int, help="home outfield slot to control the ball before diagnosis")
    parser.add_argument("--first-pass-target-slot", type=int, help="override the first action with a pass toward this slot")
    parser.add_argument("--short-pass-fixture", action="store_true", help="place a nearby receiver and request one CONTROL")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--chunks", type=int, help="number of PPO rollout chunks")
    budget.add_argument("--train-steps", type=int, help="exact budget of PPO control steps")
    parser.add_argument("--chunk-steps", type=int, default=256)
    parser.add_argument("--actor-learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--eval-steps", type=int)
    parser.add_argument("--eval-seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.evaluation_actor and not args.evaluate_only:
        parser.error("--evaluation-actor requires --evaluate-only")
    names = [name for name, _ in args.evaluation_actor]
    if "initial" in names or len(names) != len(set(names)):
        parser.error("evaluation actor names must be unique and cannot be 'initial'")
    args.evaluation_actor = [(name, Path(path)) for name, path in args.evaluation_actor]
    if args.record_match and not args.diagnose_pass:
        parser.error("--record-match requires --diagnose-pass")
    if args.controlled_start_slot is not None and not args.diagnose_pass:
        parser.error("--controlled-start-slot requires --diagnose-pass")
    if args.first_pass_target_slot is not None and args.controlled_start_slot is None:
        parser.error("--first-pass-target-slot requires --controlled-start-slot")
    if args.short_pass_fixture and args.first_pass_target_slot is None:
        parser.error("--short-pass-fixture requires --first-pass-target-slot")
    counts = (args.chunks, args.train_steps, args.chunk_steps, args.eval_steps, args.diagnostic_steps)
    if any(value is not None and value <= 0 for value in counts):
        parser.error("chunks and step counts must be positive")
    if not math.isfinite(args.actor_learning_rate) or args.actor_learning_rate <= 0:
        parser.error("--actor-learning-rate must be finite and positive")
    if args.chunks is not None:
        args.train_steps = args.chunks * args.chunk_steps
    args.chunks = 8 if args.chunks is None else args.chunks
    args.eval_seeds = args.eval_seeds or ([101] if args.baseline_only else [101, 102, 103])
    if len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error("evaluation seeds must be unique")
    if not (args.diagnose_pass or args.evaluate_only) and args.seed in args.eval_seeds:
        parser.error("training and evaluation seeds must be distinct")
    run(args)


if __name__ == "__main__":
    main()
