"""Train shared field and goalkeeper policies against five opponents in one JAX batch."""

import argparse
from dataclasses import asdict
import importlib.util
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.environment.episode import MAX_WALL_CONTROL_TICKS, regulation_elapsed_ticks
from footballworld.policies import make_rule_based_policy, tactical_plan_code
from footballworld.runtime import environment_fingerprint
from project.algorithms.buffer import Transition, stack_transitions
from project.algorithms.gae import compute_masked_gae
from project.algorithms.optim import make_optimizer
from project.algorithms.update import ppo_update_epochs
from project.check_baseline_reward_11v11 import ROOT, hash_match_sources, match_keys
from project.check_reward_tuning_11v11_batch import stack_matches, write_json
from project.envs.critic_encoder import encode_critic_state
from project.envs.messi_5v5 import DEFAULT_FORMATION_5V5, FORMATIONS_5V5, make_5v5_env, reset_5v5_env
from project.envs.reward_baseline import BaselineWeights, GoalkeeperWeights, compute_baseline_reward, compute_goalkeeper_reward
from project.envs.reward_baseline_adapter import BaselineRewardAdapter
from project.envs.reward_fine_grained import FineGrainedRewardAdapter, FineGrainedWeights, compute_fine_grained_reward
from project.models.action_head import HybridActionHead
from project.models.action_sampling import action_log_prob, sample_action
from project.models.critic import CentralizedCritic
from project.models.intent_guard import apply_retouch_guard
from project.models.mlp_actor import MLPActorBackbone
from project.models.position_actor import (
    FIELD_ACTOR_MODES, PositionLayers, field_position_sizes, position_actor_optimizer, split_field_actor,
)
from project.pass_match_record import write_line
from project.player_match_stats import PlayerMatchStats
from project.run_pass_reward_ppo_11v11 import encode_release_observation, field_reward_terms, tally_reward_terms
from project.run_role_reward_ppo_11v11 import (
    FIVE_ROLES, FRESH_HIDDEN_WIDTHS, GAMMA, GK_MOVEMENT, ROLES, TARGET_KL,
    actor_parameter_changes, five_player_slots, initialize_5v5_actors, initialize_role_actors, write_checkpoint,
)
from project.train_fresh_role_series_11v11 import OPPONENT_PLANS


CHUNK_STEPS = 128


@jax.jit
def match_gae(rewards, values, bootstrap, terminated, truncated, valid):
    """Apply time recursion per match before merging the time and match axes."""
    return jax.vmap(compute_masked_gae, in_axes=(1, 1, 0, 1, 1, 1, None), out_axes=1)(
        rewards, values, bootstrap, terminated, truncated, valid, GAMMA,
    )


def flatten_samples(value):
    return value.reshape((-1, *value.shape[2:]))


def complete_rows(rows, length):
    """Pad the last collection window without carrying another match across a boundary."""
    if len(rows) < length:
        padding = jax.tree.map(jnp.zeros_like, rows[0])
        rows.extend([padding] * (length - len(rows)))
    return stack_transitions(rows)


def build_steps(env, policy, indices, roles, player_slots, actor_models, actor_heads, critic):
    spec = importlib.util.spec_from_file_location("parallel_5v5_gk_movement", GK_MOVEMENT)
    movement = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(movement)

    def choose(rollout, roster, si_roster, memory, actors, critics, actor_key, rule_key):
        si = env.observe_all_si(rollout)
        obs = encode_release_observation(env, rollout, roster, si, si_roster, roles, player_slots)
        rule = policy.step(si, si_roster, memory, rule_key)
        action = rule.action
        value_obs = encode_critic_state(env.global_state_view(rollout), controlled_team=0)
        key = jax.random.fold_in(actor_key, rollout.state.control_tick)
        samples = {}
        for index, role in enumerate(ROLES):
            slots = indices[role]
            seen = obs[slots]
            latent = actor_models[role].apply({"params": actors[role]["backbone"]}, seen)
            dist = apply_retouch_guard(actor_heads[role].apply({"params": actors[role]["head"]}, latent), seen)
            sampled = sample_action(dist, jax.random.fold_in(key, index))
            log_prob = action_log_prob(dist, sampled.action.intent, sampled.pre_tanh_continuous)
            value = critic.apply({"params": critics[role]}, value_obs[None, :])[0]
            samples[role] = (seen, sampled.action.intent, sampled.pre_tanh_continuous, log_prob, value)
            action = jax.tree.map(lambda full, rows: full.at[slots].set(rows), action, sampled.action)
        action, _, _ = movement.limit_gk_move(env, rollout.state, action)
        return action, rule.state, samples, value_obs

    @jax.jit
    def choose_batch(rollouts, rosters, si_rosters, memories, actors, critics, actor_keys, rule_keys):
        return jax.vmap(choose, in_axes=(0, 0, 0, 0, None, None, 0, 0))(
            rollouts, rosters, si_rosters, memories, actors, critics, actor_keys, rule_keys,
        )

    @jax.jit
    def advance_batch(rollouts, setups, actions, physics_keys):
        keys = jax.vmap(jax.random.fold_in)(physics_keys, rollouts.state.control_tick)
        return jax.vmap(env.step_with_events)(rollouts, setups, actions, keys)

    return choose_batch, advance_batch


def reward_terms(adapter, env, before, receipt, field_weights, fine_weights, gk_weights):
    signals = adapter.signals(before, receipt)
    if isinstance(adapter, FineGrainedRewardAdapter):
        reward = compute_fine_grained_reward(signals, field_weights, fine_weights)
        field = {**field_reward_terms(signals.baseline, reward.baseline, field_weights),
                 "forward_pass_bonus": reward.forward_pass_bonus, "interception_bonus": reward.interception_bonus,
                 "total": reward.total}
    else:
        reward = compute_baseline_reward(signals, field_weights)
        field = {**field_reward_terms(signals, reward, field_weights), "total": reward.total}
    return {"field": field, "gk": asdict(compute_goalkeeper_reward(env, before, receipt, gk_weights))}


def match_seeds(training_seed, set_index):
    return [training_seed + 3 * (set_index * len(OPPONENT_PLANS) + index) for index in range(len(OPPONENT_PLANS))]


def prepare_set(env, policy, seeds, formation, first=None):
    resets = [reset_5v5_env(env, seed, formation=formation) if index or first is None else first
              for index, seed in enumerate(seeds)]
    rosters = [env.roster_metadata(r.rollout) for r in resets]
    si_rosters = [env.roster_metadata_si(r.rollout) for r in resets]
    memories = stack_matches([
        policy.initialize(env.observe_all_si(r.rollout), metadata) for r, metadata in zip(resets, si_rosters, strict=True)
    ])
    plans = jnp.asarray([tactical_plan_code(plan) for plan in OPPONENT_PLANS], dtype=jnp.int32)
    memories = memories._replace(team_tactical_plan=memories.team_tactical_plan.at[:, 1].set(plans))
    keys = tuple(jnp.stack(keys) for keys in zip(*(match_keys(seed)[2:] for seed in seeds)))
    return (stack_matches([r.rollout for r in resets]), stack_matches([r.setup for r in resets]),
            stack_matches(rosters), stack_matches(si_rosters), memories, keys)


def run(args):
    actor_mode = getattr(args, "field_actor_mode", "shared")
    if actor_mode == "position" and args.formation_5v5 != "2-1-1":
        raise ValueError("position actors in 5v5 require the 2-1-1 formation")
    env, first = make_5v5_env(args.seed, formation=args.formation_5v5)
    policy = make_rule_based_policy(env)
    first_roster = env.roster_metadata(first.rollout)
    first_si_roster = env.roster_metadata_si(first.rollout)
    team = np.asarray(first_roster.team_id) == 0
    keepers = np.asarray(first_roster.is_goalkeeper)
    indices = {"field": np.flatnonzero(team & ~keepers), "gk": np.flatnonzero(team & keepers)}
    roles = jax.nn.one_hot(jnp.asarray(FIVE_ROLES[args.formation_5v5] * 2), 4)
    player_slots = jnp.asarray(five_player_slots(args.formation_5v5))
    backbone, head, critic = MLPActorBackbone(*FRESH_HIDDEN_WIDTHS), HybridActionHead(), CentralizedCritic(*FRESH_HIDDEN_WIDTHS)
    obs = encode_release_observation(env, first.rollout, first_roster, env.observe_all_si(first.rollout),
                                     first_si_roster, roles, player_slots)
    actors = initialize_5v5_actors(initialize_role_actors(backbone, head, obs, indices, args.seed), args.formation_5v5)
    actor_models = dict.fromkeys(ROLES, backbone)
    actor_heads = dict.fromkeys(ROLES, head)
    actor_optimizers = {role: make_optimizer(learning_rate=1e-4) for role in ROLES}
    if actor_mode == "position":
        sizes = field_position_sizes(FIVE_ROLES[args.formation_5v5], indices["field"])
        actors = split_field_actor(actors)
        actor_models["field"] = PositionLayers(backbone, sizes)
        actor_heads["field"] = PositionLayers(head, sizes)
        actor_optimizers["field"] = position_actor_optimizer(actor_optimizers["field"])
    initial_actors = dict(actors)
    value_obs = encode_critic_state(env.global_state_view(first.rollout), controlled_team=0)[None, :]
    critic_keys = jax.random.split(jax.random.fold_in(jax.random.key(args.seed), 31), len(ROLES))
    critics = {role: critic.init(key, value_obs)["params"] for role, key in zip(ROLES, critic_keys, strict=True)}
    critic_optimizer = make_optimizer(learning_rate=3e-4)
    actor_opts = {role: actor_optimizers[role].init(actors[role]) for role in ROLES}
    critic_opts = {role: critic_optimizer.init(critics[role]) for role in ROLES}
    choose, advance = build_steps(env, policy, indices, roles, player_slots, actor_models, actor_heads, critic)
    encode_batch = jax.jit(jax.vmap(lambda r: encode_critic_state(env.global_state_view(r), controlled_team=0)))
    family = FineGrainedRewardAdapter if args.field_reward == "fine-grained" else BaselineRewardAdapter
    batch_size = len(OPPONENT_PLANS)
    adapters = [family(env, team=0) for _ in OPPONENT_PLANS]
    field_weights, fine_weights, gk_weights = BaselineWeights(), FineGrainedWeights(), GoalkeeperWeights()
    guards = np.ones(batch_size, dtype=bool)
    zeros = np.zeros(batch_size, dtype=np.float32)
    checkpoint_options = {"players_per_team": 5, "field_reward": args.field_reward, "formation_5v5": args.formation_5v5}
    if actor_mode == "position":
        checkpoint_options["field_actor_mode"] = actor_mode
    args.output.mkdir(parents=True, exist_ok=False)
    summary_path = args.output / "summary.json"
    report = {"status": "running", **checkpoint_options, "seed": args.seed, "storage_axes": ["time", "match"],
              "devices": [str(device) for device in jax.devices()], "chunk_steps_per_match": args.chunk_steps,
              "runtime": environment_fingerprint(env),
              "max_steps_per_match": args.max_steps_per_match, "matches": [], "sets_per_seed": args.sets_per_seed,
              "scheduled_matches": batch_size * args.sets_per_seed, "completed_sets": 0, "set_checkpoints": [],
              "opponent_order": OPPONENT_PLANS,
              "control_dt_seconds": env.timebase.control_dt, "declared_fulltime_seconds": env.match.fulltime_seconds,
              "hidden_widths": FRESH_HIDDEN_WIDTHS, "rosters": [first_roster.player_id.tolist()] * batch_size,
              "formation": FORMATIONS_5V5[args.formation_5v5], "baseline_weights": asdict(field_weights),
              "fine_grained_weights": asdict(fine_weights) if family is FineGrainedRewardAdapter else None,
              "goalkeeper_weights": asdict(gk_weights), "gamma": GAMMA, "target_kl": TARGET_KL,
              "source_sha256": hash_match_sources([Path(__file__).resolve(), GK_MOVEMENT, *[ROOT / file for file in (
                  "project/run_role_reward_ppo_11v11.py", "project/envs/critic_encoder.py", "project/models/critic.py",
                  "project/models/intent_guard.py", "project/envs/reward_fine_grained.py", "project/algorithms/gae.py",
                  "project/algorithms/update.py", "project/algorithms/ppo.py", "project/algorithms/optim.py",
                  "project/run_pass_reward_ppo_11v11.py", "project/train_fresh_role_series_11v11.py",
                  "project/player_match_stats.py",
                  "src/footballworld/policies/rule_based/policy.py", "project/algorithms/buffer.py",
                  *(("project/models/position_actor.py",) if actor_mode == "position" else ()),
              )]])}
    write_json(summary_path, report)
    write_checkpoint(args.output / "checkpoint_initial.pkl", actors, critics, actor_opts, critic_opts, 0, **checkpoint_options)
    total_steps = rounds = 0
    updates = dict.fromkeys(ROLES, 0)
    with (args.output / "updates.jsonl").open("x") as log:
        for set_index in range(args.sets_per_seed):
            set_number = set_index + 1
            seeds = match_seeds(args.seed, set_index)
            rollouts, setups, rosters, si_rosters, memories, keys = prepare_set(
                env, policy, seeds, args.formation_5v5, first if set_index == 0 else None,
            )
            actor_keys, rule_keys, physics_keys = keys
            for adapter in adapters:
                adapter.reset()
            active = np.ones(batch_size, dtype=bool)
            role_ids = FIVE_ROLES[args.formation_5v5] * 2
            host_rosters = jax.device_get(rosters)
            player_stats = [
                PlayerMatchStats(jax.tree.map(lambda value: value[index], host_rosters), role_ids)
                for index in range(batch_size)
            ]
            match_reports = [
                {"set": set_number, "match_number": set_index * batch_size + index + 1,
                 "opponent": plan, "seed": seed, "steps": 0, "score": [0, 0],
                 "reward_terms": {role: {} for role in ROLES}}
                for index, (plan, seed) in enumerate(zip(OPPONENT_PLANS, seeds, strict=True))
            ]
            report["matches"].extend(match_reports)
            report["current_set"] = set_number
            write_json(summary_path, report)
            set_start_steps = total_steps
            print(f"Starting set {set_number}/{args.sets_per_seed}, match seeds={seeds}", flush=True)
            while active.any():
                chunk_start = time.perf_counter()
                start_steps = total_steps
                buffers = {role: [] for role in ROLES}
                masks = {role: [] for role in ROLES}
                for _ in range(args.chunk_steps):
                    action, memories, samples, values_obs = choose(rollouts, rosters, si_rosters, memories, actors, critics, actor_keys, rule_keys)
                    result = advance(rollouts, setups, action, physics_keys)
                    before, receipts = jax.device_get((rollouts.state, result))
                    after = receipts.rollout.state
                    rewards = {role: zeros.copy() for role in ROLES}
                    for index in np.flatnonzero(active):
                        state = jax.tree.map(lambda value: value[index], before)
                        receipt = jax.tree.map(lambda value: value[index], receipts)
                        player_stats[index].observe(receipt)
                        row = match_reports[index]
                        terms = reward_terms(adapters[index], env, state, receipt, field_weights, fine_weights, gk_weights)
                        for role in ROLES:
                            reward = terms[role]["total"]
                            if not math.isfinite(reward):
                                raise RuntimeError(f"nonfinite reward in match {index}, role {role}")
                            rewards[role][index] = reward
                            tally_reward_terms(row["reward_terms"][role], terms[role])
                        row.update(steps=row["steps"] + 1, score=receipt.rollout.state.score.tolist(),
                                   terminated=bool(receipt.terminated), truncated=bool(receipt.truncated))
                    for role in ROLES:
                        slots = indices[role]
                        obs, intent, continuous, log_prob, value = samples[role]
                        masks[role].append(active[:, None] & before.players.active[:, slots])
                        buffers[role].append(Transition(
                            actor_obs=obs, critic_obs=values_obs, intent=intent, pre_tanh_continuous=continuous,
                            log_prob=log_prob, value=value, reward=rewards[role],
                            terminated=receipts.terminated | ~after.players.active[:, slots].any(axis=1),
                            truncated=receipts.truncated, done=receipts.done,
                            base_reward=zeros, shaping_reward=zeros, retouch_guard_enabled=guards,
                            approach_shaping_reward=zeros, possession_shaping_reward=zeros, lawful_possession=zeros,
                        ))
                    total_steps += int(active.sum())
                    active &= ~receipts.done
                    if args.max_steps_per_match is not None:
                        active &= np.asarray([row["steps"] < args.max_steps_per_match for row in match_reports])
                    rollouts = result.rollout
                    if not active.any():
                        break

                final_obs = encode_batch(rollouts)
                metrics_by_role = {}
                for role in ROLES:
                    actor_mask = complete_rows(masks[role], args.chunk_steps)
                    valid = actor_mask.any(axis=-1)
                    if not bool(valid.any()):
                        continue
                    batch = complete_rows(buffers[role], args.chunk_steps)
                    bootstrap = critic.apply({"params": critics[role]}, final_obs)
                    advantages, returns = match_gae(batch.reward, batch.value, bootstrap, batch.terminated, batch.truncated, valid)
                    actors[role], critics[role], actor_opts[role], critic_opts[role], history = ppo_update_epochs(
                        actors[role], critics[role], actor_opts[role], critic_opts[role], actor_optimizers[role],
                        critic_optimizer, actor_models[role], actor_heads[role], critic,
                        jax.tree.map(flatten_samples, batch), flatten_samples(advantages),
                        flatten_samples(returns), num_epochs=2, target_kl=TARGET_KL,
                        valid_mask=flatten_samples(valid), actor_valid_mask=flatten_samples(actor_mask),
                    )
                    metrics = [{name: float(value) for name, value in epoch._asdict().items()} for epoch in history]
                    if not all(math.isfinite(value) for epoch in metrics for value in epoch.values()):
                        raise RuntimeError(f"nonfinite PPO metrics for {role}")
                    metrics_by_role[role] = {"valid_transitions": int(valid.sum()), "epochs": metrics}
                    updates[role] += 1
                rounds += 1
                elapsed = time.perf_counter() - chunk_start
                write_line(log, {"set": set_number, "round": rounds, "steps": total_steps, "collected": total_steps - start_steps,
                                 "seconds": elapsed, "transitions_per_second": (total_steps - start_steps) / elapsed,
                                 "model_updates": metrics_by_role})
                log.flush()
                report.update(steps=total_steps, ppo_rounds=rounds, updates=updates)
                write_json(summary_path, report)
                if start_steps == set_start_steps or rounds % 16 == 0:
                    print(f"set={set_number} round={rounds} transitions={total_steps} scores={[r['score'] for r in match_reports]}", flush=True)
                if total_steps // 25_000 > start_steps // 25_000:
                    write_checkpoint(args.output / "checkpoint_latest.pkl", actors, critics, actor_opts, critic_opts,
                                     total_steps, **checkpoint_options)

            final = jax.device_get(rollouts.state)
            for index, row in enumerate(match_reports):
                state = jax.tree.map(lambda value: value[index], final)
                row.update(regulation_ticks=int(regulation_elapsed_ticks(state)),
                           player_stats=player_stats[index].rows(),
                           full_match_finished=row["truncated"] and not row["terminated"]
                           and int(state.control_tick) < MAX_WALL_CONTROL_TICKS)
                if args.max_steps_per_match is None and not (row["full_match_finished"] or row["terminated"]):
                    raise RuntimeError(f"match {row['match_number']} hit the environment wall-clock bound before full time")
            checkpoint = f"checkpoint_set_{set_number:02d}.pkl"
            write_checkpoint(args.output / checkpoint, actors, critics, actor_opts, critic_opts,
                             total_steps, **checkpoint_options)
            report["completed_sets"] = set_number
            report["set_checkpoints"].append({"set": set_number, "steps": total_steps, "checkpoint": checkpoint})
            write_json(summary_path, report)
            print(f"Completed set {set_number}/{args.sets_per_seed} at {total_steps} transitions", flush=True)

    deltas = actor_parameter_changes(actors, initial_actors, actor_mode)
    if not all(value > 0 for value in deltas.values()):
        raise RuntimeError(f"one or more actors did not update: {deltas}")
    report.pop("current_set")
    stats = jax.devices()[0].memory_stats() or {}
    report.update(status="complete", actor_parameter_change=deltas, peak_device_bytes=stats.get("peak_bytes_in_use"),
                  final_checkpoint="checkpoint_final.pkl")
    write_checkpoint(args.output / "checkpoint_final.pkl", actors, critics, actor_opts, critic_opts,
                     total_steps, **checkpoint_options)
    write_json(summary_path, report)
    print(f"Completed {total_steps} transitions across {report['scheduled_matches']} matches: {summary_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--field-reward", choices=("baseline", "fine-grained"), default="baseline")
    parser.add_argument("--field-actor-mode", choices=FIELD_ACTOR_MODES, default="shared")
    parser.add_argument("--formation-5v5", choices=FORMATIONS_5V5, default=DEFAULT_FORMATION_5V5)
    parser.add_argument("--chunk-steps", type=int, default=CHUNK_STEPS)
    parser.add_argument("--sets-per-seed", type=int, default=1, help="sets of five simultaneous matches")
    parser.add_argument("--max-steps-per-match", type=int, help="diagnostic limit; omitted for native fulltime")
    args = parser.parse_args()
    if (args.seed < 0 or args.sets_per_seed <= 0 or args.chunk_steps <= 0
            or (args.max_steps_per_match is not None and args.max_steps_per_match <= 0)):
        parser.error("seed must be nonnegative and step counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
