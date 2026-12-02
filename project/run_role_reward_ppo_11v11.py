"""One FootballWorld match with independent field and goalkeeper PPO."""

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.constants import RK_NONE
from footballworld.core.contact import INTENT_SOURCE_POLICY, OUTCOME_CATCH
from footballworld.environment.episode import MAX_WALL_CONTROL_TICKS, regulation_elapsed_ticks
from footballworld.policies import RulePolicyConfig, TacticalPlan, make_rule_based_policy
from footballworld.runtime import environment_fingerprint
from project.algorithms.buffer import Transition, stack_transitions
from project.algorithms.gae import compute_masked_gae
from project.algorithms.optim import make_optimizer
from project.algorithms.update import ppo_update_epochs
from project.check_baseline_reward_11v11 import ROOT, hash_match_sources, load_environment_module, match_keys
from project.check_reward_tuning_11v11_batch import count_home_contact_events, write_json
from project.envs.critic_encoder import (
    CRITIC_CATEGORICAL_DIM, CRITIC_CONTEXT_DIM, CRITIC_PLAYER_FEATURE_DIM, encode_critic_state,
)
from project.envs.messi_5v5 import DEFAULT_FORMATION_5V5, FORMATIONS_5V5, make_5v5_env
from project.envs.obs_encoder import PLAYER_FEATURE_DIM
from project.envs.reward_baseline import (
    BaselineWeights, GoalkeeperWeights, compute_baseline_reward, compute_goalkeeper_reward,
)
from project.envs.reward_baseline_adapter import BaselineRewardAdapter
from project.envs.reward_fine_grained import (
    FineGrainedRewardAdapter, FineGrainedWeights, compute_fine_grained_reward,
)
from project.field_pass_kicks import FieldPassKicks
from project.models.action_head import HybridActionHead
from project.models.action_sampling import action_log_prob, sample_action
from project.models.critic import CentralizedCritic
from project.models.intent_guard import RELEASE_11V11_OBS_DIM, apply_retouch_guard
from project.models.mlp_actor import MLPActorBackbone
from project.models.position_actor import (
    FIELD_ACTOR_MODES, FIELD_POSITIONS, PositionLayers, field_backbone_parameters,
    field_position_sizes, position_actor_optimizer, require_actor_mode, split_field_actor,
)
from project.pass_match_record import write_line
from project.player_match_stats import PlayerMatchStats
from project.run_pass_reward_ppo_11v11 import CHECKPOINT, encode_release_observation, field_reward_terms, tally_reward_terms


GK_MOVEMENT = CHECKPOINT.parent / "review/candidate_runtime/vendor/project/models/gk_movement.py"
ROLES = ("field", "gk")
GAMMA = 0.995
TARGET_KL = 0.02
FRESH_HIDDEN_WIDTHS = (1024, 512)
FULL_MATCH_CAPTURE_INTERVAL_TICKS = 5
# Match each 5v5 line to the corresponding positions in the 11v11 4-4-2.
FIVE_PLAYER_SLOTS = {"2-2": (0, 1, 4, 9, 10), "2-1-1": (0, 1, 4, 6, 9)}
FIVE_ROLES = {"2-2": (0, 1, 1, 3, 3), "2-1-1": (0, 1, 1, 2, 3)}
FIVE_ACTOR_LAYOUT = "11v11-4-4-2-padded/1"


def checkpoint_kind(players_per_team):
    return f"baseline_field_legacy_gk_{players_per_team}v{players_per_team}"


def write_checkpoint(path, actors, critics, actor_opts, critic_opts, step, previous_steps=0, *,
                     players_per_team=11, field_reward="baseline", formation_5v5=None, field_actor_mode="shared"):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        pickle.dump(jax.device_get({
            "kind": checkpoint_kind(players_per_team), "steps": step,
            "actor_layout": FIVE_ACTOR_LAYOUT if players_per_team == 5 else None,
            "field_reward": field_reward,
            "formation_5v5": (formation_5v5 or DEFAULT_FORMATION_5V5) if players_per_team == 5 else None,
            "cumulative_steps": previous_steps + step,
            "actor_params": actors, "critic_params": critics,
            "actor_opt_state": actor_opts, "critic_opt_state": critic_opts,
            **({"field_actor_mode": field_actor_mode} if field_actor_mode != "shared" else {}),
        }), file)
    temp.replace(path)


def parameter_delta(new, original):
    differences = [float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                   for a, b in zip(jax.tree.leaves(new), jax.tree.leaves(original), strict=True)]
    if not all(math.isfinite(value) for value in differences):
        raise RuntimeError("nonfinite actor parameter change")
    return max(differences)


def actor_parameter_changes(actors, initial, mode):
    if mode == "shared":
        return {role: parameter_delta(actors[role], initial[role]) for role in ROLES}
    changes = {"gk": parameter_delta(actors["gk"], initial["gk"])}
    for position in FIELD_POSITIONS:
        new, old = ({name: tree[position] for name, tree in state["field"].items()}
                    for state in (actors, initial))
        changes[position] = parameter_delta(new, old)
    return changes


def select_role_actors(initial, trained, trained_roles):
    return {role: (trained if role in trained_roles else initial)[role] for role in ROLES}


def mlp_hidden_widths(params):
    """Recover the two hidden widths from either generation of checkpoint."""
    first, second = (params[name]["kernel"].shape for name in ("Dense_0", "Dense_1"))
    if len(first) != 2 or len(second) != 2 or first[1] != second[0]:
        raise ValueError("checkpoint MLP has incompatible hidden layers")
    return first[1], second[1]


def initialize_role_actors(backbone, head, observations, slots, seed):
    actors = {}
    for index, role in enumerate(ROLES):
        key = jax.random.fold_in(jax.random.key(seed), index)
        backbone_key, head_key = jax.random.split(key)
        obs = observations[slots[role]]
        backbone_vars = backbone.init(backbone_key, obs)
        latent = backbone.apply(backbone_vars, obs)
        actors[role] = {"backbone": backbone_vars["params"], "head": head.init(head_key, latent)["params"]}
    return actors


def five_player_slots(formation):
    return tuple(slot + offset for offset in (0, 11) for slot in FIVE_PLAYER_SLOTS[formation])


def unused_player_rows(formation):
    unused = sorted(set(range(22)) - set(five_player_slots(formation)))
    return (np.asarray(unused)[:, None] * PLAYER_FEATURE_DIM + np.arange(PLAYER_FEATURE_DIM)).ravel()


def initialize_5v5_actors(actors, formation):
    # Leave new-player weights at zero so they cannot inject random signals at handoff.
    rows = unused_player_rows(formation)
    for params in actors.values():
        layer = params["backbone"]["Dense_0"]
        layer["kernel"] = layer["kernel"].at[rows].set(0.)
    return actors


def checkpoint_5v5_formation(payload, expected=None):
    formation = payload.get("formation_5v5", DEFAULT_FORMATION_5V5)
    if (payload.get("kind") != checkpoint_kind(5) or payload.get("actor_layout") != FIVE_ACTOR_LAYOUT
            or formation not in FIVE_PLAYER_SLOTS or (expected is not None and formation != expected)):
        raise ValueError("expected a padded 5v5 checkpoint with the matching formation")
    return formation


def validate_transfer_parameters(params, template, model):
    if jax.tree.structure(params) != jax.tree.structure(template):
        raise ValueError(f"5v5 checkpoint {model} structure differs from the 11v11 model")
    for source, target in zip(jax.tree.leaves(params), jax.tree.leaves(template), strict=True):
        array = np.asarray(source)
        if array.shape != target.shape or array.dtype != target.dtype or not np.isfinite(array).all():
            raise ValueError(f"5v5 checkpoint {model} has an incompatible shape, dtype or nonfinite weights")


def load_5v5_actors(payload, template, *, expected_formation=None):
    formation = checkpoint_5v5_formation(payload, expected_formation)
    if int(payload["cumulative_steps"]) <= 0:
        raise ValueError("--init-from-5v5 requires a trained checkpoint from the padded 5v5 role trainer")
    actors = payload["actor_params"]
    validate_transfer_parameters(actors, template, "actor")
    rows = unused_player_rows(formation)
    field = actors["field"]["backbone"]
    field_groups = (field[position] for position in FIELD_POSITIONS) if "def" in field else (field,)
    if any(np.any(params["Dense_0"]["kernel"][rows]) for params in (*field_groups, actors["gk"]["backbone"])):
        raise ValueError("5v5 checkpoint has nonzero weights for unused players")
    return jax.device_put(actors)


def transfer_5v5_critics(payload, template, formation):
    """Map compact 5v5 player features into the first layer of the 11v11 Critic."""
    source = payload.get("critic_params")
    if source is None or jax.tree.structure(source) != jax.tree.structure(template):
        raise ValueError("5v5 checkpoint is missing compatible field and goalkeeper Critics")

    slots = np.asarray(five_player_slots(formation))
    player_dim = CRITIC_PLAYER_FEATURE_DIM
    small_rows, full_rows = len(slots) * player_dim, 22 * player_dim
    shared_rows = CRITIC_CONTEXT_DIM + CRITIC_CATEGORICAL_DIM
    critics = {}
    for role, params in source.items():
        kernel = np.asarray(params["Dense_0"]["kernel"])
        target = template[role]["Dense_0"]["kernel"]
        width = target.shape[1]
        if kernel.shape != (small_rows + shared_rows, width) or target.shape[0] != full_rows + shared_rows:
            raise ValueError(f"5v5 checkpoint {role} Critic has an incompatible input layout")
        expanded = np.zeros(target.shape, dtype=kernel.dtype)
        expanded[:full_rows].reshape(22, player_dim, width)[slots] = kernel[:small_rows].reshape(-1, player_dim, width)
        expanded[full_rows:] = kernel[small_rows:]
        critics[role] = {**params, "Dense_0": {**params["Dense_0"], "kernel": expanded}}
    validate_transfer_parameters(critics, template, "Critic")
    return jax.device_put(critics)


def run(args):
    evaluation = args.evaluate
    render_full_match = getattr(args, "render_full_match", False)
    actor_mode = getattr(args, "field_actor_mode", "shared")
    team_size = args.players_per_team
    is_small = team_size == 5
    formation_5v5 = (args.formation_5v5 or DEFAULT_FORMATION_5V5) if is_small else None
    if is_small:
        env, reset = make_5v5_env(seed=args.seed, formation=formation_5v5)
        positions = FORMATIONS_5V5[formation_5v5]
        role_ids = FIVE_ROLES[formation_5v5] * 2
        player_slots = jnp.asarray(five_player_slots(formation_5v5))
    else:
        module = load_environment_module()
        env, reset = module.make_env(seed=args.seed)
        positions, role_ids, player_slots = module.POSITIONS, module.ROLES * 2, None
    current = reset.rollout
    roster = env.roster_metadata(current)
    si_roster = env.roster_metadata_si(current)
    teams, keepers = np.asarray(roster.team_id), np.asarray(roster.is_goalkeeper)
    slots = {
        "field": np.flatnonzero((teams == 0) & ~keepers),
        "gk": np.flatnonzero((teams == 0) & keepers),
    }
    position_sizes = field_position_sizes(role_ids, slots["field"]) if actor_mode == "position" else None
    if (not np.array_equal(teams, np.repeat((0, 1), team_size))
            or not np.array_equal(keepers, np.asarray(role_ids) == 0)):
        raise ValueError("roster order and goalkeeper slots must match the policy observation layout")
    home_gk = int(slots["gk"][0])
    field_teams = np.where(keepers, -1, teams)
    role_features = jax.nn.one_hot(jnp.asarray(role_ids), 4)
    base_policy = RulePolicyConfig()
    opponent = make_rule_based_policy(env, replace(base_policy, team_tactical_plans=(
        base_policy.team_tactical_plans[0], TacticalPlan(args.opponent_plan),
    )))
    si_initial = env.observe_all_si(current)
    memory = opponent.initialize(si_initial, si_roster)
    _, _, actor_key, rule_key, physics_key = match_keys(args.seed)

    spec = importlib.util.spec_from_file_location("released_gk_movement", GK_MOVEMENT)
    movement = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(movement)

    head = HybridActionHead()
    initial_obs = encode_release_observation(env, current, roster, si_initial, si_roster, role_features, player_slots)
    if initial_obs.shape != (2 * team_size, RELEASE_11V11_OBS_DIM):
        raise ValueError(f"unexpected policy observation shape: {initial_obs.shape}")
    actor_source = args.continue_from or args.init_from_5v5
    checkpoint_digest = actor_digest = None
    previous_steps = 0
    pretraining_steps = None
    pretraining = None
    continuation = None
    checkpoint_field_reward = None
    checkpoint_formation = None

    def actor_template(backbone):
        params = initialize_role_actors(backbone, head, initial_obs, slots, args.seed)
        if is_small:
            params = initialize_5v5_actors(params, formation_5v5)
        return split_field_actor(params) if position_sizes else params

    if is_small and evaluation:
        actor_source = args.evaluation_checkpoint
        data = actor_source.read_bytes()
        checkpoint_digest = actor_digest = hashlib.sha256(data).hexdigest()
        payload = pickle.loads(data)
        require_actor_mode(payload, actor_mode)
        backbone = MLPActorBackbone(*mlp_hidden_widths(field_backbone_parameters(payload["actor_params"])))
        initial_actors = load_5v5_actors(payload, actor_template(backbone), expected_formation=formation_5v5)
        checkpoint_formation = formation_5v5
        checkpoint_field_reward = payload.get("field_reward", "baseline")
    elif args.fresh:
        initial_actors = actor_template(MLPActorBackbone(*FRESH_HIDDEN_WIDTHS))
    elif args.init_from_5v5 is not None:
        data = actor_source.read_bytes()
        checkpoint_digest = actor_digest = hashlib.sha256(data).hexdigest()
        payload = pickle.loads(data)
        require_actor_mode(payload, actor_mode)
        if actor_mode == "position" and payload.get("field_reward") != args.field_reward:
            raise ValueError("--init-from-5v5 requires the same field reward as the position checkpoint")
        backbone = MLPActorBackbone(*mlp_hidden_widths(field_backbone_parameters(payload["actor_params"])))
        initial_actors = load_5v5_actors(payload, actor_template(backbone),
                                       expected_formation="2-1-1" if position_sizes else None)
        pretraining = payload
        checkpoint_formation = checkpoint_5v5_formation(payload)
        pretraining_steps = int(payload["cumulative_steps"])
        checkpoint_field_reward = payload.get("field_reward", "baseline")
    else:
        actor_source = args.continue_from or CHECKPOINT
        data = actor_source.read_bytes()
        checkpoint_digest = actor_digest = hashlib.sha256(data).hexdigest()
        payload = pickle.loads(data) if args.continue_from is not None else None
        if payload is None:
            receipt = json.loads(CHECKPOINT.with_name("inference_check.json").read_text())
            if checkpoint_digest != receipt["checkpoint_sha256"]:
                raise ValueError("released checkpoint does not match its inference receipt")
            payload = pickle.loads(data)
        else:
            require_actor_mode(payload, actor_mode)
            if payload.get("kind") != checkpoint_kind(team_size):
                raise ValueError("--continue-from requires a role-training checkpoint for the same team size")
            if is_small:
                checkpoint_formation = checkpoint_5v5_formation(payload, formation_5v5)
            checkpoint_field_reward = payload.get("field_reward", "baseline")
            if checkpoint_field_reward != args.field_reward:
                raise ValueError("--continue-from requires the same field reward as the checkpoint")
            continuation = payload
            previous_steps = int(payload.get("cumulative_steps", payload["steps"]))
        initial_actors = jax.device_put(payload["actor_params"])
    actors = dict(initial_actors)
    trained_roles = args.evaluation_trained_roles
    if args.evaluation_checkpoint is not None and not is_small:
        actor_source = args.evaluation_checkpoint
        payload = actor_source.read_bytes()
        actor_digest = hashlib.sha256(payload).hexdigest()
        trained = pickle.loads(payload)
        require_actor_mode(trained, actor_mode)
        if render_full_match and trained.get("kind") != checkpoint_kind(11):
            raise ValueError("--render-full-match requires an 11v11 role-training checkpoint")
        checkpoint_field_reward = trained.get("field_reward", "baseline")
        if render_full_match and checkpoint_field_reward != args.field_reward:
            raise ValueError(f"Use --field-reward {checkpoint_field_reward} for this checkpoint")
        actors = jax.device_put(select_role_actors(initial_actors, trained["actor_params"], trained_roles))
    actor_widths = {"field": mlp_hidden_widths(field_backbone_parameters(actors)),
                    "gk": mlp_hidden_widths(actors["gk"]["backbone"])}
    actor_models = {role: MLPActorBackbone(*widths) for role, widths in actor_widths.items()}
    actor_heads = dict.fromkeys(ROLES, head)
    critic_widths = {}
    if not evaluation:
        source = continuation if continuation is not None else pretraining
        critic_widths = (dict(actor_widths) if source is None else
                         {role: mlp_hidden_widths(source["critic_params"][role]) for role in ROLES})
    critic_models = {role: CentralizedCritic(*widths) for role, widths in critic_widths.items()}
    actor_optimizers = {role: make_optimizer(learning_rate=args.actor_learning_rate) for role in ROLES}
    if position_sizes:
        actor_models["field"] = PositionLayers(actor_models["field"], position_sizes)
        actor_heads["field"] = PositionLayers(head, position_sizes)
        actor_optimizers["field"] = position_actor_optimizer(actor_optimizers["field"])
    critic_optimizer = make_optimizer(learning_rate=args.critic_learning_rate)
    actor_opts = {}

    def encode_values(rollout):
        return encode_critic_state(env.global_state_view(rollout), controlled_team=0)

    critics, critic_opts = {}, {}
    if continuation is not None:
        critics = jax.device_put(continuation["critic_params"])
        actor_opts = jax.device_put(continuation["actor_opt_state"])
        critic_opts = jax.device_put(continuation["critic_opt_state"])
    elif not evaluation:
        actor_opts = {role: actor_optimizers[role].init(actors[role]) for role in ROLES}
        critic_keys = jax.random.split(jax.random.fold_in(jax.random.key(args.seed), 31), len(ROLES))
        critic_features = encode_values(current)[None, :]
        critics = {role: critic_models[role].init(key, critic_features)["params"]
                   for role, key in zip(ROLES, critic_keys, strict=True)}
        if pretraining is not None:
            critics = transfer_5v5_critics(pretraining, critics, checkpoint_formation)
        critic_opts = {role: critic_optimizer.init(critics[role]) for role in ROLES}

    def distribution(role, actor, obs):
        latent = actor_models[role].apply({"params": actor["backbone"]}, obs)
        return apply_retouch_guard(actor_heads[role].apply({"params": actor["head"]}, latent), obs)

    for role in ROLES:
        jax.block_until_ready(distribution(role, actors[role], initial_obs[slots[role]]))

    @jax.jit
    def choose(rollout, state, params, value_params):
        si = env.observe_all_si(rollout)
        obs = encode_release_observation(env, rollout, roster, si, si_roster, role_features, player_slots)
        rule = opponent.step(si, si_roster, state, rule_key)
        action = rule.action
        inputs = {}
        value_obs = None if evaluation else encode_values(rollout)
        key = jax.random.fold_in(actor_key, rollout.state.control_tick)
        for index, role in enumerate(ROLES):
            idx = slots[role]
            role_obs = obs[idx]
            dist = distribution(role, params[role], role_obs)
            sampled = sample_action(dist, jax.random.fold_in(key, index))
            if not evaluation:
                log_prob = action_log_prob(dist, sampled.action.intent, sampled.pre_tanh_continuous)
                value = critic_models[role].apply({"params": value_params[role]}, value_obs[None, :])[0]
                inputs[role] = (role_obs, sampled.action.intent, sampled.pre_tanh_continuous, log_prob, value)
            action = jax.tree.map(lambda full, rows: full.at[idx].set(rows), action, sampled.action)
        action, _, _ = movement.limit_gk_move(env, rollout.state, action)
        return action, rule.state, inputs, value_obs

    @jax.jit
    def advance(rollout, action):
        key = jax.random.fold_in(physics_key, rollout.state.control_tick)
        return env.step_with_events(rollout, reset.setup, action, key)

    gae = jax.jit(compute_masked_gae)
    fine_adapter = FineGrainedRewardAdapter(env, team=0) if args.field_reward == "fine-grained" else None
    adapter = (fine_adapter.baseline if fine_adapter is not None
               else BaselineRewardAdapter(env, team=0, trace_pass=args.trace_pass_reward))
    field_weights, gk_weights = BaselineWeights(), GoalkeeperWeights()
    fine_weights = FineGrainedWeights()
    checkpoint_options = {"players_per_team": team_size, "field_reward": args.field_reward,
                          "formation_5v5": formation_5v5}
    if actor_mode == "position":
        checkpoint_options["field_actor_mode"] = actor_mode
    totals = {role: {} for role in ROLES}
    updates = dict.fromkeys(ROLES, 0)
    catches = steps = 0
    field_activity = dict(pass_releases=0, shot_releases=0, tackle_won_receipts=0,
                          open_play_field_possession_frames=0)
    done = False
    limit = args.max_steps
    player_stats = PlayerMatchStats(roster, role_ids) if evaluation else None
    clip_seconds = getattr(args, "render_clip_seconds", None)
    frames = []
    frame_limit = math.ceil(clip_seconds / env.timebase.control_dt) if clip_seconds else 0
    if frame_limit or render_full_match:
        frames.append(jax.device_get(current.state))
    report = {
        "status": "running", "mode": "evaluation" if evaluation else "training",
        "seed": args.seed, "devices": [str(d) for d in jax.devices()],
        "declared_fulltime_seconds": env.match.fulltime_seconds, "control_dt_seconds": env.timebase.control_dt,
        "external_step_limit": limit, "checkpoint_sha256": actor_digest,
        "checkpoint": str(actor_source) if actor_source is not None else None,
        "initialized_from_scratch": args.fresh, "previous_training_steps": previous_steps,
        "players_per_team": team_size, "actor_pretraining_5v5_steps": pretraining_steps,
        "critic_pretraining_5v5_steps": pretraining_steps,
        "formation_5v5": formation_5v5, "checkpoint_formation_5v5": checkpoint_formation,
        "observation_player_slots": five_player_slots(formation_5v5) if is_small else None,
        "opponent_plan": args.opponent_plan,
        "actor_checkpoints": {
            role: {
                "path": (str(actor_source if role in trained_roles or not evaluation else CHECKPOINT)
                         if actor_source is not None else None),
                "sha256": actor_digest if role in trained_roles else checkpoint_digest,
            }
            for role in ROLES
        },
        "roster_ids": roster.player_id.tolist(),
        "role_slots": {role: ids.tolist() for role, ids in slots.items()},
        "formation": positions, "opponent": repr(opponent.config),
        "formation_11v11": "4-4-2" if not is_small else None, "field_actor_mode": actor_mode,
        "runtime": environment_fingerprint(env),
        "match_config": asdict(env.match), "stadium": asdict(env.stadium),
        "field_weights": asdict(field_weights), "goalkeeper_weights": asdict(gk_weights),
        "field_reward": args.field_reward, "checkpoint_field_reward": checkpoint_field_reward,
        "fine_grained_weights": asdict(fine_weights) if fine_adapter is not None else None,
        "actor_learning_rate": args.actor_learning_rate, "critic_learning_rate": args.critic_learning_rate,
        "chunk_steps": args.chunk_steps, "gamma": GAMMA, "target_kl": TARGET_KL,
        "actor_hidden_widths": actor_widths, "critic_hidden_widths": critic_widths,
        "source_sha256": hash_match_sources([
            Path(__file__).resolve(), GK_MOVEMENT, *[ROOT / path for path in (
                "project/algorithms/gae.py", "project/algorithms/ppo.py", "project/algorithms/update.py",
                "project/algorithms/buffer.py", "project/algorithms/optim.py", "project/models/intent_guard.py",
                "project/envs/critic_encoder.py", "project/models/critic.py", "project/run_pass_reward_ppo_11v11.py",
                "project/check_reward_tuning_11v11_batch.py", "project/field_pass_kicks.py",
                "project/envs/reward_fine_grained.py",
                "project/player_match_stats.py",
                *(("project/models/position_actor.py",) if position_sizes else ()),
            )],
        ]),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    summary_path = args.output / "summary.json"
    write_json(summary_path, report)
    if args.fresh or args.init_from_5v5 is not None:
        write_checkpoint(args.output / "checkpoint_initial.pkl", actors, critics, actor_opts, critic_opts, 0,
                         **checkpoint_options)
    print(f"{'Evaluating' if evaluation else 'Training'} both roles on {jax.devices()}; "
          f"seed={args.seed}, step limit={limit}", flush=True)
    active_next = np.asarray(current.state.players.active)
    chunk = 0
    pass_log = (args.output / "field_pass_kicks.jsonl").open("x") if args.record_pass_kicks else nullcontext()
    trace_log = (args.output / "pass_reward_trace.jsonl").open("x") if args.trace_pass_reward else nullcontext()
    trace_reasons = Counter()
    with pass_log as pass_file, trace_log as trace_file, (args.output / "updates.jsonl").open("x") as log:
        pass_kicks = (FieldPassKicks(pass_file, env, slots["field"], roster.player_id, adapter.pass_timeout)
                      if pass_file is not None else None)
        while not done and (limit is None or steps < limit):
            start = steps
            chunk += 1
            buffer = {role: [] for role in ROLES}
            activity = {role: [] for role in ROLES}
            terms = {role: {} for role in ROLES}
            count = args.chunk_steps if limit is None else min(args.chunk_steps, limit - steps)
            for _ in range(count):
                action, memory, samples, value_obs = choose(current, memory, actors, critics)
                result = advance(current, action)
                state, receipt = jax.device_get((current.state, result))
                after = receipt.rollout.state
                if player_stats is not None:
                    player_stats.observe(receipt)
                if steps < frame_limit or (render_full_match and (
                    (steps + 1) % FULL_MATCH_CAPTURE_INTERVAL_TICKS == 0 or bool(receipt.done)
                )):
                    frames.append(after)
                active_next = after.players.active
                pass_pending = (trace_file is not None and
                                (adapter.memory.actor >= 0 or pass_kicks.pending is not None))
                if fine_adapter is None:
                    field_signals = adapter.signals(state, receipt)
                    field = compute_baseline_reward(field_signals, field_weights)
                    field_terms = {**field_reward_terms(field_signals, field, field_weights), "total": field.total}
                else:
                    fine_signals = fine_adapter.signals(state, receipt)
                    field_signals = fine_signals.baseline
                    field = compute_fine_grained_reward(fine_signals, field_weights, fine_weights)
                    field_terms = {**field_reward_terms(field_signals, field.baseline, field_weights),
                                   "forward_pass_bonus": field.forward_pass_bonus,
                                   "interception_bonus": field.interception_bonus, "total": field.total}
                gk = compute_goalkeeper_reward(env, state, receipt, gk_weights)
                breakdown = {"field": field_terms, "gk": asdict(gk)}
                event = receipt.events.deliberate_contact
                observed = count_home_contact_events(event, field_teams)
                if trace_file is not None and (pass_pending or observed["pass_releases"]):
                    trace_reasons.update(entry["reason"] for entry in adapter.pass_trace)
                    write_line(trace_file, {
                        "tick": int(state.control_tick), "next_tick": int(after.control_tick),
                        "actual_field_pass_releases": observed["pass_releases"],
                        "adapter_decisions": adapter.pass_trace, "pending_after": adapter.memory.actor,
                        "stored_carrier_slot": int(after.possession.player),
                        "stored_carrier_team": int(after.possession.team),
                        "completed_pass_rewarded": field_signals.completed_pass,
                        "deliberate_contacts": [
                            {"substep": index, "slot": int(event.actor[index]),
                             "intent": int(event.intent[index]), "outcome": int(event.outcome[index]),
                             "kick_applied": bool(event.kick_applied[index])}
                            for index in np.flatnonzero(event.actor >= 0).tolist()
                        ],
                        "contact_slots_by_substep": [
                            actors[occurred].tolist() for actors, occurred in
                            zip(receipt.events.contacts.actor, receipt.events.contacts.occurred, strict=True)
                        ],
                    })
                if pass_kicks is not None:
                    pass_kicks.observe(state, receipt)
                for name, amount in observed.items():
                    field_activity[name] += amount
                carrier = int(after.possession.player)
                if (bool(after.ball.live) and int(after.restart.kind) == RK_NONE
                        and 0 <= carrier < len(teams) and field_teams[carrier] == 0
                        and int(after.possession.team) == 0):
                    field_activity["open_play_field_possession_frames"] += 1
                catches += int(np.count_nonzero((event.actor == home_gk) & (event.outcome == OUTCOME_CATCH)
                                                & (event.intent_source == INTENT_SOURCE_POLICY)))
                for role in ROLES:
                    if not all(math.isfinite(value) for value in breakdown[role].values()):
                        raise RuntimeError(f"nonfinite {role} reward at step {steps}")
                    if not math.isclose(sum(value for key, value in breakdown[role].items() if key != "total"),
                                        breakdown[role]["total"], rel_tol=1e-9, abs_tol=1e-12):
                        raise RuntimeError(f"{role} reward breakdown differs at step {steps}")
                    tally_reward_terms(totals[role], breakdown[role])
                    tally_reward_terms(terms[role], breakdown[role])
                    if evaluation:
                        continue
                    obs, intent, continuous, log_prob, value = samples[role]
                    idx = slots[role]
                    activity[role].append(state.players.active[idx])
                    buffer[role].append(Transition(
                        actor_obs=obs, critic_obs=value_obs, intent=intent, pre_tanh_continuous=continuous,
                        log_prob=log_prob, value=value, reward=jnp.float32(breakdown[role]["total"]),
                        terminated=bool(receipt.terminated) or not np.any(active_next[idx]),
                        truncated=result.truncated, done=result.done, retouch_guard_enabled=jnp.bool_(True),
                    ))
                current = result.rollout
                steps += 1
                done = bool(receipt.done)
                if done:
                    break
            final_obs = None if evaluation else encode_values(current)[None, :]
            metrics_by_role = {}
            for role in (() if evaluation else ROLES):
                actor_mask = np.asarray(activity[role], dtype=bool)
                valid = actor_mask.any(axis=1)
                if not valid.any():
                    metrics_by_role[role] = []
                    continue
                batch = stack_transitions(buffer[role])
                mask = jnp.asarray(valid)
                bootstrap = critic_models[role].apply({"params": critics[role]}, final_obs)[0]
                advantages, returns = gae(batch.reward, batch.value, bootstrap, batch.terminated,
                                          batch.truncated, mask, gamma=GAMMA)
                (actors[role], critics[role], actor_opts[role], critic_opts[role], history) = ppo_update_epochs(
                    actors[role], critics[role], actor_opts[role], critic_opts[role], actor_optimizers[role],
                    critic_optimizer, actor_models[role], actor_heads[role], critic_models[role], batch, advantages, returns,
                    num_epochs=2, target_kl=TARGET_KL,
                    valid_mask=mask, actor_valid_mask=jnp.asarray(actor_mask),
                )
                metrics = [{name: float(value) for name, value in row._asdict().items()} for row in history]
                if not metrics or not all(math.isfinite(value) for row in metrics for value in row.values()):
                    raise RuntimeError(f"missing or nonfinite {role} PPO metrics")
                metrics_by_role[role] = metrics
                updates[role] += 1
            score = after.score.tolist()
            write_line(log, {"chunk": chunk, "start_step": start, "end_step": steps, "score": score,
                             "reward_terms": terms, "epochs": metrics_by_role})
            log.flush()
            report.update(steps=steps, cumulative_training_steps=previous_steps + (0 if evaluation else steps),
                          score=score, updates=updates, reward_terms=totals, gk_catches=catches,
                          field_activity=field_activity,
                          regulation_ticks=int(regulation_elapsed_ticks(after)),
                          terminated=bool(receipt.terminated), truncated=bool(receipt.truncated))
            if chunk == 1 and not evaluation:
                report["first_actor_parameter_change"] = actor_parameter_changes(actors, initial_actors, actor_mode)
            if pass_kicks is not None:
                if done or (limit is not None and steps >= limit):
                    pass_kicks.finish("match_or_rollout_end", int(after.control_tick))
                if sum(pass_kicks.releases.values()) != field_activity["pass_releases"]:
                    raise RuntimeError("pass-kick ledger does not match field activity")
                pass_file.flush()
                report["field_pass_kicks"] = pass_kicks.summary()
            if trace_file is not None:
                trace_file.flush()
                report["pass_reward_trace"] = {"file": "pass_reward_trace.jsonl", "reasons": dict(trace_reasons)}
            write_json(summary_path, report)
            if chunk == 1 or chunk % 16 == 0 or done:
                print(f"steps={steps} score={score} updates={updates}", flush=True)
            if not evaluation and steps // 25_000 > start // 25_000:
                write_checkpoint(args.output / f"checkpoint_{steps}.pkl", actors, critics, actor_opts, critic_opts,
                                 steps, previous_steps, **checkpoint_options)
    if not evaluation:
        deltas = actor_parameter_changes(actors, initial_actors, actor_mode)
        if not all(value > 0 for value in deltas.values()):
            raise RuntimeError(f"one or more actors did not update: {deltas}")
        write_checkpoint(args.output / "checkpoint_final.pkl", actors, critics, actor_opts, critic_opts,
                         steps, previous_steps, **checkpoint_options)
        report["actor_parameter_change"] = deltas
    full_match_finished = (done and report["truncated"] and not report["terminated"]
                           and int(after.control_tick) < MAX_WALL_CONTROL_TICKS)
    if player_stats is not None:
        report["player_stats"] = player_stats.rows()
    report.update(status="complete", full_match_finished=full_match_finished)
    if render_full_match and not full_match_finished:
        report["video"] = {"scope": "full_match", "status": "match_ended_before_full_time"}
        write_json(summary_path, report)
        raise RuntimeError(f"Full-match video requires regulation to finish. See {summary_path}")
    if frames:
        from footballworld.rendering.defaults import RenderStyle
        from footballworld.rendering.renderer import render_mp4

        fps = (env.timebase.control_fps / FULL_MATCH_CAPTURE_INTERVAL_TICKS if render_full_match else 10)
        report["video"] = {
            "file": "video/match.mp4", "first_tick": int(frames[0].control_tick),
            "last_tick": int(frames[-1].control_tick), "requested_clip_seconds": clip_seconds,
            "scope": "full_match" if render_full_match else "opening_clip",
            "fps": fps, "source_frames": len(frames), "status": "pending",
        }
        write_json(summary_path, report)
        stacked = jax.tree.map(lambda *values: np.stack(values), *frames)
        render_mp4(stacked, args.output / "video", env=env, fps=fps, workers=1,
                   style=RenderStyle(width_px=1280, height_px=720, dpi=100, encoder_threads=2),
                   metadata=report)
        report["video"]["status"] = "complete"
    write_json(summary_path, report)
    print(f"Results: {summary_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--players-per-team", type=int, choices=(5, 11), default=11)
    parser.add_argument("--formation-5v5", choices=FORMATIONS_5V5)
    parser.add_argument("--field-reward", choices=("baseline", "fine-grained"), default="baseline")
    parser.add_argument("--field-actor-mode", choices=FIELD_ACTOR_MODES, default="shared")
    parser.add_argument("--opponent-plan", choices=[plan.value for plan in TacticalPlan],
                        default=TacticalPlan.JUEGO_DE_POSICION.value)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--fresh", action="store_true", help="initialize both actors and critics from the seed")
    initialization.add_argument("--continue-from", type=Path,
                                help="load a trusted prior match's actors, critics and optimizer states")
    initialization.add_argument("--init-from-5v5", type=Path,
                                help="initialize 11v11 actors and critics from a trusted padded 5v5 checkpoint")
    parser.add_argument("--chunk-steps", type=int, default=256)
    parser.add_argument("--record-pass-kicks", action="store_true", help="stream actual field-pass receipts")
    parser.add_argument("--trace-pass-reward", action="store_true", help="record pass-adapter decisions")
    parser.add_argument("--max-steps", type=int, help="diagnostic limit; omitted for native fulltime")
    video = parser.add_mutually_exclusive_group()
    video.add_argument("--render-clip-seconds", type=float, help="export the opening of a checkpoint evaluation to MP4")
    video.add_argument("--render-full-match", action="store_true", help="export one full 11v11 checkpoint evaluation to MP4")
    parser.add_argument("--actor-learning-rate", type=float, default=1e-4)
    parser.add_argument("--critic-learning-rate", type=float, default=3e-4)
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--evaluate-checkpoint", type=Path, help="evaluate a trusted checkpoint without PPO")
    evaluation.add_argument("--compare-checkpoint", type=Path,
                        help="compare the release and a trusted trained checkpoint without PPO")
    parser.add_argument("--cross-roles", action="store_true",
                        help="evaluate trained field with initial goalkeeper, and the reverse")
    args = parser.parse_args()
    if args.chunk_steps <= 0 or (args.max_steps is not None and args.max_steps <= 0):
        parser.error("step counts must be positive")
    if any(not math.isfinite(lr) or lr <= 0 for lr in (args.actor_learning_rate, args.critic_learning_rate)):
        parser.error("learning rates must be finite and positive")
    if args.trace_pass_reward:
        args.record_pass_kicks = True
    if args.formation_5v5 and args.players_per_team != 5:
        parser.error("--formation-5v5 requires --players-per-team 5")
    args.evaluate = args.compare_checkpoint is not None or args.evaluate_checkpoint is not None
    if args.field_actor_mode == "position":
        if args.players_per_team == 5 and args.formation_5v5 != "2-1-1":
            parser.error("position actors in 5v5 require --formation-5v5 2-1-1")
        if not (args.fresh or args.continue_from or args.init_from_5v5 or args.evaluate_checkpoint):
            parser.error("position actors require fresh training or a position actor checkpoint")
    if args.render_full_match and (
        args.evaluate_checkpoint is None or args.players_per_team != 11 or args.max_steps is not None
    ):
        parser.error("--render-full-match requires 11v11 --evaluate-checkpoint with no --max-steps")
    if args.render_clip_seconds is not None and (
        args.evaluate_checkpoint is None or not 0 < args.render_clip_seconds <= 120
    ):
        parser.error("--render-clip-seconds requires --evaluate-checkpoint and a duration between 0 and 120")
    if args.evaluate and (args.fresh or args.continue_from or args.init_from_5v5):
        parser.error("evaluation cannot be combined with training initialization options")
    if args.players_per_team == 5 and not (args.fresh or args.continue_from or args.evaluate_checkpoint):
        parser.error("5v5 training requires --fresh or a 5v5 --continue-from checkpoint")
    if args.cross_roles and args.compare_checkpoint is None:
        parser.error("--cross-roles requires --compare-checkpoint")
    args.evaluation_checkpoint = args.evaluate_checkpoint
    args.evaluation_trained_roles = ROLES if args.evaluate_checkpoint is not None else ()
    if args.compare_checkpoint is None:
        if args.evaluate_checkpoint is not None and not args.evaluate_checkpoint.is_file():
            parser.error("--evaluate-checkpoint must point to an existing file")
        run(args)
        return
    if not args.compare_checkpoint.is_file():
        parser.error("--compare-checkpoint must point to an existing file")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    variants = (("trained_field_initial_gk", ("field",)), ("initial_field_trained_gk", ("gk",))) if args.cross_roles else (
        ("initial", ()), ("trained", ROLES),
    )
    comparison = {"status": "running", "seed": args.seed, "models": {}, "cross_roles": args.cross_roles}
    write_json(root / "summary.json", comparison)
    for label, trained_roles in variants:
        print(f"Evaluating {label} model", flush=True)
        report = run(argparse.Namespace(**{**vars(args), "output": root / label,
                                          "evaluation_checkpoint": args.compare_checkpoint if trained_roles else None,
                                          "evaluation_trained_roles": trained_roles}))
        comparison["models"][label] = report
        write_json(root / "summary.json", comparison)
    comparison["status"] = "complete"
    write_json(root / "summary.json", comparison)
    print(f"Comparison: {root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
