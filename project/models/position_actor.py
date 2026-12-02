"""Independent field actors on the existing roster axis and PPO objective."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import optax


FIELD_POSITIONS = ("def", "mid", "fwd")
POSITION_IDS = (1, 2, 3)
FIELD_ACTOR_MODES = ("shared", "position")


def field_position_sizes(role_ids, field_slots):
    roles = tuple(int(role_ids[slot]) for slot in field_slots)
    sizes = tuple(roles.count(role) for role in POSITION_IDS)
    if not all(sizes) or roles != tuple(role for role, size in zip(POSITION_IDS, sizes, strict=True)
                                        for _ in range(size)):
        raise ValueError("position actors require field slots ordered as defenders, midfielders and forwards")
    return sizes


def split_field_actor(actors):
    # JAX arrays are immutable. After PPO, each position owns its own parameter leaves.
    shared = actors["field"]
    return {**actors, "field": {
        layer: {position: params for position in FIELD_POSITIONS}
        for layer, params in shared.items()
    }}


def require_actor_mode(payload, expected):
    actual = payload.get("field_actor_mode", "shared")
    if actual != expected:
        raise ValueError(f"expected a {expected} field actor checkpoint, found {actual}")
    if expected == "position":
        field = payload["actor_params"]["field"]
        if set(field) != {"backbone", "head"} or any(
            set(params) != set(FIELD_POSITIONS) for params in field.values()
        ):
            raise ValueError("checkpoint must contain defender, midfielder and forward actors")


def field_backbone_parameters(actors):
    field = actors["field"]["backbone"]
    return field["def"] if "def" in field else field


@dataclass(frozen=True)
class PositionLayers:
    """Route contiguous player groups through independent copies of one layer type."""

    layer: object
    sizes: tuple[int, int, int]

    def apply(self, variables, inputs):
        if inputs.shape[-2] != sum(self.sizes):
            raise ValueError("position actor inputs do not match field roster slots")
        blocks = []
        start = 0
        for position, count in zip(FIELD_POSITIONS, self.sizes, strict=True):
            blocks.append(self.layer.apply(
                {"params": variables["params"][position]}, inputs[..., start:start + count, :],
            ))
            start += count
        return jax.tree.map(lambda *values: jnp.concatenate(values, axis=-2), *blocks)


def position_actor_optimizer(optimizer):
    # Clip and apply Adam independently per position while retaining the field PPO loss.
    def label(params):
        return {layer: {position: position for position in groups} for layer, groups in params.items()}

    return optax.partition({position: optimizer for position in FIELD_POSITIONS}, label)
