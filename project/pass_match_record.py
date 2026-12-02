"""Stream control-frame match state and authoritative events as JSON Lines."""

from dataclasses import asdict
import json

import numpy as np


def _fields(record):
    return {name: np.asarray(value).tolist() for name, value in record._asdict().items()}


def _events(record, mask):
    return [
        {"index": [int(i) for i in index], **{
            name: np.asarray(value[index]).tolist() for name, value in record._asdict().items()
        }}
        for index in zip(*np.nonzero(mask), strict=True)
    ]


def snapshot(state):
    return {
        "tick": int(state.control_tick), "score": state.score.tolist(),
        "player_xy": state.players.position.tolist(), "active": state.players.active.tolist(),
        "ball": _fields(state.ball), "attack_direction": state.attack_direction.tolist(),
        "possession": {"team": int(state.possession.team), "slot": int(state.possession.player)},
        "restart": _fields(state.restart),
    }


def write_line(file, entry):
    file.write(json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n")


def write_frame(file, tick, action, result, signals, reward):
    events = result.events
    authoritative = {
        name: _events(event, event.occurred) for name, event in (
            ("contacts", events.contacts), ("foul", events.foul), ("offside", events.offside),
            ("boundary", events.boundary), ("retouch", events.retouch),
        )
    }
    authoritative["deliberate_contact"] = _events(events.deliberate_contact,
                                                   events.deliberate_contact.actor >= 0)
    write_line(file, {
        "type": "transition", "tick": tick, "action": _fields(action),
        "action_receipt": _fields(result.action_receipt), "events": authoritative,
        "after": snapshot(result.rollout.state), "reward_signals": asdict(signals),
        "field_reward": asdict(reward), "terminated": bool(result.terminated),
        "truncated": bool(result.truncated), "halftime_reset": bool(result.halftime_reset),
    })
