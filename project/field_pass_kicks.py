"""Host diagnostics for actual home-field PASS releases and subsequent possession."""

from collections import Counter

import jax
import numpy as np

from footballworld.core.constants import (
    RK_CORNER, RK_FREEKICK, RK_GK_HOLD, RK_GOALKICK, RK_KICKOFF, RK_NONE,
    RK_OFFSIDE, RK_PENALTY, RK_THROWIN,
)
from footballworld.core.contact import INTENT_PASS, INTENT_SOURCE_NAMES, OUTCOME_RELEASE
from footballworld.dynamics.contact_predicates import verified_controlled_carrier
from project.pass_match_record import write_line


RESTART_NAMES = {
    RK_NONE: "open_play", RK_KICKOFF: "kickoff", RK_THROWIN: "throw_in",
    RK_GOALKICK: "goal_kick", RK_CORNER: "corner", RK_FREEKICK: "free_kick",
    RK_PENALTY: "penalty", RK_OFFSIDE: "offside", RK_GK_HOLD: "goalkeeper_hold",
}


class FieldPassKicks:
    def __init__(self, file, env, field_slots, player_ids, timeout_ticks):
        self.file = file
        self.field_slots = frozenset(int(slot) for slot in field_slots)
        self.player_ids = np.asarray(player_ids)
        self.timeout_ticks = timeout_ticks
        self.pending = None
        self.releases = Counter()
        self.outcomes = {}
        self.carrier = jax.jit(lambda state: verified_controlled_carrier(
            state, env.ball, env.reach, env.action_scale))

    def finish(self, outcome, tick, carrier=None, team=None):
        if self.pending is None:
            return
        record = self.pending
        phase = record["restart"]
        self.outcomes.setdefault(phase, Counter())[outcome] += 1
        write_line(self.file, {**record, "outcome": outcome, "outcome_tick": tick,
                               "next_carrier_slot": carrier, "next_carrier_team": team,
                               "next_carrier_player_id": int(self.player_ids[carrier]) if carrier is not None else None})
        self.pending = None

    def observe(self, before, receipt):
        tick = int(before.control_tick)
        after = receipt.rollout.state
        if self.pending is not None and tick - self.pending["release_tick"] > self.timeout_ticks:
            self.finish("timeout", tick)
        contact = receipt.events.deliberate_contact
        if self.pending is None and not np.any(contact.kick_applied & (contact.intent == INTENT_PASS)):
            return
        for substep in np.flatnonzero(contact.kick_applied):
            self.finish("next_kick_before_control", tick)
            slot = int(contact.actor[substep])
            if (slot in self.field_slots and contact.intent[substep] == INTENT_PASS
                    and contact.outcome[substep] == OUTCOME_RELEASE):
                kind = int(contact.restart_kind[substep])
                phase = RESTART_NAMES.get(kind, f"unknown_{kind}")
                source = int(contact.intent_source[substep])
                self.releases[phase] += 1
                self.pending = {
                    "release_tick": tick, "substep": int(substep), "passer_slot": slot,
                    "passer_player_id": int(self.player_ids[slot]), "restart_kind": kind, "restart": phase,
                    "intent_source": INTENT_SOURCE_NAMES[source],
                }
        if self.pending is None:
            return
        next_tick = int(after.control_tick)
        if bool(receipt.halftime_reset) or bool(receipt.done):
            self.finish("period_or_match_end", next_tick)
        elif bool(receipt.restart_opened) or not bool(after.ball.live) or int(after.restart.kind) != RK_NONE:
            self.finish("play_stopped", next_tick)
        elif int(after.possession.player) >= 0:
            slot = int(self.carrier(after))
            if slot >= 0:
                team = int(after.players.team_id[slot])
                if slot == self.pending["passer_slot"]:
                    outcome = "passer"
                else:
                    outcome = "teammate" if team == 0 else "opponent"
                self.finish(outcome, next_tick, slot, team)

    def summary(self):
        return {"releases_by_restart": dict(self.releases),
                "outcomes_by_restart": {phase: dict(counts) for phase, counts in self.outcomes.items()},
                "pending": self.pending is not None, "timeout_ticks": self.timeout_ticks,
                "file": "field_pass_kicks.jsonl"}
