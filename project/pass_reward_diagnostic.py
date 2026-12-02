"""Host-side pass funnel for a frozen 11v11 policy rollout."""

import jax
import numpy as np

from footballworld.core.contact import INTENT_PASS, INTENT_SOURCE_POLICY, OUTCOME_RELEASE
from footballworld.dynamics.action import ACTION_FLAG_NAMES, ACTION_REASON_NAMES, ELIGIBILITY_NAMES
from footballworld.dynamics.contact_predicates import verified_controlled_carrier


def flag_names(mask, names):
    return [name for bit, name in enumerate(names) if int(mask) & (1 << bit)]


class PassDiagnostic:
    def __init__(self, env, team_ids, field_slots, timeout_ticks):
        self.teams = np.asarray(team_ids)
        self.field = frozenset(int(slot) for slot in field_slots)
        self.timeout_ticks = timeout_ticks
        self.pending = None
        self.requests = []
        self.counts = dict(pass_available_player_frames=0, pass_requests=0, pass_releases=0,
                           matched_pass_requests=0, teammate_control_after_release=0,
                           rewarded_completed_pass_frames=0)
        self.carrier = jax.jit(lambda state: verified_controlled_carrier(
            state, env.ball, env.reach, env.action_scale))

    def observe(self, tick, intents, availability, receipt, signals):
        requested = {slot for slot, intent in zip(sorted(self.field), intents, strict=True)
                     if int(intent) == INTENT_PASS}
        self.counts["pass_available_player_frames"] += int(np.count_nonzero(availability))
        self.counts["pass_requests"] += len(requested)
        self.counts["rewarded_completed_pass_frames"] += int(signals.completed_pass)
        contact = receipt.events.deliberate_contact
        passes = (contact.kick_applied & (contact.intent == INTENT_PASS)
                  & (contact.outcome == OUTCOME_RELEASE) & (contact.intent_source == INTENT_SOURCE_POLICY))
        released = [int(actor) for actor in contact.actor[passes] if int(actor) in self.field]
        self.counts["pass_releases"] += len(released)
        self.counts["matched_pass_requests"] += len(requested.intersection(released))
        action = receipt.action_receipt
        for slot in sorted(requested):
            self.requests.append({
                "tick": tick, "slot": slot, "pass_released": slot in released,
                "effective_intent": int(action.effective_intent[slot]),
                "reason": ACTION_REASON_NAMES[int(action.primary_reason[slot])],
                "flags": flag_names(action.flags[slot], ACTION_FLAG_NAMES),
                "eligibility_seen": flag_names(action.eligibility_seen[slot], ELIGIBILITY_NAMES),
                "deliberate_contacts": [
                    {"substep": i, "actor": int(actor), "intent": int(contact.intent[i]),
                     "outcome": int(contact.outcome[i]), "kick_applied": bool(contact.kick_applied[i])}
                    for i, actor in enumerate(contact.actor) if int(actor) >= 0
                ],
            })
        # This receipt-based proxy accepts any verified teammate carrier after a
        # pass, independently of the reward adapter's required trap receipt.
        if not signals.open_play_transition:
            self.pending = None
            return
        if self.pending is not None and tick - self.pending[1] > self.timeout_ticks:
            self.pending = None
        contacts = receipt.events.contacts
        for index, actor in enumerate(contact.actor):
            actor = int(actor)
            touched = contacts.actor[index][contacts.occurred[index]]
            if bool(contact.kick_applied[index]):
                self.pending = (actor, tick) if passes[index] and actor in self.field else None
            if any(self.teams[slot] != 0 for slot in touched if 0 <= slot < len(self.teams)):
                self.pending = None
        if self.pending is not None:
            carrier = int(self.carrier(receipt.rollout.state))
            if carrier >= 0 and carrier != self.pending[0]:
                self.counts["teammate_control_after_release"] += int(self.teams[carrier] == 0)
                self.pending = None
