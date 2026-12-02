"""Count player activity from host-side FootballWorld transition receipts."""

import numpy as np

from footballworld.core.constants import RK_NONE
from footballworld.core.contact import (
    INTENT_PASS, INTENT_SHOT, OUTCOME_CATCH, OUTCOME_RELEASE, OUTCOME_TACKLE_WON,
)


METRICS = ("pass_releases", "shot_releases", "tackles_won", "catches", "open_play_carrier_frames")


class PlayerMatchStats:
    def __init__(self, roster, role_ids):
        self.roster = [
            {"slot": slot, "player_id": int(player_id), "team": int(team), "role": ("GK", "DEF", "MID", "FWD")[role]}
            for slot, (player_id, team, role) in enumerate(
                zip(roster.player_id, roster.team_id, role_ids, strict=True)
            )
        ]
        self.counts = np.zeros((len(METRICS), len(self.roster)), dtype=np.int64)

    def observe(self, receipt):
        contact = receipt.events.deliberate_contact
        # A release requires an applied kick. Count actual receipts, including set pieces.
        for index in np.flatnonzero((contact.actor >= 0) & (contact.actor < len(self.roster))):
            slot = int(contact.actor[index])
            outcome = int(contact.outcome[index])
            if outcome == OUTCOME_RELEASE and contact.kick_applied[index]:
                intent = int(contact.intent[index])
                if intent == INTENT_PASS:
                    self.counts[0, slot] += 1
                elif intent == INTENT_SHOT:
                    self.counts[1, slot] += 1
            elif outcome == OUTCOME_TACKLE_WON:
                self.counts[2, slot] += 1
            elif outcome == OUTCOME_CATCH:
                self.counts[3, slot] += 1
        after = receipt.rollout.state
        # The stored carrier is an environment state sample, not a new control verification.
        slot = int(after.possession.player)
        if (0 <= slot < len(self.roster) and bool(after.players.active[slot])
                and bool(after.ball.live) and int(after.restart.kind) == RK_NONE):
            self.counts[4, slot] += 1

    def rows(self):
        return [
            {**player, **dict(zip(METRICS, counts, strict=True))}
            for player, counts in zip(self.roster, self.counts.T.tolist(), strict=True)
        ]
