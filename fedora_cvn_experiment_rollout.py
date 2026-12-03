"""Capture one verified public set for the experimental single-seat learner."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fedora_selfplay_policy import (
    _FAST_KO_DECAY_SECONDS, _FAST_KO_REWARD, _MAX_SEAT_STEPS, _MIN_SEAT_STEPS,
    _health_loss, _save_atomic,
)

if TYPE_CHECKING:
    from fedora_selfplay_policy import SelfPlayBout
    from game_state import BattleState


KIND = "indexai-cvn-single-seat-v1"


@dataclass(slots=True)
class _Round:
    bout: SelfPlayBout
    start_us: int | None
    result: tuple[str, int] | None = None
    terminal: BattleState | None = None
    end_us: int | None = None


class ExperimentRollout:
    """Keep the sampled local actions and only publish a complete native set."""

    def __init__(self, queue: Path, match_id: str, generation: int, checkpoint_sha256: str):
        self.queue = queue
        self.match_id = match_id
        self.generation = generation
        self.checkpoint_sha256 = checkpoint_sha256
        self._rounds: list[_Round] = []
        self._conflict = False

    def start_round(self, bout: SelfPlayBout, guest_us: int | None) -> None:
        if bout.generation != self.generation:
            self._conflict = True
        self._rounds.append(_Round(bout, guest_us))

    def observe_result(self, round_number: int, battle: BattleState, guest_us: int | None) -> None:
        """Accept a terminal snapshot already checked by the CVN result verifier."""
        result = battle.ad_hoc_result
        if not 1 <= round_number <= len(self._rounds) or result is None or result[1] not in (0, 1):
            self._conflict = True
            return
        round_record = self._rounds[round_number - 1]
        if round_record.result is not None:
            if round_record.result[1] != result[1]:
                self._conflict = True
            return
        round_record.result = result
        round_record.terminal = battle
        round_record.end_us = guest_us

    def publish(self, winner: int | None) -> Path | None:
        if self._conflict or winner not in (0, 1) or len(self._rounds) not in (2, 3):
            return None
        results = [record.result for record in self._rounds]
        if any(result is None for result in results):
            return None
        round_winners = tuple(result[1] for result in results)
        if round_winners[-1] != winner or round_winners.count(winner) != 2:
            return None

        steps = []
        rewards = []
        terminals = []
        for record in self._rounds:
            # The existing sampler stores exactly the frames, log probabilities and values
            # it used. Only seat zero acted, so a two-seat SelfPlayRollout cannot finalize it.
            bout = record.bout
            decisions = bout._decisions[0]
            if not _MIN_SEAT_STEPS <= len(decisions) < _MAX_SEAT_STEPS or bout._decisions[1]:
                return None
            own, peer = record.terminal.fighters
            previous_own, previous_peer = bout._previous[0]
            if (own.character, peer.character) != (previous_own.character, previous_peer.character):
                return None
            outcome, round_winner = record.result
            decisive = outcome in {"knockout", "finish"}
            reward = 1.0 if decisive else 0.2
            if round_winner == 1:
                reward = -reward
            elif decisive and record.start_us is not None and record.end_us is not None:
                seconds = (record.end_us - record.start_us) / 1e6
                if seconds > 0:
                    reward += _FAST_KO_REWARD * math.exp(-seconds / _FAST_KO_DECAY_SECONDS)
            reward += _health_loss(previous_peer, peer) - _health_loss(previous_own, own)
            steps.extend(decisions)
            rewards.extend(decision.reward for decision in decisions)
            rewards[-1] += reward
            terminals.extend([False] * (len(decisions) - 1) + [True])

        path = self.queue / f"{self.match_id}.pt"
        if path.exists():
            raise FileExistsError(path)
        _save_atomic(path, {
            "kind": KIND,
            "match_id": self.match_id,
            "generation": self.generation,
            "checkpoint_sha256": self.checkpoint_sha256,
            "winner": winner,
            "outcome": "win" if winner == 0 else "loss",
            "round_winners": round_winners,
            "categories": torch.tensor([step.categories for step in steps], dtype=torch.long),
            "features": torch.tensor([step.features for step in steps], dtype=torch.float32),
            "actions": torch.tensor([step.action for step in steps], dtype=torch.long),
            "log_probs": torch.tensor([step.log_prob for step in steps], dtype=torch.float32),
            "values": torch.tensor([step.value for step in steps], dtype=torch.float32),
            "rewards": torch.tensor(rewards, dtype=torch.float32),
            "terminals": torch.tensor(terminals, dtype=torch.bool),
        })
        return path
