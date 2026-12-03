"""Validate and store the local policy's decisions from a confirmed CVN round."""

from dataclasses import dataclass, fields
import re

import torch

from fedora_arena_policy import ARENA_CATEGORY_SIZES, ARENA_HISTORY, ArenaKind, ArenaOwner
from fedora_arena_training import (
    ArenaHistory, _ROUND_MEMORY_VERSION, _check_arena_layout, _check_round_memory, _digest, _pad_slots,
    round_memory_version,
)
from fedora_cvn_data import SOURCE
from fedora_selfplay_policy import (
    ARENA_CONTROL_ACTIONS, ARENA_CONTROL_VERSION, BUTTONS, _CATEGORIES, _FEATURES,
    _HISTORY, _MAX_SEAT_STEPS, _MIN_SEAT_STEPS, _save_atomic,
)


_KIND = "indexai-arena-cvn-public-round"
_VERSION = 1
_RESULTS = {1: "knockout", 2: "finish", 8: "timeout"}
_REWARDS = {-1: 0.0, 0: 1.0, 1: -1.0}


def confirmed_native_result(control):
    """Return the reconciled local result, using the game's peer result flags."""
    if (
        not isinstance(control, tuple) or len(control) != 4
        or any(type(value) is not int or not 0 <= value <= 0xFFFF for value in control)
        or control[:2] != (4, 4)
    ):
        return None
    local, peer = (value & 0x30F for value in control[2:])
    if local == peer == 8:
        return "timeout", -1
    reason = _RESULTS.get(local & 0xF)
    winner = {0x100: 0, 0x200: 1}.get(local & 0x300)
    if reason is not None and winner is not None and peer == (local ^ 0x300):
        return reason, winner
    return None


@dataclass(frozen=True, slots=True)
class PublicNativeRound:
    generation: int
    winner: int
    categories: torch.Tensor
    features: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor

    action_version = ARENA_CONTROL_VERSION
    learning_seat = 0
    opponent_generation = None
    training_slice = slice(None)

    @property
    def training_samples(self):
        return len(self.actions)

    @property
    def seat_sizes(self):
        return self.training_samples, 0

    @classmethod
    def from_decisions(cls, generation, winner, decisions):
        rewards = torch.zeros(len(decisions), dtype=torch.float32)
        if decisions:
            rewards[-1] = _REWARDS[winner]
        return cls(
            generation, winner,
            torch.tensor([row.categories for row in decisions], dtype=torch.int64),
            torch.tensor([row.features for row in decisions], dtype=torch.float32),
            torch.tensor([row.action for row in decisions], dtype=torch.int64),
            torch.tensor([row.log_prob for row in decisions], dtype=torch.float32),
            torch.tensor([row.value for row in decisions], dtype=torch.float32),
            rewards,
        )

    def _validate(self):
        if (
            type(self.generation) is not int or self.generation < 0
            or type(self.winner) is not int or self.winner not in _REWARDS
            or not isinstance(self.actions, torch.Tensor) or self.actions.ndim != 1
            or not _MIN_SEAT_STEPS <= self.training_samples < _MAX_SEAT_STEPS
        ):
            raise ValueError("Invalid public result or local decision count")
        count = self.training_samples
        tensors = (
            (self.categories, (count, _HISTORY, len(_CATEGORIES) + 1), torch.int64),
            (self.features, (count, _HISTORY, _FEATURES), torch.float32),
            (self.actions, (count,), torch.int64),
            *((field, (count,), torch.float32) for field in (self.log_probs, self.values, self.rewards)),
        )
        for tensor, shape, dtype in tensors:
            if (
                not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.shape != shape or tensor.dtype != dtype or not torch.isfinite(tensor).all()
            ):
                raise ValueError("Malformed local decision tensor")
        limits = torch.tensor((*_CATEGORIES, len(BUTTONS)))
        if (
            (self.actions < 0).any() or (self.actions >= len(ARENA_CONTROL_ACTIONS)).any()
            or (self.categories < 0).any() or (self.categories >= limits).any() or (self.log_probs > 0).any()
            or self.rewards[:-1].count_nonzero() or self.rewards[-1].item() != _REWARDS[self.winner]
        ):
            raise ValueError("Public trajectory has invalid observations, actions, or terminal reward")


@dataclass(frozen=True, slots=True)
class ArenaPublicRollout:
    native: PublicNativeRound
    history: ArenaHistory
    round_memory: torch.Tensor | None
    lineage: str
    checkpoint_sha256: str
    match_id: str
    round_number: int
    start_guest_us: int
    end_guest_us: int
    native_control: tuple[int, int, int, int]
    characters: tuple[int, int]

    source = SOURCE
    opponent_kind = "unknown"

    @property
    def generation(self):
        return self.native.generation

    @property
    def training_samples(self):
        return self.native.training_samples

    @property
    def arena_present(self):
        return self.history[2]

    def _terminal_only(self, **_):
        return self.native

    @classmethod
    def from_decisions(cls, decisions, histories, round_memories, *, generation, winner, **provenance):
        native = PublicNativeRound.from_decisions(generation, winner, decisions)
        if len(histories) != native.training_samples or not histories:
            raise ValueError("Each public policy decision needs one structured observation")
        if round_memories is not None and len(round_memories) != native.training_samples:
            raise ValueError("Each public policy decision needs one round-memory observation")
        for history in histories:
            _check_arena_layout(history, 2)
            if history[2].shape[0] != ARENA_HISTORY:
                raise ValueError("Each public observation must match the actor's fixed history")
        slots = max(history[2].shape[-1] for history in histories)
        packed = tuple(torch.stack(values) for values in zip(
            *(_pad_slots(history, slots) for history in histories), strict=True,
        ))
        memory = torch.stack(round_memories) if round_memories is not None else None
        return cls(native, packed, memory, **provenance)

    def _validate(self):
        result = confirmed_native_result(self.native_control)
        if (
            type(self.native) is not PublicNativeRound or not _digest(self.lineage)
            or not _digest(self.checkpoint_sha256) or not isinstance(self.match_id, str)
            or re.fullmatch(r"[0-9a-f]{32}", self.match_id) is None
            or type(self.round_number) is not int or self.round_number < 1
            or type(self.start_guest_us) is not int or type(self.end_guest_us) is not int
            or not 0 <= self.start_guest_us < self.end_guest_us
            or not isinstance(self.characters, tuple) or len(self.characters) != 2
            or any(type(character) is not int or not 1 <= character <= 14 for character in self.characters)
            or result is None or result[1] != self.native.winner
        ):
            raise ValueError("Public trajectory lacks matching native round evidence")
        self.native._validate()
        roster = self.native.categories[0, -1, :4]
        if tuple(roster[:2].tolist()) != self.characters or not (self.native.categories[..., :4] == roster).all():
            raise ValueError("Public trajectory lineup differs from the native round")
        if not isinstance(self.history, tuple) or len(self.history) != 3:
            raise ValueError("Expected the structured observation tensors")
        _check_arena_layout(self.history, 3)
        categories, features, present = self.history
        if present.shape[:2] != (self.training_samples, ARENA_HISTORY):
            raise ValueError("Structured histories and local decisions do not align")
        if self.round_memory is not None:
            _check_round_memory(self.round_memory, self.training_samples)
        known = categories[present]
        fighters = (categories[..., 0] == ArenaKind.FIGHTER) & present
        owners = categories[..., 1]
        if (
            (known < 0).any() or (known >= torch.tensor(ARENA_CATEGORY_SIZES)).any()
            or torch.isinf(features[present]).any()
            or not ((fighters & (owners == ArenaOwner.SELF)).sum(-1) == 1).all()
            or not ((fighters & (owners == ArenaOwner.OPPONENT)).sum(-1) == 1).all()
        ):
            raise ValueError("Public observation has invalid fields or fighter roles")

    def save(self, path):
        self._validate()
        data = {field.name: getattr(self, field.name) for field in fields(self)}
        data["native"] = {field.name: getattr(self.native, field.name) for field in fields(self.native)}
        if self.round_memory is not None:
            data["round_memory_version"] = round_memory_version(self.round_memory)
        _save_atomic(path, {"kind": _KIND, "version": _VERSION, "source": SOURCE,
                            "opponent_input_observed": False, **data})

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(state, dict) or state.get("kind") != _KIND or type(state.get("version")) is not int
            or state["version"] != _VERSION or state.get("source") != SOURCE
            or state.get("opponent_input_observed") is not False
        ):
            raise ValueError("Expected a local-seat CVN Arena V2 round")
        try:
            values = {field.name: state[field.name] for field in fields(cls)}
            values["native"] = PublicNativeRound(**values["native"])
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed public round") from error
        rollout = cls(**values)
        rollout._validate()
        version = round_memory_version(rollout.round_memory)
        default = _ROUND_MEMORY_VERSION if version is not None else None
        declared = state.get("round_memory_version", default)
        if declared != version or (declared is not None and type(declared) is not int):
            raise ValueError("Public trajectory round memory version differs from its layout")
        return rollout
