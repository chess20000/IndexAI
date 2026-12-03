"""Structured-only trajectory I/O and an independent localhost Ad Hoc PPO learner."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
from secrets import token_hex
import time
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from fedora_arena_policy import (
    ARENA_CATEGORY_FIELDS, ARENA_CATEGORY_SIZES, ARENA_FEATURE_FIELDS, ARENA_HISTORY,
    ArenaActorCritic, ArenaKind, ArenaOwner, ArenaVisibility,
)
from fedora_arena_round_memory import ROUND_MEMORY_WIDTH
from fedora_opponent_style import STYLE_WIDTH
from fedora_roster_selector import legal_choices
from fedora_selfplay_policy import (
    ARENA_CONTROL_VERSION, DEFAULT_GAE_LAMBDA, LEGACY_CONTROL_VERSION, SOURCE, SelfPlayRollout,
    _ActorCritic, _KL_PROBE_LIMIT, _MAX_STALENESS,
    _VERSION as _BASE_VERSION, _advantages, _anchor_kl, _save_atomic, native_timeout_draw,
)

if TYPE_CHECKING:
    from game_state import BattleState


_MODEL_KIND = "indexai-arena-ppo"
_ROLLOUT_KIND = "indexai-arena-localhost-ad-hoc"
_SUPPORTED_VERSIONS = (LEGACY_CONTROL_VERSION, ARENA_CONTROL_VERSION)
_ROUND_MEMORY_VERSION = 1
_OPPONENT_STYLE_VERSION = 2
_MEMORY_WIDTHS = {
    _ROUND_MEMORY_VERSION: ROUND_MEMORY_WIDTH,
    _OPPONENT_STYLE_VERSION: ROUND_MEMORY_WIDTH + STYLE_WIDTH,
}
_DRAW = -1
PUBLIC_ROUND_WEIGHT = 2.0
LONG_ROUND_SECONDS = 60.0
_OUTCOMES = ("knockout", "finish", "timeout")
_FAST_KO_REWARD = 0.5
FAST_WIN_BONUS_LIMIT = 1.0
MAX_PRIORITY_OPPONENT_WEIGHT = 2.0
_NATIVE_FIELDS = tuple(field.name for field in fields(SelfPlayRollout) if field.name != "action_version")
ArenaHistory = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def round_memory_version(memory: torch.Tensor | None) -> int | None:
    if memory is None:
        return None
    if isinstance(memory, torch.Tensor) and memory.ndim == 2:
        for version, width in _MEMORY_WIDTHS.items():
            if memory.shape[1] == width:
                return version
    raise ValueError("Unknown packed round memory width")


def _check_round_memory(memory: torch.Tensor, count: int) -> int:
    version = round_memory_version(memory)
    if (
        version is None or memory.shape[0] != count or memory.dtype != torch.float32
        or memory.device.type != "cpu" or not torch.isfinite(memory).all()
    ):
        raise ValueError("Malformed native round memory")
    if version == _OPPONENT_STYLE_VERSION:
        confidence = memory[:, ROUND_MEMORY_WIDTH]
        if ((confidence < 0) | (confidence > 1)).any():
            raise ValueError("Opponent style confidence must be between zero and one")
    return version


def _digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _generation(value) -> bool:
    return type(value) is int and value >= 0


def _slot_pair(values) -> bool:
    return (
        isinstance(values, tuple) and len(values) == 2
        and all(type(value) is int and value in (0, 1) for value in values)
    )


def _number(value) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class ArenaTerminal:
    """Matching native results and terminal HP, in policy seat order."""

    outcome: str
    winner: int
    guest_seconds: float
    health: tuple[float, float]
    characters: tuple[int, int]
    slots: tuple[int, int]
    native_winners: tuple[int | None, int | None]

    @classmethod
    def from_battles(cls, terminal: tuple[BattleState, BattleState], slots: tuple[int, int],
                     guest_seconds: float) -> ArenaTerminal:
        """Use both emulator snapshots captured by the private native match driver."""
        slots = tuple(slots)
        if len(terminal) != 2 or not _slot_pair(slots):
            raise ValueError("Expected two private native terminal snapshots and their fighter slots")
        results = tuple(battle.ad_hoc_result if battle is not None else None for battle in terminal)
        if any(result is None for result in results) or results[0][0] != results[1][0]:
            raise ValueError("Native Ad Hoc outcomes do not agree")
        own = tuple(battle.fighters[slot] for battle, slot in zip(terminal, slots, strict=True))
        enemy = tuple(battle.fighters[1 - slot] for battle, slot in zip(terminal, slots, strict=True))
        characters = tuple(fighter.character for fighter in own)
        if (
            characters != tuple(fighter.character for fighter in reversed(enemy))
            or any(fighter.max_hp <= 0 for fighter in own)
        ):
            raise ValueError("Native terminal rosters or health do not agree with a two-seat round")
        winners = tuple(result[1] for result in results)
        draw = all(native_timeout_draw(battle) for battle in terminal)
        result = cls(results[0][0], _DRAW if draw else int(winners[0] != slots[0]), guest_seconds,
                     tuple(fighter.hp_fraction for fighter in own), characters, slots, winners)
        result._validate()
        return result

    def _validate(self) -> None:
        draw = self.winner == _DRAW and self.outcome == "timeout" and self.native_winners == (None, None)
        if (
            self.outcome not in _OUTCOMES or type(self.winner) is not int
            or not _number(self.guest_seconds) or self.guest_seconds <= 0
            or not isinstance(self.health, tuple) or len(self.health) != 2
            or not all(_number(value) and 0 <= value <= 1 for value in self.health)
            or not isinstance(self.characters, tuple) or len(self.characters) != 2
            or not all(type(character) is int and 1 <= character <= 14 for character in self.characters)
            or not _slot_pair(self.slots)
            or (not draw and (
                self.winner not in (0, 1) or not _slot_pair(self.native_winners)
                or any((slot == native_winner) != (seat == self.winner) for seat, (slot, native_winner) in
                       enumerate(zip(self.slots, self.native_winners, strict=True)))
            ))
        ):
            raise ValueError("Invalid or inconsistent native terminal result")

    def rewards(self, *, outcome_only: bool = False, linear_fast_win_reward: bool = False,
                fast_win_max_bonus: float = _FAST_KO_REWARD) -> tuple[float, float]:
        if self.winner == _DRAW:
            return 0.0, 0.0
        if outcome_only:
            return (1.0, -1.0) if self.winner == 0 else (-1.0, 1.0)
        margin = self.health[self.winner] - self.health[1 - self.winner]
        speed = 0.0
        if self.outcome in ("knockout", "finish"):
            progress = (max(0.0, 1 - self.guest_seconds / 70) if linear_fast_win_reward
                        else math.exp(-self.guest_seconds / 30))
            speed = fast_win_max_bonus * progress
        score = 1 + 0.2 * margin
        return (score + speed, -score) if self.winner == 0 else (-score, score + speed)


def _check_arena_layout(history: ArenaHistory, ndim: int) -> None:
    categories, numeric, present = history
    if (
        not all(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu" for tensor in history)
        or present.ndim != ndim or present.dtype != torch.bool or present.shape[-1] < 1
        or not 1 <= present.shape[-2] <= ARENA_HISTORY
        or categories.shape != (*present.shape, len(ARENA_CATEGORY_FIELDS)) or categories.dtype != torch.int64
        or numeric.shape != (*present.shape, len(ARENA_FEATURE_FIELDS)) or numeric.dtype != torch.float32
    ):
        raise ValueError("Malformed CPU arena history tensors")


def fixed_arena_history(history: ArenaHistory) -> ArenaHistory:
    """Left-pad [T,N,*] by repeating the oldest frame before sampling and recording an action."""
    _check_arena_layout(history, 2)
    missing = ARENA_HISTORY - history[2].shape[0]
    if not missing:
        return history
    return tuple(torch.cat((tensor[:1].expand(missing, *tensor.shape[1:]), tensor)) for tensor in history)


def _pad_slots(history: ArenaHistory, slots: int) -> ArenaHistory:
    categories, numeric, present = history
    missing = slots - present.shape[-1]
    if not missing:
        return history
    return (F.pad(categories, (0, 0, 0, missing)), F.pad(numeric, (0, 0, 0, missing), value=math.nan),
            F.pad(present, (0, missing)))


@dataclass(frozen=True, slots=True)
class ArenaRollout:
    """Native seat-major decisions with the structured history used at each action."""

    native: SelfPlayRollout
    arena_categories: torch.Tensor
    arena_features: torch.Tensor
    arena_present: torch.Tensor
    terminal: ArenaTerminal
    lineage: str
    round_memory: torch.Tensor | None = None

    @property
    def history(self) -> ArenaHistory:
        return self.arena_categories, self.arena_features, self.arena_present

    @property
    def training_samples(self) -> int:
        return self.native.training_samples

    @classmethod
    def from_histories(
        cls, native: SelfPlayRollout, histories, terminal: ArenaTerminal, *, lineage: str, round_memory=None,
    ) -> ArenaRollout:
        """Pack unbatched [4,N,*] observations in the exact order used by the native rollout."""
        if type(native) is not SelfPlayRollout:
            raise ValueError("Expected a native self-play decision record")
        native._validate()
        histories = tuple(histories)
        if len(histories) != sum(native.seat_sizes):
            raise ValueError("Each recorded decision requires its own structured history")
        for history in histories:
            _check_arena_layout(history, 2)
            if history[2].shape[0] != ARENA_HISTORY:
                raise ValueError("Call fixed_arena_history before behavior inference")
        slots = max(history[2].shape[-1] for history in histories)
        padded = (_pad_slots(history, slots) for history in histories)
        packed = (torch.stack(tensors) for tensors in zip(*padded, strict=True))
        if round_memory is not None:
            if len(round_memory) != len(native.seat_sizes):
                raise ValueError("Round memory requires one tensor per training seat")
            version = round_memory_version(round_memory[0])
            if tuple(memory.shape for memory in round_memory) != tuple(
                (size, _MEMORY_WIDTHS[version]) for size in native.seat_sizes
            ):
                raise ValueError("Round memory must align with the native decisions for both seats")
            round_memory = torch.cat(round_memory)
        result = cls(native, *packed, terminal, lineage, round_memory)
        result._validate()
        return result

    def _validate(self) -> None:
        if (
            type(self.native) is not SelfPlayRollout or type(self.terminal) is not ArenaTerminal
            or not _digest(self.lineage)
        ):
            raise ValueError("Structured rollout requires native provenance, terminal snapshots, and policy lineage")
        self.native._validate()
        self.terminal._validate()
        native_tensors = ("categories", "features", "actions", "log_probs", "values", "rewards")
        if any(getattr(self.native, name).device.type != "cpu" for name in native_tensors):
            raise ValueError("Native decisions must be stored on CPU")
        first_view = tuple(self.native.categories[0, -1, :2].tolist())
        if self.native.winner != self.terminal.winner or first_view != self.terminal.characters:
            raise ValueError("Native terminal winner or lineup differs from the decision record")
        _check_arena_layout(self.history, 3)
        if self.arena_present.shape[:2] != (sum(self.native.seat_sizes), ARENA_HISTORY):
            raise ValueError("Structured histories and native decision count differ")
        if self.round_memory is not None:
            if self.native.action_version != ARENA_CONTROL_VERSION:
                raise ValueError("Round memory requires Arena V2 controls")
            _check_round_memory(self.round_memory, sum(self.native.seat_sizes))
        known = self.arena_categories[self.arena_present]
        limits = torch.tensor(ARENA_CATEGORY_SIZES)
        fighters = (self.arena_categories[..., 0] == ArenaKind.FIGHTER) & self.arena_present
        owners = self.arena_categories[..., 1]
        if (
            (known < 0).any() or (known >= limits).any()
            or torch.isinf(self.arena_features[self.arena_present]).any()
            or not ((fighters & (owners == ArenaOwner.SELF)).sum(-1) == 1).all()
            or not ((fighters & (owners == ArenaOwner.OPPONENT)).sum(-1) == 1).all()
        ):
            raise ValueError("Arena frames require two distinct fighter roles and valid structured fields")

    def save(self, path: str | Path) -> None:
        self._validate()
        version = self.native.action_version
        native = {field: getattr(self.native, field) for field in _NATIVE_FIELDS}
        if version == ARENA_CONTROL_VERSION:
            native["action_version"] = version
        state = {
            "kind": _ROLLOUT_KIND, "version": version, "source": SOURCE, "lineage": self.lineage,
            "native": native,
            "terminal": asdict(self.terminal), "arena": self.history,
        }
        if self.round_memory is not None:
            state.update(round_memory_version=round_memory_version(self.round_memory), round_memory=self.round_memory)
        _save_atomic(Path(path), state)

    @classmethod
    def load(cls, path: str | Path) -> ArenaRollout:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(state, dict) or state.get("kind") != _ROLLOUT_KIND
            or type(state.get("version")) is not int or state["version"] not in _SUPPORTED_VERSIONS
            or state.get("source") != SOURCE
        ):
            raise ValueError("Expected a structured localhost Ad Hoc trajectory")
        if ("round_memory_version" in state or "round_memory" in state) and (
            type(state.get("round_memory_version")) is not int
            or state["round_memory_version"] != round_memory_version(state.get("round_memory"))
        ):
            raise ValueError("Unknown structured round memory layout")
        try:
            rollout = cls(SelfPlayRollout(**state["native"]), *state["arena"],
                          ArenaTerminal(**state["terminal"]), state["lineage"], state.get("round_memory"))
        except (TypeError, KeyError) as exc:
            raise ValueError("Malformed structured trajectory") from exc
        if (rollout.native.action_version != state["version"]
                or (("action_version" in state["native"]) != (state["version"] == ARENA_CONTROL_VERSION))):
            raise ValueError("Native and structured trajectory control versions differ")
        rollout._validate()
        return rollout

    def _terminal_only(self, *, outcome_only: bool = False, linear_fast_win_reward: bool = False,
                       fast_win_max_bonus: float = _FAST_KO_REWARD) -> SelfPlayRollout:
        rewards = torch.zeros_like(self.native.rewards)
        rewards[self.native.seat_sizes[0] - 1], rewards[-1] = self.terminal.rewards(
            outcome_only=outcome_only, linear_fast_win_reward=linear_fast_win_reward,
            fast_win_max_bonus=fast_win_max_bonus)
        return replace(self.native, rewards=rewards)


class ArenaLearner:
    """Own one structured checkpoint, or follow committed weights between worker rounds."""

    def __init__(self, checkpoint: str | Path, *, initial_checkpoint: str | Path | None = None,
                 device: str = "cpu", seed: int = 0, training: bool = True, learning_rate: float = 3e-5,
                 ppo_kl_limit: float = 0.02, action_version: int | None = None,
                 initial_arena_checkpoint: str | Path | None = None, linear_fast_win_reward: bool = False,
                 priority_opponent: int | None = None, priority_opponent_weight: float = 1.0,
                 fast_win_max_bonus: float = _FAST_KO_REWARD, gae_lambda: float = DEFAULT_GAE_LAMBDA,
                 round_memory_parent: str | Path | None = None, opponent_style_parent: str | Path | None = None):
        if not _number(learning_rate) or learning_rate <= 0 or not _number(ppo_kl_limit) or ppo_kl_limit <= 0:
            raise ValueError("Arena learning rate and PPO KL limit must be finite and positive")
        if not _number(fast_win_max_bonus) or not 0 <= fast_win_max_bonus <= FAST_WIN_BONUS_LIMIT:
            raise ValueError(f"Fast-win maximum bonus must be between 0 and {FAST_WIN_BONUS_LIMIT:g}")
        if not _number(gae_lambda) or not 0 <= gae_lambda <= 1:
            raise ValueError("GAE lambda must be between 0 and 1")
        if action_version is not None and (type(action_version) is not int or action_version not in _SUPPORTED_VERSIONS):
            raise ValueError("Unknown arena control version")
        self.checkpoint = Path(checkpoint)
        if round_memory_parent is not None and opponent_style_parent is not None:
            raise ValueError("Provide one memory migration parent")
        memory_parent = opponent_style_parent or round_memory_parent
        if memory_parent is not None:
            if (not training or self.checkpoint.exists() or initial_checkpoint is not None
                    or initial_arena_checkpoint is not None or action_version not in (None, ARENA_CONTROL_VERSION)):
                raise ValueError("Round memory requires a new learner seeded from one V2 arena checkpoint")
            action_version = ARENA_CONTROL_VERSION
        if initial_arena_checkpoint is not None:
            if (not training or self.checkpoint.exists() or initial_checkpoint is not None
                    or action_version not in (None, ARENA_CONTROL_VERSION)):
                raise ValueError("V2 control migration requires a fresh output checkpoint and one V1 arena parent")
            action_version = ARENA_CONTROL_VERSION
        if memory_parent is not None and (
            linear_fast_win_reward or priority_opponent is not None or fast_win_max_bonus != _FAST_KO_REWARD
            or gae_lambda != DEFAULT_GAE_LAMBDA
        ):
            raise ValueError("Round memory training only uses native outcomes with no reward discount")
        if linear_fast_win_reward and (
            not training or action_version == LEGACY_CONTROL_VERSION
            or (action_version is None and not self.checkpoint.exists())
        ):
            raise ValueError("Linear fast-win rewards require an Arena V2 training learner")
        if (priority_opponent is not None
                and (type(priority_opponent) is not int or priority_opponent not in legal_choices("attacker"))):
            raise ValueError("Priority opponent must be a playable main fighter")
        if (not _number(priority_opponent_weight) or not 1.0 <= priority_opponent_weight <= MAX_PRIORITY_OPPONENT_WEIGHT
                or (priority_opponent is None and priority_opponent_weight != 1.0)):
            raise ValueError(f"Priority opponent weight requires a fighter and must be between 1 and {MAX_PRIORITY_OPPONENT_WEIGHT:g}")
        if priority_opponent is not None and (
            not training or action_version == LEGACY_CONTROL_VERSION
            or (action_version is None and not self.checkpoint.exists())
        ):
            raise ValueError("Priority opponent weighting requires an Arena V2 training learner")
        custom_bonus = fast_win_max_bonus != _FAST_KO_REWARD
        if custom_bonus and (
            not training or action_version == LEGACY_CONTROL_VERSION
            or (action_version is None and not self.checkpoint.exists())
        ):
            raise ValueError("A custom fast-win bonus requires an Arena V2 training learner")
        custom_gae = gae_lambda != DEFAULT_GAE_LAMBDA
        if custom_gae and (
            not training or action_version == LEGACY_CONTROL_VERSION
            or (action_version is None and not self.checkpoint.exists())
        ):
            raise ValueError("A custom GAE lambda requires an Arena V2 training learner")
        self.device = torch.device(device)
        self.training = training
        self._requested_action_version = (ARENA_CONTROL_VERSION
                                          if linear_fast_win_reward or priority_opponent is not None or custom_bonus or custom_gae
                                          else action_version)
        self.action_version = action_version or LEGACY_CONTROL_VERSION
        self._seed = seed
        self._learning_rate = learning_rate
        self._ppo_kl_limit = ppo_kl_limit
        self._linear_fast_win_reward = linear_fast_win_reward
        self._fast_win_max_bonus = fast_win_max_bonus
        self._gae_lambda = gae_lambda
        self._priority_opponent = priority_opponent
        self._priority_opponent_weight = priority_opponent_weight
        self._shuffle = torch.Generator().manual_seed(seed)
        self._stamp = None
        self._optimizer = None
        self.lineage = None
        self.model = self._make_model(self.action_version, uses_round_memory=memory_parent is not None,
                                      uses_opponent_style=opponent_style_parent is not None)
        if self.checkpoint.exists():
            self.refresh()
            if initial_checkpoint is not None:
                supplied_sha256 = sha256(Path(initial_checkpoint).read_bytes()).hexdigest()
                if supplied_sha256 != self.parent_sha256:
                    raise ValueError("Structured checkpoint was seeded from a different base checkpoint")
        elif initial_arena_checkpoint is not None:
            self._upgrade_controls(Path(initial_arena_checkpoint))
        elif memory_parent is not None:
            self._migrate_memory(Path(memory_parent))
        elif not training or initial_checkpoint is None:
            raise FileNotFoundError("Provide a base self-play checkpoint when creating a structured learner")
        else:
            parent = Path(initial_checkpoint).read_bytes()
            base = torch.load(BytesIO(parent), map_location="cpu", weights_only=True)
            if (
                not isinstance(base, dict) or base.get("kind") != "indexai-all-character-ppo"
                or type(base.get("version")) is not int or base["version"] != _BASE_VERSION
                or not _generation(base.get("generation"))
            ):
                raise ValueError("Expected a base all-character self-play checkpoint")
            self.model.base.load_state_dict(base["model"])
            self.parent_sha256 = sha256(parent).hexdigest()
            self.lineage = token_hex(32)
            self.generation = self.base_generation = base["generation"]
            self._optimizer = self._make_optimizer(self.model)
            self.save()
        if self.model.uses_round_memory and (
            linear_fast_win_reward or priority_opponent is not None or custom_bonus or custom_gae
        ):
            raise ValueError("Round memory training only uses native outcomes with no reward discount")

    @property
    def round_memory_version(self):
        if self.model.uses_opponent_style:
            return _OPPONENT_STYLE_VERSION
        return _ROUND_MEMORY_VERSION if self.model.uses_round_memory else None

    def _make_model(self, action_version, *, uses_round_memory=False, uses_opponent_style=False):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self._seed)
            return ArenaActorCritic(
                _ActorCritic(), action_version=action_version, uses_round_memory=uses_round_memory,
                uses_opponent_style=uses_opponent_style,
            ).to(self.device).train(self.training)

    @staticmethod
    def _read_checkpoint(source):
        state = torch.load(source, map_location="cpu", weights_only=True)
        if (
            not isinstance(state, dict) or state.get("kind") != _MODEL_KIND
            or type(state.get("version")) is not int or state["version"] not in _SUPPORTED_VERSIONS
            or not _digest(state.get("lineage")) or not _digest(state.get("parent_sha256"))
            or not _generation(state.get("base_generation")) or not _generation(state.get("generation"))
            or state["generation"] < state["base_generation"]
        ):
            raise ValueError("Expected a committed structured checkpoint from this learner lineage")
        if "round_memory_version" in state and (
            type(state["round_memory_version"]) is not int or state["round_memory_version"] not in _MEMORY_WIDTHS
            or state["version"] != ARENA_CONTROL_VERSION
        ):
            raise ValueError("Unknown arena round memory checkpoint architecture")
        return state

    def _upgrade_controls(self, source):
        parent = source.read_bytes()
        state = self._read_checkpoint(BytesIO(parent))
        if state["version"] != LEGACY_CONTROL_VERSION:
            raise ValueError("Expected a V1 arena parent for V2 control migration")
        missing, unexpected = self.model.load_state_dict(state["model"], strict=False)
        if set(missing) != {"control_head.weight", "control_head.bias"} or unexpected:
            raise ValueError("V1 arena parent is missing shared weights or already includes a control head")
        self._optimizer = self._make_optimizer(self.model)
        optimizer_state = state["optimizer"]
        old, = optimizer_state["param_groups"]
        current, = self._optimizer.state_dict()["param_groups"]
        if old["params"] != current["params"][:-2]:
            raise ValueError("V1 arena optimizer does not match the shared parameter order")
        old["params"] = current["params"]
        self._optimizer.load_state_dict(optimizer_state)
        self._shuffle.set_state(state["shuffle"])
        self.parent_sha256 = sha256(parent).hexdigest()
        self.lineage = token_hex(32)
        self.generation = self.base_generation = state["generation"]
        self.save()

    def _make_optimizer(self, model):
        return torch.optim.Adam((parameter for parameter in model.parameters() if parameter.requires_grad),
                                lr=self._learning_rate)

    def _migrate_memory(self, source):
        parent = source.read_bytes()
        state = self._read_checkpoint(BytesIO(parent))
        expected = _ROUND_MEMORY_VERSION if self.model.uses_opponent_style else None
        if state["version"] != ARENA_CONTROL_VERSION or state.get("round_memory_version") != expected:
            raise ValueError("Incompatible Arena V2 parent for this memory migration")
        adapter = "opponent_style" if self.model.uses_opponent_style else "round_memory"
        missing, unexpected = self.model.load_state_dict(state["model"], strict=False)
        if set(missing) != {f"{adapter}.{key}" for key in getattr(self.model, adapter).state_dict()} or unexpected:
            raise ValueError("V2 arena parent does not match the shared model weights")
        self._optimizer = self._make_optimizer(self.model)
        self.parent_sha256 = sha256(parent).hexdigest()
        self.lineage = token_hex(32)
        self.generation = self.base_generation = state["generation"]
        self.save()

    def _stat(self):
        stat = self.checkpoint.stat()
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    def refresh(self) -> bool:
        stamp = self._stat()
        if stamp == self._stamp:
            return False
        if self.training and self._stamp is not None:
            raise RuntimeError("Another writer changed the structured learner checkpoint")
        state = self._read_checkpoint(self.checkpoint)
        version = state["version"]
        memory_version = state.get("round_memory_version")
        if self._requested_action_version is not None and version != self._requested_action_version:
            raise ValueError("Checkpoint uses a different arena control version")
        if self.lineage is not None and (
            state["lineage"] != self.lineage or state["generation"] < self.generation
            or state["parent_sha256"] != self.parent_sha256 or state["base_generation"] != self.base_generation
            or version != self.action_version or memory_version != self.round_memory_version
        ):
            raise ValueError("A refreshed checkpoint must continue the worker's existing learner lineage")
        same_architecture = version == self.action_version and memory_version == self.round_memory_version
        model = (deepcopy(self.model) if same_architecture
                 else self._make_model(version, uses_round_memory=memory_version is not None,
                                       uses_opponent_style=memory_version == _OPPONENT_STYLE_VERSION))
        model.load_state_dict(state["model"])
        if self.training:
            optimizer = self._make_optimizer(model)
            optimizer.load_state_dict(state["optimizer"])
            self._shuffle.set_state(state["shuffle"])
            self._optimizer = optimizer
        self.model = model
        self.action_version = version
        self.generation = state["generation"]
        self.base_generation = state["base_generation"]
        self.parent_sha256 = state["parent_sha256"]
        self.lineage, self._stamp = state["lineage"], stamp
        return True

    def _publish(self, model, optimizer, shuffle, generation):
        current = self._stat() if self.checkpoint.exists() else None
        if self._stamp != current:
            raise RuntimeError("Another writer changed the structured learner checkpoint")
        state = {
            "kind": _MODEL_KIND, "version": self.action_version, "lineage": self.lineage,
            "parent_sha256": self.parent_sha256,
            "generation": generation, "base_generation": self.base_generation,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "shuffle": shuffle.get_state(),
        }
        if self.round_memory_version is not None:
            state["round_memory_version"] = self.round_memory_version
        _save_atomic(self.checkpoint, state)
        self._stamp = self._stat()

    def save(self) -> None:
        if self._optimizer is None:
            raise RuntimeError("Structured inference checkpoints are read-only")
        self._publish(self.model, self._optimizer, self._shuffle, self.generation)

    def update(self, rollouts, *, probe_kinds: tuple[ArenaKind, ...] = (),
               publish_not_before: float | None = None) -> dict:
        from fedora_arena_public_rollout import ArenaPublicRollout

        if self._optimizer is None:
            raise RuntimeError("Structured inference checkpoints cannot train")
        if publish_not_before is not None and not _number(publish_not_before):
            raise ValueError("Earliest publication time must be finite")
        if any(not isinstance(kind, ArenaKind) or kind == ArenaKind.UNKNOWN for kind in probe_kinds):
            raise ValueError("Gradient audit requires a known arena entity kind")
        entity_probes = {kind: {"visible_decisions": 0, "history_decisions": 0, "gradient_max": 0.0}
                         for kind in probe_kinds}
        accepted = []
        stale = 0
        public_stale = 0
        long_seen = long_stale = 0
        for rollout in rollouts:
            public = type(rollout) is ArenaPublicRollout
            if type(rollout) is not ArenaRollout and not (public and self.model.uses_round_memory):
                raise ValueError("Expected a structured trajectory from this learner's supported training sources")
            rollout._validate()
            if rollout.native.action_version != self.action_version:
                raise ValueError("Trajectory uses a different arena control version")
            if round_memory_version(rollout.round_memory) != self.round_memory_version:
                raise ValueError("Trajectory must use the learner's round memory layout")
            if rollout.native.winner == _DRAW and not self.model.uses_round_memory:
                raise ValueError("Only outcome-only training accepts native draws")
            generation = rollout.native.generation
            if rollout.lineage != self.lineage or not self.base_generation <= generation <= self.generation:
                raise ValueError("Trajectory belongs to another policy lineage or generation")
            guest_seconds = ((rollout.end_guest_us - rollout.start_guest_us) / 1e6 if public
                             else rollout.terminal.guest_seconds)
            long_round = guest_seconds >= LONG_ROUND_SECONDS
            long_seen += long_round
            if self.generation - generation > _MAX_STALENESS:
                stale += 1
                public_stale += public
                long_stale += long_round
            else:
                accepted.append(rollout)
        report = {"updated": False, "generation": self.generation, "matches": len(accepted),
                  "stale_matches": stale, "long_rounds": long_seen, "long_stale_matches": long_stale,
                  "long_round_guest_seconds": LONG_ROUND_SECONDS}
        if not self.model.uses_round_memory:
            report.update(fast_ko_max_bonus=self._fast_win_max_bonus,
                          fast_win_curve="linear" if self._linear_fast_win_reward else "exponential")
        if self._gae_lambda != DEFAULT_GAE_LAMBDA:
            report["gae_lambda"] = self._gae_lambda
        if entity_probes:
            report["entity_probes"] = {kind.name: audit for kind, audit in entity_probes.items()}
        if self._priority_opponent is not None:
            report["priority_opponent"] = {"character": self._priority_opponent, "weight": self._priority_opponent_weight,
                                           "matched_actor_samples": 0, "actor_weight_applied": False}
        public_samples = sum(rollout.training_samples for rollout in accepted if type(rollout) is ArenaPublicRollout)
        if self.model.uses_round_memory:
            report.update(public_samples=public_samples, public_stale_matches=public_stale,
                          public_loss_weight=PUBLIC_ROUND_WEIGHT,
                          terminal_reward="win+1_loss-1_draw0")
        if not accepted:
            return {**report, "samples": 0}
        if self.model.uses_opponent_style:
            report["style_decisions"] = sum(
                int((rollout.round_memory[rollout.native.training_slice, ROUND_MEMORY_WIDTH] > 0).sum())
                for rollout in accepted
            )
            if not report["style_decisions"]:
                return {**report, "samples": 0}

        rounds = [rollout._terminal_only(outcome_only=self.model.uses_round_memory,
                                         linear_fast_win_reward=self._linear_fast_win_reward,
                                         fast_win_max_bonus=self._fast_win_max_bonus)
                  for rollout in accepted]
        slots = max(rollout.arena_present.shape[-1] for rollout in accepted)
        histories = [
            _pad_slots(tuple(tensor[rollout.native.training_slice] for tensor in rollout.history), slots)
            for rollout in accepted
        ]
        arena = tuple(torch.cat(tensors).to(self.device) for tensors in zip(*histories, strict=True))
        for kind, audit in entity_probes.items():
            tracked = (arena[0][..., 0] == kind) & arena[2]
            visible = tracked[:, -1] & (arena[0][:, -1, :, 3] == ArenaVisibility.VISIBLE)
            audit.update(visible_decisions=int(visible.any(-1).sum().item()),
                         history_decisions=int(tracked.any(dim=(-1, -2)).sum().item()))
        categories, features, actions, log_probs, values = (
            torch.cat([getattr(round_, field)[round_.training_slice] for round_ in rounds]).to(self.device)
            for field in ("categories", "features", "actions", "log_probs", "values")
        )
        inputs = (categories, features, *arena)
        if self.model.uses_round_memory:
            memory = torch.cat([rollout.round_memory[rollout.native.training_slice] for rollout in accepted])
            inputs += (memory.to(self.device),)
        trace_options = ({"discount": 1.0, "gae_lambda": 1.0} if self.model.uses_round_memory
                         else {"gae_lambda": self._gae_lambda})
        advantages = torch.cat([_advantages(round_, **trace_options) for round_ in rounds]).to(self.device)
        targets = advantages + values
        gains = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
        count = len(actions)
        temperature = torch.cat([
            torch.full((round_.training_samples,), getattr(round_, "learning_temperature", 1.0),
                       device=self.device)
            for round_ in rounds
        ])
        tempered = temperature != 1
        if tempered.any():
            report["tempered_learning_samples"] = int(tempered.sum().item())
            report["max_learning_temperature"] = float(temperature.max().item())
        actor_weights = None
        source_weights = None
        if 0 < public_samples < count:
            source_weights = torch.cat([
                torch.full((rollout.training_samples,),
                           PUBLIC_ROUND_WEIGHT if type(rollout) is ArenaPublicRollout else 1.0, device=self.device)
                for rollout in accepted
            ])
            source_weights /= source_weights.mean()
        if self._priority_opponent is not None:
            # The input already contains only learning seats, with the main opponent at category 1 in each seat view.
            priority = categories[:, -1, 1] == self._priority_opponent
            matched = priority.sum().item()
            if 0 < matched < count and self._priority_opponent_weight != 1.0:
                actor_weights = torch.where(priority, self._priority_opponent_weight, 1.0)
            report["priority_opponent"].update(matched_actor_samples=matched,
                                               actor_weight_applied=actor_weights is not None)

        # Stage updates in a separate copy so a failed batch or publish leaves live weights intact.
        model = deepcopy(self.model)
        optimizer = self._make_optimizer(model)
        optimizer.load_state_dict(deepcopy(self._optimizer.state_dict()))
        shuffle = torch.Generator().set_state(self._shuffle.get_state())
        probe_count = min(count, _KL_PROBE_LIMIT)
        probe = torch.arange(probe_count, device=self.device) * count // probe_count
        probe_inputs = tuple(tensor[probe] for tensor in inputs)
        probe_temperature = temperature[probe, None]
        with torch.no_grad():
            anchor = (model(*probe_inputs)[0] / probe_temperature).log_softmax(-1)
        losses = []
        completed_epochs = 0
        anchor_kl = 0.0
        rejected_kl = None
        for _ in range(3):
            previous_model = deepcopy(model.state_dict())
            previous_optimizer = deepcopy(optimizer.state_dict())
            previous_shuffle = shuffle.get_state()
            epoch_losses = []
            epoch_probe_gradients = dict.fromkeys(entity_probes, 0.0)
            order = torch.randperm(count, generator=shuffle).to(self.device)
            for indices in order.split(128):
                logits, predicted = model(*(tensor[indices] for tensor in inputs))
                distribution = (logits / temperature[indices, None]).log_softmax(-1)
                selected = distribution.gather(1, actions[indices, None]).squeeze(-1)
                ratio = (selected - log_probs[indices]).exp()
                gain = gains[indices]
                surrogate = torch.minimum(ratio * gain, ratio.clamp(0.8, 1.2) * gain)
                if source_weights is not None:
                    actor_loss = -(surrogate * source_weights[indices]).mean()
                elif actor_weights is None:
                    actor_loss = -surrogate.mean()
                else:
                    weights = actor_weights[indices]
                    actor_loss = -(surrogate * weights).sum() / weights.sum()
                critic_error = (predicted - targets[indices]).square()
                decision_entropy = -(distribution.exp() * distribution).sum(-1)
                if source_weights is not None:
                    critic_error = critic_error * source_weights[indices]
                    decision_entropy = decision_entropy * source_weights[indices]
                critic_loss = critic_error.mean()
                entropy = decision_entropy.mean()
                loss = actor_loss + 0.5 * critic_loss - 0.015 * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite structured PPO objective")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                for kind in epoch_probe_gradients:
                    gradient = model.object_embeddings[0].weight.grad
                    if gradient is not None:
                        epoch_probe_gradients[kind] = max(
                            epoch_probe_gradients[kind], gradient[kind].abs().max().item(),
                        )
                nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
                optimizer.step()
                epoch_losses.append(loss.item())
            with torch.no_grad():
                distance = _anchor_kl(anchor, (model(*probe_inputs)[0] / probe_temperature).log_softmax(-1))
            if not math.isfinite(distance) or distance > self._ppo_kl_limit:
                model.load_state_dict(previous_model)
                optimizer.load_state_dict(previous_optimizer)
                shuffle.set_state(previous_shuffle)
                rejected_kl = distance if math.isfinite(distance) else None
                break
            anchor_kl = distance
            for kind, gradient in epoch_probe_gradients.items():
                audit = entity_probes[kind]
                audit["gradient_max"] = max(audit["gradient_max"], gradient)
            completed_epochs += 1
            losses.extend(epoch_losses)
            if anchor_kl >= 0.8 * self._ppo_kl_limit:
                break

        report.update(anchor_kl=anchor_kl, rejected_anchor_kl=rejected_kl, ppo_epochs=completed_epochs)
        if not losses:
            return {**report, "samples": 0, "rejected_update_samples": count}
        generation = self.generation + 1
        if publish_not_before is not None:
            remaining = publish_not_before - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
        self._publish(model, optimizer, shuffle, generation)
        self.model, self._optimizer, self._shuffle = model, optimizer, shuffle
        self.generation = generation
        return {
            **report, "updated": True, "generation": generation, "samples": count,
            "loss": sum(losses) / len(losses),
        }
