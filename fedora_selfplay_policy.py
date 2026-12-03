"""Uninitialized all-fighter policy and PPO rolls for isolated local Ad Hoc matches."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

import torch
from torch import nn

from ppsspp import PSP_BUTTONS

if TYPE_CHECKING:
    from game_state import BattleState, Fighter


DECISION_SECONDS = 0.10
SOURCE = "localhost_ad_hoc"
_FAST_KO_REWARD = 0.8
_FAST_KO_DECAY_SECONDS = 30.0
_VERSION = 1
_OPPONENT_ROLLOUT_VERSION = 2
_OPPONENT_ROLLOUT_FIELDS = ("learning_seat", "opponent_generation")
_HISTORY = 4
_CATEGORIES = (18, 18, 17, 17, 257, 257)
_FEATURES = 16
_MIN_SEAT_STEPS = 8
_MAX_SEAT_STEPS = 4096
_MAX_STALENESS = 8
_KL_PROBE_LIMIT = 512
_DIRECTIONS = ("up", "down", "left", "right")
_FACE = ("square", "triangle", "cross")
BUTTONS: tuple[tuple[str, ...], ...] = (
    (), *((direction,) for direction in _DIRECTIONS),
    *((button,) for button in (*_FACE, "circle", "ltrigger", "rtrigger")),
    *((direction, button) for direction in _DIRECTIONS for button in _FACE),
    ("up", "left", "square"), ("up", "right", "square"),
)
LEGACY_CONTROL_VERSION = 1
ARENA_CONTROL_VERSION = 2
_ARENA_LATCH_BUTTONS = ("triangle", "square", "circle", "ltrigger", "rtrigger")


@dataclass(frozen=True, slots=True)
class ArenaControlIntent:
    """One policy decision with temporary and independently latched PSP buttons."""

    pulse: tuple[str, ...] = ()
    press: tuple[str, ...] = ()
    release: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        fields = (self.pulse, self.press, self.release)
        if any(type(buttons) is not tuple or any(type(button) is not str or button not in PSP_BUTTONS
                                                for button in buttons) for buttons in fields):
            raise ValueError("Arena control fields require tuples of PSP buttons")
        buttons = self.pulse + self.press + self.release
        if len(buttons) != len(set(buttons)):
            raise ValueError("Pulse, latch and release buttons must be disjoint")


_ARENA_CONTROL_EXTENSIONS = (
    (ArenaControlIntent(press=("triangle",)), BUTTONS.index(("triangle",))),
    *((ArenaControlIntent(pulse=(direction,), press=("triangle",)), BUTTONS.index((direction, "triangle")))
      for direction in _DIRECTIONS),
    *((ArenaControlIntent(press=(button,)), BUTTONS.index((button,))) for button in _ARENA_LATCH_BUTTONS[1:]),
    *((ArenaControlIntent(release=(button,)), 0) for button in _ARENA_LATCH_BUTTONS),
    (ArenaControlIntent(pulse=("ltrigger", "rtrigger")), 0),
)
ARENA_CONTROL_ACTIONS = tuple(ArenaControlIntent(pulse=buttons) for buttons in BUTTONS) + tuple(
    intent for intent, _ in _ARENA_CONTROL_EXTENSIONS
)
_ARENA_PREVIOUS_ACTIONS = tuple(range(len(BUTTONS))) + tuple(
    previous for _, previous in _ARENA_CONTROL_EXTENSIONS
)


class _ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.character = nn.Embedding(18, 8)
        self.support = nn.Embedding(17, 6)
        self.action = nn.Embedding(257, 10)
        self.action_chosen = nn.Embedding(len(BUTTONS), 6)
        self.gru = nn.GRU(54 + _FEATURES, 64, batch_first=True)
        self.actor = nn.Linear(64, len(BUTTONS))
        self.critic = nn.Linear(64, 1)
        # A symmetric exploration prior encourages contact at cold start for every fighter.
        # It contains no character matchup rules or learned weights.
        self.register_buffer("cold_start_bias", torch.tensor([
            (0.7 if "square" in action or "triangle" in action else 0.0) - (0.6 if not action else 0.0)
            for action in BUTTONS
        ]))
        self.register_buffer("approach_bias", torch.tensor([
            1.3 if action == ("up",) else (0.85 if action in (("up", "square"), ("up", "triangle")) else 0.0)
            for action in BUTTONS
        ]))

    def forward(self, categories, features):
        parts = (
            self.character(categories[..., :2]).flatten(-2),
            self.support(categories[..., 2:4]).flatten(-2),
            self.action(categories[..., 4:6]).flatten(-2),
            self.action_chosen(categories[..., 6]),
            features,
        )
        _, hidden = self.gru(torch.cat(parts, dim=-1))
        outside_contact = (features[:, -1, 4] * 10 - 1.1).clamp(0, 2)
        logits = self.actor(hidden[0]) + self.cold_start_bias + outside_contact[:, None] * self.approach_bias
        return logits, self.critic(hidden[0]).squeeze(-1)


def _save_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as temp:
            temp_path = Path(temp.name)
            torch.save(data, temp)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class SelfPlayRollout:
    generation: int
    winner: int
    seat_sizes: tuple[int, int]
    categories: torch.Tensor
    features: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    learning_seat: int | None = None
    opponent_generation: int | None = None
    action_version: int = LEGACY_CONTROL_VERSION
    learning_temperature: float = 1.0

    @property
    def training_samples(self) -> int:
        return sum(self.seat_sizes) if self.learning_seat is None else self.seat_sizes[self.learning_seat]

    @property
    def training_slice(self) -> slice:
        left, right = self.seat_sizes
        if self.learning_seat is None:
            return slice(None)
        return slice(0, left) if self.learning_seat == 0 else slice(left, left + right)

    def save(self, path: str | Path) -> None:
        if self.action_version != LEGACY_CONTROL_VERSION or self.learning_temperature != 1.0:
            raise ValueError("Extended controls require a structured arena trajectory")
        historical = self.learning_seat is not None or self.opponent_generation is not None
        _save_atomic(Path(path), {
            "kind": SOURCE, "version": _OPPONENT_ROLLOUT_VERSION if historical else _VERSION,
            **{name: getattr(self, name) for name in self.__dataclass_fields__
               if name not in ("action_version", "learning_temperature")
               and (historical or name not in _OPPONENT_ROLLOUT_FIELDS)},
        })

    @classmethod
    def load(cls, path: str | Path) -> SelfPlayRollout:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(data, dict) or data.get("kind") != SOURCE or type(data.get("version")) is not int
                or data["version"] not in (_VERSION, _OPPONENT_ROLLOUT_VERSION)):
            raise ValueError("Expected a local Ad Hoc self-play rollout")
        historical = data["version"] == _OPPONENT_ROLLOUT_VERSION
        if historical and any(data.get(name) is None for name in _OPPONENT_ROLLOUT_FIELDS):
            raise ValueError("Historical rollout is missing its learning seat or opponent generation")
        if "action_version" in data or "learning_temperature" in data:
            raise ValueError("Raw native rollouts cannot specify arena controls or a learning temperature")
        if not historical and any(name in data for name in _OPPONENT_ROLLOUT_FIELDS):
            raise ValueError("Legacy rollout may not specify a historical opponent")
        try:
            row = cls(**{name: data[name] for name in cls.__dataclass_fields__
                         if name not in ("action_version", "learning_temperature")
                         and (historical or name not in _OPPONENT_ROLLOUT_FIELDS)})
        except KeyError as exc:
            raise ValueError("Incomplete self-play rollout") from exc
        row._validate()
        return row

    def _validate(self) -> None:
        if (
            type(self.generation) is not int or self.generation < 0
            or type(self.action_version) is not int
            or self.action_version not in (LEGACY_CONTROL_VERSION, ARENA_CONTROL_VERSION)
            or type(self.winner) is not int
            or (self.winner not in (0, 1) and (self.winner != -1 or self.action_version != ARENA_CONTROL_VERSION))
            or not isinstance(self.seat_sizes, tuple) or len(self.seat_sizes) != 2
            or not all(type(n) is int and _MIN_SEAT_STEPS <= n <= _MAX_SEAT_STEPS for n in self.seat_sizes)
        ):
            raise ValueError("Invalid self-play result or seat sample counts")
        if self.learning_seat is not None or self.opponent_generation is not None:
            if (
                type(self.learning_seat) is not int or self.learning_seat not in (0, 1)
                or type(self.opponent_generation) is not int or not 0 <= self.opponent_generation < self.generation
            ):
                raise ValueError("Historical rollout requires one learning seat and an earlier opponent generation")
        temperature = self.learning_temperature
        if (type(temperature) not in (float, int) or not math.isfinite(temperature) or temperature <= 0
                or (temperature != 1.0 and (self.learning_seat is None or self.action_version != ARENA_CONTROL_VERSION))):
            raise ValueError("Non-default learning temperature requires one Arena V2 learning seat")
        count = sum(self.seat_sizes)
        fields = (
            (self.categories, (count, _HISTORY, len(_CATEGORIES) + 1), torch.int64),
            (self.features, (count, _HISTORY, _FEATURES), torch.float32),
            (self.actions, (count,), torch.int64),
            *((values, (count,), torch.float32) for values in (self.log_probs, self.values, self.rewards)),
        )
        for tensor, shape, dtype in fields:
            if not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype:
                raise ValueError("Malformed rollout tensor")
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError("Non-finite rollout data")
        limits = torch.tensor((*_CATEGORIES, len(BUTTONS)), device=self.categories.device)
        action_count = len(BUTTONS) if self.action_version == LEGACY_CONTROL_VERSION else len(ARENA_CONTROL_ACTIONS)
        if (
            (self.categories < 0).any() or (self.categories >= limits).any()
            or (self.actions < 0).any() or (self.actions >= action_count).any()
            or (self.log_probs > 0).any()
        ):
            raise ValueError("Rollout action or observation lies outside the policy schema")
        first = self.categories[0, -1, :4]
        second = self.categories[self.seat_sizes[0], -1, :4]
        if (
            not _mirrored_lineups(first.tolist(), second.tolist())
            or not (self.categories[:self.seat_sizes[0], :, :4] == first).all()
            or not (self.categories[self.seat_sizes[0]:, :, :4] == second).all()
        ):
            raise ValueError("Self-play roster changed or does not agree between seats")


def _bounded(value: float, limit: float = 1.0) -> float:
    return max(-limit, min(limit, value))


def _mirrored_lineups(first, second) -> bool:
    return (
        1 <= first[0] <= 14 and 1 <= first[1] <= 14
        and 0 <= first[2] <= 16 and 0 <= first[3] <= 16
        and tuple(first) == (second[1], second[0], second[3], second[2])
    )


def _health_loss(previous: Fighter, current: Fighter) -> float:
    hp_loss = max(0, previous.hp - current.hp) / previous.max_hp
    if previous.hp or not current.hit_confirmed_since(previous):
        return hp_loss
    return max(0, previous.overdrive_hp - current.overdrive_hp) / 3200


def native_timeout_draw(battle: BattleState | None) -> bool:
    """Identify a settled network timeout without assigned or conflicting winners."""
    if battle is None or battle.ad_hoc_result != ("timeout", None):
        return False
    _, _, local_flags, peer_flags = battle.control
    # The timeout result dispatcher sets bit 0x8 and adds one winner bit only for a winning slot.
    return local_flags & 0x30F == 0x8 and peer_flags & 0x30F in (0, 0x8)


def _fighters_frame(own, enemy, own_support, opponent_support, previous, last_action):
    categories = (
        own.character, enemy.character,
        own_support if type(own_support) is int and 0 <= own_support <= 16 else 0,
        opponent_support if type(opponent_support) is int and 0 <= opponent_support <= 16 else 0,
        own.action_id, enemy.action_id, last_action,
    )
    distance = (
        math.dist(own.position[:2], enemy.position[:2])
        if own.position is not None and enemy.position is not None else 0.0
    )
    old_distance = distance
    if previous is not None and all(fighter.position is not None for fighter in previous):
        old_distance = math.dist(previous[0].position[:2], previous[1].position[:2])
    features = (
        own.hp_fraction, enemy.hp_fraction,
        _bounded(own.overdrive_hp / 800), _bounded(enemy.overdrive_hp / 800),
        min(1.0, distance / 10), _bounded((distance - old_distance) / 2.5),
        _bounded((own.position or (0, 0, 0))[2] / 10), _bounded((enemy.position or (0, 0, 0))[2] / 10),
        min(1.0, (own.action_ticks or 0) / 90), min(1.0, (enemy.action_ticks or 0) / 90),
        _bounded((own.assist_cooldown or 0) / 600), _bounded((enemy.assist_cooldown or 0) / 600),
        min(1.0, (own.combo_received or 0) / 16), min(1.0, (enemy.combo_received or 0) / 16),
        float(own.hp == 0 and own.overdrive_hp > 0), float(enemy.hp == 0 and enemy.overdrive_hp > 0),
    )
    return categories, features


@dataclass(slots=True)
class _Decision:
    categories: tuple
    features: tuple
    action: int
    log_prob: float
    value: float
    reward: float = 0.0


class SelfPlayBout:
    """Two actor seats have independent state, RNG, and optional historical weights."""

    def __init__(self, model: _ActorCritic, device: torch.device, generation: int, seed: int, training: bool,
                 *, opponent_model: _ActorCritic | None = None, opponent_seat: int | None = None,
                 opponent_generation: int | None = None, action_version: int = LEGACY_CONTROL_VERSION,
                 sampling_temperatures: tuple[float, float] = (1.0, 1.0)):
        if (type(action_version) is not int or action_version not in (LEGACY_CONTROL_VERSION, ARENA_CONTROL_VERSION)
                or getattr(model, "action_version", LEGACY_CONTROL_VERSION) != action_version
                or (opponent_model is not None
                    and getattr(opponent_model, "action_version", LEGACY_CONTROL_VERSION) != action_version)):
            raise ValueError("The bout driver does not support this model's control version")
        if (
            not isinstance(sampling_temperatures, tuple) or len(sampling_temperatures) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                   for value in sampling_temperatures)
            or (not training and sampling_temperatures != (1.0, 1.0))
        ):
            raise ValueError("Non-default temperatures require a sampling bout with two positive temperatures")
        self.action_version = action_version
        self.uses_round_memory = bool(getattr(model, "uses_round_memory", False))
        self.sampling_temperatures = sampling_temperatures
        self._model = model
        self._opponent_model = opponent_model
        self._opponent_seat = opponent_seat
        self._opponent_generation = opponent_generation
        self._device = device
        self.generation = generation
        self._training = training
        self._random = [torch.Generator().manual_seed(seed + i) for i in (0, 1)]
        self._history = [deque(maxlen=_HISTORY), deque(maxlen=_HISTORY)]
        self._previous: list[tuple[Fighter, Fighter] | None] = [None, None]
        self._actions = [0, 0]
        self._decisions: list[list[_Decision]] = [[], []]
        self._ended = False

    def act(self, battle: BattleState | None, slot: int, supports=(None, None), seat: int | None = None,
            *, scene: torch.Tensor | None = None, audio: torch.Tensor | None = None,
            arena: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
            round_memory: torch.Tensor | None = None):
        """Return the whole PSP button state. The driver controls the input cadence."""
        if seat is None:
            seat = slot
        if slot not in (0, 1) or seat not in (0, 1):
            raise ValueError("The observed fighter slot and local seat must be zero or one")
        if self._ended:
            raise RuntimeError("Cannot reuse a completed match")
        if battle is None or not battle.active:
            return ArenaControlIntent() if self.action_version == ARENA_CONTROL_VERSION else ()
        if self._training and battle.mode != 1:
            raise ValueError("Only native network bouts may enter the training recorder")
        own, enemy = battle.fighters[slot], battle.fighters[1 - slot]
        previous = self._previous[seat]
        history = self._history[seat]
        decisions = self._decisions[seat]
        if previous is not None and (
            own.character != previous[0].character or enemy.character != previous[1].character
        ):
            raise ValueError("Fighter identities changed within one bout")
        if decisions and previous is not None and not self.uses_round_memory:
            decisions[-1].reward += _health_loss(previous[1], enemy) - _health_loss(previous[0], own)
        frame = _fighters_frame(own, enemy, supports[slot], supports[1 - slot], previous, self._actions[seat])
        history.append(frame)
        frames = (history[0],) * (_HISTORY - len(history)) + tuple(history)
        category_frames, feature_frames = tuple(zip(*frames, strict=True))
        actor = self._opponent_model if seat == self._opponent_seat else self._model
        with torch.inference_mode():
            inputs = (
                torch.tensor([category_frames], dtype=torch.long, device=self._device),
                torch.tensor([feature_frames], dtype=torch.float32, device=self._device),
            )
            if scene is not None:
                inputs += (scene.unsqueeze(0).to(self._device),)
            if audio is not None:
                inputs += (audio.unsqueeze(0).to(self._device),)
            if arena is not None:
                inputs += tuple(tensor.unsqueeze(0).to(self._device) for tensor in arena)
            actor_options = {}
            if round_memory is not None:
                actor_options["round_memory"] = round_memory.unsqueeze(0).to(self._device)
            logits, value = actor(*inputs, **actor_options)
            if self._training:
                seat_logits = logits[0]
                temperature = self.sampling_temperatures[seat]
                if temperature != 1.0:
                    seat_logits = seat_logits / temperature
                log_prob = torch.log_softmax(seat_logits, dim=-1).cpu()
                action = int(torch.multinomial(log_prob.exp(), 1, generator=self._random[seat]).item())
                if len(decisions) < _MAX_SEAT_STEPS:
                    decisions.append(_Decision(category_frames, feature_frames, action, log_prob[action].item(), value.item()))
            else:
                action = int(logits.argmax(dim=-1).item())
        self._previous[seat] = own, enemy
        if self.action_version == ARENA_CONTROL_VERSION:
            self._actions[seat] = _ARENA_PREVIOUS_ACTIONS[action]
            return ARENA_CONTROL_ACTIONS[action]
        self._actions[seat] = action
        return BUTTONS[action]

    def finish(
        self, winner: int | None, final_battle: BattleState | None = None, *,
        elapsed_guest_seconds: float | None = None, outcome: str = "knockout",
    ) -> SelfPlayRollout | None:
        """Finalize a confirmed native round and apply the policy's terminal reward."""
        if self._ended:
            raise RuntimeError("Match already finalized")
        self._ended = True
        draw = self.uses_round_memory and winner == -1 and outcome == "timeout"
        if not self._training or type(winner) is not int or (winner not in (0, 1) and not draw):
            return None
        if outcome not in ("knockout", "finish", "timeout"):
            raise ValueError("Unknown native self-play result")
        if outcome == "finish" and final_battle is None:
            return None
        if draw and not native_timeout_draw(final_battle):
            return None
        decisive = outcome in ("knockout", "finish")
        speed_bonus = 0.0
        if elapsed_guest_seconds is not None:
            if (
                type(elapsed_guest_seconds) not in (float, int)
                or not math.isfinite(elapsed_guest_seconds) or elapsed_guest_seconds <= 0
            ):
                raise ValueError("Guest round duration must be finite and positive")
            if decisive and not self.uses_round_memory:
                speed_bonus = _FAST_KO_REWARD * math.exp(-elapsed_guest_seconds / _FAST_KO_DECAY_SECONDS)
        sizes = tuple(len(steps) for steps in self._decisions)
        if min(sizes) < _MIN_SEAT_STEPS or max(sizes) == _MAX_SEAT_STEPS:
            return None
        first, second = (steps[0].categories[-1][:4] for steps in self._decisions)
        if not _mirrored_lineups(first, second):
            return None
        if final_battle is not None:
            result = final_battle.ad_hoc_result
            if result is None and final_battle.mode == 1 and final_battle.knockout_winner == winner:
                result = ("knockout", winner)
            if result != (outcome, None if draw else winner):
                return None
            for seat, decisions in enumerate(self._decisions):
                own, enemy = final_battle.fighters[seat], final_battle.fighters[1 - seat]
                old_own, old_enemy = self._previous[seat]
                if (own.character, enemy.character) != (old_own.character, old_enemy.character):
                    return None
                if not self.uses_round_memory:
                    decisions[-1].reward += _health_loss(old_enemy, enemy) - _health_loss(old_own, own)
        terminal_reward = 0.0 if draw else (1.0 if decisive or self.uses_round_memory else 0.2)
        for seat, decisions in enumerate(self._decisions):
            decisions[-1].reward += terminal_reward + speed_bonus if winner == seat else -terminal_reward
        steps = self._decisions[0] + self._decisions[1]
        learning_seat = 1 - self._opponent_seat if self._opponent_seat is not None else None
        return SelfPlayRollout(
            self.generation, winner, sizes,
            torch.tensor([row.categories for row in steps], dtype=torch.long),
            torch.tensor([row.features for row in steps], dtype=torch.float32),
            torch.tensor([row.action for row in steps], dtype=torch.long),
            torch.tensor([row.log_prob for row in steps], dtype=torch.float32),
            torch.tensor([row.value for row in steps], dtype=torch.float32),
            torch.tensor([row.reward for row in steps], dtype=torch.float32),
            learning_seat=learning_seat,
            opponent_generation=self._opponent_generation,
            action_version=self.action_version,
            learning_temperature=float(self.sampling_temperatures[learning_seat]) if learning_seat is not None else 1.0,
        )


DEFAULT_GAE_LAMBDA = 0.96


def _advantages(rollout: SelfPlayRollout, *, gae_lambda: float = DEFAULT_GAE_LAMBDA,
                discount: float = 0.995) -> torch.Tensor:
    selected = rollout.training_slice
    values = rollout.values[selected].tolist()
    selected_rewards = rollout.rewards[selected]
    rewards = selected_rewards.tolist()
    result = torch.zeros_like(selected_rewards)
    sizes = rollout.seat_sizes if rollout.learning_seat is None else (rollout.training_samples,)
    decay = discount * gae_lambda
    start = 0
    for size in sizes:
        next_value = advantage = 0.0
        for i in reversed(range(start, start + size)):
            advantage = rewards[i] + discount * next_value - values[i] + decay * advantage
            result[i] = advantage
            next_value = values[i]
        start += size
    return result


@torch.inference_mode()
def _policy_distribution(model, categories, features):
    logits, _ = model(categories, features)
    return torch.log_softmax(logits, dim=-1)


def _anchor_kl(anchor, candidate):
    return ((anchor - candidate) * anchor.exp()).sum(dim=-1).mean().clamp_min(0).item()


def _behavior_stats(distribution, actions, behavior_log_probs):
    selected = distribution.gather(1, actions[:, None]).squeeze(-1)
    log_ratio = (selected - behavior_log_probs).double()
    approx_kl = (torch.expm1(log_ratio) - log_ratio).mean().item()
    clipped = (log_ratio < math.log(0.8)) | (log_ratio > math.log(1.2))
    return {
        "behavior_approx_kl": approx_kl if math.isfinite(approx_kl) else None,
        "clip_fraction": clipped.float().mean().item(),
        "entropy": -(distribution.exp() * distribution).sum(dim=-1).mean().item(),
    }


class SelfPlayPolicy:
    """A separate checkpoint format for native two-seat PPO from random weights."""

    def __init__(self, checkpoint: str | Path, *, seed: int = 0, device: str = "cpu", training: bool = True,
                 ppo_kl_limit: float | None = None):
        if ppo_kl_limit is not None and (not math.isfinite(ppo_kl_limit) or ppo_kl_limit <= 0):
            raise ValueError("PPO KL limit must be finite and positive")
        self.checkpoint = Path(checkpoint)
        self.training = training
        self.device = torch.device(device)
        self._ppo_kl_limit = ppo_kl_limit
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the installed PyTorch build")
        self.generation = 0
        self._stamp = None
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self._model = _ActorCritic().to(self.device)
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=0.0003) if training else None
        self._shuffle = torch.Generator().manual_seed(seed)
        if self.checkpoint.exists():
            self.refresh()
        elif not training:
            raise FileNotFoundError(self.checkpoint)

    def _stat(self):
        stat = self.checkpoint.stat()
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    def refresh(self) -> bool:
        """Load published weights between bouts without changing a running episode."""
        stamp = self._stat()
        if self._stamp == stamp:
            return False
        if self._stamp is not None and not self.training:
            raise RuntimeError("Frozen inference may only load one checkpoint")
        item = torch.load(self.checkpoint, weights_only=True, map_location=self.device)
        if (
            not isinstance(item, dict) or item.get("kind") != "indexai-all-character-ppo"
            or item.get("version") != _VERSION or type(item.get("generation")) is not int or item["generation"] < 0
        ):
            raise ValueError("Expected an all-character self-play checkpoint")
        self._model.load_state_dict(item["model"])
        if self._optimizer is not None:
            self._optimizer.load_state_dict(item["optimizer"])
        self.generation = item["generation"]
        self._stamp = stamp
        return True

    def new_bout(self, *, seed: int, training: bool = True,
                 opponent: SelfPlayPolicy | None = None, opponent_seat: int | None = None) -> SelfPlayBout:
        if training and not self.training:
            raise ValueError("Frozen benchmark checkpoints may only run inference")
        if opponent is not None or opponent_seat is not None:
            if not training or opponent is None or type(opponent_seat) is not int or opponent_seat not in (0, 1):
                raise ValueError("A historical opponent requires a training bout and one opponent seat")
            if opponent.training or opponent.device != self.device or opponent.generation >= self.generation:
                raise ValueError("The historical opponent must be a frozen earlier checkpoint on the same device")
        model = deepcopy(self._model) if self.training else self._model
        return SelfPlayBout(model, self.device, self.generation, seed, training, opponent_seat=opponent_seat,
                            opponent_model=opponent._model if opponent is not None else None,
                            opponent_generation=opponent.generation if opponent is not None else None)

    def save(self) -> None:
        if self._optimizer is None:
            raise RuntimeError("Frozen benchmark checkpoints are read-only")
        _save_atomic(self.checkpoint, {
            "kind": "indexai-all-character-ppo", "version": _VERSION, "generation": self.generation,
            "model": self._model.state_dict(), "optimizer": self._optimizer.state_dict(),
        })
        self._stamp = self._stat()

    def update(self, rollouts) -> dict:
        if self._optimizer is None:
            raise RuntimeError("Frozen benchmark checkpoints cannot train")
        accepted = []
        stale = 0
        for rollout in rollouts:
            if not isinstance(rollout, SelfPlayRollout):
                raise ValueError("Only validated two-seat local self-play rollouts are trainable")
            if rollout.action_version != LEGACY_CONTROL_VERSION:
                raise ValueError("Only legacy pulse trajectories may train this policy")
            rollout._validate()
            if not 0 <= self.generation - rollout.generation <= _MAX_STALENESS:
                stale += 1
            else:
                accepted.append(rollout)
        result = {"updated": False, "generation": self.generation, "matches": len(accepted), "stale_matches": stale}
        if not accepted:
            return {**result, "samples": 0}

        categories, features, actions, log_probs, values = (
            torch.cat([getattr(row, field)[row.training_slice] for row in accepted]).to(self.device)
            for field in ("categories", "features", "actions", "log_probs", "values")
        )
        advantages = torch.cat([_advantages(row) for row in accepted]).to(self.device)
        targets = advantages + values
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
        count = len(actions)
        kl_limit = self._ppo_kl_limit
        if kl_limit is not None:
            # Evenly cover the combined rollout without consuming the optimizer's RNG.
            probe_count = min(count, _KL_PROBE_LIMIT)
            probe = torch.arange(probe_count, device=self.device) * count // probe_count
            probe_categories, probe_features = categories[probe], features[probe]
            probe_actions, probe_behavior = actions[probe], log_probs[probe]
            anchor = safe_distribution = _policy_distribution(self._model, probe_categories, probe_features)
            anchor_distance = 0.0
            rejected_distance = None
            stop_reason = None
        losses = []
        completed_epochs = 0
        for _ in range(3):
            if kl_limit is not None:
                safe_model = deepcopy(self._model.state_dict())
                safe_optimizer = deepcopy(self._optimizer.state_dict())
                safe_shuffle = self._shuffle.get_state()
                safe_loss_count = len(losses)
            order = torch.randperm(count, generator=self._shuffle).to(self.device)
            for indices in order.split(128):
                logits, predicted = self._model(categories[indices], features[indices])
                all_log_probs = torch.log_softmax(logits, dim=-1)
                selected = all_log_probs.gather(1, actions[indices, None]).squeeze(-1)
                ratio = torch.exp(selected - log_probs[indices])
                gain = advantages[indices]
                clipped = ratio.clamp(0.8, 1.2) * gain
                actor_loss = -torch.minimum(ratio * gain, clipped).mean()
                critic_loss = (predicted - targets[indices]).square().mean()
                entropy = -(all_log_probs.exp() * all_log_probs).sum(dim=-1).mean()
                loss = actor_loss + 0.5 * critic_loss - 0.015 * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PPO objective")
                self._optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), 0.5, error_if_nonfinite=True)
                self._optimizer.step()
                losses.append(loss.item())
            if kl_limit is not None:
                proposed = _policy_distribution(self._model, probe_categories, probe_features)
                distance = _anchor_kl(anchor, proposed)
                if not math.isfinite(distance) or distance > kl_limit:
                    self._model.load_state_dict(safe_model)
                    self._optimizer.load_state_dict(safe_optimizer)
                    self._shuffle.set_state(safe_shuffle)
                    del losses[safe_loss_count:]
                    rejected_distance = distance if math.isfinite(distance) else None
                    stop_reason = "hard_limit"
                    break
                safe_distribution, anchor_distance = proposed, distance
            completed_epochs += 1
            if kl_limit is not None and anchor_distance >= 0.8 * kl_limit:
                stop_reason = "near_limit"
                break

        if kl_limit is not None:
            lags = [self.generation - rollout.generation for rollout in accepted]
            result.update(
                ppo_kl_limit=kl_limit, anchor_kl=anchor_distance, rejected_anchor_kl=rejected_distance,
                kl_probe_samples=probe_count, ppo_epochs=completed_epochs, ppo_stop_reason=stop_reason,
                rollout_lag_mean=sum(lags) / len(lags), rollout_lag_max=max(lags),
                behavior_approx_kl_before=_behavior_stats(anchor, probe_actions, probe_behavior)["behavior_approx_kl"],
                **_behavior_stats(safe_distribution, probe_actions, probe_behavior),
            )
        if not losses:
            return {**result, "samples": 0, "rejected_update_samples": count}

        self.generation += 1
        self.save()
        return {
            **result, "updated": True, "generation": self.generation, "samples": count,
            "loss": sum(losses) / len(losses),
        }
