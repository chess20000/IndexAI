"""Combat decisions for the bot's PSP controller."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time


# These are roster identifiers, independent of cursor order or unlock state.
# https://w.atwiki.jp/toaruindexpsp/pages/45.html
ATTACKER_IDS = (
    "touma",
    "mikoto",
    "stiyl",
    "kanzaki",
    "accelerator",
    "misaka_sister",
    "kuroko",
    "tsuchimikado",
    "sasha",
    "oriana",
    "itsuwa",
    "kazakiri",
    "acqua",
    "mugino",
)
SUPPORT_ONLY_IDS = ("index", "last_order")
SUPPORT_IDS = ATTACKER_IDS + SUPPORT_ONLY_IDS

# Each pair is an opponent and their support in the game's fixed Time Attack.
# https://w.atwiki.jp/toaruindexpsp/pages/37.html
TIME_ATTACK_LINEUP = (
    ("stiyl", "tsuchimikado"),
    ("kuroko", "misaka_sister"),
    ("oriana", "stiyl"),
    ("kanzaki", "mikoto"),
    ("misaka_sister", "last_order"),
    ("itsuwa", "oriana"),
    ("kazakiri", "index"),
    ("tsuchimikado", "itsuwa"),
    ("sasha", "kanzaki"),
    ("mugino", "kuroko"),
    ("acqua", "sasha"),
    ("mikoto", "mugino"),
    ("accelerator", "kazakiri"),
    ("touma", "accelerator"),
)

_ALIASES = {
    "kamijou": "touma",
    "kamijou_touma": "touma",
    "misaka_mikoto": "mikoto",
    "misaka": "mikoto",
    "railgun": "mikoto",
    "steyl": "stiyl",
    "stiyl_magnus": "stiyl",
    "kanzaki_kaori": "kanzaki",
    "misaka_imouto": "misaka_sister",
    "sister": "misaka_sister",
    "misaka_10032": "misaka_sister",
    "shirai_kuroko": "kuroko",
    "tsuchimikado_motoharu": "tsuchimikado",
    "sasha_kreutzev": "sasha",
    "oriana_thomson": "oriana",
    "kazakiri_hyouka": "kazakiri",
    "acqua_of_the_back": "acqua",
    "mugino_shizuri": "mugino",
    "lastorder": "last_order",
    "上条当麻": "touma",
    "上条": "touma",
    "御坂美琴": "mikoto",
    "美琴": "mikoto",
    "炮姐": "mikoto",
    "史提尔": "stiyl",
    "神裂火织": "kanzaki",
    "神裂": "kanzaki",
    "一方通行": "accelerator",
    "御坂妹": "misaka_sister",
    "白井黑子": "kuroko",
    "黑子": "kuroko",
    "土御门元春": "tsuchimikado",
    "土御门": "tsuchimikado",
    "土御門元春": "tsuchimikado",
    "萨莎": "sasha",
    "莎夏": "sasha",
    "欧莉安娜": "oriana",
    "五和": "itsuwa",
    "风斩冰华": "kazakiri",
    "后方之水": "acqua",
    "麦野沈利": "mugino",
    "茵蒂克丝": "index",
    "最后之作": "last_order",
}


def normalize_character(character: str) -> str:
    """Resolve a display name or alias to a stable roster identifier."""
    key = character.strip().casefold().replace("-", " ").replace("_", " ")
    key = "_".join(key.split())
    if key in SUPPORT_IDS:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"Unknown character: {character!r}")


@dataclass(frozen=True, slots=True)
class Observation:
    """One decision snapshot. Distances and known health values are fractions."""

    phase: str = "unknown"
    distance: float | None = None
    confidence: float = 1.0
    self_hp: float | None = None
    opponent_hp: float | None = None
    incoming_threat: str = "none"
    self_action: str = "unknown"
    opponent_action: str = "unknown"
    opponent_recovering: bool = False
    opponent_guarding: bool = False
    hit_confirmed: bool = False
    support_ready: bool = False
    powered_up: bool = False
    opponent_approaching: bool = False
    lateral_direction: int = 0
    self_hit_confirmed: bool = False
    support_on_cooldown: bool = False
    support_locked: bool = False


@dataclass(frozen=True, slots=True)
class InputAction:
    """A complete PSP input state, held for duration seconds."""

    name: str
    buttons: tuple[str, ...] = ()
    analog_x: float = 0.0
    analog_y: float = 0.0
    duration: float = 0.0


@dataclass(frozen=True, slots=True)
class _Attack:
    name: str
    buttons: tuple[str, ...]
    hold: float
    recovery: float


@dataclass(frozen=True, slots=True)
class _Profile:
    near_limit: float
    far_limit: float
    close_attack: _Attack
    range_attack: _Attack | None = None
    fallback_attack: _Attack | None = None


# Button mappings come from the basic controls and character move tables.
# https://notebooklover.pixnet.net/blog/posts/44780455
# https://w.atwiki.jp/toaruindexpsp/pages/17.html
# https://w.atwiki.jp/toaruindexpsp/pages/19.html
# https://w.atwiki.jp/toaruindexpsp/pages/21.html
# https://w.atwiki.jp/toaruindexpsp/pages/23.html
# https://w.atwiki.jp/toaruindexpsp/pages/25.html
# Hold times and range thresholds are initial bot tuning values.
_LIGHT = _Attack("light", ("square",), 0.075, 0.13)
_HEAVY = _Attack("heavy", ("triangle",), 0.075, 0.28)
_JAB = _Attack("jab", ("square",), 0.065, 0.12)
_SWEEP = _Attack("sweep", ("down", "square"), 0.075, 0.26)
_FRONT_KICK = _Attack("front_kick", ("up", "square"), 0.075, 0.23)
_STRAIGHT = _Attack("right_straight", ("up", "triangle"), 0.075, 0.28)
_UPPERCUT = _Attack("uppercut", ("down", "triangle"), 0.075, 0.31)
_KNEE = _Attack("knee", ("square",), 0.065, 0.12)
_THRUST = _Attack("thrust", ("up", "square"), 0.075, 0.20)
_SEVEN_FLASHES = _Attack("seven_flashes", ("triangle",), 0.075, 0.23)
_IRON_SAND_SWORD = _Attack("iron_sand_sword", ("up", "square"), 0.075, 0.24)
_LIGHTNING = _Attack("lightning_bolt", ("triangle",), 0.075, 0.27)
_SUMMON_LIGHTNING = _Attack("summon_lightning", ("down", "triangle"), 0.075, 0.38)
_RIFLE = _Attack("rifle", ("square",), 0.29, 0.17)
_SHOCKWAVE = _Attack("shockwave", ("down", "square"), 0.11, 0.22)
_PISTOL = _Attack("pistol", ("triangle",), 0.46, 0.19)
_SUPPORT = _Attack("support", ("ltrigger",), 0.075, 0.29)
_MELEE = _Profile(0.0, 0.26, _LIGHT)
_MIDRANGE_MELEE = _Profile(0.0, 0.39, _LIGHT)
_SHOOTER = _Profile(0.32, 0.67, _HEAVY, _HEAVY)
_BALANCED = _Profile(0.0, 0.61, _LIGHT, _HEAVY)
_PROFILES = {
    "touma": _Profile(0.0, 0.48, _JAB),
    "mikoto": _Profile(0.0, 0.68, _LIGHT, _LIGHTNING, _LIGHTNING),
    "stiyl": _Profile(0.27, 0.62, _LIGHT, _HEAVY),
    "kanzaki": _Profile(0.0, 0.58, _KNEE, _SEVEN_FLASHES),
    "accelerator": _BALANCED,
    "misaka_sister": _Profile(0.29, 0.64, _SHOCKWAVE, _RIFLE, _RIFLE),
    "kuroko": _MELEE,
    "tsuchimikado": _Profile(0.0, 0.62, _LIGHT, _PISTOL),
    "sasha": _SHOOTER,
    "oriana": _SHOOTER,
    "itsuwa": _MIDRANGE_MELEE,
    "kazakiri": _BALANCED,
    "acqua": _BALANCED,
    "mugino": _SHOOTER,
}

_NEUTRAL = InputAction("neutral")
_RECOVERY_ACTIONS = frozenset({"recovery", "recovering", "hitstun", "stunned"})
_LOCKED_ACTIONS = _RECOVERY_ACTIONS | {"attack", "attacking"}
_KNOCKDOWN_ACTIONS = frozenset({"down", "knockdown", "knocked_down"})
_THREATS = frozenset({"melee", "projectile", "unblockable", "unknown", "attack"})
_MOVEMENT_ACTIONS = frozenset({"approach", "retreat", "reposition"})
ATTACK_BUTTONS = frozenset({"square", "triangle", "circle", "ltrigger", "rtrigger"})


class CombatPolicy:
    """Produce a timed input stream from observations of a PSP battle."""

    def __init__(
        self, character: str = "mikoto", *, seed: int | None = None, attack_recovery_scale: float = 1.0,
    ):
        self.character = normalize_character(character)
        if self.character not in _PROFILES:
            raise ValueError(f"{self.character!r} is a support-only character")
        self._profile = _PROFILES[self.character]
        self._attack_recovery_scale = attack_recovery_scale
        self._random = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self._active = _NEUTRAL
        self._expires_at = 0.0
        self._recover_at = 0.0
        self._last_support_at = -math.inf
        self._fallback_count = 0

    def choose(self, observation: Observation, now: float | None = None) -> InputAction:
        """Return the current input, keeping object identity until it changes.

        The caller should send a whole input state when it sees a new object,
        expire it locally after its duration, and call reset between matches.
        """
        now = time.monotonic() if now is None else now
        if observation.phase != "battle":
            self.reset()
            return self._active

        interrupt_movement = (
            self._active.name in _MOVEMENT_ACTIONS
            and observation.confidence >= 0.45
            and observation.incoming_threat in _THREATS
        )
        if not interrupt_movement:
            if now < self._expires_at:
                return self._active
            if now < self._recover_at:
                self._active = _NEUTRAL
                return self._active

        action, recovery = self._select(observation, now)
        self._active = action
        self._expires_at = now + action.duration
        if not ATTACK_BUTTONS.isdisjoint(action.buttons):
            recovery *= self._attack_recovery_scale
        self._recover_at = self._expires_at + recovery
        return action

    def _select(self, observation: Observation, now: float) -> tuple[InputAction, float]:
        if observation.self_action in _KNOCKDOWN_ACTIONS:
            return InputAction("ukemi", ("cross",), duration=0.075), 0.12
        if observation.self_action in _LOCKED_ACTIONS:
            return InputAction("wait", duration=0.05), 0.0
        if observation.confidence >= 0.45 and observation.incoming_threat in _THREATS:
            return self._defend(observation)

        distance = observation.distance
        if observation.confidence < 0.45 or distance is None or not math.isfinite(distance):
            self._fallback_count += 1
            if self._fallback_count % 3 == 1:
                return InputAction("approach", ("up",), duration=0.16), 0.06
            attack = self._profile.fallback_attack or self._profile.close_attack
            action, recovery = self._attack(attack)
            return action, max(recovery, 0.35)
        self._fallback_count = 0

        punish = (
            observation.opponent_recovering
            or observation.hit_confirmed
            or observation.opponent_action in _RECOVERY_ACTIONS
        )
        if observation.support_ready and now - self._last_support_at >= 2.0:
            if (observation.hit_confirmed or observation.opponent_approaching) and distance < 0.42:
                self._last_support_at = now
                return self._attack(_SUPPORT)

        profile = self._profile
        if distance > profile.far_limit:
            return InputAction("approach", ("up",), duration=0.17), 0.05

        opponent_guarding = observation.opponent_guarding or observation.opponent_action == "guard"
        if self.character == "touma":
            if distance <= 0.24:
                if opponent_guarding:
                    return self._attack(_SWEEP)
                if observation.hit_confirmed:
                    return self._attack(_UPPERCUT)
                return self._attack(_JAB)
            if punish or distance >= 0.34:
                return self._attack(_STRAIGHT)
            return self._attack(_FRONT_KICK)

        if opponent_guarding and not punish:
            side = self._lateral_button(observation)
            return InputAction("reposition", (side,), duration=0.16), 0.05

        if distance < profile.near_limit and not punish:
            if observation.opponent_approaching and self.character == "misaka_sister":
                return self._attack(_SHOCKWAVE)
            return InputAction("retreat", ("down",), duration=0.18), 0.05

        if self.character == "kanzaki" and 0.20 < distance < 0.32:
            return self._attack(_THRUST)

        if self.character == "mikoto":
            if distance <= 0.34 and (punish or observation.opponent_approaching) and distance > 0.16:
                return self._attack(_SUMMON_LIGHTNING)
            if observation.powered_up and 0.24 < distance <= 0.46:
                return self._attack(_IRON_SAND_SWORD)

        if profile.range_attack is not None and (distance >= 0.28 or self.character == "misaka_sister"):
            return self._attack(profile.range_attack)
        return self._attack(profile.close_attack)

    def _defend(self, observation: Observation) -> tuple[InputAction, float]:
        if observation.incoming_threat == "unblockable":
            side = self._lateral_button(observation)
            return InputAction("evade", (side, "cross"), duration=0.085), 0.15
        duration = 0.22 if observation.incoming_threat == "projectile" else 0.12
        return InputAction("guard", ("cross",), duration=duration), 0.06

    def _lateral_button(self, observation: Observation) -> str:
        if observation.lateral_direction:
            return "right" if observation.lateral_direction > 0 else "left"
        return self._random.choice(("left", "right"))

    @staticmethod
    def _attack(attack: _Attack) -> tuple[InputAction, float]:
        return InputAction(attack.name, attack.buttons, duration=attack.hold), attack.recovery
