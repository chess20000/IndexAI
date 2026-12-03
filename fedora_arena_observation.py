"""Build structured policy inputs from observed fighter and arena-object state."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING

import torch

from fedora_arena_policy import (
    ARENA_ATTACHMENT_KIND_OFFSET, ARENA_CATEGORY_FIELDS, ARENA_FEATURE_FIELDS, ARENA_HISTORY,
    ArenaKind, ArenaOwner, ArenaPhase, ArenaVisibility,
)
from fedora_guard_telemetry import confirmed_guard_contact
from game_state import BattleState, Fighter

if TYPE_CHECKING:
    from fedora_arena_attachment import AttachmentScreenReceipt
    from fedora_arena_entities import VisibleSecondaryActor, VisibleWorldObject
    from fedora_arena_hud_extra import PublicFighterGauge
    from fedora_arena_reader import NativeSecondaryActor


_UNKNOWN_VECTOR = (float("nan"),) * 3
_Point = tuple[float, float, float]
_RELEASE_HISTORY_SECONDS = 0.5
_WORLD_MEMORY_SECONDS = 1.0
_CATEGORY_PADDING = (0,) * len(ARENA_CATEGORY_FIELDS)
_FEATURE_PADDING = (float("nan"),) * len(ARENA_FEATURE_FIELDS)
_CONTROL_KINDS = {
    "up": ArenaKind.CONTROL_UP, "down": ArenaKind.CONTROL_DOWN,
    "left": ArenaKind.CONTROL_LEFT, "right": ArenaKind.CONTROL_RIGHT,
    "square": ArenaKind.CONTROL_SQUARE, "triangle": ArenaKind.CONTROL_TRIANGLE,
    "cross": ArenaKind.CONTROL_CROSS, "circle": ArenaKind.CONTROL_CIRCLE,
    "ltrigger": ArenaKind.CONTROL_L, "rtrigger": ArenaKind.CONTROL_R,
}
_GAUGE_KINDS = (ArenaKind.OD_SEGMENTS, ArenaKind.HEAT_UP_LEVEL, ArenaKind.ENERGY_BAR_EXTENT, ArenaKind.ASSIST_READY)
_SECONDARY_KINDS = {1: ArenaKind.ASSIST, 2: ArenaKind.CLONE}
_SECONDARY_SCREEN_KINDS = {1: ArenaKind.ASSIST_SCREEN_POSITION, 2: ArenaKind.CLONE_SCREEN_POSITION}
_WORLD_KINDS = {
    kind - ARENA_ATTACHMENT_KIND_OFFSET: kind for kind in ArenaKind
    if ArenaKind.MIKOTO_HOLD <= kind <= ArenaKind.LAST_ORDER_SURROUND
}
_WORLD_KINDS.update({9: ArenaKind.STIYL_RUNE, 22: ArenaKind.SISTER_RIFLE_BULLET})
_WORLD_ASSET_KINDS = {
    (30, 0x73): ArenaKind.KUROKO_CROSS_DART,
    (33, 0x81): ArenaKind.TSUCHIMIKADO_ORIGAMI_NORTH, (33, 0x82): ArenaKind.TSUCHIMIKADO_ORIGAMI_WEST,
    (33, 0x83): ArenaKind.TSUCHIMIKADO_ORIGAMI_SOUTH, (33, 0x84): ArenaKind.TSUCHIMIKADO_ORIGAMI_EAST,
}
_ORIGAMI_KINDS = (ArenaKind.ORIGAMI_NORTH, ArenaKind.ORIGAMI_WEST,
                  ArenaKind.ORIGAMI_SOUTH, ArenaKind.ORIGAMI_EAST)
_ITSUWA_ELEMENT_KINDS = {
    1: ArenaKind.ITSUWA_FIRE_MARK, 2: ArenaKind.ITSUWA_WATER_MARK,
    3: ArenaKind.ITSUWA_WIND_MARK, 4: ArenaKind.ITSUWA_EARTH_MARK,
}


@dataclass(frozen=True, slots=True)
class ObservedEntity:
    """A confirmed public cue with unknown fields unset."""

    kind: int
    owner: ArenaOwner
    phase: int = ArenaPhase.UNKNOWN
    visibility: ArenaVisibility = ArenaVisibility.UNKNOWN
    position: _Point | None = None
    velocity: _Point | None = None
    radius: float | None = None
    quantity: float | None = None
    screen_position: tuple[float, float] | None = None


def _screen_point(pixel: tuple[float, float]) -> tuple[float, float] | None:
    x, y = pixel
    if 0 <= x <= 479 and 0 <= y <= 271:
        return 2 * x / 479 - 1, 2 * y / 271 - 1
    return None


def visible_attachment_entity(receipt: AttachmentScreenReceipt) -> ObservedEntity | None:
    """Represent a positively visible attachment without imputing world depth or phase."""
    position = _screen_point(receipt.pixel_center)
    if position is None:
        return None
    return ObservedEntity(receipt.kind, receipt.owner, ArenaPhase.SCREEN_OBSERVED, ArenaVisibility.VISIBLE,
                          screen_position=position)


@dataclass(frozen=True, slots=True)
class _ButtonTransition:
    down: bool
    guest_us: int | None
    held_seconds: float | None = None


def _elapsed_seconds(start_us: int | None, end_us: int | None) -> float | None:
    if start_us is None or end_us is None or end_us < start_us:
        return None
    return (end_us - start_us) / 1e6


class ControlHistory:
    """Remember successful local input edges for one round."""

    def __init__(self) -> None:
        self._down: frozenset[str] = frozenset()
        self._edges: dict[str, _ButtonTransition] = {}

    def record(self, buttons, guest_us: int | None) -> None:
        down = frozenset(buttons).intersection(_CONTROL_KINDS)
        for button in down - self._down:
            self._edges[button] = _ButtonTransition(True, guest_us)
        for button in self._down - down:
            held = _elapsed_seconds(self._edges[button].guest_us, guest_us)
            self._edges[button] = _ButtonTransition(False, guest_us, held)
        self._down = down

    def entities(self, guest_us: int | None) -> tuple[ObservedEntity, ...]:
        entities = []
        for button, kind in _CONTROL_KINDS.items():
            edge = self._edges.get(button)
            if edge is None:
                continue
            age = _elapsed_seconds(edge.guest_us, guest_us)
            if not edge.down and (age is None or age > _RELEASE_HISTORY_SECONDS):
                continue
            entities.append(ObservedEntity(kind, ArenaOwner.SELF,
                                           ArenaPhase.ACTIVE if edge.down else ArenaPhase.RECOVERY,
                                           quantity=age if edge.down else edge.held_seconds))
        return tuple(entities)


def hud_entities(battle: BattleState, viewpoint: int, rune_counts: tuple[int | None, int | None],
                 sister_levels: tuple[int | None, int | None], *, round_seconds: int | None = None,
                 gauges: tuple[PublicFighterGauge | None, PublicFighterGauge | None] = (None, None),
                 itsuwa_marks: tuple[int | None, int | None] = (None, None),
                 origami_masks: tuple[int | None, int | None] = (None, None),
                 itsuwa_elements: tuple[int | None, int | None] = (None, None),
                 ) -> tuple[ObservedEntity, ...]:
    """Represent each fighter's character-specific public HUD value."""
    counters = {3: (ArenaKind.RUNE_COUNTER, rune_counts), 6: (ArenaKind.SISTER_NETWORK_LEVEL, sister_levels)}
    entities = []
    for slot, fighter in enumerate(battle.fighters):
        counter = counters.get(fighter.character)
        if counter is None:
            continue
        kind, values = counter
        owner = ArenaOwner.SELF if slot == viewpoint else ArenaOwner.OPPONENT
        entities.append(ObservedEntity(kind, owner, quantity=values[slot]))
    if round_seconds is not None:
        entities.append(ObservedEntity(ArenaKind.ROUND_TIME, ArenaOwner.NEUTRAL, quantity=round_seconds))
    for slot, (gauge, mark, origami, element) in enumerate(zip(
        gauges, itsuwa_marks, origami_masks, itsuwa_elements, strict=True,
    )):
        owner = ArenaOwner.SELF if slot == viewpoint else ArenaOwner.OPPONENT
        if gauge is not None:
            for kind, value in zip(_GAUGE_KINDS, gauge, strict=True):
                entities.append(ObservedEntity(kind, owner, quantity=value))
        if mark is not None:
            entities.append(ObservedEntity(ArenaKind.ITSUWA_MARK_ACTIVE, owner, quantity=mark))
            kind = _ITSUWA_ELEMENT_KINDS.get(element)
            if mark == 1 and kind is not None:
                entities.append(ObservedEntity(kind, owner, visibility=ArenaVisibility.VISIBLE))
        if origami is not None:
            for bit, kind in enumerate(_ORIGAMI_KINDS):
                entities.append(ObservedEntity(kind, owner, quantity=(origami >> bit) & 1))
    return tuple(entities)


def _difference(point: _Point | None, origin: _Point | None) -> _Point:
    if point is None or origin is None:
        return _UNKNOWN_VECTOR
    return tuple(a - b if isfinite(a) and isfinite(b) else float("nan")
                 for a, b in zip(point, origin, strict=True))


def public_hud_entities(battle, viewpoint, public) -> tuple[ObservedEntity, ...]:
    unknown = (None, None)
    return hud_entities(battle, viewpoint, public.stiyl_rune_count if public is not None else unknown,
                        public.sister_network_level if public is not None else unknown,
                        round_seconds=public.round_seconds if public is not None else None,
                        gauges=public.gauges if public is not None else unknown,
                        itsuwa_marks=public.itsuwa_marks if public is not None else unknown,
                        origami_masks=public.origami_masks if public is not None else unknown,
                        itsuwa_elements=public.itsuwa_elements if public is not None else unknown)


class ArenaInputHistory:
    """One combat viewpoint. Start a new history at each native round."""

    def __init__(self, slot: int):
        if slot not in (0, 1):
            raise ValueError("Arena viewpoint must match a fighter slot")
        self.slot = slot
        self._previous: tuple[Fighter, Fighter] | None = None
        self._previous_us: int | None = None
        self._previous_actors: dict[tuple[int, int, int], _Point] = {}
        self._previous_objects: dict[tuple[int, int, int, int, int], VisibleWorldObject] = {}
        self._last_seen: dict[tuple[int, ...], tuple[int, ObservedEntity]] = {}
        self._frames = deque(maxlen=ARENA_HISTORY)

    def observe(self, battle: BattleState, guest_us: int | None,
                visible_entities: tuple[ObservedEntity, ...] = (), *,
                secondary_actors: tuple[VisibleSecondaryActor | NativeSecondaryActor, ...] = (),
                world_objects: tuple[VisibleWorldObject, ...] = (), native_objects: bool = False) -> None:
        points = tuple(fighter.position for fighter in battle.fighters)
        origin = points[self.slot]
        seconds = None
        if guest_us is not None and self._previous_us is not None:
            elapsed = guest_us - self._previous_us
            if 0 < elapsed <= 500_000:
                seconds = elapsed / 1e6
        fighters = []
        changes = []
        for index, (fighter, point) in enumerate(zip(battle.fighters, points, strict=True)):
            owner = ArenaOwner.SELF if index == self.slot else ArenaOwner.OPPONENT
            velocity = None
            if seconds is not None and self._previous is not None:
                previous = self._previous[index]
                velocity = tuple(delta / seconds for delta in _difference(point, previous.position))
                if fighter.hp != previous.hp:
                    changes.append(ObservedEntity(ArenaKind.FIGHTER_HP_CHANGE, owner,
                                                  quantity=(fighter.hp - previous.hp) / fighter.max_hp))
                if confirmed_guard_contact(previous, fighter):
                    changes.append(ObservedEntity(ArenaKind.GUARD_CONTACT, owner))
            fighters.append(ObservedEntity(
                ArenaKind.FIGHTER, owner, position=point, velocity=velocity,
            ))
        active_actors = {}
        observed_world = {}
        screen_entities = []
        for actor in secondary_actors:
            kind = _SECONDARY_KINDS.get(actor.role)
            if kind is None:
                continue
            key = (actor.fighter_slot, actor.character, actor.role)
            previous = self._previous_actors.get(key)
            velocity = None
            if actor.position is not None:
                active_actors[key] = actor.position
                if previous is not None and seconds is not None:
                    velocity = tuple(delta / seconds for delta in _difference(actor.position, previous))
            owner = ArenaOwner.SELF if actor.fighter_slot == self.slot else ArenaOwner.OPPONENT
            action = getattr(actor, "action", None)
            screen = getattr(actor, "screen_position", None)
            observed_world[key] = ObservedEntity(
                kind, owner, ArenaPhase.ACTIVE if action is None else action + 1,
                ArenaVisibility.VISIBLE if action is None else ArenaVisibility.UNKNOWN,
                position=actor.position, velocity=velocity,
                quantity=None if action is None else actor.action_ticks / 60,
            )
            if screen is not None:
                screen_position = _screen_point(screen)
                if screen_position is not None:
                    screen_entities.append(ObservedEntity(
                        _SECONDARY_SCREEN_KINDS[actor.role], owner, ArenaPhase.ACTIVE, ArenaVisibility.VISIBLE,
                        screen_position=screen_position,
                    ))
        active_objects = {}
        for obj in world_objects:
            slot, native_kind, *_ = obj.identity
            kind = _WORLD_KINDS.get(native_kind)
            if kind is None:
                continue
            if obj.position is not None:
                kind = _WORLD_ASSET_KINDS.get((native_kind, obj.family), kind)
            owner = ArenaOwner.SELF if slot == self.slot else ArenaOwner.OPPONENT
            velocity = None
            if obj.position is not None:
                active_objects[obj.identity] = obj
                previous = self._previous_objects.get(obj.identity)
                if previous is not None:
                    elapsed = _elapsed_seconds(previous.guest_us, obj.guest_us)
                    if elapsed is not None and 0 < elapsed <= 0.5:
                        velocity = tuple(delta / elapsed for delta in _difference(obj.position, previous.position))
            visibility = ArenaVisibility.UNKNOWN if native_objects else ArenaVisibility.VISIBLE
            observed_world[obj.identity] = ObservedEntity(kind, owner, visibility=visibility,
                                                         position=obj.position, velocity=velocity)
        recalled = []
        if guest_us is not None and not native_objects:
            still_recent = {}
            for key, (seen_us, entity) in self._last_seen.items():
                age = _elapsed_seconds(seen_us, guest_us)
                if key in observed_world or age is None or age > _WORLD_MEMORY_SECONDS:
                    continue
                still_recent[key] = (seen_us, entity)
                if age > 0:
                    recalled.append(replace(entity, phase=ArenaPhase.UNKNOWN, visibility=ArenaVisibility.UNKNOWN,
                                            velocity=None, quantity=age))
            still_recent.update((key, (guest_us, entity)) for key, entity in observed_world.items()
                                if entity.position is not None)
            self._last_seen = still_recent
        self._frames.append((origin, (*fighters, *visible_entities, *changes, *observed_world.values(),
                                      *screen_entities, *recalled)))
        self._previous_actors = active_actors
        self._previous_objects = active_objects
        self._previous, self._previous_us = battle.fighters, guest_us

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return one padded history, with no limit on the number of observed objects."""
        if not self._frames:
            raise ValueError("Observe an arena state before encoding it")
        rows = max(len(entities) for _, entities in self._frames)
        categories = []
        numeric = []
        present = []
        for origin, entities in self._frames:
            frame_categories = []
            frame_numeric = []
            for entity in entities:
                frame_categories.append((entity.kind, entity.owner, entity.phase, entity.visibility))
                velocity = entity.velocity if entity.velocity is not None else _UNKNOWN_VECTOR
                radius = float("nan") if entity.radius is None else entity.radius
                quantity = float("nan") if entity.quantity is None else entity.quantity
                position = (_difference(entity.position, origin) if entity.screen_position is None
                            else (*entity.screen_position, float("nan")))
                frame_numeric.append((*position, *velocity, radius, quantity))
            padding = rows - len(entities)
            categories.append(frame_categories + [_CATEGORY_PADDING] * padding)
            numeric.append(frame_numeric + [_FEATURE_PADDING] * padding)
            present.append([True] * len(entities) + [False] * padding)
        return (torch.tensor(categories, dtype=torch.long), torch.tensor(numeric, dtype=torch.float32),
                torch.tensor(present, dtype=torch.bool))
