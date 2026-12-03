"""Randomize opening HP only in the private native Ad Hoc collector."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import random
import struct

from fedora_selfplay import emit
from game_state import _BATTLE_TABLE, _MAIN_OBJECT_FIELDS, _valid_pointer


_FIGHTER_STATE = 0x1C
_CURRENT_HP = 0x468
_STARTING_HP_PERCENTAGES = (35, 55, 75)


def _health_views(battles, slots):
    """Read HP in host/guest player order from both local views."""
    return tuple(
        tuple((fighter.character, fighter.hp, fighter.max_hp) for fighter in
              (battle.fighters[first], battle.fighters[1 - first]))
        for battle, first in zip(battles, (slots[0], 1 - slots[1]), strict=True)
    )


def _mirrored_health(battles, slots):
    views = _health_views(battles, slots)
    if views[0] != views[1]:
        raise RuntimeError(f"Native HP disagrees between localhost emulators: {views}")
    return views[0]


def _read_opening(seat):
    battle, ok = seat.sample()
    if not ok or battle is None or battle.mode != 1 or not battle.active:
        raise RuntimeError("Each paused guest must be in the same active native round")
    return battle


def _hp_address(client, slot, expected):
    batch = client.read_batch(((_BATTLE_TABLE, (_MAIN_OBJECT_FIELDS[slot], _FIGHTER_STATE), 4),))
    if batch is None or batch[2][0] is None:
        raise RuntimeError("Missing native fighter-state pointer in the paused guest")
    state_address, = struct.unpack("<I", batch[2][0])
    if not _valid_pointer(state_address):
        raise RuntimeError("Invalid native fighter-state pointer in the paused guest")
    address = state_address + _CURRENT_HP
    if struct.unpack("<HH", client.read_bytes(address, 4)) != expected:
        raise RuntimeError("The native HP address does not agree with the paused observation")
    return address


@dataclass(frozen=True)
class _Start:
    seat: int
    percent: int
    hp: tuple[int, int]
    max_hp: tuple[int, int]


class LowHealthCurriculum:
    def __init__(self, percent, *, seed):
        self.percent = percent
        self.random = random.Random(seed ^ 0x76324850)
        self.start = None

    def prepare_bout(self, seats, slots, _battles):
        self.start = None
        if self.random.randrange(100) >= self.percent:
            return
        reduced_seat = self.random.randrange(2)
        percent = self.random.choice(_STARTING_HP_PERCENTAGES)
        if any(seat.held for seat in seats):
            raise RuntimeError("Native low-HP opening must precede combat inputs")
        clients = tuple(seat.client for seat in seats)
        with ThreadPoolExecutor(max_workers=2) as pool:
            paused = tuple(pool.map(lambda client: client.set_stepping(True), clients))
            views = _health_views(tuple(pool.map(_read_opening, seats)), slots)
            before, other_view = views
            if before != other_view or any(hp != maximum for _, hp, maximum in before):
                tuple(pool.map(lambda client: client.set_stepping(False), clients))
                emit("native_low_health_skipped", seat=reduced_seat, percent=percent,
                     reason="opening_hp_not_mirrored" if before != other_view else "opening_hp_not_full",
                     health_views=views, pause_us=paused)
                return
            original, maximum = before[reduced_seat][1:]
            local_slots = tuple(slot if i == reduced_seat else 1 - slot for i, slot in enumerate(slots))
            addresses = tuple(_hp_address(client, slot, (original, maximum))
                              for client, slot in zip(clients, local_slots, strict=True))
            value = max(1, round(maximum * percent / 100))
            for client, address in zip(clients, addresses, strict=True):
                response = client.request("memory.write_u16", address=address, value=value)
                if response.get("value") != value:
                    raise RuntimeError("Paused native HP update did not write the requested value")
            expected = tuple((character, value if i == reduced_seat else hp, maximum)
                             for i, (character, hp, maximum) in enumerate(before))
            after = _mirrored_health(tuple(pool.map(_read_opening, seats)), slots)
            if after != expected:
                raise RuntimeError(f"Mirrored native HP opening differs from requested values: {after}, {expected}")
            tuple(pool.map(lambda client: client.set_stepping(False), clients))
        self.start = _Start(reduced_seat, percent, tuple(row[1] for row in after), tuple(row[2] for row in after))
        emit("native_low_health_start", seat=reduced_seat, percent=percent,
             before_hp=[row[1] for row in before], after_hp=self.start.hp, player_max_hp=self.start.max_hp,
             local_slots=local_slots, pause_us=paused)

    def verify_rollout(self, rollout, terminal, slots, result):
        start = self.start
        if start is None:
            return
        received = _mirrored_health(terminal, slots)
        first_host = rollout.features[0, -1, :2].tolist()
        first_guest = rollout.features[rollout.seat_sizes[0], -1, :2].tolist()
        # Once the paused writes agree, either live decision may see additional damage.
        fraction = start.hp[start.seat] / start.max_hp[start.seat]
        modified_health = (first_host[start.seat], first_guest[1 - start.seat])
        if not all(0 <= observed <= fraction + 1e-6 for observed in modified_health):
            raise RuntimeError(f"Opening policy observations did not retain reduced HP: {first_host}, {first_guest}")
        emit("native_low_health_verified", generation=rollout.generation, seat=start.seat, percent=start.percent,
             first_observation=[first_host, first_guest], final_hp=[row[1] for row in received],
             winner=result.winner, native_winners=result.native_winners, outcome=result.outcome,
             guest_seconds=result.guest_seconds)
