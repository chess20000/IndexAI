"""Read battle telemetry from the supported Japanese PSP executable."""

from dataclasses import dataclass, replace
from math import hypot, isfinite
import struct


DISC_ID = "ULJS00329"
_BATTLE_TABLE = 0x08A464F0
_BATTLE_CONTROL = 0x08A46590
_MODE = 0x08A465AC
_SURVIVAL_STAGE = 0x08A4475A
_SURVIVAL_TASK = 0x08A4657C
_SURVIVAL_DISPATCH = 0x08A14BB0
_SURVIVAL_FIGHT = 7
_SURVIVAL_TERMINAL = (0x1B, 0x1C)
_SURVIVAL_RESULT = 0x1C
_RESULT_SCORE_WORK = 0x08A75F3C
_MAIN_OBJECT_FIELDS = (0x14, 0x1F88)
_SUPPORT_ID_OFFSETS = (0x0A80, 0x29F4)
_IDENTIFIER = b"Survival(stage=%d)\n"
_IDENTIFIER_ADDRESS = 0x08A06FC8
_BATTLE_SIGNATURE = bytes.fromhex("A4 08 02 3C F0 64 46 8C")
_BATTLE_SIGNATURE_ADDRESS = 0x0885D304
_FIGHTER_FIELDS_START = 0x418
_FIGHTER_FIELDS_SIZE = 0x924 - _FIGHTER_FIELDS_START
_BATTLE_HEADER_SIZE = _MODE - _BATTLE_TABLE + 4
_SURVIVAL_SAMPLE_PATHS = (
    (_BATTLE_TABLE, (), _BATTLE_HEADER_SIZE),
    (_SURVIVAL_STAGE, (), 2),
    (_SURVIVAL_TASK, (8,), 4),
    (_SURVIVAL_TASK, (8, 0), 8),
    (_SURVIVAL_TASK, (8, 0x37C), 2),
    *(path for slot_offset in _MAIN_OBJECT_FIELDS for path in (
        (_BATTLE_TABLE, (slot_offset,), 4),
        (_BATTLE_TABLE, (slot_offset, 0x0C), 0x14),
        (_BATTLE_TABLE, (slot_offset, 0x1C, _FIGHTER_FIELDS_START), _FIGHTER_FIELDS_SIZE),
        (_BATTLE_TABLE, (slot_offset, 0x0C, 0x10), 12),
    )),
)
_OVERDRIVE_FLAG = 0x8
_KNOCKOUT_FLAG = 0x20
_ACCELERATOR_HIT_REACTIONS = frozenset({18, 20})


def _valid_pointer(address):
    return 0x08800000 <= address < 0x0A000000 and address % 4 == 0


@dataclass(frozen=True)
class Fighter:
    character: int
    action_id: int
    hp: int
    max_hp: int
    overdrive_hp: int
    flags: int
    position: tuple[float, float, float] | None
    combo_received: int | None = None
    action_ticks: int | None = None
    assist_cooldown: int | None = None

    @property
    def hp_fraction(self):
        return self.hp / self.max_hp

    @property
    def native_knockout(self):
        """Return the defeat flag used by the native Survival fight handler."""
        return bool(self.flags & _KNOCKOUT_FLAG)

    def hit_confirmed_since(self, previous):
        """Use a native hit cue to distinguish Overdrive damage from gauge changes."""
        if self.character != previous.character:
            return False
        if self.hp < previous.hp:
            return True
        if self.hp or previous.hp or not (previous.flags & _OVERDRIVE_FLAG):
            return False
        if not 0 <= self.overdrive_hp < previous.overdrive_hp:
            return False
        if (
            self.combo_received is not None and previous.combo_received is not None
            and self.combo_received > previous.combo_received
        ):
            return True
        if self.character != 5 or self.action_id not in _ACCELERATOR_HIT_REACTIONS:
            return False
        return self.action_id != previous.action_id or (
            self.action_ticks is not None and previous.action_ticks is not None
            and self.action_ticks < previous.action_ticks
        )


@dataclass(frozen=True)
class BattleState:
    fighters: tuple[Fighter, Fighter]
    mode: int
    mode_flags: int
    stage: int
    control: tuple[int, int, int, int] | None
    offline_screen: str | None
    survival_winner: int | None = None
    survival_phase: int | None = None

    @property
    def active(self):
        if self.control is not None:
            return self.control[0] == 2
        if self.survival_phase is not None:
            return self.survival_phase == _SURVIVAL_FIGHT
        return self.offline_screen == "battle"

    @property
    def survival(self):
        return self.mode == 0 and bool(self.mode_flags & 0x40)

    @property
    def knockout_winner(self):
        if self.active or (self.control is not None and self.control[0] != 4):
            return None
        losses = [fighter.hp == 0 and fighter.overdrive_hp == 0 for fighter in self.fighters]
        if losses[0] != losses[1]:
            return 1 if losses[0] else 0
        return None

    @property
    def ad_hoc_result(self):
        """Read the local seat order from the native network round's result flags."""
        if self.mode != 1 or self.control is None or self.control[0] != 4:
            return None
        flags = self.control[2]
        winner = {0x100: 0, 0x200: 1}.get(flags & 0x300)
        if flags & 0x8:
            return "timeout", winner
        if flags & 0xF == 0x2 and winner is not None:
            # The native dispatcher labels the special defeat path FINISH.
            return "finish", winner
        if flags & 1 and winner is not None:
            return "knockout", winner
        knockout = self.knockout_winner
        if knockout is not None and winner in (None, knockout):
            return "knockout", knockout
        return None

    @property
    def distance(self):
        first, second = [fighter.position for fighter in self.fighters]
        if first is None or second is None:
            return None
        return hypot(first[0] - second[0], first[1] - second[1])


class GameStateReader:
    def __init__(self, client):
        self.client = client
        self.identified = False
        read_many = getattr(type(client), "read_many", None)
        self._read_many = client.read_many if callable(read_many) else None
        read_batch = getattr(type(client), "read_batch", None)
        self._read_batch = client.read_batch if callable(read_batch) else None
        self.sample_us: int | None = None
        self.sample_vblank: int | None = None

    def identify(self):
        status = self.client.status()
        metadata = status.get("game")
        if metadata is None:
            return False
        if metadata.get("id") != DISC_ID:
            raise ValueError(f"Unsupported PSP disc {metadata.get('id')!r}; expected {DISC_ID}")

        checks = ((_IDENTIFIER_ADDRESS, len(_IDENTIFIER)), (_BATTLE_SIGNATURE_ADDRESS, len(_BATTLE_SIGNATURE)))
        if self._read_many is None:
            identifier, signature = (self.client.read_bytes(address, size) for address, size in checks)
        else:
            identifier, signature = self._read_many(checks)
        if identifier != _IDENTIFIER or signature != _BATTLE_SIGNATURE:
            raise ValueError("Battle data signature did not match the supported game executable")
        self.identified = True
        return True

    def support_character(self, slot):
        """Read the support ID from the initialized battle resource table."""
        battle = struct.unpack("<I", self.client.read_bytes(_BATTLE_TABLE, 4))[0]
        if not _valid_pointer(battle):
            return None
        return struct.unpack("<H", self.client.read_bytes(battle + _SUPPORT_ID_OFFSETS[slot], 2))[0]

    def in_survival_mode(self):
        if not self.identified:
            return False
        mode, flags = struct.unpack("<HH", self.client.read_bytes(_MODE, 4))
        return mode == 0 and bool(flags & 0x40)

    def survival_result_score(self, battle: BattleState) -> int | None:
        """Read the official cumulative total after the Survival result settles."""
        if not battle.survival or battle.survival_phase != _SURVIVAL_RESULT:
            return None
        work = struct.unpack("<I", self.client.read_bytes(_RESULT_SCORE_WORK, 4))[0]
        if not _valid_pointer(work) or not _valid_pointer(work + 0x14B0):
            return None
        return struct.unpack("<I", self.client.read_bytes(work + 0x14B0, 4))[0]

    def _fighter(self, object_address):
        if not _valid_pointer(object_address):
            return None
        header = self.client.read_bytes(object_address + 0x0C, 0x14)
        transform = struct.unpack_from("<I", header)[0]
        fighter = struct.unpack_from("<I", header, 0x10)[0]
        if not _valid_pointer(fighter):
            return None
        fields = self.client.read_bytes(fighter + _FIGHTER_FIELDS_START, _FIGHTER_FIELDS_SIZE)
        result = self._decode_fighter(fields)
        if result is None or not _valid_pointer(transform):
            return result
        return replace(result, position=self._position(self.client.read_bytes(transform + 0x10, 12)))

    @staticmethod
    def _decode_fighter(fields):
        fields_start = _FIGHTER_FIELDS_START
        action = fields[0]
        # The current action handler clears this counter and increments it each update.
        action_ticks = struct.unpack_from("<I", fields, 0x41C - fields_start)[0]
        character = struct.unpack_from("<h", fields, 0x426 - fields_start)[0]
        hp, maximum, overdrive = struct.unpack_from("<hhh", fields, 0x468 - fields_start)
        if not (0 <= character < 18 and 1 <= maximum <= 30000 and 0 <= hp <= maximum):
            return None
        # The battle HUD and both shoulder-button paths use this shared cooldown.
        assist_cooldown = struct.unpack_from("<i", fields, 0x48C - fields_start)[0]
        # The battle HUD reads fighter + 0x57C and caps the displayed count at 99.
        hit_count = struct.unpack_from("<h", fields, 0x57C - fields_start)[0]
        combo_received = min(hit_count, 99) if hit_count >= 0 else None
        flags = struct.unpack_from("<I", fields, 0x91C - fields_start)[0]
        return Fighter(
            character, action, hp, maximum, overdrive, flags, None,
            combo_received, action_ticks, assist_cooldown,
        )

    @staticmethod
    def _position(raw):
        coords = struct.unpack("<fff", raw)
        return coords if all(isfinite(value) and abs(value) < 1e6 for value in coords) else None

    def _fighters(self, addresses):
        if self._read_many is None:
            return tuple(self._fighter(address) for address in addresses)
        if not all(_valid_pointer(address) for address in addresses):
            return None, None
        headers = self._read_many((address + 0x0C, 0x14) for address in addresses)
        pointers = tuple(struct.unpack_from("<I", header, 0x10)[0] for header in headers)
        if not all(_valid_pointer(address) for address in pointers):
            return None, None
        fields = self._read_many((address + _FIGHTER_FIELDS_START, _FIGHTER_FIELDS_SIZE) for address in pointers)
        fighters = [self._decode_fighter(raw) for raw in fields]
        if any(fighter is None for fighter in fighters):
            return tuple(fighters)

        transforms = [struct.unpack_from("<I", header)[0] for header in headers]
        valid = [index for index, address in enumerate(transforms) if _valid_pointer(address)]
        positions = self._read_many((transforms[index] + 0x10, 12) for index in valid)
        for index, raw in zip(valid, positions, strict=True):
            fighters[index] = replace(fighters[index], position=self._position(raw))
        return tuple(fighters)

    def _survival_batch(self, fields, offline_screen):
        raw, stage_raw, work_pointer, phase_raw, outcome_raw, *slots = fields
        if raw is None or stage_raw is None:
            return None
        battle = struct.unpack_from("<I", raw)[0]
        mode, flags = struct.unpack_from("<HH", raw, _MODE - _BATTLE_TABLE)
        if mode != 0 or not flags & 0x40 or not _valid_pointer(battle):
            return None
        fighters = []
        for index in range(0, len(slots), 4):
            pointer, header, fighter_fields, position = slots[index:index + 4]
            if pointer is None or header is None or fighter_fields is None:
                return None
            transform = struct.unpack_from("<I", header)[0]
            fighter_pointer = struct.unpack_from("<I", header, 0x10)[0]
            if not (_valid_pointer(struct.unpack("<I", pointer)[0]) and _valid_pointer(fighter_pointer)):
                return None
            fighter = self._decode_fighter(fighter_fields)
            if fighter is None:
                return None
            if position is not None and _valid_pointer(transform):
                fighter = replace(fighter, position=self._position(position))
            fighters.append(fighter)
        stage = struct.unpack("<H", stage_raw)[0]
        task = struct.unpack_from("<I", raw, _SURVIVAL_TASK - _BATTLE_TABLE)[0]
        phase = winner = None
        if _valid_pointer(task) and work_pointer is not None and _valid_pointer(struct.unpack("<I", work_pointer)[0]):
            if phase_raw is not None:
                dispatch, current_phase = struct.unpack("<II", phase_raw)
                if dispatch == _SURVIVAL_DISPATCH and current_phase <= _SURVIVAL_RESULT:
                    phase = current_phase
            if outcome_raw is not None and (phase in _SURVIVAL_TERMINAL or (
                phase is None and stage == 29 and offline_screen == "results"
            )):
                outcome = struct.unpack("<h", outcome_raw)[0]
                if outcome in (0, 1):
                    winner = outcome
        return BattleState(tuple(fighters), mode, flags, stage, None, offline_screen, winner, phase)

    def sample(self, *, offline_screen=None, native_survival=False):
        self.sample_us = None
        self.sample_vblank = None
        if not self.identified and not self.identify():
            return None
        if native_survival and self._read_batch is not None:
            batch = self._read_batch(_SURVIVAL_SAMPLE_PATHS)
            if batch is not None:
                stamp, vblank, fields = batch
                header = fields[0]
                if header is None or struct.unpack_from("<H", header, _MODE - _BATTLE_TABLE)[0] != 1:
                    self.sample_us = stamp
                    self.sample_vblank = vblank
                    return self._survival_batch(fields, offline_screen)
        raw = self.client.read_bytes(_BATTLE_TABLE, _BATTLE_HEADER_SIZE)
        battle = struct.unpack_from("<I", raw)[0]
        control_address = struct.unpack_from("<I", raw, _BATTLE_CONTROL - _BATTLE_TABLE)[0]
        mode, mode_flags = struct.unpack_from("<HH", raw, _MODE - _BATTLE_TABLE)
        online = mode == 1 and _valid_pointer(control_address)
        survival = mode == 0 and bool(mode_flags & 0x40) and (offline_screen is not None or native_survival)
        if not _valid_pointer(battle) or not (online or survival):
            return None
        slots = self.client.read_bytes(battle, _MAIN_OBJECT_FIELDS[1] + 4)
        first, second = self._fighters(tuple(struct.unpack_from("<I", slots, offset)[0] for offset in _MAIN_OBJECT_FIELDS))
        if first is None or second is None:
            return None
        control = None
        if online:
            control_bytes = self.client.read_bytes(control_address + 0x102A4, 12)
            state, queued, _, _, flags, next_flags = struct.unpack("<6H", control_bytes)
            control = (state, queued, flags, next_flags)
        stage = struct.unpack("<H", self.client.read_bytes(_SURVIVAL_STAGE, 2))[0]
        phase = None
        winner = None
        final_result = stage == 29 and offline_screen == "results"
        if survival and (native_survival or final_result):
            task = struct.unpack_from("<I", raw, _SURVIVAL_TASK - _BATTLE_TABLE)[0]
            if _valid_pointer(task):
                work_offset = task + 8 - _BATTLE_TABLE
                if 0 <= work_offset <= len(raw) - 4:
                    work = struct.unpack_from("<I", raw, work_offset)[0]
                else:
                    work = struct.unpack("<I", self.client.read_bytes(task + 8, 4))[0]
                if _valid_pointer(work):
                    if native_survival:
                        dispatch, current_phase = struct.unpack("<II", self.client.read_bytes(work, 8))
                        if dispatch == _SURVIVAL_DISPATCH and current_phase <= 0x1C:
                            phase = current_phase
                    if phase in _SURVIVAL_TERMINAL or (final_result and phase is None):
                        outcome = struct.unpack("<h", self.client.read_bytes(work + 0x37C, 2))[0]
                        if outcome in (0, 1):
                            winner = outcome
        return BattleState(
            (first, second), mode, mode_flags, stage, control, offline_screen if survival else None, winner, phase
        )
