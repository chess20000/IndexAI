"""Record one normal-input Stiyl and Misaka Sister localhost fixture on Fedora.

Use the same arguments as fedora_selfplay.py. Run in a loopback-only network
namespace with fresh --directory and --queue paths. Standard output is JSONL.
The trace contains research candidates, not validated policy observations.
Set INDEXAI_ENTITY_FIXTURE_STILLS=1 for diagnostic PNGs from the private seats.
"""

from __future__ import annotations

from base64 import b64decode
from math import isfinite
import os
from pathlib import Path
import signal
import socket
import struct
import sys
import time

from probe_arena_entities import (
    _ATTACHMENTS_START, _ATTACHMENT_ENTRY, _OWNER_STRIDE, _vectors, _verify, sample_live,
)

import fedora_roster_probe as roster
import fedora_selfplay as pair
from fedora_arena_reader import FedoraArenaReader
from fedora_arena_render import capture_primitive_trace
from game_state import _BATTLE_TABLE, _MODE, _valid_pointer
from ppsspp import PPSSPPError


LINEUP = (
    {"attacker": 3, "partner": 8},
    {"attacker": 6, "partner": 1},
)
POLL_SECONDS = 0.018
WALL_LIMIT = 75
STILL_CLOCK_PATH = ((_MODE, (), 4),)
ACTOR_OFFSETS = (0x14, 0xA90, 0x150C, 0x1F88, 0x2A04, 0x3480)
CAMERA_PATH = (0x08A64700, (), 0xC0)
ACTOR_PATHS = tuple(path for offset in ACTOR_OFFSETS for path in (
    (_BATTLE_TABLE, (offset,), 4),
    (_BATTLE_TABLE, (offset, 0), 0x28),
    (_BATTLE_TABLE, (offset, 0x0C, 8), 0x48),
    (_BATTLE_TABLE, (offset, 0x10, 0), 0xA4),
    (_BATTLE_TABLE, (offset, 0x1C, 0x418), 20),
))
RIFLE_KIND = 22
RIFLE_SLOTS = 3
MAIN_SLOTS = (0, 3)
RIFLE_PATHS = tuple(path for owner in MAIN_SLOTS for slot in range(RIFLE_SLOTS) for path in (
    (_BATTLE_TABLE, (owner * _OWNER_STRIDE + _ATTACHMENTS_START + slot * _ATTACHMENT_ENTRY.size,),
     _ATTACHMENT_ENTRY.size),
    (_BATTLE_TABLE, (owner * _OWNER_STRIDE + _ATTACHMENTS_START + slot * _ATTACHMENT_ENTRY.size + 8, 8), 4),
    (_BATTLE_TABLE, (owner * _OWNER_STRIDE + _ATTACHMENTS_START + slot * _ATTACHMENT_ENTRY.size + 8, 0xC, 0x10), 12),
))
NEUTRAL_ACTION = 2
HOST_CPU_LIMIT = 80
RENDER_DUMP_FRAMES = {"sister_release_scramble_c": 13, "sister_release_assist": 20}
POSE_POOL = 0x08A54E54


class FixtureHostGuard:
    def __init__(self):
        self.previous = None
        self.pressure = 0

    def check(self):
        now = time.monotonic()
        if self.previous is not None and now - self.previous[0] < 2:
            return
        slots = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
        total, idle = sum(slots), slots[3] + slots[4]
        if self.previous is not None:
            _, previous_total, previous_idle = self.previous
            busy = 100 * (1 - (idle - previous_idle) / max(1, total - previous_total))
            self.pressure = self.pressure + 1 if busy >= HOST_CPU_LIMIT else 0
            if self.pressure >= 2:
                raise RuntimeError(f"Entity fixture stopped at sustained host CPU pressure ({busy:.1f}%)")
        self.previous = now, total, idle


class FixtureSeat(roster.ProbeSeat):
    def observe_character(self, role, choices, *, excluding=None, wait=1.4):
        deadline = time.monotonic() + wait
        recent = None
        since = deadline
        while time.monotonic() < deadline:
            roster.guard.check()
            frame = roster._screen(self.photograph())
            character = None
            if roster._classify(frame).value == role:
                character = roster.character_for_signature(roster.name_signature(frame))
            if character not in choices or character == excluding:
                recent = None
            elif character != recent:
                recent = character
                since = time.monotonic()
            elif time.monotonic() - since >= 0.22:
                return character
            time.sleep(0.08)
        return None

    def choose_from_labels(self, role):
        choices = roster.legal_choices(role, roster.targets[self.number].get("attacker"))
        target = roster.planned[self.number][role]
        current = self.observe_character(role, choices)
        visited = [current]
        for _ in range(len(choices) + 2):
            direction = roster.carousel_button(choices, current, target)
            if direction == "circle":
                pair.emit("roster_probe_selection", seat=self.number, role=role, target=target, visited=visited)
                return target
            if direction is None:
                break
            self.press_menu(direction, 6)
            updated = self.observe_character(role, choices, excluding=current)
            if updated is None:
                updated = self.observe_character(role, choices)
                if updated == current:
                    self.press_menu(direction, 8)
                    updated = self.observe_character(role, choices, excluding=current)
            pair.emit("fixture_roster_edge", seat=self.number, role=role, direction=direction,
                      before=current, after=updated)
            current = updated
            visited.append(current)
        raise RuntimeError(f"Seat {self.number} could not reach verified {role} target {target}: {visited}")


def _camera_fields(raw):
    if raw is None:
        return None
    values = struct.unpack("<48f", raw)
    if not all(isfinite(value) for value in values):
        return None
    return {"projection": values[:16], "view": values[16:32], "view_projection": values[32:]}


def sample_native_actors(client):
    """Capture both mirrored actor groups, including dormant auxiliary bodies."""
    batch = client.read_batch((*ACTOR_PATHS, CAMERA_PATH))
    if batch is None:
        raise RuntimeError("Actor trace requires the batched guest clock")
    guest_us, vblank, fields = batch
    actors = []
    for slot, offset in enumerate(ACTOR_OFFSETS):
        pointer, object_fields, transform, model, actor = fields[slot * 5:slot * 5 + 5]
        address = int.from_bytes(pointer or b"", "little")
        if not _valid_pointer(address) or object_fields is None or actor is None:
            continue
        actors.append({
            "slot": slot,
            "battle_offset": offset,
            "address": address,
            "action": actor[0],
            "action_ticks": struct.unpack_from("<I", actor, 4)[0],
            "actor_slot": struct.unpack_from("<H", actor, 0xC)[0],
            "character": struct.unpack_from("<H", actor, 0xE)[0],
            "team": struct.unpack_from("<H", actor, 0x10)[0],
            "native_role": struct.unpack_from("<H", actor, 0x12)[0],
            "object_flags": struct.unpack_from("<I", object_fields, 0x20)[0],
            "model_flags": struct.unpack_from("<H", model, 2)[0] if model is not None else None,
            "model_state": model[0x6C:0x70].hex() if model is not None else None,
            "model_alpha_override": model[0x73] if model is not None else None,
            "model_linked_actor": struct.unpack_from("<I", model, 0xA0)[0] if model is not None else None,
            "model_pose_index": struct.unpack_from("<h", model, 0x70)[0] if model is not None else None,
            "model_texture_table": struct.unpack_from("<I", model, 0x88)[0] if model is not None else None,
            "model_origin": _vectors(model[8:20]) if model is not None else None,
            "model_float_18": _vectors(model[0x18:0x24]) if model is not None else None,
            "model_float_44": struct.unpack_from("<2f", model, 0x44) if model is not None else None,
            "model_cull_bounds": _vectors(model[0x4C:0x58]) if model is not None else None,
            "transform_flags": struct.unpack_from("<I", transform)[0] if transform is not None else None,
            "position": _vectors(transform[8:20]) if transform is not None else None,
            "transform_float_48": struct.unpack_from("<2f", transform, 0x40) if transform is not None else None,
        })
    return guest_us, vblank, actors, _camera_fields(fields[-1])


def sample_rifle_objects(client):
    batch = client.read_batch((*RIFLE_PATHS, CAMERA_PATH))
    if batch is None:
        raise RuntimeError("Rifle trace requires the batched guest clock")
    guest_us, vblank, fields = batch
    objects = []
    for index in range(len(MAIN_SLOTS) * RIFLE_SLOTS):
        entry, generation_raw, position_raw = fields[index * 3:index * 3 + 3]
        if entry is None or generation_raw is None or position_raw is None:
            continue
        slot, kind, _, address, generation = _ATTACHMENT_ENTRY.unpack(entry)
        if (slot != index % RIFLE_SLOTS or kind != RIFLE_KIND or not _valid_pointer(address)
                or generation != int.from_bytes(generation_raw, "little")):
            continue
        position = _vectors(position_raw)
        if position is not None:
            objects.append({"owner_slot": MAIN_SLOTS[index // RIFLE_SLOTS], "slot": slot,
                            "generation": generation, "address": address, "position": position})
    return guest_us, vblank, objects, _camera_fields(fields[-1])


class Fixture:
    def __init__(self, seats, slots):
        self.seats = seats
        self.slots = slots
        self.last_vblank = None
        self.deadline = time.monotonic() + WALL_LIMIT
        self.stills = os.environ.get("INDEXAI_ENTITY_FIXTURE_STILLS") == "1"
        self.clone_only = os.environ.get("INDEXAI_ENTITY_FIXTURE_SCENARIO") == "clone_c"
        self.render_dumps = os.environ.get("INDEXAI_ENTITY_FIXTURE_RENDER_DUMP") == "1"
        self.world_canary = os.environ.get("INDEXAI_WORLD_CANARY") == "1"
        self.world_exact_ge = os.environ.get("INDEXAI_WORLD_CANARY_EXACT_GE") == "1"
        self.idle = False
        self.assist_cooldowns = (None, None)

    def sample(self, phase):
        roster.guard.check()
        if time.monotonic() >= self.deadline:
            raise RuntimeError("Entity fixture exceeded its wall time limit")
        observer = self.seats[0]
        battle, ok = observer.sample()
        if not ok or battle is None or not battle.active:
            raise RuntimeError("Entity fixture left the verified battle")
        self.idle = all(fighter.action_id == NEUTRAL_ACTION for fighter in battle.fighters)
        self.assist_cooldowns = tuple(fighter.assist_cooldown for fighter in battle.fighters)
        arena = observer.reader.sample_arena
        if self.clone_only:
            guest_us, stamp, actors, camera = sample_native_actors(observer.client)
            if self.last_vblank is not None and stamp < self.last_vblank:
                raise RuntimeError("Entity fixture lost a monotonic guest vblank clock")
            if stamp != self.last_vblank:
                peer_us, peer_vblank, peer_actors, peer_camera = sample_native_actors(self.seats[1].client)
                pair.emit("clone_actor_sample", phase=phase, guest_us=guest_us, vblank=stamp,
                          fighter_vblank=observer.reader.sample_vblank,
                          hp=[fighter.hp for fighter in battle.fighters], actors=actors, camera=camera,
                          assist_cooldowns=self.assist_cooldowns,
                          peer={"guest_us": peer_us, "vblank": peer_vblank,
                                "actors": peer_actors, "camera": peer_camera},
                          hud_vblank=arena.vblank if arena is not None else None,
                          hud_sister_level=arena.sister_network_level if arena is not None else None)
                if phase.startswith("sister_rifle"):
                    rifle_us, rifle_vblank, objects, rifle_camera = sample_rifle_objects(observer.client)
                    pair.emit("rifle_object_sample", phase=phase, guest_us=rifle_us, vblank=rifle_vblank,
                              fighter_vblank=observer.reader.sample_vblank,
                              hp=[fighter.hp for fighter in battle.fighters], objects=objects, camera=rifle_camera)
                self.last_vblank = stamp
            return stamp
        telemetry = sample_live(observer.client, attachment_slots=True)
        stamp = telemetry["vblank"]
        if stamp is None or (self.last_vblank is not None and stamp < self.last_vblank):
            raise RuntimeError("Entity fixture lost a monotonic guest vblank clock")
        if stamp != self.last_vblank:
            pair.emit("entity_fixture_sample", phase=phase,
                      fighter_vblank=observer.reader.sample_vblank,
                      hp=[fighter.hp for fighter in battle.fighters],
                      hud_vblank=arena.vblank if arena is not None else None,
                      hud_stiyl_rune_count=arena.stiyl_rune_count if arena is not None else None,
                      **telemetry)
            self.last_vblank = stamp
        return stamp

    def still(self, phase, relative_frame):
        from PIL import ImageGrab

        rifle_phase = self.clone_only and phase.startswith("sister_rifle")

        def capture(client):
            if rifle_phase:
                return sample_rifle_objects(client)
            return sample_native_actors(client) if self.clone_only else client.read_batch(STILL_CLOCK_PATH)

        for seat in self.seats:
            before = capture(seat.client)
            with ImageGrab.grab(xdisplay=seat.display) as image:
                after = capture(seat.client)
                if before is None or after is None:
                    raise RuntimeError("Entity fixture still requires the batched guest clock")
                path = seat.directory / (
                    f"entity-{phase}-f{relative_frame:03d}-v{before[1]:09d}-{after[1]:09d}.png"
                )
                image.save(path)
            pair.emit("entity_fixture_still", phase=phase, seat=seat.number, path=str(path),
                      requested_relative_frame=relative_frame, guest_us_before=before[0],
                      guest_us_after=after[0], vblank_before=before[1], vblank_after=after[1],
                      actors_before=before[2] if self.clone_only and not rifle_phase else None,
                      actors_after=after[2] if self.clone_only and not rifle_phase else None,
                      rifle_objects_before=before[2] if rifle_phase else None,
                      rifle_objects_after=after[2] if rifle_phase else None,
                      camera_before=before[3] if self.clone_only else None,
                      camera_after=after[3] if self.clone_only else None)

    def render_dump(self, phase):
        seat = self.seats[1]
        role = 2 if phase == "sister_release_scramble_c" else 1

        def capture():
            native = sample_native_actors(seat.client)
            pose = None
            for actor in native[2]:
                index = actor["model_pose_index"]
                if actor["team"] != self.slots[seat.number] or actor["native_role"] != role:
                    continue
                if index is not None and 0 <= index < 4096:
                    batch = seat.client.read_batch(((POSE_POOL, (index * 0x10C + 0x8C,), 64),))
                    if batch is not None and batch[2][0] is not None:
                        pose = {"vblank": batch[1], "index": index, "root": batch[2][0].hex(),
                                "primitive_trace": capture_primitive_trace(
                                    seat.client, index, vblank=batch[1], alpha_override=actor["model_alpha_override"],
                                )}
                break
            return native, pose

        before, pose_before = capture()
        try:
            response = seat.client.request("gpu.record.dump", _timeout=5)
            prefix, _, payload = response["uri"].partition(",")
            if prefix != "data:application/octet-stream;base64":
                raise ValueError("Unexpected GE dump encoding")
            dump = b64decode(payload, validate=True)
        except (PPSSPPError, KeyError, ValueError) as error:
            pair.emit("entity_fixture_render_dump_failed", phase=phase, seat=seat.number, reason=str(error))
            return
        after, pose_after = capture()
        path = seat.directory / f"entity-{phase}-v{before[1]:09d}-{after[1]:09d}.ppdmp"
        path.write_bytes(dump)
        pair.emit("entity_fixture_render_dump", phase=phase, seat=seat.number, path=str(path), size=len(dump),
                  vblank_before=before[1], vblank_after=after[1], actors_before=before[2], actors_after=after[2],
                  camera_before=before[3], camera_after=after[3], pose_before=pose_before, pose_after=pose_after)

    def interval(self, phase, frames, still_frames=()):
        start = self.sample(phase)
        stamp = start
        capture_at = still_frames if self.stills else ()
        canary_at = (13, 34, 54) if self.world_canary and phase == "sister_release_scramble_c" else ()
        for target in sorted({*capture_at, *canary_at, frames}):
            while stamp - start < target:
                time.sleep(POLL_SECONDS)
                stamp = self.sample(phase)
            if target in capture_at:
                self.still(phase, target)
                if self.clone_only and self.render_dumps and RENDER_DUMP_FRAMES.get(phase) == target:
                    self.render_dump(phase)
                stamp = self.sample(phase)
            if target in canary_at:
                self.check_displayed_clone(1 if target == 13 else 0)
                stamp = self.sample(phase)

    def check_displayed_clone(self, observer):
        from fedora_ge_region_proof import UncertifiableFrame
        from fedora_world_canary import live_visibility_receipt, sample_clone_visibility
        from survival_bench import _guest_vblank

        seat = self.seats[observer]
        clone_team = self.slots[observer] if observer == 1 else 1 - self.slots[observer]

        def report(vblank, xy, framebuffer, reason):
            pair.emit("world_canary_rejected_frame", seat=observer, submission_vblank=vblank, region=xy,
                      framebuffer=framebuffer, reason=reason)

        try:
            sample = sample_clone_visibility(seat, pair.SEAT_PORTS[observer], self.slots[observer], clone_team,
                                             sample_native_actors, _guest_vblank, roster.guard.check,
                                             live=True, exact_ge=self.world_exact_ge, on_rejection=report)
            receipt = None if sample is None else live_visibility_receipt(sample, seat.client.version()["pid"])
        except (PPSSPPError, UncertifiableFrame) as error:
            pair.emit("world_canary_sample_unavailable", seat=observer, reason=str(error))
            return
        if receipt is None:
            pair.emit("world_canary_sample_unavailable", seat=observer, reason="no compatible displayed region")
            return
        pair.emit("world_canary_visible", **receipt)
        self.record_private_disconnect(observer)
        raise roster.ProbeComplete

    def record_private_disconnect(self, observer):
        """Leave screenshots from the survivor of this isolated two-seat fixture."""
        survivor = self.seats[observer]
        peer = self.seats[1 - observer]
        try:
            peer_pid = peer.client.version()["pid"]
            if peer_pid == survivor.client.version()["pid"]:
                raise RuntimeError("Both private seats resolved to one emulator")
            os.kill(peer_pid, signal.SIGTERM)
            started = time.monotonic()
            for sample_ms in (250, 800, 1600, 3000, 5000, 7500):
                time.sleep(max(0.0, started + sample_ms / 1000 - time.monotonic()))
                roster.guard.check()
                survivor.photograph()
                path = survivor.directory / f"world-private-disconnect-{sample_ms:04d}.png"
                survivor.frame.save(path)
                pair.emit("world_private_disconnect_still", seat=observer, peer_pid=peer_pid, path=str(path))
        except (OSError, PPSSPPError, RuntimeError) as error:
            pair.emit("world_private_disconnect_unavailable", seat=observer, reason=str(error))

    def set_input(self, phase, seat_number, buttons):
        stamp = self.sample(phase)
        seat = self.seats[seat_number]
        seat.action(buttons, time.monotonic())
        pair.emit("entity_fixture_input", phase=phase, seat=seat_number,
                  issuer_actor_slot=self.slots[seat_number], observer_actor_slot=seat_number,
                  held=list(buttons),
                  observer_vblank_before=stamp,
                  issuer_guest_us_after=seat.client.request("cpu.status")["us"])

    def wait_for_idle(self, phase):
        start = stamp = self.sample(phase)
        idle_since = None
        while stamp - start < 240:
            if self.idle:
                if idle_since is None:
                    idle_since = stamp
                elif stamp - idle_since >= 8:
                    return
            else:
                idle_since = None
            time.sleep(POLL_SECONDS)
            stamp = self.sample(phase)
        raise RuntimeError(f"Both fighters never reached stable idle before {phase}")

    def run(self):
        observer = self.seats[0]
        _verify(observer.client)
        observer.reader = FedoraArenaReader(observer.client)
        self.wait_for_idle("wait_for_opening_effects")
        self.interval("neutral", 12, (4,))
        if self.clone_only:
            self.record_clone_control()
            return
        self.set_input("stiyl_place_rune", 0, ("down", "square"))
        self.interval("stiyl_place_rune", 8)
        self.set_input("stiyl_rune_settle", 0, ())
        self.interval("stiyl_rune_settle", 32, (7, 24))
        self.wait_for_idle("wait_for_rune_placement")
        self.set_input("stiyl_arm_rune", 0, ("down", "triangle"))
        self.interval("stiyl_arm_rune", 8)
        self.set_input("stiyl_trap_settle", 0, ())
        self.interval("stiyl_trap_settle", 26, (5, 17))
        self.set_input("sister_approach_rune", 1, ("up",))
        self.interval("sister_approach_rune", 55, (8, 20, 35, 48))
        self.set_input("sister_approach_end", 1, ())
        self.wait_for_idle("wait_for_trap_recovery")
        self.set_input("sister_hold_scramble_c", 1, ("down", "triangle"))
        self.interval("sister_hold_scramble_c", 34, (7, 23))
        self.set_input("sister_release_scramble_c", 1, ())
        self.interval("sister_release_scramble_c", 75, (4, 12, 24, 48))
        self.wait_for_idle("wait_for_scramble_recovery")
        self.set_input("sister_rifle", 1, ("square",))
        self.interval("sister_rifle", 14, (7,))
        self.set_input("sister_rifle_end", 1, ())
        self.interval("sister_rifle_end", 35, (6,))

    def record_clone_control(self):
        self.set_input("sister_hold_scramble_c", 1, ("down", "triangle"))
        self.interval("sister_hold_scramble_c", 18, (5, 12))
        self.set_input("sister_release_scramble_c", 1, ())
        self.interval("sister_release_scramble_c", 92, (1, 3, 5, 8, 13, 20, 34, 54, 76))
        if self.world_canary:
            self.record_private_disconnect(1)
            return
        self.wait_for_idle("wait_for_scramble_recovery")
        self.interval("after_scramble", 15, (5,))
        self.set_input("sister_rifle", 1, ("square",))
        self.interval("sister_rifle", 14, (8,))
        self.set_input("sister_rifle_end", 1, ())
        self.interval("sister_rifle_end", 45, (6, 14, 23))
        self.record_assist_control()

    def record_assist_control(self):
        phase = "wait_for_touma_ready"
        start = self.sample(phase)
        stamp = start
        while stamp - start < 330:
            cooldown = self.assist_cooldowns[1]
            if self.idle and cooldown is not None and cooldown <= 0:
                self.set_input("sister_call_touma", 1, ("ltrigger",))
                self.interval("sister_call_touma", 12, (1, 4, 6, 9))
                self.set_input("sister_release_assist", 1, ())
                self.interval("sister_release_assist", 58, (8, 20, 35, 51))
                return
            time.sleep(POLL_SECONDS)
            stamp = self.sample(phase)
        pair.emit("entity_fixture_assist_not_ready", held=[], cooldown=self.assist_cooldowns[1], vblank=stamp)


def main():
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("Entity fixture requires a loopback-only network namespace")

    roster.fast = True
    roster.planned = LINEUP
    roster.targets = [{}, {}]
    roster.guard = FixtureHostGuard()
    roster.native_lineup = pair.match_lineup
    pair.Seat = FixtureSeat if os.environ.get("INDEXAI_ENTITY_FIXTURE_SCENARIO") == "clone_c" else roster.ProbeSeat

    def verified_match(seats, battles, second_slot):
        try:
            return roster.verify_lineup(seats, battles, second_slot)
        except roster.ProbeComplete:
            Fixture(seats, (0, second_slot)).run()
            raise

    pair.match_lineup = verified_match
    try:
        pair.main()
    except roster.ProbeComplete:
        pair.emit("entity_fixture_completed", expected_lineup=LINEUP)


if __name__ == "__main__":
    sys.exit(main())
