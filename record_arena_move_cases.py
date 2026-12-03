"""Record one named move case in a private native Ad Hoc match on Fedora."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import signal
import socket
import sys
import time

from record_private_arena_fixture import (
    NEUTRAL_ACTION,
    POLL_SECONDS,
    Fixture,
    FixtureHostGuard,
    FixtureSeat,
    sample_native_actors,
    sample_rifle_objects,
)

import fedora_roster_probe as roster
import fedora_selfplay as pair
from fedora_arena_entities import (
    SECONDARY_RENDER_PATHS,
    RegisteredAttachmentReader,
    decode_secondary_render_candidates,
)
from fedora_arena_reader import FedoraArenaReader
from ppsspp import PPSSPPError


@dataclass(frozen=True)
class Pulse:
    name: str
    seat: int
    buttons: tuple[str, ...]
    hold: int
    observe: int
    hold_stills: tuple[int, ...] = ()
    release_stills: tuple[int, ...] = ()
    needs_idle: bool = False


@dataclass(frozen=True)
class MoveCase:
    lineup: tuple[tuple[int, int], tuple[int, int]]
    pulses: tuple[Pulse, ...]
    candidate_kinds: tuple[int, ...] = ()
    assist_seat: int | None = None


STIYL_SISTER = ((3, 8), (6, 1))
CASES = {
    "ordinary-assist": MoveCase(STIYL_SISTER, (
        Pulse("sister_call_touma", 1, ("ltrigger",), 12, 58, (1, 4, 6, 9), (8, 20, 35, 51)),
    ), assist_seat=1),
    "stiyl-rune": MoveCase(STIYL_SISTER, (
        Pulse("stiyl_place_rune", 0, ("down", "square"), 8, 32, (), (7, 24)),
        Pulse("stiyl_arm_rune", 0, ("down", "triangle"), 8, 26, (), (5, 17), needs_idle=True),
        Pulse("sister_approach_rune", 1, ("up",), 55, 26, (8, 20, 35, 48), (5, 20)),
    ), candidate_kinds=(9,)),
    "sister-projectile": MoveCase(STIYL_SISTER, (
        Pulse("sister_rifle", 1, ("square",), 14, 45, (7,), (6, 14, 23)),
    ), candidate_kinds=(22,)),
    "tsuchimikado-origami": MoveCase(((8, 3), (6, 1)), tuple(
        Pulse(f"origami_{direction}", 0, ("triangle",), 4, 48, (), (4, 12, 27, 42), needs_idle=True)
        for direction in ("north_black", "west_white", "south_red", "east_blue")
    ), candidate_kinds=(33,)),
}


class MoveFixture(Fixture):
    def __init__(self, seats, slots, name, case):
        super().__init__(seats, slots)
        self.name = name
        self.case = case
        self.stills = True
        self.clone_only = self.render_dumps = self.world_canary = False
        self.attachments = RegisteredAttachmentReader(seats[0].client)

    def sample(self, phase):
        roster.guard.check()
        if time.monotonic() >= self.deadline:
            raise RuntimeError("Move fixture exceeded its wall time limit")
        observer = self.seats[0]
        battle, ok = observer.sample()
        stamp = observer.reader.sample_vblank
        if not ok or battle is None or not battle.active or stamp is None:
            raise RuntimeError("Move fixture lost the verified battle or its guest clock")
        if self.last_vblank is not None and stamp < self.last_vblank:
            raise RuntimeError("Move fixture guest clock went backwards")
        if stamp == self.last_vblank:
            return stamp
        self.last_vblank = stamp
        self.idle = all(fighter.action_id == NEUTRAL_ACTION for fighter in battle.fighters)
        self.assist_cooldowns = tuple(fighter.assist_cooldown for fighter in battle.fighters)
        arena = observer.reader.sample_arena
        hud = None
        if arena is not None and arena.vblank == stamp:
            hud = {
                "stiyl_rune_count": arena.stiyl_rune_count,
                "sister_network_level": arena.sister_network_level,
                "origami_masks": arena.origami_masks,
            }
        evidence = {}
        client = observer.client
        if self.case.candidate_kinds:
            attachment = self.attachments.sample(battle, expected_vblank=stamp)
            evidence["registered_candidates"] = None if attachment is None else [
                asdict(candidate) for candidate in attachment.candidates
                if candidate.native_kind in self.case.candidate_kinds
            ]
        if self.name == "sister-projectile":
            rifle_us, rifle_stamp, objects, _ = sample_rifle_objects(client)
            evidence["rifle_trajectory"] = {
                "guest_us": rifle_us, "vblank": rifle_stamp, "objects": objects,
            }
        if self.case.assist_seat is not None:
            # The first seat's view always orders its own fighter before the peer.
            team = self.case.assist_seat
            actor_us, actor_stamp, actors, _ = sample_native_actors(client)
            evidence["native_assist_actor"] = {
                "guest_us": actor_us, "vblank": actor_stamp,
                "actor": next((actor for actor in actors if actor["team"] == team and actor["native_role"] == 1), None),
            }
            batch = client.read_batch(SECONDARY_RENDER_PATHS)
            evidence["assist_render_candidates"] = None if batch is None or batch[1] != stamp else [
                asdict(candidate) for candidate in decode_secondary_render_candidates(battle, batch[2])
                if candidate.actor.fighter_slot == team and candidate.actor.role == 1
            ]
        pair.emit("move_case_sample", case=self.name, phase=phase, vblank=stamp,
                  guest_us=observer.reader.sample_us, hud=hud,
                  fighters=[asdict(fighter) for fighter in battle.fighters], **evidence)
        return stamp

    def wait_for_assist(self, team):
        phase = "wait_for_assist_cooldown"
        start = stamp = self.sample(phase)
        while stamp - start < 330:
            cooldown = self.assist_cooldowns[team]
            if self.idle and cooldown is not None and cooldown <= 0:
                self.wait_for_idle("wait_for_assist_idle")
                cooldown = self.assist_cooldowns[team]
                if cooldown is not None and cooldown <= 0:
                    return
            time.sleep(POLL_SECONDS)
            stamp = self.sample(phase)
        raise RuntimeError(f"Native assist cooldown did not become ready before vblank {stamp}")

    def run(self):
        observer = self.seats[0]
        observer.reader = FedoraArenaReader(observer.client)
        self.wait_for_idle("wait_for_opening_effects")
        self.interval("baseline", 12, (4,))
        if self.case.assist_seat is not None:
            self.wait_for_assist(self.case.assist_seat)
        for pulse in self.case.pulses:
            if pulse.needs_idle:
                self.wait_for_idle(f"{pulse.name}_ready")
            self.set_input(pulse.name, pulse.seat, pulse.buttons)
            self.interval(pulse.name, pulse.hold, pulse.hold_stills)
            released = f"{pulse.name}_released"
            self.set_input(released, pulse.seat, ())
            self.interval(released, pulse.observe, pulse.release_stills)


class FixtureOnlyPilot:
    roster_selection = "fixed_move_case"

    def open_audio(self, *_):
        return None

    def refresh(self):
        raise RuntimeError("Move fixture failed to intercept the match before policy execution")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list-cases", action="store_true")
    mode.add_argument("--case", choices=CASES)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--iso", type=Path)
    parser.add_argument("--save-template", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Existing path required by the pair launcher. Never loaded.")
    parser.add_argument("--directory", type=Path, help="Fresh directory for this isolated recording")
    parser.add_argument("--backend", choices=pair.BACKENDS, default="VULKAN")
    parser.add_argument("--second-slot", type=int, choices=(0, 1), default=0)
    args = parser.parse_args(argv)
    if args.list_cases:
        for name, case in CASES.items():
            print(f"{name}\t{case.lineup}")
        return 0
    for key in ("exe", "iso", "save_template", "checkpoint", "directory"):
        value = getattr(args, key)
        if value is None:
            parser.error(f"--{key.replace('_', '-')} is required with --case")
        setattr(args, key, value.resolve())
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        parser.error("Move recording requires a private network namespace with only loopback")
    if args.backend == "VULKAN_CPU" and not pair.MESA_VULKAN_DRIVER.is_file():
        parser.error(f"Mesa's CPU Vulkan driver is missing at {pair.MESA_VULKAN_DRIVER}")

    root = args.directory
    root.mkdir(parents=True)
    args.directory = root / "clients"
    args.directory.mkdir()
    args.queue = root / "unused-queue"
    args.seed = 17
    args.render_skip = 0
    args.menu_timeout = 90
    args.opponent_history_pinned_percent = 0

    case = CASES[args.case]
    lineup = tuple(dict(attacker=attacker, partner=partner) for attacker, partner in case.lineup)
    roster.fast = True
    roster.planned = lineup
    roster.targets = [{}, {}]
    roster.guard = FixtureHostGuard()
    roster.native_lineup = pair.match_lineup
    pair.Seat = FixtureSeat

    def verified_match(seats, battles, second_slot):
        try:
            return roster.verify_lineup(seats, battles, second_slot)
        except roster.ProbeComplete:
            try:
                MoveFixture(seats, (0, second_slot), args.case, case).run()
            finally:
                for seat in seats:
                    try:
                        seat.action((), time.monotonic())
                    except (OSError, PPSSPPError) as error:
                        pair.emit("move_case_input_release_failed", seat=seat.number, reason=str(error))
            raise

    pair.match_lineup = verified_match
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(143))
    try:
        pair.run_pair(args, policy_pilot=FixtureOnlyPilot())
    except roster.ProbeComplete:
        pair.emit("move_case_recorded", case=args.case, lineup=lineup, directory=str(root))
        return 0
    raise RuntimeError("Move fixture ended before recording a verified match")


if __name__ == "__main__":
    raise SystemExit(main())
