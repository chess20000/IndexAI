"""Run and scale isolated native Ad Hoc PPO collectors on Fedora."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from pickle import UnpicklingError
import json
import os
import random
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from fedora_combat_input import CombatButtons

if TYPE_CHECKING:
    from fedora_arena_observation import ControlHistory


DISC_SAVE = "ULJS00329DATA00"
SEAT_PORTS = (49851, 49852)
MENU_PERIOD = 0.20
PLAY_PERIOD = 0.025
PULSE_TIME = 0.075
BACKENDS = ("OPENGL", "VULKAN", "VULKAN_CPU", "NULL")
MESA_VULKAN_DRIVER = Path("/usr/share/vulkan/icd.d/lvp_icd.x86_64.json")
PINNED_HISTORY_PERCENT = 50


def emit(event, **data):
    print(json.dumps({"event": event, "at": time.time(), **data}, ensure_ascii=False), flush=True)


def atomic_json(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2), encoding="utf-8")
    pending.replace(path)


def close_process(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=4)


def start_display(stack, directory):
    read_fd, write_fd = os.pipe()
    try:
        try:
            with (directory / "xvfb.log").open("wb") as log:
                proc = subprocess.Popen(
                    ["Xvfb", "-displayfd", str(write_fd), "-screen", "0", "480x272x24", "-nolisten", "tcp", "-noreset"],
                    stdout=log, stderr=log, pass_fds=(write_fd,),
                )
        finally:
            os.close(write_fd)
        stack.callback(close_process, proc)
        # Xvfb sends the number and the newline in separate writes.
        deadline = time.monotonic() + 15
        message = b""
        while len(message) < 32 and not message.endswith(b"\n"):
            if not select.select([read_fd], [], [], max(0, deadline - time.monotonic()))[0]:
                raise RuntimeError("Xvfb did not allocate an isolated display")
            chunk = os.read(read_fd, 32 - len(message))
            if not chunk:
                break
            message += chunk
        display = message.removesuffix(b"\n")
        if not message.endswith(b"\n") or not display.isdigit():
            raise RuntimeError("Invalid Xvfb display number")
        return ":" + display.decode("ascii")
    finally:
        os.close(read_fd)


def start_emulator(stack, args, seat, directory, display, *, audio_path=None):
    memstick = directory / "memstick"
    savedata = memstick / "PSP" / "SAVEDATA"
    savedata.mkdir(parents=True)
    shutil.copytree(args.save_template, savedata / DISC_SAVE)
    config = directory / "ppsspp.ini"
    headless = args.backend == "NULL"
    graphics = "VULKAN" if args.backend == "VULKAN_CPU" else args.backend
    config.write_text(
        "[General]\nPauseOnLostFocus = False\nRemoteDebuggerOnStartup = False\n"
        f"RemoteShareOnStartup = False\nReportingHost =\nForceLagSync2 = {headless}\n"
        "[Graphics]\n"
        f"GraphicsBackend = {graphics}\nInternalResolution = 1\n"
        f"VSync = False\nFrameSkip = {args.render_skip}\nAutoFrameSkip = False\n"
        "ShowTouchControls = False\n"
        "[Network]\nEnableWlan = True\n"
        f"EnableAdhocServer = {'True' if seat == 0 else 'False'}\n"
        "proAdhocServer = 127.0.0.1\nAdhocServerRelayMode = 0\n"
        "EnableUPnP = False\nPortOffset = 10000\n"
        f"[SystemParam]\nNickName = IndexSeat{seat + 1}\nGameLanguage = 0\nButtonPreference = 0\n"
        f"MacAddress = 02:49:44:58:50:{seat + 1:02x}\n"
        f"MemStickSize = 1\n[Sound]\nEnable = {'True' if audio_path is not None else 'False'}\n",
        encoding="ascii",
    )
    environment = {**os.environ, "SDL_AUDIODRIVER": "dummy", "LP_NUM_THREADS": "1"}
    if headless:
        (directory / "game.iso").symlink_to(args.iso)
        command = [str(args.exe), "game.iso", "--graphics=null", "--memstick=memstick",
                   "--appendconfig=ppsspp.ini", f"--debugger={SEAT_PORTS[seat]}"]
        environment.pop("DISPLAY", None)
        environment.pop("WAYLAND_DISPLAY", None)
        environment["PPSSPP_HEADLESS_INSTANCE_ID"] = str(seat + 1)
    else:
        command = [str(args.exe), str(args.iso), "--fullscreen", f"--graphics={graphics.lower()}",
                   f"--memstick={memstick}", f"--config={config}", f"--debugger={SEAT_PORTS[seat]}"]
        environment.update(DISPLAY=display, SDL_VIDEODRIVER="x11")
    if audio_path is not None:
        environment.update(SDL_AUDIO_DRIVER="disk", SDL_AUDIODRIVER="disk", SDL_AUDIO_DISK_OUTPUT_FILE=str(audio_path))
    if args.backend == "VULKAN_CPU":
        environment["VK_DRIVER_FILES"] = str(MESA_VULKAN_DRIVER)
        environment["VK_ICD_FILENAMES"] = str(MESA_VULKAN_DRIVER)
    with (directory / "emulator.log").open("wb") as log:
        proc = subprocess.Popen(command, cwd=directory if headless else args.exe.parent,
                                env=environment, stdout=log, stderr=log)
    stack.callback(close_process, proc)
    return proc


def connect(stack, process, port):
    from ppsspp import PPSSPPClient, PPSSPPError

    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"PPSSPP exited at boot with code {process.returncode}")
        client = None
        try:
            client = PPSSPPClient(port, timeout=1.0)
            version = client.version()
            if version["pid"] != process.pid:
                client.close()
                raise RuntimeError("Debugger belongs to another process")
            game = client.status().get("game")
            if game and game.get("id") == "ULJS00329":
                return stack.enter_context(client)
        except PPSSPPError:
            pass
        if client is not None:
            client.close()
        time.sleep(0.25)
    raise RuntimeError(f"Game did not boot on localhost debugger port {port}")


@dataclass
class Seat:
    number: int
    display: str | None
    client: object
    reader: object
    navigator: object
    directory: Path
    pending_roles: set[str] = field(default_factory=set)
    combat_buttons: CombatButtons = field(default_factory=CombatButtons)
    release_at: float = 0.0
    last_screen: str = ""
    frame: object | None = None
    entered_lobby: bool = False
    system_confirm_at: float = 0.0
    boot_start_at: float = 0.0
    network_confirm_at: float = 0.0
    read_errors: int = 0
    reselect_requested: bool = False
    control_history: ControlHistory | None = None
    roster_rng: random.Random | None = None
    drafted_team: tuple[int, int] | None = None

    def sample(self):
        from ppsspp import PPSSPPError

        try:
            battle = self.reader.sample()
        except PPSSPPError as exc:
            self.read_errors += 1
            if self.read_errors >= 5:
                raise
            emit("sample_retry", seat=self.number, reason=str(exc), count=self.read_errors)
            return None, False
        self.read_errors = 0
        return battle, True

    def guest_clock(self):
        stamp = self.reader.sample_us
        return stamp if stamp is not None else self.client.request("cpu.status")["us"]

    def action(self, buttons, now):
        previous = self.held
        held = self.combat_buttons.issue(buttons, self.client.set_buttons)
        self.release_at = max(now, time.monotonic()) + PULSE_TIME
        self._record_controls(previous, held)
        return held

    def decide_combat(self, bout, battle, slot, supports, guard, clock, now, policy_pilot):
        guest_us = self.reader.sample_us
        if clock is not None and (self.pulse_active or not clock.decide(guest_us)):
            return
        if policy_pilot is None:
            buttons = bout.act(battle, slot, supports, seat=self.number)
        else:
            buttons = policy_pilot.act(bout, battle, slot, supports, self)
        cross_rising = "cross" not in self.held
        held = self.action(buttons, now)
        guard.note_decision(battle, slot, held, guest_us, cross_rising=cross_rising)
        if clock is not None:
            clock.issued(guest_us, self.pulse_active)

    @property
    def held(self):
        return self.combat_buttons.held

    @property
    def pulse_active(self):
        return self.combat_buttons.pulse_active

    def release_pulse(self):
        previous = self.held
        held = self.combat_buttons.release_pulse(self.client.set_buttons)
        self._record_controls(previous, held)
        return held

    def _record_controls(self, previous, held):
        if held != previous and self.control_history is not None:
            self.control_history.record(held, self.reader.sample_us)

    def press_menu(self, button, frames=6):
        if self.display is None:
            self.client.press(button, min(frames, 3), wait=False)
            return
        key = {
            "left": "Left", "right": "Right", "up": "Up", "down": "Down",
            "start": "Return", "select": "BackSpace", "circle": "l", "cross": "k", "square": "j",
        }[button]
        seconds = str(frames / 60)
        subprocess.run(["xdotool", "keydown", key, "sleep", seconds, "keyup", key],
                       env={**os.environ, "DISPLAY": self.display}, check=True, timeout=4)

    def photograph(self):
        import numpy as np
        from PIL import ImageGrab
        self.frame = ImageGrab.grab(xdisplay=self.display).convert("RGB")
        return np.asarray(self.frame)[:, :, ::-1].copy()

    def select_character(self, role):
        sample = self.directory / f"{role}-grid.png"
        if not sample.is_file():
            self.frame.save(sample)
        self.press_menu("square", 6)
        self.pending_roles.remove(role)
        emit("native_roster_draw", seat=self.number, role=role)

    def menu(self):
        if self.display is None:
            return self.native_menu()
        image = self.photograph()
        command = self.navigator.step(image)
        stage = self.navigator.state
        self.entered_lobby |= stage == "lobby"
        if stage == "main_vs_human":
            from network import NetCommand

            now = time.monotonic()
            if now - self.network_confirm_at >= 0.8:
                self.network_confirm_at = now
                command = NetCommand("circle", 6, stage)
        if not self.entered_lobby and stage in {"unknown", "boot_dialogue"}:
            from network import NetCommand

            now = time.monotonic()
            confirmation = "boot_dialogue" if stage == "boot_dialogue" else None
            if confirmation is None and startup_dialog(image):
                confirmation = "system_save_dialog"
            if confirmation is not None:
                if now - self.system_confirm_at >= 2:
                    self.system_confirm_at = now
                    stage, command = confirmation, NetCommand("circle", 8, confirmation)
            elif now - self.boot_start_at >= 7:
                self.boot_start_at = now
                stage, command = "skip_intro", NetCommand("start", 8, "skip_intro")
        if stage != self.last_screen:
            self.last_screen = stage
            emit("screen", seat=self.number, state=stage)
        if command is None:
            return stage
        if stage in self.pending_roles:
            self.select_character(stage)
        else:
            if stage == "network_rematch_reselect" and not self.reselect_requested:
                self.begin_roster_selection()
                self.reselect_requested = True
                emit("native_roster_reselect", seat=self.number)
            self.press_menu(command.button, command.frames)
        return stage

    def native_menu(self):
        from ppsspp import PPSSPPError

        try:
            stage, button = self.navigator.step(self.client, self.pending_roles, self.drafted_team)
        except PPSSPPError as exc:
            if str(exc) != "Timed out waiting for memory.readBatch":
                raise
            return "unknown"
        if stage != self.last_screen:
            self.last_screen = stage
            emit("screen", seat=self.number, state=stage)
        if button is None:
            return stage
        if stage == "network_rematch_reselect" and button == "circle" and not self.reselect_requested:
            self.begin_roster_selection()
            self.reselect_requested = True
            emit("native_roster_reselect", seat=self.number)
        self.press_menu(button)
        confirm = "circle" if self.drafted_team is not None else "square"
        if stage in self.pending_roles and button == confirm:
            self.pending_roles.remove(stage)
            if self.drafted_team is None:
                emit("native_roster_draw", seat=self.number, role=stage)
            else:
                emit("native_roster_confirm", seat=self.number, role=stage,
                     character=self.drafted_team[0 if stage == "attacker" else 1])
        return stage

    def begin_roster_selection(self):
        from fedora_roster_selector import draft_team

        self.reveal_roster()
        self.pending_roles = {"attacker", "partner"}
        if self.roster_rng is not None:
            self.drafted_team = draft_team(self.roster_rng)
            emit("roster_drafted", seat=self.number, attacker=self.drafted_team[0], partner=self.drafted_team[1])

    def reveal_roster(self):
        from fedora_roster_unlock import reveal
        unlocked = reveal(self.client)
        emit("roster_verified", seat=self.number, unlocked=unlocked, attackers=14, supports=16)


def startup_dialog(image):
    from navigation import _screen

    image = _screen(image)
    background = image[24:55, 42:438]
    horizontal = image[61:70, 41:439].min(axis=2).mean(axis=1)
    return float(background.std(axis=(0, 1)).max()) < 5 and float(horizontal.max()) > 185


def match_lineup(seats, matches, second_slot):
    slots = (0, second_slot)
    identities = tuple(tuple(f.character for f in m.fighters) for m in matches)
    supports = tuple(tuple(seat.reader.support_character(i) for i in (0, 1)) for seat in seats)
    mirrored = (1, 0) if second_slot == 0 else (0, 1)
    if identities[0] != tuple(identities[1][i] for i in mirrored):
        return None
    if supports[0] != tuple(supports[1][i] for i in mirrored):
        return None
    if any(not isinstance(c, int) or not 1 <= c <= 14 for c in identities[0]):
        return None
    # Native random selection can leave a fighter without an assist (ID 0).
    if any(type(c) is not int or not 0 <= c <= 16 for lineup in supports for c in lineup):
        return None
    return slots, identities[0], supports


def add_pinned_history_arguments(parser):
    parser.add_argument("--opponent-history-pinned", type=Path, action="append", default=[], metavar="CHECKPOINT",
                        help="Use a frozen local learner checkpoint as a persistent historical opponent (repeatable)")
    parser.add_argument("--opponent-history-pinned-percent", type=int, choices=range(0, 101),
                        default=PINNED_HISTORY_PERCENT, metavar="0..100",
                        help="Share of historical draws using pinned opponents when both pools are available")


def resolve_pinned_history_arguments(parser, args):
    paths = tuple(path.resolve() for path in args.opponent_history_pinned)
    for path in paths:
        if not path.is_file():
            parser.error(f"Pinned historical opponent checkpoint does not exist: {path}")
    if paths and args.opponent_history_pinned_percent and not args.opponent_history_percent:
        parser.error("Set --opponent-history-percent above zero to enable pinned historical opponents")
    args.opponent_history_pinned = paths


def load_pinned_history(paths):
    """Read each named checkpoint once and keep the opponent weights frozen."""
    if not paths:
        return ()
    from fedora_selfplay_policy import SelfPlayPolicy

    by_generation = {}
    for path in paths:
        try:
            opponent = SelfPlayPolicy(path, device="cpu", training=False)
        except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid pinned historical opponent checkpoint {path}: {exc}") from exc
        if opponent.generation in by_generation:
            raise ValueError(f"Duplicate pinned historical opponent generation {opponent.generation}: {path}")
        by_generation[opponent.generation] = opponent
    return tuple(by_generation[generation] for generation in sorted(by_generation))


def draw_history_opponent(directory, share, current_generation, rng, *, pinned_opponents=(),
                          pinned_share=PINNED_HISTORY_PERCENT, load_opponent=None, max_age=250):
    """Draw a frozen earlier learner using only the local checkpoint history."""
    from fedora_selfplay_policy import SelfPlayPolicy

    if (directory is None and not pinned_opponents) or rng.randrange(100) >= share:
        return None
    pinned = {opponent.generation: opponent for opponent in pinned_opponents
              if pinned_share and opponent.generation < current_generation}
    if pinned and rng.randrange(100) < pinned_share:
        return rng.choice(tuple(pinned.values()))

    paths = directory.glob("generation-*.pt") if directory is not None else ()
    candidates = []
    for path in paths:
        suffix = path.stem.removeprefix("generation-")
        if suffix.isascii() and suffix.isdecimal():
            generation = int(suffix)
            if generation not in pinned and 10 <= current_generation - generation <= max_age:
                candidates.append((generation, path))
    if candidates:
        generation, path = rng.choice(sorted(candidates))
        try:
            opponent = (load_opponent(path) if load_opponent is not None
                        else SelfPlayPolicy(path, device="cpu", training=False))
            if opponent.generation != generation:
                raise ValueError("Checkpoint generation disagrees with the filename")
            return opponent
        except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError, KeyError, TypeError) as exc:
            emit("history_opponent_unavailable", checkpoint=path.name, reason=str(exc))
    return rng.choice(tuple(pinned.values())) if pinned else None


def finish_bout(bout, terminal, slots, queue, pair, duration, guest_seconds, end_trace, guards=(), clocks=(), *,
                on_rollout=None):
    host = terminal[0]
    results = [snapshot.ad_hoc_result if snapshot is not None else None for snapshot in terminal]
    reasons, native = zip(*(result or (None, None) for result in results), strict=True)
    winner = native[0]
    verified = (winner in (0, 1) and reasons[0] == reasons[1]
                and native[1] == (slots[1] if winner == 1 else 1 - slots[1]))
    if getattr(bout, "uses_round_memory", False) and results == [("timeout", None)] * 2:
        from fedora_selfplay_policy import native_timeout_draw

        verified = all(native_timeout_draw(snapshot) for snapshot in terminal)
        if verified:
            winner = -1
    rollout = bout.finish(winner if verified else None, host if verified else None,
                          elapsed_guest_seconds=guest_seconds, outcome=reasons[0] if verified else "knockout")
    archive = getattr(bout, "archive", None)
    if archive is not None:
        archive(winner=winner if verified else None, terminal=tuple(terminal) if verified else None,
                slots=tuple(slots) if verified else None, elapsed_guest_seconds=guest_seconds,
                outcome=reasons[0] if verified else None)
    if rollout is not None and on_rollout is not None:
        on_rollout(bout, rollout, tuple(terminal), tuple(slots), guest_seconds)
    elif rollout is not None:
        rollout.save(queue / f"{pair}-{uuid4().hex}.pt")
    emit("match_finished", generation=bout.generation, verified=verified, winner=winner if verified else None,
         samples=rollout.training_samples if rollout is not None else 0, seconds=round(duration, 3),
         native_winners=native, result_reasons=reasons, guest_seconds=guest_seconds,
         native_flags=[snapshot.control[2] if snapshot is not None else None for snapshot in terminal],
         **({"guard_telemetry": [guard.summary() for guard in guards]} if guards else {}),
         **({"guest_input_timing": [clock.summary() for clock in clocks]} if clocks else {}),
         **({"last_native_states": [list(trace) for trace in end_trace]} if not verified else {}))
    return rollout is not None


def depleted_winner(battle):
    if battle is None:
        return None
    exhausted = [fighter.hp == 0 and fighter.overdrive_hp == 0 for fighter in battle.fighters]
    return exhausted.index(False) if exhausted.count(True) == 1 else None


def log_stalled_start(seats, battles, screens):
    emit("stalled_start", screens=screens, seats=[{
        "guest_us": seat.reader.sample_us,
        "control": battle.control if battle is not None else None,
        "characters": [fighter.character for fighter in battle.fighters] if battle is not None else None,
        "supports": seat.reader.sample_supports,
        "native_menu": asdict(seat.navigator.last_snapshot) if (
            seat.display is None and seat.navigator.last_snapshot is not None
        ) else None,
    } for seat, battle in zip(seats, battles, strict=True)])


def run_pair(args, *, policy_pilot=None):
    import torch
    from fedora_combat_clock import GuestCombatClock
    from fedora_guard_telemetry import GuardTelemetry
    from fedora_online_reader import OnlineGameStateReader
    from fedora_selfplay_policy import ARENA_CONTROL_VERSION, DECISION_SECONDS, LEGACY_CONTROL_VERSION, SelfPlayPolicy

    headless = args.backend == "NULL"
    parallel_native_controls = getattr(args, "parallel_native_controls", False)
    if parallel_native_controls and (
        not headless or not getattr(policy_pilot, "native_arena", False)
        or getattr(policy_pilot, "queue", None) is None
    ):
        raise ValueError("Parallel controls require a private native NULL arena collector")
    roster_selection = getattr(policy_pilot, "roster_selection", "native_random")
    explicit_draft = headless and roster_selection == "native_random"
    if explicit_draft:
        roster_selection = "independent_random"
    if headless:
        from fedora_native_menu import NativeMenuNavigator
    else:
        import cv2
        from network import NetworkNavigator

        cv2.setNumThreads(1)

    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("A self-play pair requires a private network namespace with only loopback")
    torch.set_num_threads(1)
    rng = random.Random(args.seed)
    history_rng = random.Random(args.seed ^ 0x7A524ADC)
    policy = policy_pilot if policy_pilot is not None else SelfPlayPolicy(
        args.checkpoint, seed=args.seed, device="cpu", training=True,
    )
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    pinned_share = getattr(args, "opponent_history_pinned_percent", PINNED_HISTORY_PERCENT)
    pinned_history = load_pinned_history(getattr(args, "opponent_history_pinned", ())) if pinned_share else ()
    history_loader = getattr(policy, "load_history_opponent", None)
    history_max_age = getattr(args, "opponent_history_max_age", 250)
    reader_type = getattr(policy_pilot, "reader_type", OnlineGameStateReader)
    prepare_bout = getattr(policy_pilot, "prepare_bout", None)
    with ExitStack() as stack:
        seats = []
        for i in (0, 1):
            directory = args.directory / f"seat-{i + 1}"
            directory.mkdir()
            display = None if headless else start_display(stack, directory)
            audio_path = policy_pilot.open_audio(stack, i, directory) if policy_pilot is not None else None
            if headless and audio_path is not None:
                raise RuntimeError("Null self-play requires native observations without audio")
            process = start_emulator(stack, args, i, directory, display, audio_path=audio_path)
            client = connect(stack, process, SEAT_PORTS[i])
            if headless:
                client.timeout = 2.5
                speed = client.request("game.speed.set", fastForward=False, percent=100)
                if speed.get("limitFps") != 60:
                    raise RuntimeError("Null self-play requires a paced 60 Hz guest clock")
                navigator = NativeMenuNavigator()
            else:
                navigator = NetworkNavigator(redraw_after_result=True)
            roster_rng = random.Random((args.seed << 1) | i) if explicit_draft else None
            seats.append(Seat(i, display, client, reader_type(client), navigator, directory, roster_rng=roster_rng))
            emit("seat_booted", seat=i, emulator_pid=process.pid, display=display)
        if headless:
            for seat in seats:
                seat.client.set_stepping(False)
        combat_pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(seats))) if parallel_native_controls else None
        bout = None
        last_invite = next_menu = next_action = 0.0
        last_progress = time.monotonic()
        previous_state = ("", "")
        menu_progress = [set(), set()]
        bout_at = 0.0
        guest_start = guest_end = None
        ko_winner = ko_guest_us = None
        inactive_since = None
        terminal = [None, None]
        selected = None
        bouts = 0
        rounds_in_match = 0
        opponent = opponent_seat = None
        guards = ()
        clocks = ()
        battles = [None, None]
        drain_request = args.directory.parent / "capacity-drain.json"

        def wait_for_next_sample(started):
            if combat_pool is not None and bout is not None:
                time.sleep(max(0, started + PLAY_PERIOD - time.monotonic()))
            else:
                time.sleep(PLAY_PERIOD)

        try:
            while True:
                if bout is None and drain_request.is_file():
                    emit("worker_drained", completed_rounds=bouts)
                    break
                now = time.monotonic()
                if bout is not None and now - bout_at >= args.fight_timeout:
                    raise RuntimeError("A native Ad Hoc fight did not settle before the wall timeout")
                menu_limit = min(30, args.menu_timeout) if previous_state == ("battle", "battle") else args.menu_timeout
                if bout is None and now - last_progress >= menu_limit:
                    log_stalled_start(seats, battles, previous_state)
                    raise RuntimeError(f"Ad Hoc menus stalled at {previous_state}")
                if selected is None:
                    results = [(None, True)] * 2
                elif combat_pool is not None and bout is not None:
                    # Each seat has its own emulator, debugger connection, and reader.
                    results = list(combat_pool.map(Seat.sample, seats))
                else:
                    results = [seat.sample() for seat in seats]
                if not all(ok for _, ok in results):
                    for i, guard in enumerate(guards):
                        guard.observe(None, slots[i], None)
                    for i, seat in enumerate(seats):
                        if seat.held and now >= seat.release_at + (0.35 if clocks else 0):
                            seat.action((), now)
                            if clocks:
                                clocks[i].released(None)
                    wait_for_next_sample(now)
                    continue
                battles = [battle for battle, _ in results]
                active = [b is not None and b.mode == 1 and b.active for b in battles]
                if all(active) and bout is None:
                    lineup = match_lineup(seats, battles, args.second_slot)
                    if lineup is not None:
                        if selected is None:
                            raise RuntimeError("Unexpected network match without a local invitation")
                        if any(seat.pending_roles for seat in seats):
                            raise RuntimeError("Native match started before all random picks were confirmed")
                        if all(seat.reselect_requested for seat in seats):
                            rounds_in_match = 0
                            for seat in seats:
                                seat.reselect_requested = False
                        slots, characters, supports = lineup
                        if explicit_draft:
                            actual = tuple((characters[i], supports[0][i]) for i in range(len(seats)))
                            expected = tuple(seat.drafted_team for seat in seats)
                            if actual != expected:
                                emit("roster_mismatch", expected=expected, actual=actual)
                                raise RuntimeError("Native lineup does not match the independently drafted teams")
                        from fedora_roster_unlock import verify
                        for seat in seats:
                            verify(seat.client)
                        if prepare_bout is not None:
                            prepare_bout(seats, slots, battles)
                            for i, seat in enumerate(seats):
                                battle, ok = seat.sample()
                                if not ok or battle is None or not battle.active:
                                    raise RuntimeError("Private bout preparation left the active round")
                                battles[i] = battle
                        policy.refresh()
                        if getattr(policy_pilot, "league_champion", None) is not None:
                            opponent = policy_pilot.draw_league_opponent(history_rng)
                            if opponent is None:
                                raise RuntimeError("No verified frozen defender is available for the league")
                            opponent_seat = history_rng.randrange(2)
                        elif not rounds_in_match:
                            draw_approved = getattr(policy_pilot, "draw_approved_history_opponent", None)
                            opponent = draw_approved(history_rng) if draw_approved is not None else None
                            if opponent is None:
                                opponent = draw_history_opponent(
                                    args.opponent_history, args.opponent_history_percent, policy.generation, history_rng,
                                    pinned_opponents=pinned_history, pinned_share=pinned_share,
                                    load_opponent=history_loader, max_age=history_max_age,
                                )
                            opponent_seat = history_rng.randrange(2) if opponent is not None else None
                        bout = policy.new_bout(seed=rng.randrange(2**31), opponent=opponent, opponent_seat=opponent_seat)
                        bout_at = time.monotonic() if prepare_bout is not None else now
                        guest_start = seats[0].guest_clock()
                        guest_end = None
                        ko_winner = ko_guest_us = None
                        inactive_since = None
                        terminal = [None, None]
                        end_trace = [deque(maxlen=5), deque(maxlen=5)]
                        guards = (GuardTelemetry(), GuardTelemetry())
                        action_version = getattr(bout, "action_version", LEGACY_CONTROL_VERSION)
                        if args.guest_combat_clock or action_version == ARENA_CONTROL_VERSION:
                            clocks = tuple(GuestCombatClock(round(DECISION_SECONDS * 1e6), round(PULSE_TIME * 1e6))
                                           for _ in seats)
                        emit("match_started", generation=bout.generation, attackers=characters, supports=supports[0],
                             selection=selected, round=rounds_in_match + 1, slots=slots, action_version=action_version,
                             parallel_native_controls=parallel_native_controls,
                             **({"history_generation": opponent.generation, "history_seat": opponent_seat}
                                if opponent is not None else {}),
                             **({"history_pool": getattr(opponent, "opponent_pool",
                                                         "pinned" if opponent in pinned_history else "recent")}
                                if opponent is not None else {}),
                             **({"seat_temperatures": bout.sampling_temperatures}
                                if getattr(bout, "sampling_temperatures", (1.0, 1.0)) != (1.0, 1.0) else {}))
                if bout is not None:
                    candidate = depleted_winner(battles[0])
                    if battles[0] is not None and candidate != ko_winner:
                        ko_winner = candidate
                        ko_guest_us = seats[0].guest_clock() if candidate is not None else None
                    for i, (seat, battle) in enumerate(zip(seats, battles)):
                        guest_us = seat.reader.sample_us
                        guards[i].observe(battle, slots[i], guest_us, seat.reader.sample_vblank)
                        trace = end_trace[i]
                        if battle is not None and (not trace or trace[-1]["control"] != battle.control):
                            trace.append(dict(control=battle.control, guest_us=seat.reader.sample_us,
                                              hp=[fighter.hp for fighter in battle.fighters],
                                              overdrive=[fighter.overdrive_hp for fighter in battle.fighters]))
                        if terminal[i] is None and battle is not None and battle.ad_hoc_result is not None:
                            terminal[i] = battle
                            if i == 0 and guest_end is None:
                                guest_end = seat.guest_clock()
                        release_due = now >= seat.release_at
                        if clocks:
                            release_due = clocks[i].release(guest_us) or now >= seat.release_at + 0.35
                        if (seat.held and not active[i]) or (seat.pulse_active and release_due):
                            if active[i]:
                                seat.release_pulse()
                            else:
                                seat.action((), now)
                            if clocks:
                                clocks[i].released(guest_us)
                    if any(active):
                        inactive_since = None
                    elif inactive_since is None:
                        inactive_since = now
                    settled = not any(active) and (
                        all(snapshot is not None for snapshot in terminal) or now - inactive_since >= 6.0
                    )
                    if settled:
                        outcome = terminal[0].ad_hoc_result if terminal[0] is not None else None
                        knockout = outcome[1] if outcome is not None and outcome[0] in {"knockout", "finish"} else None
                        finished_at = ko_guest_us if ko_guest_us is not None and ko_winner == knockout else guest_end
                        guest_seconds = (finished_at - guest_start) / 1e6 if finished_at is not None and finished_at > guest_start else None
                        finish_bout(bout, terminal, slots, args.queue, args.directory.name, now - bout_at,
                                    guest_seconds, end_trace, guards, clocks,
                                    on_rollout=policy_pilot.update if policy_pilot is not None else None)
                        bouts += 1
                        rounds_in_match += 1
                        bout = None
                        guards = ()
                        clocks = ()
                        last_progress = time.monotonic()
                        menu_progress = [set(), set()]
                        if drain_request.is_file():
                            emit("worker_drained", completed_rounds=bouts)
                            break
                        if (args.bouts and bouts >= args.bouts) or getattr(policy_pilot, "completed", False):
                            break
                    elif all(active) and (clocks or now >= next_action):
                        def decide_for_seat(i):
                            seats[i].decide_combat(bout, battles[i], slots[i], supports[i], guards[i],
                                                   clocks[i] if clocks else None, now, policy_pilot)

                        if combat_pool is not None and clocks:
                            # Native inference uses shared read-only weights and seat-local histories and RNG.
                            tuple(combat_pool.map(decide_for_seat, range(len(seats))))
                        else:
                            for i in range(len(seats)):
                                decide_for_seat(i)
                        if not clocks:
                            next_action = now + DECISION_SECONDS
                if bout is None and not any(active) and now >= next_menu:
                    states = tuple(seat.menu() for seat in seats)
                    for i, state in enumerate(states):
                        if state not in {"unknown", "skip_intro"} and state not in menu_progress[i]:
                            menu_progress[i].add(state)
                            last_progress = now
                    previous_state = states
                    if states == ("lobby", "lobby") and rounds_in_match:
                        rounds_in_match = 0
                        selected = None
                    if states == ("lobby", "lobby") and now - last_invite >= 5.0:
                        for seat in seats:
                            seat.reselect_requested = False
                            seat.begin_roster_selection()
                        selected = roster_selection
                        emit("invite", selection=selected)
                        seats[0].press_menu("circle", 6)
                        last_invite = now
                    next_menu = now + MENU_PERIOD
                wait_for_next_sample(now)
        finally:
            for seat in seats:
                if seat.frame is not None:
                    seat.frame.save(seat.directory / "last-screen.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--iso", type=Path, required=True)
    parser.add_argument("--save-template", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--backend", choices=BACKENDS, default="OPENGL")
    parser.add_argument("--render-skip", type=int, choices=range(9), default=0)
    parser.add_argument("--second-slot", type=int, choices=(0, 1), default=0)
    parser.add_argument("--menu-timeout", type=float, default=90)
    parser.add_argument("--fight-timeout", type=float, default=150)
    parser.add_argument("--guest-combat-clock", action="store_true",
                        help="Time the private match policy pulses from the guest combat clock")
    parser.add_argument("--bouts", type=int, default=0)
    parser.add_argument("--opponent-history", type=Path)
    parser.add_argument("--opponent-history-percent", type=int, choices=range(0, 101), default=20,
                        metavar="0..100")
    add_pinned_history_arguments(parser)
    args = parser.parse_args()
    if args.backend == "VULKAN_CPU" and not MESA_VULKAN_DRIVER.is_file():
        parser.error(f"Mesa's CPU Vulkan driver is missing at {MESA_VULKAN_DRIVER}")
    if args.opponent_history is not None and not args.opponent_history.is_dir():
        parser.error("Opponent history must point to a directory of local training checkpoints")
    resolve_pinned_history_arguments(parser, args)
    for name in ("exe", "iso", "save_template", "checkpoint", "queue", "directory"):
        setattr(args, name, getattr(args, name).resolve())
    args.directory.mkdir(parents=True)
    args.queue.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(143))
    run_pair(args)


if __name__ == "__main__":
    main()
