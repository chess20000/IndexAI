"""Host IndexAI in the public CVN-Play lobby with optional experimental rollout capture."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, suppress
import errno
import filecmp
import hashlib
import os
from pathlib import Path
from pickle import UnpicklingError
import re
import secrets
import shutil
import signal
import struct
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from typing import NamedTuple
from uuid import uuid4

from fedora_selfplay import (
    BACKENDS, DISC_SAVE, MENU_PERIOD, MESA_VULKAN_DRIVER, PLAY_PERIOD, PULSE_TIME, Seat, atomic_json,
    close_process, connect, emit, start_display,
)
from ppsspp import CVN_PLAY_SERVER, PPSSPPError


RELAY_PORT = 27312
DATA_RELAY_PORT = 27313
CHECK_INTERVAL = 2.0
EXPERIMENT_RELOAD_WAIT = 2.0
DATA_RELAY_JOIN_GRACE = 20.0
DATA_RELAY_RESTART_CHECKS = 3
DATA_RELAY_RETRANSMIT_LIMIT = 3
COMMUNICATION_ERROR_POLL = 0.12
COMMUNICATION_RECOVERY_WINDOW = 8.0
_COMMUNICATION_ERROR_TEXTS = {
    "通信エラーがおきました。".encode("cp932"),
    bytes.fromhex("89 f8 8e 84 90 c2 89 59 90 f5 90 53 81 43"),  # Localized font mapping.
}
_COMMUNICATION_DIALOG = (0x08A75854, (), 0x48 + 1 + max(map(len, _COMMUNICATION_ERROR_TEXTS)))
_COMMUNICATION_SIGNATURES = (
    (0x088D8A88, bytes.fromhex(
        "54 58 64 26 78 00 06 24 40 04 45 8c 5a 00 23 0e 21 38 00 00 "
        "08 00 03 8e 10 00 02 24 00 00 62 ac",
    )),
    (0x088BF864, bytes.fromhex("e0 ff bd 27 00 00 b0 af 48 00 90 24 07 00 06 24 08 00 b2 af 17 00 07 24")),
)
RESULT_LABEL_BOX = (180 / 480, 7 / 272, 290 / 480, 45 / 272)
RESULT_LABELS = {
    0: (0x02FC56CA2DC1B596, 0x0EF0F30DA50AD876),
    1: (0x2ED0DDB52308F50E, 0x2AF4DCF4B308692A),
}


def profile_mac(config: Path) -> str:
    if config.is_file():
        match = re.search(
            r"^MacAddress[ \t]*=[ \t]*((?:[0-9a-f]{2}:){5}[0-9a-f]{2})[ \t]*$",
            config.read_text(encoding="utf-8-sig"), re.M | re.I,
        )
        if match:
            return match.group(1)
    return "02:" + secrets.token_bytes(5).hex(":")


def start_client(stack, args, display):
    profile = args.profile
    memstick = profile / "memstick"
    save = memstick / "PSP" / "SAVEDATA" / DISC_SAVE
    save.parent.mkdir(parents=True, exist_ok=True)
    if not save.exists():
        with TemporaryDirectory(dir=save.parent, prefix=".indexai-save-") as stage:
            staged_save = Path(stage) / DISC_SAVE
            shutil.copytree(args.save_template, staged_save)
            staged_save.replace(save)
    config = profile / "ppsspp.ini"
    mac = profile_mac(config)
    graphics = "VULKAN" if args.backend == "VULKAN_CPU" else args.backend
    temporary = config.with_suffix(".pending")
    temporary.write_text(
        "[General]\nPauseOnLostFocus = False\nRemoteDebuggerOnStartup = False\n"
        "RemoteShareOnStartup = False\nReportingHost =\n"
        f"[Graphics]\nGraphicsBackend = {graphics}\nInternalResolution = 1\n"
        f"VSync = False\nFrameSkip = {args.render_skip}\nAutoFrameSkip = False\n"
        "ShowTouchControls = False\n"
        "[Network]\nEnableWlan = True\nEnableAdhocServer = False\nEnableNetworkChat = True\n"
        f"proAdhocServer = {args.server}\nAdhocServerRelayMode = 1\n"
        "EnableUPnP = False\nPortOffset = 10000\n"
        f"[SystemParam]\nNickName = {args.nickname}\nGameLanguage = 0\nButtonPreference = 0\n"
        f"MacAddress = {mac}\nMemStickSize = 1\n[Sound]\nEnable = False\n",
        encoding="utf-8",
    )
    temporary.replace(config)
    command = [
        str(args.exe), str(args.iso), "--fullscreen", f"--graphics={graphics.lower()}",
        f"--memstick={memstick}", f"--config={config}", f"--debugger={args.port}",
    ]
    env = {
        **os.environ, "DISPLAY": display, "SDL_VIDEODRIVER": "x11",
        "SDL_AUDIODRIVER": "dummy", "LP_NUM_THREADS": "1",
    }
    if args.backend == "VULKAN_CPU":
        env["VK_DRIVER_FILES"] = env["VK_ICD_FILENAMES"] = str(MESA_VULKAN_DRIVER)
    with (profile / "emulator.log").open("wb") as log:
        process = subprocess.Popen(command, cwd=args.exe.parent, env=env, stdout=log, stderr=log)
    stack.callback(close_process, process)
    return process


class TCPConnection(NamedTuple):
    local: str
    remote: str
    state: str
    tx_queue: int
    retries: int

    @property
    def remote_port(self):
        return int(self.remote.rsplit(":", 1)[1], 16)

    @classmethod
    def from_proc(cls, row):
        local, remote, state = row[1:4]
        tx_queue = int(row[4].split(":", 1)[0], 16)
        return cls(local, remote, state, tx_queue, int(row[6], 16))


def tcp_connections(pid):
    """Yield this emulator's own TCP socket rows across both address families."""
    process = Path(f"/proc/{pid}")
    inodes = set()
    for fd in (process / "fd").iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            continue
        if target.startswith("socket:["):
            inodes.add(target[8:-1])
    for name in ("tcp", "tcp6"):
        table = process / "net" / name
        if not table.exists():
            continue
        for line in table.read_text(encoding="ascii").splitlines()[1:]:
            row = line.split()
            if len(row) > 9 and row[9] in inodes:
                yield TCPConnection.from_proc(row)


def relay_status(connections):
    established = [connection for connection in connections if connection.state == "01"]
    connected = any(connection.remote_port == RELAY_PORT for connection in established)
    data_connections = [connection for connection in established if connection.remote_port == DATA_RELAY_PORT]
    if not data_connections:
        return connected, "missing"
    retries = max((connection.retries for connection in data_connections if connection.tx_queue), default=0)
    if retries >= DATA_RELAY_RETRANSMIT_LIMIT:
        return connected, "stalled"
    return connected, "lagging" if retries else "healthy"


class DataRelayWatchdog:
    def __init__(self):
        self.missing_since = None
        self.stalled_checks = 0

    def restart_reason(self, now, *, connected, data_status, lobby_visible):
        if connected and data_status == "missing" and lobby_visible:
            if self.missing_since is None:
                self.missing_since = now
            if now - self.missing_since >= DATA_RELAY_JOIN_GRACE:
                return "data relay missing after entering the lobby"
        else:
            self.missing_since = None
        self.stalled_checks = self.stalled_checks + 1 if connected and data_status == "stalled" else 0
        if self.stalled_checks >= DATA_RELAY_RESTART_CHECKS:
            return "data relay persistently retransmitting queued traffic"
        return None


class CommunicationErrorDialog:
    """Read the native open modal and its exact text from the local guest."""

    def __init__(self, client):
        self.client = client
        self.layout_matches = None

    def present(self):
        if self.layout_matches is False:
            return False
        paths = (_COMMUNICATION_DIALOG,)
        if self.layout_matches is None:
            paths += tuple((address, (), len(opcodes)) for address, opcodes in _COMMUNICATION_SIGNATURES)
        try:
            batch = self.client.read_batch(paths)
        except PPSSPPError:
            return False
        if batch is None:
            return False
        _, _, (modal, *instructions) = batch
        if self.layout_matches is None:
            if any(raw is None for raw in instructions):
                return False
            self.layout_matches = tuple(instructions) == tuple(code for _, code in _COMMUNICATION_SIGNATURES)
        if not self.layout_matches or modal is None or len(modal) != _COMMUNICATION_DIALOG[-1]:
            return False
        kind, phase = struct.unpack_from("<II", modal, 4)
        text, terminator, _ = modal[0x48:].partition(b"\0")
        return kind == 2 and phase == 7 and bool(terminator) and text in _COMMUNICATION_ERROR_TEXTS


def verify_local_debugger(pid, port):
    listeners = [
        connection.local.rsplit(":", 1)[0] for connection in tcp_connections(pid)
        if connection.state == "0A" and int(connection.local.rsplit(":", 1)[1], 16) == port
    ]
    if not listeners or any(
        not (len(address) == 8 and address.endswith("7F"))
        and address != "00000000000000000000000001000000"
        for address in listeners
    ):
        raise RuntimeError("The CVN client requires a loopback-only debugger")


def file_stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def read_model(path, *, sample_actions=False, arena=False):
    if arena:
        from fedora_arena_training import ArenaLearner

        policy_type = ArenaLearner
    else:
        from fedora_selfplay_policy import SelfPlayPolicy

        policy_type = SelfPlayPolicy

    stamp = file_stamp(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    policy = policy_type(path, device="cpu", training=sample_actions)
    if file_stamp(path) != stamp:
        raise OSError("Published checkpoint changed during the load")
    return policy, stamp, digest


def result_winner(frame):
    """Read the game's whole-set WIN or LOSE heading in the native result view."""
    import numpy as np
    from network import _hash

    image = np.asarray(frame)[:, :, ::-1].copy()
    label = _hash(image, RESULT_LABEL_BOX)
    distance, winner = min(
        ((label ^ reference).bit_count(), side)
        for side, references in RESULT_LABELS.items() for reference in references
    )
    return winner if distance <= 7 else None


class NativeSetResult:
    """Collect distinct native round winners for one public match."""

    def __init__(self):
        self.round_winners: dict[int, set[int]] = {}

    def observe(self, round_number, battle):
        if not round_number or battle is None:
            return False
        result = battle.ad_hoc_result
        if result is None or result[1] not in (0, 1):
            return False
        reason, winner = result
        if reason == "finish":
            peer_flags = battle.control[3]
            expected_peer = 0x202 if winner == 0 else 0x102
            if peer_flags & 0x30F != expected_peer:
                return False
        winners = self.round_winners.setdefault(round_number, set())
        if winner in winners:
            return False
        winners.add(winner)
        return True

    def resolve(self, last_round, scoreboard_winner):
        final = self.round_winners.get(last_round, set())
        first_to_two = (
            len(final) == 1
            and len(self.round_winners) <= 3
            and all(len(winners) == 1 for winners in self.round_winners.values())
            and sum(winners == final for winners in self.round_winners.values()) == 2
        )
        if first_to_two:
            native_winner, = final
            if scoreboard_winner is None:
                return native_winner, "native_round_results"
            if scoreboard_winner != native_winner:
                return None, "scoreboard_native_conflict"
        return scoreboard_winner, None


class PublicCVNSeat(Seat):
    def press_menu(self, button, frames=6):
        if getattr(self.navigator, "native_selection", False):
            self.client.press(button, min(frames, 3), wait=False)
        else:
            super().press_menu(button, frames)


class ExperimentSeat(PublicCVNSeat):
    """Hold a result menu input briefly while a completed set is learned."""

    _defer_result = False
    _pending_result: tuple[str, int] | None = None

    def menu(self, *, defer_result=False):
        self._defer_result = defer_result
        try:
            return super().menu()
        finally:
            self._defer_result = False

    def press_menu(self, button, frames=6):
        if self._defer_result and self.navigator.state == "network_result":
            self._pending_result = (button, frames)
        else:
            super().press_menu(button, frames)

    def release_result(self, *, discard=False):
        command, self._pending_result = self._pending_result, None
        if command is not None and not discard:
            super().press_menu(*command)
            return True
        return False


class ArenaCVNRound:
    """Evaluate structured observations from the public client's own seat."""

    def __init__(self, policy, seat, *, seed, record_public=False):
        from fedora_arena_observation import ArenaInputHistory, ControlHistory
        from fedora_combat_clock import GuestCombatClock
        from fedora_selfplay_policy import ARENA_CONTROL_VERSION, DECISION_SECONDS, SelfPlayBout

        self.history = ArenaInputHistory(0)
        self.bout = SelfPlayBout(policy.model, policy.device, policy.generation, seed, training=record_public,
                                 action_version=policy.action_version)
        self.lineage = policy.lineage if record_public else None
        self.public_histories = [] if record_public else None
        self.public_memories = None
        self.public_start_us = None
        self.round_memory = None
        if getattr(policy.model, "uses_round_memory", False):
            from fedora_arena_round_memory import ArenaRoundMemory

            self.round_memory = ArenaRoundMemory()
            if record_public:
                self.public_memories = []
        self.combat_clock = (GuestCombatClock(round(DECISION_SECONDS * 1e6), round(PULSE_TIME * 1e6))
                             if policy.action_version == ARENA_CONTROL_VERSION else None)
        seat.control_history = ControlHistory()
        seat.control_history.record(seat.held, seat.reader.sample_us)
        self.reported_first_decision = False

    def act(self, battle, supports, seat):
        from fedora_arena_observation import public_hud_entities
        from fedora_arena_training import fixed_arena_history

        public = seat.reader.sample_arena
        clock = seat.reader.sample_us
        entities = public_hud_entities(battle, 0, public) + seat.control_history.entities(clock)
        secondary = public.secondary_actors if public is not None else ()
        self.history.observe(battle, clock, entities, secondary_actors=secondary,
                             world_objects=seat.reader.native_world_objects(battle), native_objects=True)
        observation = fixed_arena_history(self.history.tensors())
        features = {}
        if self.round_memory is not None:
            features["round_memory"] = self.round_memory.observe(battle, 0, clock)
        if self.public_histories is not None:
            decisions = self.bout._decisions[0]
            previous_count = len(decisions)
        buttons = self.bout.act(battle, 0, supports, seat=0, arena=observation, **features)
        if self.public_histories is not None and len(decisions) > previous_count:
            if previous_count == 0:
                self.public_start_us = clock
            self.public_histories.append(observation)
            if self.public_memories is not None:
                self.public_memories.append(features["round_memory"])
        if not self.reported_first_decision:
            emit("cvn_arena_decision", generation=self.bout.generation, vblank=seat.reader.sample_vblank,
                 observation_rows=int(observation[2][-1].sum()), public_hud=public is not None)
            self.reported_first_decision = True
        return buttons

    def publish(self, queue, match_id, match_round, battle, end_guest_us, checkpoint_sha256, winner, *, archive=None):
        from fedora_arena_public_rollout import ArenaPublicRollout

        rollout = ArenaPublicRollout.from_decisions(
            self.bout._decisions[0], self.public_histories, self.public_memories,
            generation=self.bout.generation, winner=winner, lineage=self.lineage,
            checkpoint_sha256=checkpoint_sha256, match_id=match_id, round_number=match_round,
            start_guest_us=self.public_start_us, end_guest_us=end_guest_us, native_control=battle.control,
            characters=tuple(fighter.character for fighter in battle.fighters),
        )
        path = queue / f"cvn-{match_id}-round-{match_round:02d}.pt"
        if archive is None:
            rollout.save(path)
        else:
            save_archived_round(rollout, path, archive)
        return path


class RoundDeliveryPending(OSError):
    """Verified round bytes are safe in the local spool and await delivery."""


def deliver_archived_round(staged: Path, path: Path, archive: Path):
    destination = archive / path.name
    archive.mkdir(parents=True, exist_ok=True, mode=0o700)
    if destination.exists():
        if not destination.is_file() or not filecmp.cmp(staged, destination, shallow=False):
            raise OSError(f"Existing public archive conflicts with staged round: {path.name}")
    else:
        try:
            os.link(staged, destination)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            pending = None
            try:
                with NamedTemporaryFile(dir=archive, prefix=".pending-", delete=False) as stream:
                    pending = Path(stream.name)
                    with staged.open("rb") as source:
                        shutil.copyfileobj(source, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                pending.replace(destination)
            finally:
                if pending is not None:
                    pending.unlink(missing_ok=True)
    if hasattr(os, "O_DIRECTORY"):
        descriptor = os.open(archive, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    # The queue consumer only sees *.pt. This rename also commits delivery,
    # so restarting the host after consumption cannot requeue the same round.
    staged.replace(path)


def save_archived_round(rollout, path: Path, archive: Path):
    staged = path.with_suffix(".archive-pending")
    if not staged.exists():
        with suppress(OSError):
            if (archive / path.name).is_file():
                return
        rollout.save(staged)
    try:
        deliver_archived_round(staged, path, archive)
    except OSError as error:
        raise RoundDeliveryPending(str(error)) from error


def retry_archived_rounds(queue: Path, archive: Path):
    for staged in sorted(queue.glob("cvn-*-round-*.archive-pending"))[:4]:
        path = staged.with_suffix(".pt")
        try:
            deliver_archived_round(staged, path, archive)
        except OSError as error:
            emit("cvn_arena_round_deferred", path=str(staged), reason=str(error))
            break
        emit("cvn_arena_round_delivered", path=str(path), archive=str(archive / path.name))


def known_indexai_peer(pid):
    from fedora_cvn_opponents import read_nickname

    try:
        name = read_nickname(pid, "")
    except (OSError, ValueError, struct.error):
        return False
    return name is not None and name.strip().casefold() == "indexai"


def check_public_training_policy(policy, queue):
    if queue is not None:
        from fedora_selfplay_policy import ARENA_CONTROL_VERSION

        if policy.action_version != ARENA_CONTROL_VERSION or not getattr(policy.model, "uses_round_memory", False):
            raise ValueError("The Arena CVN training queue requires an Arena V2 round-memory checkpoint")


def match_supports(reader):
    values = tuple(reader.support_character(i) for i in (0, 1))
    return tuple(value if type(value) is int and 0 <= value <= 16 else None for value in values)


def run(args):
    import cv2
    import torch
    from fedora_cvn_data import PublicMatchRecorder
    from fedora_cvn_team import PUBLIC_TEAM, PublicTeamNavigator
    from fedora_online_reader import OnlineGameStateReader
    from fedora_selfplay_policy import DECISION_SECONDS
    from network import CVNLobbyWatchdog

    experiment = args.experiment_checkpoint is not None
    arena = args.arena
    arena_training_queue = getattr(args, "arena_training_queue", None)
    arena_training_archive = getattr(args, "arena_training_archive", None)
    checkpoint = args.experiment_checkpoint if experiment else args.checkpoint
    if experiment:
        from fedora_cvn_experiment_rollout import ExperimentRollout
    if arena_training_queue is not None:
        from fedora_arena_public_rollout import confirmed_native_result

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run_id = uuid4().hex
    status_path = args.profile / "status.json"
    identity = {"run_id": run_id, "server": args.server, "nickname": args.nickname,
                "public_team": {"attacker": PUBLIC_TEAM[0], "partner": PUBLIC_TEAM[1]}}
    if arena_training_queue is not None:
        identity["arena_training_queue"] = str(arena_training_queue)
    if arena_training_archive is not None:
        identity["arena_training_archive"] = str(arena_training_archive)
    atomic_json(status_path, {
        **identity, "updated_at": time.time(), "screen": "boot",
        "relay_connected": False, "data_relay_healthy": False, "lobby_ready": False,
    })
    policy, stamp, digest = read_model(checkpoint, sample_actions=experiment, arena=arena)
    check_public_training_policy(policy, arena_training_queue)
    policy_kind = "indexai-arena-ppo" if arena else "indexai-all-character-ppo"
    emit("cvn_model_loaded", generation=policy.generation, sha256=digest, policy_kind=policy_kind)
    recorder = PublicMatchRecorder(args.data, run_id=run_id, server=args.server)
    with ExitStack() as stack:
        stack.callback(recorder.close)
        display = start_display(stack, args.profile)
        process = start_client(stack, args, display)
        client = connect(stack, process, args.port)
        verify_local_debugger(process.pid, args.port)
        video = None
        video_directory = getattr(args, "video_directory", None)
        if video_directory is not None:
            from fedora_cvn_video import CVNMatchVideo

            video = CVNMatchVideo(video_directory, display, args.profile)
            stack.callback(video.close)
        if arena:
            from fedora_arena_reader import FedoraArenaReader

            reader = FedoraArenaReader(client, native_arena=True)
        else:
            reader = OnlineGameStateReader(client)
        navigator = PublicTeamNavigator(client)
        seat_type = ExperimentSeat if experiment else PublicCVNSeat
        seat = seat_type(0, display, client, reader, navigator, args.profile)
        watchdog = CVNLobbyWatchdog(args.watchdog, time.monotonic())
        data_watchdog = DataRelayWatchdog()
        error_dialog = CommunicationErrorDialog(client)
        emit("cvn_booted", run_id=run_id, display=display, pid=process.pid, server=args.server)
        next_check = next_action = next_menu = 0.0
        next_status = next_model_check = next_archive_retry = 0.0
        next_error_check = recovery_deadline = 0.0
        communication_error = False
        clock = None
        clock_at = 0.0
        connected = lobby_ready = False
        data_status = "missing"
        screen = "boot"
        bout = None
        match_round = 0
        public_match_id = None
        public_peer_is_indexai = False
        pending_public_round = None
        native_result = NativeSetResult()
        experiment_match = None
        reload_until = 0.0
        try:
            while process.poll() is None:
                now = time.monotonic()
                if arena_training_archive is not None and not recorder.active and now >= next_archive_retry:
                    retry_archived_rounds(arena_training_queue, arena_training_archive)
                    next_archive_retry = now + 30
                restart_reason = None
                if now >= next_check:
                    connected, data_status = relay_status(tcp_connections(process.pid))
                    restart_reason = data_watchdog.restart_reason(
                        now, connected=connected, data_status=data_status, lobby_visible=screen == "lobby",
                    )
                    next_check = now + CHECK_INTERVAL
                if now >= next_error_check or restart_reason:
                    communication_error = error_dialog.present()
                    next_error_check = now + COMMUNICATION_ERROR_POLL
                if restart_reason and not communication_error and now >= recovery_deadline:
                    emit("cvn_data_relay_restart", reason=restart_reason)
                    raise RuntimeError(restart_reason)
                data_relay_healthy = data_status == "healthy"
                recovering = now < recovery_deadline
                battle, ok = (None, True) if communication_error or recovering else seat.sample()
                current_clock = reader.sample_vblank if reader.sample_vblank is not None else reader.sample_us
                if ok and current_clock is not None and current_clock != clock:
                    clock, clock_at = current_clock, now
                phase = battle.control[0] if battle is not None and battle.control else None
                if communication_error or recovering:
                    phase = None
                    if experiment and reload_until:
                        seat.release_result(discard=True)
                        reload_until = 0.0
                active = phase == 2
                health_screen = None
                if not active:
                    if seat.held:
                        seat.action((), now)
                    if arena and bout is not None and bout.combat_clock is not None:
                        bout.combat_clock.released(None)
                model_reloaded = False
                public_round_start = arena_training_queue is not None and active and bout is None
                if public_round_start or (
                    not recorder.active and (active or reload_until or (lobby_ready and now >= next_model_check))
                ):
                    next_model_check = now + CHECK_INTERVAL
                    try:
                        if file_stamp(checkpoint) != stamp:
                            old_digest = digest
                            updated, new_stamp, new_digest = read_model(
                                checkpoint, sample_actions=experiment, arena=arena,
                            )
                            check_public_training_policy(updated, arena_training_queue)
                            policy, stamp, digest = updated, new_stamp, new_digest
                            model_reloaded = digest != old_digest
                            emit("cvn_model_loaded", generation=policy.generation, sha256=digest, policy_kind=policy_kind)
                    except (OSError, ValueError, RuntimeError, EOFError, UnpicklingError) as error:
                        emit("cvn_model_reload_deferred", reason=str(error), generation=policy.generation)
                if reload_until and (active or model_reloaded or now >= reload_until):
                    reload_until = 0.0
                    if seat.release_result(discard=active) and navigator.rematch_attempts:
                        emit("cvn_rematch_requested", generation=policy.generation)
                if communication_error:
                    fresh_error = screen != "communication_error"
                    screen = health_screen = "communication_error"
                    if not fresh_error and not recovering:
                        raise RuntimeError("Communication error stayed open after Cross")
                    if fresh_error:
                        recovery_deadline = now + COMMUNICATION_RECOVERY_WINDOW
                        navigator.reset_rematch()
                        data_watchdog = DataRelayWatchdog()
                        seat.press_menu("cross", 6)
                        emit("cvn_communication_error_cross", generation=policy.generation)
                    if recorder.active:
                        if video is not None:
                            video.finish()
                        path = recorder.finish("communication_error")
                        emit("cvn_match_finished", winner=None, verified=False, reason="communication_error",
                             path=str(path))
                    bout, experiment_match, match_round = None, None, 0
                    pending_public_round, public_match_id = None, None
                    next_menu = 0.0
                elif recovering:
                    if now >= next_menu:
                        navigator.step(seat.photograph(), now=now)
                        screen = health_screen = navigator.state
                        next_menu = now + MENU_PERIOD
                        if screen in {"lobby", "invite_decline", "invite_accept"}:
                            # The timed modal may consume the first Cross. Exit when the lobby is live again.
                            seat.press_menu("cross", 6)
                            emit("cvn_communication_error_exit_lobby", generation=policy.generation)
                            next_menu = now + 0.65
                        elif screen in {"main", "main_vs_human"}:
                            recovery_deadline = 0.0
                            emit("cvn_communication_error_returned_home", generation=policy.generation)
                elif active:
                    screen = "battle"
                    pending_public_round = None
                    if not recorder.active:
                        navigator.reset_rematch()
                        native_result = NativeSetResult()
                        fighters = tuple(fighter.character for fighter in battle.fighters)
                        supports = match_supports(reader)
                        path = recorder.start(policy.generation, fighters, supports,
                                              guest_us=reader.sample_us, model_sha256=digest)
                        if video is not None:
                            video.start(path)
                        if experiment:
                            match_id = path.stem.rsplit("-", 1)[1]
                            experiment_match = ExperimentRollout(args.experiment_rollout_queue, match_id,
                                                                 policy.generation, digest)
                        if arena_training_queue is not None:
                            public_match_id = path.stem.rsplit("-", 1)[1]
                            public_peer_is_indexai = known_indexai_peer(process.pid)
                        emit("cvn_match_started", generation=policy.generation, fighters=fighters, supports=supports,
                             path=str(path))
                    if bout is None:
                        seed = secrets.randbits(31)
                        bout = (ArenaCVNRound(policy, seat, seed=seed,
                                              record_public=arena_training_queue is not None) if arena else
                                policy.new_bout(seed=seed, training=experiment))
                        match_round += 1
                        if arena_training_queue is not None:
                            emit("cvn_arena_round_started", match_id=public_match_id, round_number=match_round,
                                 generation=policy.generation, sha256=digest)
                        if experiment_match is not None:
                            experiment_match.start_round(bout, reader.sample_us)
                    guest_us = reader.sample_us
                    combat_clock = bout.combat_clock if arena else None
                    if combat_clock is None:
                        if seat.pulse_active and now >= seat.release_at:
                            seat.release_pulse()
                        decision_due = now >= next_action
                    else:
                        if seat.pulse_active and combat_clock.release(guest_us):
                            held = seat.release_pulse()
                            combat_clock.released(guest_us)
                            recorder.sample(battle, held, guest_us, round_number=match_round)
                        decision_due = not seat.pulse_active and combat_clock.decide(guest_us)
                    if decision_due:
                        supports = match_supports(reader)
                        buttons = bout.act(battle, supports, seat) if arena else bout.act(battle, 0, supports, seat=0)
                        held = seat.action(buttons, now)
                        recorder.sample(battle, held, guest_us, round_number=match_round)
                        if combat_clock is None:
                            next_action = now + DECISION_SECONDS
                        else:
                            combat_clock.issued(guest_us, seat.pulse_active)
                elif ok:
                    if arena_training_queue is not None and recorder.active and phase == 4:
                        if bout is not None:
                            pending_public_round = bout
                        result = confirmed_native_result(battle.control)
                        if pending_public_round is not None and result is not None:
                            outcome, round_winner = result
                            try:
                                public_peer_is_indexai |= known_indexai_peer(process.pid)
                                if public_peer_is_indexai:
                                    emit("cvn_arena_round_skipped", reason="known_indexai_peer", round_number=match_round)
                                else:
                                    path = pending_public_round.publish(
                                        arena_training_queue, public_match_id, match_round, battle,
                                        reader.sample_us, digest, round_winner, archive=arena_training_archive,
                                    )
                                    emit("cvn_arena_round_ready", path=str(path), winner=round_winner,
                                         outcome=outcome, generation=policy.generation, round_number=match_round)
                            except RoundDeliveryPending as error:
                                emit("cvn_arena_round_deferred", reason=str(error), round_number=match_round)
                            except (OSError, ValueError, RuntimeError) as error:
                                emit("cvn_arena_round_skipped", reason=str(error), round_number=match_round)
                            pending_public_round = None
                    new_round_result = recorder.active and native_result.observe(match_round, battle)
                    if new_round_result and experiment_match is not None:
                        experiment_match.observe_result(match_round, battle, reader.sample_us)
                    if new_round_result or (bout is not None and phase is not None and phase >= 4):
                        recorder.sample(battle, None, reader.sample_us, round_number=match_round)
                        bout = None
                    if now >= next_menu and not reload_until:
                        rematch_attempts = navigator.rematch_attempts
                        screen = seat.menu(defer_result=recorder.active) if experiment else seat.menu()
                        requested_rematch = not rematch_attempts and navigator.rematch_attempts
                        if requested_rematch and not experiment:
                            emit("cvn_rematch_requested", generation=policy.generation)
                        if screen in {"lobby", "attacker"}:
                            navigator.reset_rematch()
                        health_screen = (
                            "lobby_disconnected"
                            if screen == "lobby" and not (connected and data_relay_healthy) else screen
                        )
                        if recorder.active and screen in {"network_result", "lobby", "attacker"}:
                            scoreboard_winner = result_winner(seat.frame) if screen == "network_result" else None
                            winner, reason = native_result.resolve(match_round, scoreboard_winner)
                            if reason is None:
                                reason = "result_screen" if screen == "network_result" else "returned_to_selection"
                            if video is not None:
                                video.finish()
                            path = recorder.finish(reason, winner=winner, verified=winner is not None)
                            emit("cvn_match_finished", winner=winner, verified=winner is not None, reason=reason,
                                 scoreboard_winner=scoreboard_winner, path=str(path),
                                 native_round_winners={n: sorted(winners) for n, winners in native_result.round_winners.items()})
                            if experiment_match is not None:
                                try:
                                    rollout = experiment_match.publish(winner)
                                    if rollout is not None:
                                        reload_until = time.monotonic() + EXPERIMENT_RELOAD_WAIT
                                        emit("cvn_experiment_rollout_ready", path=str(rollout), winner=winner,
                                             generation=policy.generation)
                                    else:
                                        emit("cvn_experiment_rollout_skipped", reason="incomplete or unverified set")
                                except (OSError, ValueError, RuntimeError) as error:
                                    emit("cvn_experiment_rollout_skipped", reason=str(error))
                                experiment_match = None
                            bout = None
                            match_round = 0
                            pending_public_round, public_match_id = None, None
                        if experiment and not reload_until:
                            seat.release_result()
                            if requested_rematch:
                                emit("cvn_rematch_requested", generation=policy.generation)
                        next_menu = now + MENU_PERIOD
                ready = connected and data_relay_healthy and screen == "lobby" and now >= recovery_deadline
                if ready and not lobby_ready:
                    emit("cvn_lobby_ready", server=args.server, nickname=args.nickname, generation=policy.generation)
                lobby_ready = ready
                if watchdog.expired(now, screen=health_screen, online_phase=phase if now - clock_at < 2.0 else None):
                    raise RuntimeError(f"CVN watchdog expired after {args.watchdog}s without lobby or fight progress")
                if now >= next_status:
                    atomic_json(status_path, {
                        **identity, "updated_at": time.time(), "pid": process.pid, "display": display, "screen": screen,
                        "relay_connected": connected, "data_relay_healthy": data_relay_healthy,
                        "data_relay_state": data_status, "lobby_ready": lobby_ready, "generation": policy.generation,
                        "model_sha256": digest, "recording_match": recorder.active, "policy_kind": policy_kind,
                    })
                    next_status = now + 1.0
                time.sleep(PLAY_PERIOD if active else 0.08)
        finally:
            if seat.held:
                with suppress(PPSSPPError):
                    seat.action((), time.monotonic())
            if seat.frame is not None:
                seat.frame.save(args.profile / "last-screen.png")
            atomic_json(status_path, {
                **identity, "updated_at": time.time(), "screen": "stopped",
                "relay_connected": False, "data_relay_healthy": False, "lobby_ready": False,
                "generation": policy.generation,
            })
        raise RuntimeError(f"PPSSPP exited with code {process.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "iso", "save-template", "checkpoint", "profile", "data"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--backend", choices=BACKENDS, default="VULKAN_CPU")
    parser.add_argument("--port", default=49814, type=int, metavar="PORT")
    parser.add_argument("--render-skip", default=2, type=int, choices=range(9))
    parser.add_argument("--watchdog", default=300, type=int, metavar="SECONDS")
    parser.add_argument("--server", default=CVN_PLAY_SERVER, help="CVN-compatible Ad Hoc relay hostname")
    parser.add_argument("--nickname", default="IndexAI")
    parser.add_argument("--video-directory", type=Path, help="Save an X11 video for each public CVN match")
    parser.add_argument("--arena", action="store_true", help="Load a structured arena policy and HUD reader")
    parser.add_argument("--arena-training-queue", type=Path, metavar="PATH",
                        help="Sample Arena V2 actions and export each confirmed local CVN round")
    parser.add_argument("--arena-training-archive", type=Path, metavar="PATH",
                        help="Retain verified public training tensors before publishing them to the learner queue")
    parser.add_argument("--experiment-checkpoint", type=Path, help="Separate checkpoint for stochastic experimental play")
    parser.add_argument("--experiment-rollout-queue", type=Path, help="Publish one AI-only training rollout per verified set")
    args = parser.parse_args()
    if args.watchdog < 1:
        parser.error("--watchdog must be positive")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not re.fullmatch(r"[A-Za-z0-9.:_-]+", args.server):
        parser.error("--server requires a hostname or IP address")
    if (not args.nickname.strip() or not args.nickname.isprintable()
            or len(args.nickname.encode("utf-8")) > 127):
        parser.error("--nickname must contain 1 to 127 printable UTF-8 bytes")
    if bool(args.experiment_checkpoint) != bool(args.experiment_rollout_queue):
        parser.error("Supply --experiment-checkpoint and --experiment-rollout-queue together")
    if args.arena and args.experiment_checkpoint is not None:
        parser.error("The existing CVN experiment only supports legacy policies")
    if args.arena_training_queue is not None and not args.arena:
        parser.error("--arena-training-queue requires --arena")
    for name in ("exe", "iso", "save_template", "checkpoint", "profile", "data"):
        setattr(args, name, getattr(args, name).resolve())
    if args.video_directory is not None:
        args.video_directory = args.video_directory.resolve()
    if args.arena_training_queue is not None:
        args.arena_training_queue = args.arena_training_queue.resolve()
        if args.arena_training_queue in (args.profile, args.data):
            parser.error("The Arena training queue must differ from --profile and --data")
    if args.arena_training_archive is not None:
        args.arena_training_archive = args.arena_training_archive.resolve()
        if args.arena_training_queue is None or args.arena_training_archive == args.arena_training_queue:
            parser.error("--arena-training-archive requires a separate --arena-training-queue")
    if args.experiment_checkpoint is not None:
        args.experiment_checkpoint = args.experiment_checkpoint.resolve()
        args.experiment_rollout_queue = args.experiment_rollout_queue.resolve()
        if args.experiment_checkpoint == args.checkpoint:
            parser.error("The experimental checkpoint must differ from --checkpoint")
        if args.experiment_rollout_queue in (args.profile, args.data):
            parser.error("The experimental queue must differ from --profile and --data")
    import fcntl

    args.profile.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(0))
    with (args.profile / "client.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
