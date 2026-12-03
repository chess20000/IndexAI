"""Supervise the public IndexAI client independently of its emulator control loop."""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time

from fedora_cvn_directory import public_lobby_presence


POLL_SECONDS = 5
PUBLIC_INTERVAL = 15
BOOT_GRACE = 90
HEALTHY_RESET = 180


def read_json(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data) + "\n")
    pending.replace(path)


def event(name, **details):
    print(json.dumps({"event": name, **details}), flush=True)


def notify(message):
    address = os.environ.get("NOTIFY_SOCKET")
    if address:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            sender.sendto(message.encode(), "\0" + address[1:] if address.startswith("@") else address)


@dataclass(frozen=True)
class Snapshot:
    invocation: str
    mode: str
    delay: int = 0


def service_state(unit):
    result = subprocess.run(
        ["systemctl", "--user", "show", unit, "-p", "ActiveState", "-p", "SubState",
         "-p", "InvocationID", "-p", "ActiveEnterTimestampMonotonic", "-p", "ControlGroup"],
        capture_output=True, text=True, timeout=5, check=True,
    )
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def owns_pid(pid, group):
    if type(pid) is not int or pid <= 0 or not group:
        return False
    try:
        return any(line == f"0::{group}" or line.startswith(f"0::{group}/")
                   for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines())
    except FileNotFoundError:
        return False


def recording_advancing(matches, wall):
    for path in matches.glob("cvn-*.jsonl.partial"):
        try:
            if -5 <= wall - path.stat().st_mtime <= 25:
                return True
        except FileNotFoundError:
            continue
    return False


def snapshot(unit, status_path, matches):
    service = service_state(unit)
    invocation = service.get("InvocationID", "")
    state = service.get("ActiveState")
    if state in ("inactive", "failed"):
        return Snapshot(invocation, "client_down", 20)
    if state != "active" or service.get("SubState") != "running":
        return Snapshot(invocation, "systemd_transition")

    now = time.monotonic()
    wall = time.time()
    age = now - int(service["ActiveEnterTimestampMonotonic"]) / 1e6
    status = read_json(status_path)
    updated = status.get("updated_at")
    fresh = (type(updated) in (float, int) and math.isfinite(updated) and -5 <= wall - updated <= 20
             and owns_pid(status.get("pid"), service.get("ControlGroup")))
    if fresh:
        if status.get("recording_match") is True and status.get("screen") == "battle":
            if recording_advancing(matches, wall):
                return Snapshot(invocation, "playing")
            return Snapshot(invocation, "match_log_stalled", 100)
        if status.get("screen") == "lobby" and not status.get("recording_match"):
            if status.get("lobby_ready") and status.get("relay_connected") and status.get("data_relay_healthy"):
                return Snapshot(invocation, "lobby")
            if age >= BOOT_GRACE:
                return Snapshot(invocation, "lobby_relay_unhealthy", 35)
    if age < BOOT_GRACE:
        return Snapshot(invocation, "booting")
    if not fresh:
        return Snapshot(invocation, "heartbeat_stale", 60)
    # Normal invitations, selection and result navigation also pass here.
    return Snapshot(invocation, "away_from_lobby", 180)


class Monitor:
    def __init__(self):
        self.invocation = None
        self.mode = None
        self.since = 0
        self.next_public = 0
        self.first_absent = None
        self.absences = 0
        self.listed = None

    def observe(self, current, now, probe):
        if (current.invocation, current.mode) != (self.invocation, self.mode):
            self.invocation, self.mode, self.since = current.invocation, current.mode, now
            self.next_public, self.first_absent, self.absences, self.listed = 0, None, 0, None
        if current.mode != "lobby":
            return current.mode if current.delay and now - self.since >= current.delay else None
        if now >= self.next_public:
            self.listed = probe()
            self.next_public = now + PUBLIC_INTERVAL
            if self.listed is False:
                if self.first_absent is None:
                    self.first_absent = now
                self.absences += 1
            else:
                # An unavailable directory provides no evidence that the game is absent.
                self.first_absent, self.absences = None, 0
        if self.absences >= 4 and now - self.first_absent >= 60:
            return "missing_from_public_lobby"
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", default="indexai-cvn.service")
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--nickname", default="IndexAI")
    args = parser.parse_args()
    args.state_dir.mkdir(parents=True, exist_ok=True)
    ledger = args.state_dir / "recovery.json"
    record = read_json(ledger)
    failures = int(record.get("failures", 0))
    next_recovery = min(float(record.get("next_recovery", 0)), time.time() + 600)
    monitor = Monitor()
    healthy_since = None
    notify("READY=1")
    while True:
        try:
            current = snapshot(args.unit, args.status, args.matches)
            now = time.monotonic()
            reason = monitor.observe(current, now, lambda: public_lobby_presence(args.nickname))
            healthy = current.mode == "playing" or (current.mode == "lobby" and monitor.listed is True)
            if healthy:
                if healthy_since is None:
                    healthy_since = now
                if failures and now - healthy_since >= HEALTHY_RESET:
                    failures, next_recovery = 0, 0
                    write_json(ledger, {"failures": 0, "next_recovery": 0})
            else:
                healthy_since = None
            if reason and time.time() >= next_recovery:
                # Check the invocation and screen again after the network request.
                if snapshot(args.unit, args.status, args.matches) == current:
                    failures += 1
                    next_recovery = time.time() + min(600, 90 * 2 ** min(failures - 1, 3))
                    write_json(ledger, {"failures": failures, "next_recovery": next_recovery,
                                        "at": time.time(), "reason": reason})
                    command = "start" if current.mode == "client_down" else "try-restart"
                    event("cvn_guard_recovery", command=command, reason=reason, failures=failures)
                    subprocess.run(["systemctl", "--user", "--no-block", command, args.unit],
                                   check=True, timeout=5)
                    monitor = Monitor()
            write_json(args.state_dir / "status.json", {
                "at": time.time(), "unit": args.unit, "mode": current.mode, "invocation": current.invocation,
                "public_listed": monitor.listed, "consecutive_absences": monitor.absences,
                "recovery_allowed_after": next_recovery,
            })
            notify("WATCHDOG=1\nSTATUS=" + current.mode)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            event("cvn_guard_probe_error", reason=str(error))
            # Stay live across temporary systemd/IO failures; the next sample retries.
            notify("WATCHDOG=1\nSTATUS=retrying health check")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
