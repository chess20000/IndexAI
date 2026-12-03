"""Record the public nickname of the connected CVN opponent without restarting PPSSPP."""

import hashlib
import json
import os
import re
import struct
import subprocess
import time
from functools import lru_cache
from pathlib import Path


_MATCH = re.compile(r"cvn-\d{8}T\d{12}Z-([0-9a-f]{32})\.jsonl")
# These host addresses and packed structures belong to the deployed x86-64 executable.
_EMULATOR_SHA256 = "d2411d17ee909241bf83886fa83227aabc76e34201fd5f6a7a159532aca5b4c8"
_SOCKETS = 0x01F33960
_PEERS = 0x01F343E0
_SOCKET_TABLE = struct.Struct("<255Q")
_POINTER = struct.Struct("<Q")
_PTP_SOCKET = 2
_PTP_ESTABLISHED = 4


@lru_cache(maxsize=4)
def _executable_sha256(executable: Path, identity: tuple[int, ...]) -> str:
    with executable.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _connected_peer(read) -> tuple[bytes, str] | None:
    connected = set()
    for address in _SOCKET_TABLE.unpack(read(_SOCKET_TABLE.size, _SOCKETS)):
        if address:
            socket = read(93, address)
            sock_type, = struct.unpack_from("<i", socket)
            if sock_type == _PTP_SOCKET and struct.unpack_from("<i", socket, 89)[0] == _PTP_ESTABLISHED:
                connected.add(socket[71:77])
    if len(connected) != 1:
        return None
    peer_address, = connected
    if peer_address in (b"\0" * 6, b"\xff" * 6):
        return None

    address, = _POINTER.unpack(read(_POINTER.size, _PEERS))
    for _ in range(256):
        if not address:
            break
        peer = read(156, address)
        if peer[136:142] == peer_address and struct.unpack_from("<Q", peer, 148)[0]:
            raw_name, separator, _ = peer[8:136].partition(b"\0")
            name = raw_name.decode("utf-8", errors="replace")
            if separator and "\ufffd" not in name and name.strip() and name.isprintable():
                return peer_address, name
        address, = _POINTER.unpack_from(peer)
    return None


def read_nickname(pid: int, own_nickname: str) -> str | None:
    executable = Path(f"/proc/{pid}/exe")
    info = executable.stat()
    identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    if _executable_sha256(executable, identity) != _EMULATOR_SHA256:
        return None
    with open(f"/proc/{pid}/mem", "rb", buffering=0) as memory:
        first = _connected_peer(lambda size, address: os.pread(memory.fileno(), size, address))
        second = _connected_peer(lambda size, address: os.pread(memory.fileno(), size, address))
    if first is not None and first == second and first[1] != own_nickname:
        return first[1]
    return None


def _nickname_for_match(match: Path, status_file: Path) -> str | None:
    partial = match.with_suffix(".jsonl.partial")
    for _ in range(4):
        try:
            with partial.open(encoding="utf-8") as stream:
                start = json.loads(stream.readline())
            status = json.loads(status_file.read_text(encoding="utf-8"))
            if start["run_id"] == status["run_id"] and type(status["pid"]) is int:
                name = read_nickname(status["pid"], status["nickname"])
                if name is not None and partial.exists():
                    return name
        except (OSError, KeyError, ValueError, struct.error):
            pass
        time.sleep(0.2)
    return None


def main() -> None:
    cvn = Path("cvn").resolve()
    matches = cvn / "public-matches"
    status_file = cvn / "client" / "status.json"
    command = ["journalctl", "--user", "-u", "indexai-cvn.service", "-n", "0", "-f", "-o", "cat", "--no-pager"]
    fd = os.open(cvn / "opponents.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8", buffering=1) as output:
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding="utf-8") as journal:
            print("Watching new CVN matches for connected opponent nicknames", flush=True)
            for line in journal.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict) or event.get("event") != "cvn_match_started":
                    continue
                if not isinstance(event.get("path"), str):
                    continue
                match = Path(event["path"])
                identifier = _MATCH.fullmatch(match.name)
                if match.parent != matches or identifier is None:
                    continue
                nickname = _nickname_for_match(match, status_file)
                output.write(json.dumps({"match_id": identifier[1], "at": event["at"],
                                         "opponent_nickname": nickname}, ensure_ascii=False) + "\n")
    raise RuntimeError("CVN journal stream ended")


if __name__ == "__main__":
    main()
