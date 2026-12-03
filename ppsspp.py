"""Launch an isolated PPSSPP profile and access its local debugger."""

import base64
import json
import re
import secrets
import subprocess
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import websocket


PSP_BUTTONS = frozenset({
    "cross", "circle", "triangle", "square", "up", "down", "left", "right",
    "start", "select", "ltrigger", "rtrigger",
})
CVN_PLAY_SERVER = "cvn-play.top"


class PPSSPPError(RuntimeError):
    """A PPSSPP debugger request or connection failed."""


class PPSSPPReadManyTimeout(PPSSPPError):
    """Timed out receiving replies to a fully sent memory.read batch."""


def wait_guest_clock(client, target: int, *, exact: bool) -> int:
    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        status = client.request("cpu.status")
        now = int(status["us"])
        if now + 2 >= target and (not exact or status["stepping"]):
            return now
        time.sleep(0.002)
    raise PPSSPPError(f"Emulated clock did not reach {target} us")


class PPSSPPClient:
    """One synchronous debugger connection for an emulator on this computer."""

    def __init__(self, port: int, *, timeout: float = 2.0):
        if not 1 <= port <= 65535:
            raise ValueError("Debugger port must be between 1 and 65535")
        if timeout <= 0:
            raise ValueError("Debugger timeout must be positive")
        self.timeout = timeout
        self._ticket = 0
        self._held: set[str] = set()
        self._analog_active = False
        self._memory_batch_enabled = True
        try:
            self._ws = websocket.create_connection(
                f"ws://127.0.0.1:{port}/debugger",
                timeout=timeout,
                subprotocols=["debugger.ppsspp.org"],
                suppress_origin=True,
                http_no_proxy=["127.0.0.1"],
            )
        except (OSError, websocket.WebSocketException) as exc:
            raise PPSSPPError(f"Cannot connect to PPSSPP debugger on port {port}: {exc}") from exc

    def __enter__(self) -> "PPSSPPClient":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def request(self, event: str, *, _timeout: float | None = None, **params: Any) -> dict[str, Any]:
        self._ticket += 1
        ticket = self._ticket
        timeout = self.timeout if _timeout is None else _timeout
        deadline = time.monotonic() + timeout
        self._ws.settimeout(timeout)
        try:
            self._ws.send(json.dumps({**params, "event": event, "ticket": ticket}))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                self._ws.settimeout(remaining)
                payload = self._ws.recv()
                if not payload:
                    raise PPSSPPError(f"PPSSPP disconnected while waiting for {event}")
                reply = json.loads(payload)
                if not isinstance(reply, dict) or reply.get("ticket") != ticket:
                    continue
                if reply.get("event") == "error":
                    raise PPSSPPError(f"{event}: {reply.get('message', 'unknown error')}")
                if reply.get("event") == event:
                    return reply
        except (TimeoutError, websocket.WebSocketTimeoutException) as exc:
            raise PPSSPPError(f"Timed out waiting for {event}") from exc
        except (OSError, ValueError, websocket.WebSocketException) as exc:
            raise PPSSPPError(f"{event}: {exc}") from exc

    def version(self) -> dict[str, Any]:
        return self.request("version", name="Index PSP AI", version="0.1")

    def status(self) -> dict[str, Any]:
        return self.request("game.status")

    def set_stepping(self, enabled: bool) -> int:
        """Pause or resume the local guest and return its confirmed clock in microseconds."""
        state = self.request("cpu.status")
        if state["stepping"] == enabled:
            return int(state["us"])
        event = "cpu.stepping" if enabled else "cpu.resume"
        try:
            # These transitions broadcast their state without replying to a ticket.
            self._ws.send(json.dumps({"event": event}))
        except (OSError, websocket.WebSocketException) as exc:
            raise PPSSPPError(f"{event}: {exc}") from exc
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            state = self.request("cpu.status")
            if state["stepping"] == enabled:
                return int(state["us"])
            time.sleep(0.002)
        raise PPSSPPError(f"CPU did not enter the state requested by {event}")

    def read_bytes(self, address: int, size: int) -> bytes:
        reply = self.request("memory.read", address=address, size=size)
        return self._read_payload(reply, size)

    @staticmethod
    def _read_payload(reply: dict[str, Any], size: int) -> bytes:
        try:
            data = base64.b64decode(reply["base64"], validate=True)
        except (KeyError, TypeError, ValueError) as exc:
            raise PPSSPPError("Invalid memory.read response") from exc
        if len(data) != size:
            raise PPSSPPError(f"Expected {size} bytes from memory.read, got {len(data)}")
        return data

    def read_batch(
        self, reads: Iterable[tuple[int, tuple[int, ...], int]],
    ) -> tuple[int, int, tuple[bytes | None, ...]] | None:
        """Read direct and pointer-relative telemetry in one emulator dispatch."""
        if not self._memory_batch_enabled:
            return None
        paths = tuple(reads)
        try:
            reply = self.request("memory.readBatch", reads=[
                {"address": address, "offsets": offsets, "size": size} for address, offsets, size in paths
            ])
        except PPSSPPError as exc:
            if str(exc) != "memory.readBatch: Bad message: unknown event":
                raise
            self._memory_batch_enabled = False
            return None
        stamp, vblank, results = reply.get("us"), reply.get("vcount"), reply.get("base64")
        if (
            type(stamp) not in (int, float) or not 0 <= stamp <= 2**53 - 1 or int(stamp) != stamp
            or type(vblank) is not int or not 0 <= vblank < 2**32
            or type(results) is not list or len(results) != len(paths)
        ):
            raise PPSSPPError("Invalid memory.readBatch response")
        return int(stamp), vblank, tuple(
            None if raw is None else self._read_payload({"base64": raw}, size)
            for raw, (_, _, size) in zip(results, paths, strict=True)
        )

    def read_many(self, requests: Iterable[tuple[int, int]]) -> tuple[bytes, ...]:
        """Pipeline independent local memory reads and return them in request order."""
        reads = tuple(requests)
        if len(reads) <= 1:
            return tuple(self.read_bytes(address, size) for address, size in reads)
        pending = {}
        replies: dict[int, bytes] = {}
        deadline = time.monotonic() + self.timeout
        self._ws.settimeout(self.timeout)
        try:
            for index, (address, size) in enumerate(reads):
                self._ticket += 1
                pending[self._ticket] = index, size
                self._ws.send(json.dumps({"event": "memory.read", "ticket": self._ticket, "address": address, "size": size}))
        except (TimeoutError, websocket.WebSocketTimeoutException) as exc:
            # An interrupted send may leave a partial frame on the connection.
            raise PPSSPPError("Timed out sending memory.read batch") from exc
        except (OSError, ValueError, websocket.WebSocketException) as exc:
            raise PPSSPPError(f"memory.read batch: {exc}") from exc
        try:
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                self._ws.settimeout(remaining)
                payload = self._ws.recv()
                if not payload:
                    raise PPSSPPError("PPSSPP disconnected while waiting for memory.read batch")
                reply = json.loads(payload)
                if not isinstance(reply, dict):
                    continue
                ticket = reply.get("ticket")
                if type(ticket) is not int or ticket not in pending:
                    continue
                event = reply.get("event")
                if event == "error":
                    raise PPSSPPError(f"memory.read: {reply.get('message', 'unknown error')}")
                if event == "memory.read":
                    index, size = pending.pop(ticket)
                    replies[index] = self._read_payload(reply, size)
        except (TimeoutError, websocket.WebSocketTimeoutException) as exc:
            raise PPSSPPReadManyTimeout("Timed out waiting for memory.read batch") from exc
        except (OSError, ValueError, websocket.WebSocketException) as exc:
            raise PPSSPPError(f"memory.read batch: {exc}") from exc
        return tuple(replies[index] for index in range(len(reads)))

    def screenshot(self) -> bytes:
        """Read a debugger PNG while the emulator is stepping."""
        reply = self.request("gpu.buffer.screenshot", type="uri")
        prefix = "data:image/png;base64,"
        uri = reply.get("uri", "")
        if not isinstance(uri, str) or not uri.startswith(prefix):
            raise PPSSPPError("PPSSPP did not return a PNG screenshot")
        try:
            return base64.b64decode(uri[len(prefix):], validate=True)
        except ValueError as exc:
            raise PPSSPPError("Invalid screenshot payload") from exc

    def press(self, button: str, duration: int = 1, *, wait: bool = True) -> None:
        if button not in PSP_BUTTONS:
            raise ValueError(f"Unknown PSP button {button!r}")
        if not 1 <= duration <= 600:
            raise ValueError("Press duration must be between 1 and 600 vblanks")
        if not wait:
            try:
                self._ws.send(json.dumps({"event": "input.buttons.press", "button": button, "duration": duration}))
            except (OSError, websocket.WebSocketException) as exc:
                raise PPSSPPError(f"input.buttons.press: {exc}") from exc
            return
        self.request(
            "input.buttons.press",
            button=button,
            duration=duration,
            _timeout=self.timeout + duration / 30,
        )

    def set_buttons(self, buttons: Mapping[str, bool]) -> None:
        if any(
            button not in PSP_BUTTONS or not isinstance(pressed, bool)
            for button, pressed in buttons.items()
        ):
            raise ValueError("Expected PSP button names mapped to true or false")
        # Track the requested presses before sending so a lost reply can still be cleaned up.
        self._held.update(button for button, pressed in buttons.items() if pressed)
        self.request("input.buttons.send", buttons=dict(buttons))
        self._held.difference_update(button for button, pressed in buttons.items() if not pressed)

    def set_analog(self, x: float, y: float) -> None:
        if not (-1 <= x <= 1 and -1 <= y <= 1):
            raise ValueError("Analog axes must be between -1 and 1")
        if x != 0 or y != 0:
            self._analog_active = True
        self.request("input.analog.send", x=x, y=y)
        self._analog_active = x != 0 or y != 0

    def neutral(self) -> None:
        try:
            if self._held:
                self.set_buttons(dict.fromkeys(self._held, False))
        finally:
            if self._analog_active:
                self.set_analog(0, 0)

    def close(self) -> None:
        if self._ws.connected:
            try:
                self.neutral()
            except PPSSPPError:
                pass
            finally:
                self._ws.close(timeout=0.3)


def launch(
    exe: str | Path,
    iso: str | Path,
    profile_dir: str | Path,
    *,
    nickname: str,
    adhoc_server: str = "localhost",
    host: bool = False,
    debugger_port: int | None = None,
    port_offset: int = 10000,
    sound: bool = False,
    network: bool = True,
    window_size: tuple[int, int] | None = None,
    frame_skip: int = 0,
    graphics_backend: str = "DIRECT3D11",
    debugger_input_only: bool = False,
    detached: bool = False,
) -> subprocess.Popen:
    """Boot the supplied game with a dedicated config and memstick directory."""
    exe = Path(exe).resolve(strict=True)
    iso = Path(iso).resolve(strict=True)
    if not exe.is_file() or not iso.is_file():
        raise ValueError("Pass an emulator executable and a PSP game image file")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{3,16}", nickname):
        raise ValueError("Nickname must contain 3–16 ASCII letters, digits, underscores or hyphens")
    if not re.fullmatch(r"[a-zA-Z0-9.:-]+", adhoc_server):
        raise ValueError("Invalid Ad Hoc server address")
    if debugger_port is not None and not 1 <= debugger_port <= 65535:
        raise ValueError("Debugger port must be between 1 and 65535")
    if not 0 <= port_offset <= 65535:
        raise ValueError("Port offset must be between 0 and 65535")
    if host and not network:
        raise ValueError("Ad Hoc hosting requires networking")
    if not 0 <= frame_skip <= 8:
        raise ValueError("PPSSPP frame skip must be between 0 and 8")
    if graphics_backend not in {"DIRECT3D11", "VULKAN"}:
        raise ValueError("Unsupported PPSSPP graphics backend")

    profile = Path(profile_dir).resolve()
    profile.mkdir(parents=True, exist_ok=True)
    config = profile / "ppsspp.ini"
    controls = profile / "controls.ini"
    if debugger_input_only:
        controls = profile / "debugger-controls.ini"
        # An empty mapping section also removes PPSSPP's default gamepad shortcuts.
        controls.write_text("[ControlMapping]\n", encoding="utf-8")
    cvn_play = adhoc_server.lower().rstrip(".") == CVN_PLAY_SERVER
    window_settings = ""
    if window_size is not None:
        width, height = window_size
        window_settings = f"WindowWidth = {width}\nWindowHeight = {height}\n"
    mac_setting = ""
    if cvn_play:
        # Keep this public relay identity when a secondary instance skips config saves.
        previous = config.read_text(encoding="utf-8-sig") if config.exists() else ""
        mac = re.search(
            r"^MacAddress[ \t]*=[ \t]*((?:[0-9a-f]{2}:){5}[0-9a-f]{2})[ \t]*$",
            previous,
            re.M | re.I,
        )
        address = mac.group(1) if mac else "02:" + secrets.token_bytes(5).hex(":")
        mac_setting = f"MacAddress = {address}\n"
    # Keep the generated settings separate from PPSSPP's persistent memstick and controller files.
    config.write_text(
        "[General]\n"
        "PauseOnLostFocus = False\n"
        "RemoteShareOnStartup = False\n"
        "RemoteDebuggerOnStartup = False\n"
        "ReportingHost =\n"
        f"{window_settings}"
        "[Graphics]\n"
        f"GraphicsBackend = {graphics_backend}\n"
        "InternalResolution = 1\n"
        f"FrameSkip = {frame_skip}\n"
        "AutoFrameSkip = False\n"
        "[Network]\n"
        f"EnableWlan = {'True' if network else 'False'}\n"
        f"EnableAdhocServer = {'True' if host else 'False'}\n"
        f"proAdhocServer = {adhoc_server}\n"
        f"AdhocServerRelayMode = {1 if cvn_play else 0}\n"
        "EnableUPnP = False\n"
        f"PortOffset = {port_offset}\n"
        "[SystemParam]\n"
        f"NickName = {nickname}\n"
        f"{mac_setting}MemStickSize = 1\n"
        "[Sound]\n"
        f"Enable = {'True' if sound else 'False'}\n",
        encoding="utf-8",
    )
    args = [
        str(exe),
        str(iso),
        f"--memstick={profile / 'memstick'}",
        f"--config={config}",
        f"--controlconfig={controls}",
        f"--log={profile / 'ppsspp.log'}",
    ]
    if debugger_port is not None:
        args.append(f"--debugger={debugger_port}")
    return subprocess.Popen(args, cwd=exe.parent, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if detached else 0)
