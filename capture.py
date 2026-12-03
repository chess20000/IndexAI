"""Capture fresh frames from one PPSSPP window, even when it lacks focus."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from threading import Condition
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from windows_capture import CaptureControl, Frame as NativeFrame, InternalCaptureControl

DWMWA_EXTENDED_FRAME_BOUNDS = 9
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4


@dataclass(frozen=True, slots=True)
class Frame:
    bgr: np.ndarray
    # Windows Graphics Capture and perf_counter() use QueryPerformanceCounter.
    captured_at: float
    sequence: int


class WindowCapture:
    """A single-consumer stream of the target HWND's client area."""

    def __init__(self, hwnd: int) -> None:
        if hwnd <= 0:
            raise ValueError("A valid Windows window handle is required")
        self.hwnd = hwnd
        self._condition = Condition()
        self._control: CaptureControl | None = None
        self._active = False
        self._pending: Frame | None = None
        self._timestamp = -1
        self._sequence = 0

    def start(self) -> None:
        if self._control is not None:
            raise RuntimeError("The capture session is already started")

        import cv2
        from windows_capture import WindowsCapture

        capture = WindowsCapture(cursor_capture=False, draw_border=False, window_hwnd=self.hwnd)
        hwnd = wintypes.HWND(self.hwnd)
        user32 = ctypes.windll.user32
        dwmapi = ctypes.windll.dwmapi
        set_thread_dpi = user32.SetThreadDpiAwarenessContext
        set_thread_dpi.argtypes = [ctypes.c_void_p]
        set_thread_dpi.restype = ctypes.c_void_p

        @capture.event
        def on_frame_arrived(frame: NativeFrame, _control: InternalCaptureControl) -> None:
            captured_at = min(frame.timespan / 10_000_000, perf_counter())
            rect = wintypes.RECT()
            client = wintypes.RECT()
            origin = wintypes.POINT()
            bounds_ok = dwmapi.DwmGetWindowAttribute(
                hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)
            ) == 0
            # WGC and DWM deliver physical pixels. Ask User32 for the same coordinates.
            original_dpi = set_thread_dpi(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
            try:
                client_ok = user32.GetClientRect(hwnd, ctypes.byref(client)) and user32.ClientToScreen(
                    hwnd, ctypes.byref(origin)
                )
            finally:
                if original_dpi:
                    set_thread_dpi(original_dpi)
            x, y = origin.x - rect.left, origin.y - rect.top
            end_x, end_y = x + client.right, y + client.bottom
            if not bounds_ok or not client_ok or not (
                0 <= x < end_x <= frame.width and 0 <= y < end_y <= frame.height
            ):
                return
            if rect.right - rect.left != frame.width or rect.bottom - rect.top != frame.height:
                # The window may have resized between capture and the bounds query.
                return
            bgr = cv2.cvtColor(frame.frame_buffer[y:end_y, x:end_x], cv2.COLOR_BGRA2BGR)
            with self._condition:
                if not self._active or frame.timespan <= self._timestamp:
                    return
                self._timestamp = frame.timespan
                self._sequence += 1
                self._pending = Frame(bgr, captured_at, self._sequence)
                self._condition.notify()

        @capture.event
        def on_closed() -> None:
            with self._condition:
                self._active = False
                self._pending = None
                self._condition.notify_all()

        with self._condition:
            self._active = True
            self._timestamp = -1
        try:
            self._control = capture.start_free_threaded()
        except Exception:
            on_closed()
            raise

    def grab(self, timeout: float = 1.0, *, max_age: float = 0.25) -> Frame | None:
        """Return a new frame, or None on timeout, staleness, or window closure."""
        deadline = perf_counter() + timeout
        with self._condition:
            while self._active:
                if self._pending is not None:
                    frame, self._pending = self._pending, None
                    if perf_counter() - frame.captured_at <= max_age:
                        return frame
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
        return None

    def close(self) -> None:
        with self._condition:
            self._active = False
            self._pending = None
            self._condition.notify_all()
        control, self._control = self._control, None
        if control is not None:
            control.stop()

    def __enter__(self) -> WindowCapture:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
