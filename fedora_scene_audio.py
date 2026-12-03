"""Collect a bounded stereo PCM window from a Fedora seat's SDL disk FIFO."""

import os
from pathlib import Path
import select
from threading import Event, Thread
from time import monotonic

import numpy as np
import torch


SAMPLE_RATE = 44_100
CHANNELS = 2
PCM_DTYPE = np.dtype("<i2")
BYTES_PER_FRAME = CHANNELS * PCM_DTYPE.itemsize


class AudioCapture:
    """Drain interleaved 44.1 kHz S16LE into a rolling window of stereo frames.

    Enter before starting the SDL writer. Close after stopping the writer to
    avoid breaking its FIFO output. Closing clears the window and removes the
    FIFO. It does not stop the writer. A snapshot can outlive this context.
    """

    def __init__(self, path: str | os.PathLike[str], samples: int = 4096):
        self.path = Path(path)
        if not self.path.is_absolute():
            raise ValueError("SDL audio FIFO requires an absolute path")
        if not isinstance(samples, int) or samples < 1:
            raise ValueError("Audio window must contain a positive number of stereo frames")
        self._window_bytes = samples * BYTES_PER_FRAME
        self._latest = b"", 0.0
        self._stop = Event()
        self._fd = None
        self._thread = None

    def __enter__(self):
        if self._fd is not None:
            raise RuntimeError("Audio capture is already open")
        os.mkfifo(self.path, mode=0o600)
        fd = None
        try:
            # Linux allows a FIFO opened read/write to stay ready across writer opens.
            fd = os.open(self.path, os.O_RDWR | os.O_NONBLOCK)
            self._stop.clear()
            thread = Thread(target=self._drain, args=(fd,), name="scene-audio", daemon=True)
            thread.start()
        except BaseException:
            if fd is not None:
                os.close(fd)
            self.path.unlink(missing_ok=True)
            raise
        self._fd = fd
        self._thread = thread
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self.close()

    def _drain(self, fd: int):
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        partial = b""
        while not self._stop.is_set():
            if not poller.poll(50):
                continue
            try:
                packet = partial + os.read(fd, 65_536)
            except BlockingIOError:
                continue
            complete = len(packet) - len(packet) % BYTES_PER_FRAME
            partial = packet[complete:]
            if complete:
                window, _ = self._latest
                self._latest = (window + packet[:complete])[-self._window_bytes:], monotonic()

    def snapshot(self, *, max_age: float | None = None) -> torch.Tensor | None:
        """Return an independent CPU int16 tensor [channel, time], oldest first."""
        window, captured_at = self._latest
        if len(window) < self._window_bytes or (max_age is not None and monotonic() - captured_at > max_age):
            return None
        interleaved = np.frombuffer(window, dtype=PCM_DTYPE).reshape(-1, CHANNELS)
        return torch.from_numpy(np.array(interleaved.T, dtype=np.int16, order="C", copy=True))

    def close(self):
        """Stop draining, clear samples, and unlink the FIFO created on entry."""
        if self._fd is None:
            return
        self._stop.set()
        self._thread.join()
        os.close(self._fd)
        self._fd = None
        self._thread = None
        self._latest = b"", 0.0
        self.path.unlink(missing_ok=True)
