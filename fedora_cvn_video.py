"""Save one CVN video per native match using the client's existing Xvfb display."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from fedora_match_record import Recording, start_x11_capture
from fedora_selfplay import emit


class CVNMatchVideo:
    def __init__(self, directory: Path, display: str, profile: Path):
        self.directory = directory
        self.display = display
        self.profile = profile
        self._active = None
        self._finalizer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cvn-video")

    def start(self, match_path: Path):
        final = self.directory / f"{match_path.stem}.mp4"
        pending = self.directory / f".{match_path.stem}.partial.mp4"
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            process = start_x11_capture(self.display, pending)
        except OSError as error:
            emit("cvn_video_failed", path=str(final), reason=str(error))
            return
        self._active = Recording(self.profile, time.time(), final, pending, process, minimum_duration=0)
        emit("cvn_video_started", path=str(final), display=self.display)

    def finish(self):
        capture, self._active = self._active, None
        if capture is None:
            return
        try:
            capture.request_stop()
        except OSError as error:
            emit("cvn_video_failed", path=str(capture.final), reason=str(error))
        self._finalizer.submit(capture.finish)

    def close(self):
        self.finish()
        self._finalizer.shutdown(wait=True)
