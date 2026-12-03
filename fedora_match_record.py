"""Record one player's view of the next native self-play round on a timer."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

from fedora_selfplay import atomic_json, emit


MIN_FREE_BYTES = 2 * 1024**3


@dataclass
class PairLog:
    pid: int
    offset: int = 0
    display: str | None = None

    def read(self, path):
        try:
            with path.open("rb") as log:
                log.seek(self.offset)
                while (line := log.readline()).endswith(b"\n"):
                    self.offset = log.tell()
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if event.get("event") == "seat_booted" and event.get("seat") == 0:
                        display = event["display"]
                        if display.startswith(":") and display[1:].isdigit():
                            self.display = display
                    elif event.get("event") in {"match_started", "match_finished"}:
                        yield event
        except FileNotFoundError:
            return


@dataclass
class Recording:
    pair: Path
    started: float
    final: Path
    temporary: Path
    process: subprocess.Popen

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
        try:
            self.process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3)

    def discard(self):
        self.stop()
        self.temporary.unlink(missing_ok=True)

    def finish(self):
        self.stop()
        try:
            metadata = subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration",
                "-of", "csv=p=0", str(self.temporary),
            ], text=True, timeout=6)
            duration = float(metadata.strip())
            if duration < 1:
                raise ValueError("video too short")
            self.temporary.replace(self.final)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.temporary.unlink(missing_ok=True)
            emit("recording_failed", pair=self.pair.name, reason=str(error))
            return False
        emit("recording_saved", path=str(self.final), pair=self.pair.name, seconds=round(duration, 2))
        return True


def start_recording(output, pair, source, event):
    started = event["at"]
    stamp = datetime.fromtimestamp(started).astimezone().strftime("%Y%m%d-%H%M%S-%f")
    label = f"{stamp}_{pair.name}_gen-{event['generation']:05d}_round-{event['round']:02d}_p1"
    final = output / f"{label}.mp4"
    temporary = output / f".{label}.partial.mp4"
    command = [
        "nsenter", "-t", str(source.pid), "-U", "-n", "--preserve-credentials", "--",
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "x11grab", "-draw_mouse", "0", "-video_size", "480x272", "-framerate", "15",
        "-probesize", "32", "-analyzeduration", "0",
        "-i", f"{source.display}.0", "-an", "-t", "180", "-filter_threads", "1",
        "-c:v", "libopenh264", "-pix_fmt", "yuv420p", "-threads", "1", "-b:v", "480k", "-g", "30",
        "-movflags", "+faststart", str(temporary),
    ]
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    emit("recording_started", pair=pair.name, round=event["round"], generation=event["generation"],
         delay_seconds=round(time.time() - started, 2))
    return Recording(pair, started, final, temporary, process)


def supervise(run, output, interval):
    state_path = output / ".schedule.json"
    due = time.time()
    if state_path.exists():
        due = max(due, json.loads(state_path.read_text(encoding="utf-8"))["next_due"])
    sources = {}
    recording = None
    try:
        while True:
            try:
                status = json.loads((run / "status.json").read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                status = {"lanes": []}
            live = {Path(lane["path"]): lane["pid"] for lane in status["lanes"]}
            events = []
            for pair, pid in live.items():
                source = sources.setdefault(pair, PairLog(pid))
                events.extend((event["at"], pair, event) for event in source.read(pair / "worker.jsonl"))
            sources = {pair: sources[pair] for pair in live}
            for stamp, pair, event in sorted(events, key=lambda item: item[0]):
                if event["event"] == "match_finished":
                    if recording is not None and recording.pair == pair and stamp > recording.started:
                        if recording.finish():
                            due = recording.started + interval
                            atomic_json(state_path, {"next_due": due})
                        recording = None
                    continue
                if (recording is None and stamp >= due and time.time() - stamp <= 2
                        and sources[pair].display is not None and shutil.disk_usage(output).free >= MIN_FREE_BYTES):
                    try:
                        recording = start_recording(output, pair, sources[pair], event)
                    except OSError as error:
                        emit("recording_failed", pair=pair.name, reason=str(error))
            if recording is not None and (recording.pair not in live or recording.process.poll() is not None):
                emit("recording_failed", pair=recording.pair.name, reason="round or capture ended early")
                recording.discard()
                recording = None
            time.sleep(0.2)
    finally:
        if recording is not None:
            recording.discard()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=600)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("The recording interval must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(0))
    supervise(args.run.resolve(), args.output.resolve(), args.interval)


if __name__ == "__main__":
    main()
