"""Dataset field names and progress reporting."""

import sys
import time

HISTORY_TIME = "event_time_offset_us"
ANCHOR_TIME = "anchor_view_offset_us"
EVENT_TYPE = "event_type"


class Progress:
    def __init__(self, label: str, total: int, unit: str) -> None:
        self.label = label
        self.total = total
        self.unit = unit
        self.current = 0
        self.started = time.monotonic()
        self.last_display = self.started
        self.interactive = sys.stderr.isatty()
        self.advance(0, force=True)

    def advance(self, step: int, *, force: bool = False) -> None:
        self.current += step
        now = time.monotonic()
        interval = 0.5 if self.interactive else 10
        complete = self.current >= self.total
        if not (force or complete or now - self.last_display >= interval):
            return
        self.last_display = now
        ratio = self.current / self.total if self.total else 1
        width = 20
        filled = min(width, int(ratio * width))
        bar = "#" * filled + "." * (width - filled)
        end = "\r" if self.interactive and not complete else "\n"
        print(
            f"{self.label} [{bar}] {self.current:,}/{self.total:,} {self.unit} "
            f"({now - self.started:.1f}s)",
            file=sys.stderr,
            end=end,
            flush=True,
        )
