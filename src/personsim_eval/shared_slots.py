from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path
from typing import IO, NamedTuple


class SlotHandle(NamedTuple):
    slot: int
    file: IO[str]


class SharedSlotPool:
    """Cross-process fixed-size slot pool backed by flock files.

    Each worker holds one ``slot-N.lock`` file descriptor for its lifetime.
    Locks are attached to the open file description, so separate processes and
    separate opens in one process conflict as intended.
    """

    def __init__(self, directory: Path, slots: int = 5) -> None:
        if slots < 1:
            raise ValueError("shared slot count must be positive")
        self.directory = Path(directory)
        self.slots = slots
        self.directory.mkdir(parents=True, exist_ok=True)

    def acquire(self, *, wait_seconds: float = 0.0) -> SlotHandle | None:
        deadline = time.monotonic() + max(0.0, wait_seconds)
        while True:
            for slot in range(self.slots):
                path = self.directory / f"slot-{slot}.lock"
                handle = path.open("a+", encoding="utf-8")
                try:
                    fcntl.flock(
                        handle.fileno(),
                        fcntl.LOCK_EX | fcntl.LOCK_NB,
                    )
                except BlockingIOError:
                    handle.close()
                    continue
                handle.seek(0)
                handle.truncate()
                handle.write(str(os.getpid()))
                handle.flush()
                return SlotHandle(slot, handle)
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.2)

    @staticmethod
    def release(handle: SlotHandle | None) -> None:
        if handle is None:
            return
        try:
            fcntl.flock(handle.file.fileno(), fcntl.LOCK_UN)
        finally:
            handle.file.close()