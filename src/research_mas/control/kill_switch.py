"""Kill-switch support via asyncio events, sentinel files, and OS signals."""

from __future__ import annotations

import asyncio
import signal
import threading
from pathlib import Path


class KillSwitchError(RuntimeError):
    """Raised when execution is halted by a kill switch."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def write_kill_file(path: Path, reason: str = "Killed by CLI") -> Path:
    """Create a sentinel kill file with an optional reason string."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(reason, encoding="utf-8")
    return target


def clear_kill_file(path: Path) -> bool:
    """Remove a sentinel kill file if present, returning whether it existed."""
    target = Path(path)
    try:
        target.unlink()
        return True
    except FileNotFoundError:
        return False


class KillSwitch:
    """Coordinates manual, file-based, and signal-triggered run termination."""

    def __init__(
        self,
        global_kill_file: Path | None = None,
        run_kill_file: Path | None = None,
    ) -> None:
        self.global_kill_file = (
            Path(global_kill_file) if global_kill_file is not None else None
        )
        self.run_kill_file = Path(run_kill_file) if run_kill_file is not None else None
        self._event = asyncio.Event()
        self._reason = ""

    def trigger(self, reason: str = "Manual kill requested") -> None:
        """Programmatically trigger the kill switch."""
        self._reason = reason
        self._event.set()

    def _detect_trigger(self) -> tuple[bool, str]:
        if self._event.is_set():
            return True, self._reason or "Manual kill requested"

        for kill_file in (self.run_kill_file, self.global_kill_file):
            if kill_file is not None and kill_file.exists():
                reason = ""
                try:
                    reason = kill_file.read_text(encoding="utf-8").strip()
                except OSError:
                    reason = ""
                resolved = reason or f"Kill file detected: {kill_file}"
                self._reason = resolved
                return True, resolved

        return False, ""

    def is_triggered(self) -> bool:
        """Return True if the kill event is set or any sentinel file exists."""
        triggered, _ = self._detect_trigger()
        return triggered

    def check(self) -> None:
        """Raise KillSwitchError if the kill switch has been triggered."""
        triggered, reason = self._detect_trigger()
        if triggered:
            raise KillSwitchError(reason)

    def install_signal_handlers(self) -> None:
        """Install SIGINT/SIGTERM handlers safely when running on the main thread."""
        if threading.current_thread() is not threading.main_thread():
            return

        def _handle_signal(signum: int, _frame: object) -> None:
            try:
                sig_name = signal.Signals(signum).name
            except ValueError:
                sig_name = str(signum)
            reason = f"Received signal {sig_name}"
            try:
                loop = asyncio.get_running_loop()
                loop.call_soon_threadsafe(self.trigger, reason)
            except RuntimeError:
                self.trigger(reason)

        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError, RuntimeError):
                continue
