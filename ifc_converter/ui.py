"""Konsolenausgabe und Fortschrittsanzeige."""

import logging
import sys


class ProgressBar:
    """Ein einfacher Fortschrittsbalken ohne zusätzliche Abhängigkeiten."""

    def __init__(self, label: str, total: int, width: int = 32) -> None:
        self.label = label
        self.total = max(int(total), 1)
        self.width = width
        self._last_filled = -1
        self._finished = False

    def update(self, current: int) -> None:
        current = min(max(int(current), 0), self.total)
        filled = int(self.width * current / self.total)
        if filled == self._last_filled and current < self.total:
            return
        self._last_filled = filled
        bar = "#" * filled + "-" * (self.width - filled)
        percent = 100.0 * current / self.total
        sys.stdout.write(
            f"\r{self.label:<22} [{bar}] {percent:6.1f}% "
            f"({current}/{self.total})"
        )
        sys.stdout.flush()
        if current >= self.total:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._finished = True

    def finish(self) -> None:
        if not self._finished:
            self.update(self.total)


def setup_logging() -> None:
    """Aktiviert ein kompaktes, sofort sichtbares Konsolen-Logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
