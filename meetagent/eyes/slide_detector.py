"""
Lightweight heuristic: detects when a new slide is shared
by comparing consecutive screen descriptions for significant change.
"""
from difflib import SequenceMatcher
from loguru import logger


class SlideDetector:
    def __init__(self, change_threshold: float = 0.4):
        self._last_desc: str = ""
        self._threshold = change_threshold

    def update(self, new_desc: str) -> bool:
        if not self._last_desc:
            self._last_desc = new_desc
            return True
        ratio = SequenceMatcher(None, self._last_desc, new_desc).ratio()
        changed = ratio < (1.0 - self._threshold)
        if changed:
            logger.info(f"[SlideDetector] New slide detected (similarity={ratio:.2f})")
        self._last_desc = new_desc
        return changed

    @property
    def current(self) -> str:
        return self._last_desc
