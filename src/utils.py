"""Small shared helpers."""
from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
T = TypeVar("T")


def retry(fn: Callable[[], T], attempts: int = 3, wait_s: float = 5.0) -> T:
    """Call `fn`, retrying on any exception (public data endpoints are flaky)."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - we re-raise on the last attempt
            if i == attempts - 1:
                raise
            logging.warning("Attempt %d failed (%s), retrying...", i + 1, exc)
            time.sleep(wait_s)
    raise RuntimeError("unreachable")
