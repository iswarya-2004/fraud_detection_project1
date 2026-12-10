"""Phase 10 game day (scenario 5): a circuit breaker for the database.

Found by stopping PostgreSQL under traffic: the API kept answering (NFR-3), but every
request waited ~4 s for the connection attempt to fail (2 s connect timeout, tried
twice). Callers with a 1-2 s timeout would have seen an outage anyway.

After a failure the breaker is OPEN for `cooldown_s`: requests skip the database
(score without history, write straight to the fallback file) and stay fast. When the
cooldown is over, the next request tries the database again ("half-open"). Success
closes the breaker, failure opens it for another cooldown. So during an outage one
request per cooldown per worker pays the timeout, instead of all of them.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

logger = logging.getLogger("fraud.api.breaker")


class CircuitBreaker:
    def __init__(self, cooldown_s: float = 5.0, clock: Callable[[], float] = time.monotonic):
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._open_until = 0.0
        self._lock = threading.Lock()  # endpoints and background tasks run on threads

    def allow(self) -> bool:
        """False while open: the caller must not touch the database."""
        with self._lock:
            return self._clock() >= self._open_until

    def failure(self) -> None:
        with self._lock:
            was_closed = self._clock() >= self._open_until
            self._open_until = self._clock() + self.cooldown_s
        if was_closed:
            logger.warning("db_circuit_opened", extra={"cooldown_s": self.cooldown_s})

    def success(self) -> None:
        with self._lock:
            self._open_until = 0.0
