"""Gateway exceptions.

Why this module exists: callers must be able to tell *why* a call didn't happen, because the right
reaction differs. ``BudgetExceeded`` must stop the run, ``QuotaExhausted`` should pause it until the
next quota window, ``CapabilityError`` is a configuration bug, and ``ProviderError`` may be retried.
"""

from __future__ import annotations


class GatewayError(RuntimeError):
    """Base class for all gateway errors."""


class BudgetExceeded(GatewayError):
    """The call could cost money beyond ``ARGUS_BUDGET_USD`` (raised *before* calling)."""


class QuotaExhausted(GatewayError):
    """A provider's daily (or long-window) quota is used up; retry after ``retry_at`` (epoch s)."""

    def __init__(self, message: str, *, target: str, window: str, retry_at: float | None) -> None:
        super().__init__(message)
        self.target = target
        self.window = window
        self.retry_at = retry_at


class CapabilityError(GatewayError):
    """The request needs a capability (e.g. logprobs) the model is not known to have."""


class CacheMiss(GatewayError):
    """Offline/replay mode: the response is not in the cache and live calls are disabled."""


class ForbiddenRole(GatewayError):
    """A call with a role that is not allowed in this context (e.g. agent calls during replay)."""


class ProviderError(GatewayError):
    """A provider call failed. ``retryable`` says whether backing off may help."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status: int | None = None,
        retry_after: float | None = None,
        rate_limited: bool = False,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after
        self.rate_limited = rate_limited
