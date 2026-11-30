class LLMProviderError(Exception):
    """Base class: callers catch this for any embedding/generation provider failure."""


class ProviderUnavailableError(LLMProviderError):
    """Provider unreachable, timed out, or rate-limited: retrying later may work."""

    def __init__(self, message: str, *, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after  # seconds, if the provider told us


class ProviderResponseError(LLMProviderError):
    """Provider answered with an error: bad request, missing model, auth. Retrying won't help."""
