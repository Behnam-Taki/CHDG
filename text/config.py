"""Exceptions shared across modules."""


class LLMFatalError(RuntimeError):
    """Non-retryable API error (bad key, no credit, unknown model, invalid request).

    Raised so that the whole run stops immediately instead of burning retries on every text.
    """


# Backward-compatible alias.
CursorAuthError = LLMFatalError
