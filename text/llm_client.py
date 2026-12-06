"""LLM access through an OpenAI-compatible Responses API (AvalAI): POST {base_url}/responses."""

from __future__ import annotations

import logging
import sys
import threading

import httpx

import settings
from config import LLMFatalError

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- Cursor
def _model_selection(model: str, effort: str, fast: str):
    """Build a ModelSelection with typed ModelParameterValue params (empty values are skipped)."""
    from cursor_sdk import ModelParameterValue, ModelSelection  # ImportError -> plain model id

    params = [
        ModelParameterValue(id=pid, value=str(value))
        for pid, value in (("effort", effort), ("fast", fast))
        if value not in (None, "")
    ]
    return ModelSelection(id=model, params=params)


def _is_auth_error(exc: Exception) -> bool:
    for attr in ("status_code", "status", "http_status"):
        if getattr(exc, attr, None) in (401, 403):
            return True
    name = type(exc).__name__.lower()
    if "auth" in name or "permission" in name:
        return True
    message = (getattr(exc, "message", None) or str(exc)).lower()
    markers = ("unauthorized", "unauthenticated", "invalid api key", "invalid_api_key", "authentication", "forbidden")
    return any(marker in message for marker in markers)


def prompt_cursor(
        api_key: str,
        message: str,
        *,
        model: str = settings.CURSOR_MODEL,
        tools: list[str] | None = None,
        effort: str = settings.CURSOR_EFFORT,
        fast: str = settings.CURSOR_FAST,
) -> str | None:
    try:
        from cursor_sdk import Agent, AgentOptions, LocalAgentOptions
    except ImportError:
        sys.stderr.write("cursor-sdk is not installed.\n")
        return None

    try:
        model_arg = _model_selection(model, effort, fast)
    except ImportError:
        model_arg = model

    options = AgentOptions(
        api_key=api_key,
        model=model_arg,
        tools=[] if tools is None else tools,
        local=LocalAgentOptions(cwd=str(settings.BASE_DIR)),
    )
    try:
        result = Agent.prompt(message, options)
    except Exception as exc:  # noqa: BLE001
        if _is_auth_error(exc):
            detail = getattr(exc, "message", None) or str(exc)
            raise LLMFatalError(detail) from exc
        sys.stderr.write(f"Cursor API error: {exc}\n")
        return None

    if getattr(result, "status", None) == "error":
        sys.stderr.write(f"Cursor run failed: {getattr(result, 'id', '')}\n")
        return None

    text = getattr(result, "result", None)
    if not isinstance(text, str) or not text.strip():
        sys.stderr.write("Cursor returned an empty response.\n")
        return None
    return text


def _complete_cursor(prompt: str) -> str | None:
    return prompt_cursor(settings.CURSOR_API_KEY, prompt, model=settings.CURSOR_MODEL,
                         effort=settings.CURSOR_EFFORT, fast=settings.CURSOR_FAST)


# ---------------------------------------------------------------- AvalAI (Responses API)
# Errors that retrying cannot fix: invalid request, bad key, no credit, forbidden, unknown model.
_FATAL_STATUS = {400, 401, 402, 403, 404, 422}

_client: httpx.Client | None = None
_client_lock = threading.Lock()


def _get_client() -> httpx.Client:
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client(
                timeout=httpx.Timeout(settings.LLM_TIMEOUT_SECONDS, connect=30.0),
                limits=httpx.Limits(max_connections=max(4, settings.MAX_WORKERS * 2)),
            )
        return _client


def _error_detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        err = body.get("error", body) if isinstance(body, dict) else body
        if isinstance(err, dict):
            return str(err.get("message") or err)
        return str(err)[:500]
    except ValueError:
        return resp.text[:500]


def extract_text(data: dict) -> str | None:
    """Collect the assistant text from a Responses API payload (reasoning items are skipped)."""
    direct = data.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct
    parts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
    text = "".join(parts)
    return text if text.strip() else None


def _complete_avalai(prompt: str) -> str | None:
    """One completion. Returns None on retryable failures; raises LLMFatalError on fatal ones."""
    payload = {
        "model": settings.LLM_MODEL,
        "instructions": settings.LLM_INSTRUCTIONS,
        "input": prompt,
        **settings.LLM_EXTRA_PAYLOAD,
    }
    url = settings.LLM_BASE_URL.rstrip("/") + "/responses"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {settings.LLM_API_KEY}"}
    try:
        resp = _get_client().post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        log.warning("LLM request failed (%s): %s", type(exc).__name__, exc)
        return None

    if resp.status_code in _FATAL_STATUS:
        raise LLMFatalError(f"HTTP {resp.status_code}: {_error_detail(resp)}")
    if resp.status_code >= 400:
        log.warning("LLM HTTP %d (will retry): %s", resp.status_code, _error_detail(resp))
        return None
    try:
        data = resp.json()
    except ValueError:
        log.warning("LLM returned a non-JSON body: %s", resp.text[:200])
        return None
    if not isinstance(data, dict):
        log.warning("Unexpected LLM payload type: %s", type(data).__name__)
        return None
    if data.get("error"):
        log.warning("LLM returned an error object: %s", data["error"])
        return None
    status = data.get("status")
    if status and status != "completed":
        log.warning("LLM response status=%s details=%s", status, data.get("incomplete_details"))
        return None
    text = extract_text(data)
    if text is None:
        log.warning("LLM response contained no text.")
    return text


# ---------------------------------------------------------------- dispatcher
def complete(prompt: str) -> str | None:
    """One completion with the provider selected in settings.LLM_PROVIDER."""
    if settings.LLM_PROVIDER == "cursor":
        return _complete_cursor(prompt)
    if settings.LLM_PROVIDER == "avalai":
        return _complete_avalai(prompt)
    raise LLMFatalError(f"Unknown LLM_PROVIDER {settings.LLM_PROVIDER!r} (use 'cursor' or 'avalai').")
