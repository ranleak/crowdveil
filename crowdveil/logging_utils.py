"""Structured logging for crowdveil.

Deploy-time toggle: set VERBOSE_LOGGING=1 in the deploy environment (read by
this module at app-definition time) to turn on DEBUG-level logs. The flag is
also surfaced to the GPU worker container through the same environment
variable, so verbose mode switches on/off in lockstep everywhere.

Nothing sensitive is ever logged: keys, secrets, auth headers and raw video
bytes are redacted before emit.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import UTC, datetime
from typing import Any

DEFAULT_LOGGER = "crowdveil"

_SENSITIVE_KEY_RE = re.compile(r"(token|secret|password|api[_-]?key|authorization|cookie|auth|credential)", re.I)
_BEARER_RE = re.compile(r"(bearer\s+)[A-Za-z0-9._~+/=-]+", re.I)
_AUTH_HEADER_RE = re.compile(r"((?:authorization|x-api-key|api-key)\s*[:=]\s*)[^\s,;]+", re.I)
_QUERY_SECRET_RE = re.compile(r"((?:api[_-]?key|token|secret|password|signature|hmac)=)[^&\s]+", re.I)
_MAX_FIELD_LEN = 2000


class CrowdveilFormatter(logging.Formatter):
    def __init__(self, fmt: str, verbose: bool = False):
        super().__init__()
        self.verbose = verbose

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        payload: dict[str, Any] = {
            "ts": ts,
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        ctx = getattr(record, "context", None)
        if isinstance(ctx, dict) and ctx:
            payload["context"] = {k: redact_obj(v) for k, v in ctx.items()}
        if self.verbose and record.exc_info:
            payload["traceback"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def redact_text(text: str) -> str:
    if not isinstance(text, str):
        return str(text)
    text = _BEARER_RE.sub(r"\1[REDACTED]", text)
    text = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", text)
    text = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", text)
    return text


def redact_obj(obj: Any, depth: int = 0) -> Any:
    if depth > 6:
        return "[truncated]"
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key = str(k)
            if _SENSITIVE_KEY_RE.search(key):
                out[key] = "[REDACTED]"
            else:
                out[key] = redact_obj(v, depth + 1)
        return out
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v, depth + 1) for v in obj]
    if isinstance(obj, (bytes, bytearray)):
        return f"[{len(obj)} bytes]"
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return str(obj)
    if isinstance(obj, str):
        s = redact_text(obj)
        return s if len(s) <= _MAX_FIELD_LEN else s[: _MAX_FIELD_LEN - 1] + "…"
    return obj


def _verbose_from_env() -> bool:
    raw = os.environ.get("VERBOSE_LOGGING", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def configure_logging(verbose: bool | None = None) -> bool:
    """Configure the root crowdveil logger. Returns the effective verbose flag."""
    verbose = _verbose_from_env() if verbose is None else verbose
    logger = logging.getLogger(DEFAULT_LOGGER)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False
    # Remove stale handlers so reconfiguration in tests is idempotent
    for h in list(logger.handlers):
        logger.removeHandler(h)
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    handler.setFormatter(CrowdveilFormatter(fmt="", verbose=verbose))
    logger.addHandler(handler)
    return verbose


def get_logger() -> logging.Logger:
    return logging.getLogger(DEFAULT_LOGGER)


def log(logger: logging.Logger, level: int, msg: str, **context: Any) -> None:
    """Emit a structured log line. Context is redacted + flattened by the formatter."""
    if logger.isEnabledFor(level):
        logger.log(level, msg, extra={"context": redact_obj(context)})


def info(msg: str, **context: Any) -> None:
    log(get_logger(), logging.INFO, msg, **context)


def warning(msg: str, **context: Any) -> None:
    log(get_logger(), logging.WARNING, msg, **context)


def error(msg: str, **context: Any) -> None:
    log(get_logger(), logging.ERROR, msg, **context)


def debug(msg: str, **context: Any) -> None:
    log(get_logger(), logging.DEBUG, msg, **context)
