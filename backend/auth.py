"""API key authentication helpers for IntelliDesk endpoints."""

import secrets

from fastapi import Header, HTTPException

from backend import config


def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def require_api_key(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    """Enforce API-key auth when configured or when bound to a non-loopback host."""
    expected = config.API_KEY
    candidate = (x_api_key or "").strip() or (_extract_bearer_token(authorization) or "")

    if expected:
        if not candidate or not secrets.compare_digest(candidate, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")
        return

    if config.HOST not in config.LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=401,
            detail="INTELLIDESK_API_KEY must be set when binding to a non-loopback host.",
        )
