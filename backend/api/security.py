"""Admin protection: state-changing lifecycle actions need the X-API-Key header to match ADMIN_API_KEY.
If ADMIN_API_KEY is not configured the admin endpoints are disabled (fail closed)."""
from __future__ import annotations

import hmac

from fastapi import Header, Request

from ..core.errors import AdminDisabledError, AuthError


def require_admin(request: Request, x_api_key: str | None = Header(default=None)) -> str:
    expected = request.app.state.ctx.settings.admin_api_key
    if not expected:
        raise AdminDisabledError("Admin actions are disabled because ADMIN_API_KEY is not set on the server.")
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise AuthError("Missing or invalid X-API-Key header.")
    return "admin"
