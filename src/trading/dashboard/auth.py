"""Password gate for the private dashboard and the public read-only demo."""

from __future__ import annotations

import hashlib
import hmac
import os


def public_mode(value: str | None = None) -> bool:
    """True when the app should serve the committed snapshot with no password."""
    flag = os.environ.get("DASHBOARD_PUBLIC", "") if value is None else value
    return str(flag).strip().lower() in {"1", "true", "yes", "public"}


def expected_password(value: str | None = None) -> str:
    if value is not None:
        return value
    return os.environ.get("DASHBOARD_PASSWORD", "")


def passwords_match(entered: str, expected: str) -> bool:
    """Compare passwords without leaking length through an early return."""
    if not expected:
        return False
    left = hashlib.sha256(entered.encode("utf-8")).digest()
    right = hashlib.sha256(expected.encode("utf-8")).digest()
    return hmac.compare_digest(left, right)


def access_mode(public: bool | None = None, password: str | None = None) -> str:
    """Return `public`, `private`, or `locked`."""
    if public_mode() if public is None else public:
        return "public"
    if expected_password(password):
        return "private"
    return "locked"
