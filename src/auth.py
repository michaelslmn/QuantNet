"""Demo authentication and role-based access control for the Streamlit app.

This module is intentionally dependency-free.  It provides a small, explicit RBAC
model for local/demo deployments:

* ``admin``   - full access, including user/session administration
* ``analyst`` - view data and run analytical jobs, but no user administration
* ``viewer``  - read-only access

Sample users (development only; replace before exposing the app):

=========  ===========  ========
username   password     role
=========  ===========  ========
admin      admin123     admin
analyst    analyst123   analyst
viewer     viewer123    viewer
=========  ===========  ========

Passwords are stored as PBKDF2-HMAC-SHA256 hashes with per-user salts.  The
sample salts/hashes are fixed so the demo credentials keep working across
restarts; they are not a substitute for a real identity provider.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, MutableMapping, Optional

# --------------------------------------------------------------------------------------
# Roles and permissions
# --------------------------------------------------------------------------------------
ROLE_ADMIN = "admin"
ROLE_ANALYST = "analyst"
ROLE_VIEWER = "viewer"

PERM_VIEW = "view"
PERM_RUN_MODELS = "run_models"
PERM_UPLOAD_DATA = "upload_data"
PERM_DOWNLOAD_DATA = "download_data"
PERM_MANAGE_USERS = "manage_users"

ALL_PERMISSIONS: FrozenSet[str] = frozenset(
    {
        PERM_VIEW,
        PERM_RUN_MODELS,
        PERM_UPLOAD_DATA,
        PERM_DOWNLOAD_DATA,
        PERM_MANAGE_USERS,
    }
)

ROLE_PERMISSIONS: Dict[str, FrozenSet[str]] = {
    ROLE_VIEWER: frozenset({PERM_VIEW}),
    ROLE_ANALYST: frozenset(
        {
            PERM_VIEW,
            PERM_RUN_MODELS,
            PERM_UPLOAD_DATA,
            PERM_DOWNLOAD_DATA,
        }
    ),
    ROLE_ADMIN: ALL_PERMISSIONS,
}

ROLE_LABELS: Dict[str, str] = {
    ROLE_ADMIN: "Administrator",
    ROLE_ANALYST: "Analyst",
    ROLE_VIEWER: "Viewer",
}

PBKDF2_ITERATIONS = 120_000

SESSION_USERNAME_KEY = "auth_username"
SESSION_ROLE_KEY = "auth_role"
SESSION_DISPLAY_NAME_KEY = "auth_display_name"


# --------------------------------------------------------------------------------------
# User model
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class User:
    """Authenticated principal holding one role."""

    username: str
    role: str
    display_name: str

    @property
    def permissions(self) -> FrozenSet[str]:
        return role_permissions(self.role)

    def has_permission(self, permission: str) -> bool:
        return has_permission(self, permission)


@dataclass(frozen=True)
class _UserRecord:
    """Internal demo user record."""

    username: str
    display_name: str
    role: str
    salt: str
    password_hash: str


# Hashes are PBKDF2-HMAC-SHA256(salt=<username>-quantnet-demo-salt, iterations=120000).
SAMPLE_USERS: Dict[str, _UserRecord] = {
    "admin": _UserRecord(
        username="admin",
        display_name="Demo Administrator",
        role=ROLE_ADMIN,
        salt="admin-quantnet-demo-salt",
        password_hash="e9626441d46ee3ddab5a70a2ef20257721d2efcc13a270a2732b5de724fc8448",
    ),
    "analyst": _UserRecord(
        username="analyst",
        display_name="Demo Analyst",
        role=ROLE_ANALYST,
        salt="analyst-quantnet-demo-salt",
        password_hash="92b3baece1e3ce304de5ce63e94c3ecc79ae2900ab724844f9a7273c2b99f0cb",
    ),
    "viewer": _UserRecord(
        username="viewer",
        display_name="Demo Viewer",
        role=ROLE_VIEWER,
        salt="viewer-quantnet-demo-salt",
        password_hash="aa0ed4a486e3e0f7bf9cb38bd1df7d05d48679693c9abcd149496895a5e32f36",
    ),
}

# Demo credentials shown on the sign-in screen and in the admin access panel.
SAMPLE_CREDENTIALS: Dict[str, str] = {
    "admin": "admin123",
    "analyst": "analyst123",
    "viewer": "viewer123",
}


# --------------------------------------------------------------------------------------
# Password / permission helpers
# --------------------------------------------------------------------------------------
def hash_password(password: str, salt: str) -> str:
    """Return a hex PBKDF2 hash for ``password`` and ``salt``."""
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return derived.hex()


def verify_password(password: str, *, salt: str, password_hash: str) -> bool:
    """Constant-time verification of a password against a stored hash."""
    candidate = hash_password(password, salt)
    return hmac.compare_digest(candidate, password_hash)


def role_permissions(role: str) -> FrozenSet[str]:
    """Permissions granted to ``role`` (empty for unknown roles)."""
    return ROLE_PERMISSIONS.get(role, frozenset())


def has_permission(user: Optional[User], permission: str) -> bool:
    """Return True when ``user`` has ``permission``."""
    return user is not None and permission in user.permissions


def authenticate(username: str, password: str) -> Optional[User]:
    """Authenticate a demo user; return ``None`` for invalid credentials."""
    key = str(username or "").strip().lower()
    record = SAMPLE_USERS.get(key)
    if record is None:
        return None
    if not verify_password(
        str(password or ""), salt=record.salt, password_hash=record.password_hash
    ):
        return None
    return User(
        username=record.username,
        role=record.role,
        display_name=record.display_name,
    )


def set_session_user(session: MutableMapping[str, Any], user: User) -> None:
    """Persist the minimal, non-secret identity fields in a Streamlit session."""
    session[SESSION_USERNAME_KEY] = user.username
    session[SESSION_ROLE_KEY] = user.role
    session[SESSION_DISPLAY_NAME_KEY] = user.display_name


def clear_session_user(session: MutableMapping[str, Any]) -> None:
    """Remove authentication fields from a Streamlit session."""
    for key in (SESSION_USERNAME_KEY, SESSION_ROLE_KEY, SESSION_DISPLAY_NAME_KEY):
        session.pop(key, None)


def user_from_session(session: Mapping[str, Any]) -> Optional[User]:
    """Reconstruct a :class:`User` from session state, or ``None`` when signed out."""
    username = session.get(SESSION_USERNAME_KEY)
    role = session.get(SESSION_ROLE_KEY)
    if not username or role not in ROLE_PERMISSIONS:
        return None
    display_name = session.get(SESSION_DISPLAY_NAME_KEY) or str(username)
    return User(username=str(username), role=str(role), display_name=str(display_name))


def sample_user_rows() -> List[Dict[str, Any]]:
    """Rows for the admin-only access panel (no hashes or secrets)."""
    rows: List[Dict[str, Any]] = []
    for username in sorted(SAMPLE_USERS):
        record = SAMPLE_USERS[username]
        rows.append(
            {
                "username": record.username,
                "display_name": record.display_name,
                "role": record.role,
                "role_label": ROLE_LABELS.get(record.role, record.role),
                "password": SAMPLE_CREDENTIALS.get(record.username, ""),
                "permissions": ", ".join(sorted(role_permissions(record.role))),
            }
        )
    return rows
