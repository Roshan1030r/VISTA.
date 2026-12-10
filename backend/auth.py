import base64
import hashlib
import hmac
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, InvalidHashError
from fastapi import Cookie, Depends, Header, HTTPException, status

from .models import UserPublic
from .storage import (
    find_user_by_id,
    get_or_create_secret_key,
    is_jti_revoked,
    revoke_jti,
)

SESSION_COOKIE_NAME = "vista_session"
SHORT_SESSION_SECONDS = 12 * 3600       # 12 hours when Remember Me is unchecked
REMEMBER_SESSION_SECONDS = 30 * 24 * 3600  # 30 days when Remember Me is checked

_password_hasher = PasswordHasher()


def hash_secret(plain_text: str) -> str:
    """Hash a password or security answer using Argon2id."""
    return _password_hasher.hash(plain_text)


def verify_secret(stored_hash: str, plain_text: str) -> bool:
    """Verify a plain password or security answer against its Argon2 hash."""
    try:
        return _password_hasher.verify(stored_hash, plain_text)
    except (VerifyMismatchError, InvalidHashError):
        return False


def needs_rehash(stored_hash: str) -> bool:
    """Check whether an existing Argon2 hash should be upgraded."""
    return _password_hasher.check_needs_rehash(stored_hash)


def normalize_security_answer(answer: str) -> str:
    """Normalize whitespace and casing before hashing or verifying security answers."""
    return " ".join(answer.strip().lower().split())


def generate_user_id() -> str:
    """Generate a unique identifier for a registered VISTA account."""
    return f"usr_{uuid.uuid4().hex[:16]}"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_session_token(user_id: str, remember_me: bool = False) -> str:
    """Create an HMAC-SHA256 signed authentication token with a unique jti."""
    ttl = REMEMBER_SESSION_SECONDS if remember_me else SHORT_SESSION_SECONDS
    now = int(time.time())
    payload = {
        "sub": user_id,
        "jti": uuid.uuid4().hex,
        "iat": now,
        "exp": now + ttl,
        "rm": bool(remember_me),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    encoded_payload = _b64url_encode(payload_bytes)
    secret_key = get_or_create_secret_key()
    sig = hmac.new(secret_key, encoded_payload.encode("ascii"), hashlib.sha256).digest()
    return f"{encoded_payload}.{_b64url_encode(sig)}"


def verify_session_token(token: str) -> Optional[Dict]:
    """Validate token signature, expiration, and revocation state."""
    if not token or "." not in token:
        return None
    try:
        encoded_payload, encoded_sig = token.split(".", 1)
        secret_key = get_or_create_secret_key()
        expected_sig = hmac.new(
            secret_key, encoded_payload.encode("ascii"), hashlib.sha256
        ).digest()
        provided_sig = _b64url_decode(encoded_sig)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        claims = json.loads(_b64url_decode(encoded_payload).decode("utf-8"))
        if int(claims.get("exp", 0)) < int(time.time()):
            return None
        if is_jti_revoked(claims.get("jti", "")):
            return None
        return claims
    except Exception:
        return None


def extract_token(
    vista_session: Optional[str] = None,
    authorization: Optional[str] = None,
) -> Optional[str]:
    if vista_session:
        return vista_session
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    return None


def revoke_session_token(token: Optional[str]) -> None:
    """Revoke a session token server-side if its signature is valid."""
    if not token:
        return
    claims = verify_session_token(token)
    if claims and claims.get("jti") and claims.get("exp"):
        revoke_jti(claims["jti"], int(claims["exp"]))


def to_public_user(user_record: Dict) -> UserPublic:
    """Strip sensitive hashes before returning user details to the client."""
    return UserPublic(
        id=user_record["id"],
        full_name=user_record["full_name"],
        email=user_record["email"],
        created_at=user_record["created_at"],
    )


def get_current_user(
    vista_session: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    authorization: Optional[str] = Header(default=None),
) -> UserPublic:
    """FastAPI dependency enforcing authenticated access via HttpOnly cookie or Bearer token."""
    token = extract_token(vista_session=vista_session, authorization=authorization)

    claims = verify_session_token(token or "")
    if not claims or not claims.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please log in to continue.",
        )

    user_record = find_user_by_id(claims["sub"])
    if not user_record:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session is no longer valid. Please log in again.",
        )

    return to_public_user(user_record)
