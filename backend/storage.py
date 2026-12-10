import json
import os
import secrets
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"
USERS_FILE = DATA_DIR / "users.json"
SECRET_KEY_FILE = DATA_DIR / ".secret_key"
REVOKED_TOKENS_FILE = DATA_DIR / "revoked_tokens.json"

_file_lock = threading.Lock()


def ensure_data_dir() -> None:
    """Create the local data directory and initialize users.json if absent."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not USERS_FILE.exists():
        _atomic_write_json(USERS_FILE, [])


def _atomic_write_json(target_path: Path, payload: object) -> None:
    """Write JSON safely via temp file + atomic replace to prevent partial writes."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(DATA_DIR))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            json.dump(payload, tmp_file, indent=2)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def get_or_create_secret_key() -> bytes:
    """Persist a local HMAC signing key so auth sessions survive server restarts."""
    with _file_lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if SECRET_KEY_FILE.exists():
            key_hex = SECRET_KEY_FILE.read_text(encoding="utf-8").strip()
            if len(key_hex) >= 64:
                return bytes.fromhex(key_hex)
        new_key = secrets.token_bytes(32)
        SECRET_KEY_FILE.write_text(new_key.hex(), encoding="utf-8")
        return new_key


def read_users() -> List[Dict]:
    """Read all registered user records from backend/data/users.json."""
    with _file_lock:
        ensure_data_dir()
        raw = USERS_FILE.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if not isinstance(data, list):
            return []
        return data


def find_user_by_email(email: str) -> Optional[Dict]:
    """Look up a registered user by normalized Gmail address."""
    normalized = email.strip().lower()
    for user in read_users():
        if user.get("email", "").lower() == normalized:
            return user
    return None


def find_user_by_id(user_id: str) -> Optional[Dict]:
    """Look up a registered user by unique user ID."""
    for user in read_users():
        if user.get("id") == user_id:
            return user
    return None


def insert_user(new_user: Dict) -> Dict:
    """Append a user atomically while enforcing duplicate Gmail prevention."""
    with _file_lock:
        ensure_data_dir()
        raw = USERS_FILE.read_text(encoding="utf-8").strip()
        users = json.loads(raw) if raw else []
        if not isinstance(users, list):
            users = []

        target_email = new_user["email"].strip().lower()
        if any(u.get("email", "").lower() == target_email for u in users):
            raise ValueError("DUPLICATE_EMAIL")

        users.append(new_user)
        _atomic_write_json(USERS_FILE, users)
        return new_user


def update_user_hashes(user_id: str, password_hash: Optional[str] = None) -> None:
    """Re-persist upgraded Argon2 hashes when parameters evolve."""
    if not password_hash:
        return
    with _file_lock:
        ensure_data_dir()
        raw = USERS_FILE.read_text(encoding="utf-8").strip()
        users = json.loads(raw) if raw else []
        changed = False
        for user in users:
            if user.get("id") == user_id:
                user["password_hash"] = password_hash
                changed = True
                break
        if changed:
            _atomic_write_json(USERS_FILE, users)


def revoke_jti(jti: str, exp: int) -> None:
    """Persist a revoked token identifier locally until expiration so logout survives restarts."""
    if not jti:
        return
    import time
    now = int(time.time())
    with _file_lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        revoked: Dict[str, int] = {}
        if REVOKED_TOKENS_FILE.exists():
            raw = REVOKED_TOKENS_FILE.read_text(encoding="utf-8").strip()
            if raw:
                loaded = json.loads(raw)
                if isinstance(loaded, dict):
                    revoked = {k: int(v) for k, v in loaded.items() if int(v) >= now}
        revoked[jti] = int(exp)
        _atomic_write_json(REVOKED_TOKENS_FILE, revoked)


def is_jti_revoked(jti: str) -> bool:
    """Return True if a token identifier has been revoked via logout."""
    if not jti:
        return True
    with _file_lock:
        if not REVOKED_TOKENS_FILE.exists():
            return False
        raw = REVOKED_TOKENS_FILE.read_text(encoding="utf-8").strip()
        if not raw:
            return False
        loaded = json.loads(raw)
        return isinstance(loaded, dict) and jti in loaded
