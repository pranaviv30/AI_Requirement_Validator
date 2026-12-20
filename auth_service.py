"""Authentication and security services for ReqVerify."""

import time
from typing import Optional, Tuple

try:
    from argon2 import PasswordHasher
    from argon2.exceptions import VerifyMismatchError
    _HASHER = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=1)
    _USE_ARGON2 = True
except ImportError:
    from werkzeug.security import check_password_hash, generate_password_hash
    _USE_ARGON2 = False

from sqlalchemy import select
from database import LoginAttempt, SessionLocal, User

LOCKOUT_DURATION_SECONDS = 15 * 60  # 15 minutes
MAX_FAILED_ATTEMPTS = 5
MIN_PASSWORD_LENGTH = 10


def hash_password(password: str) -> str:
    """Hash a password using argon2-cffi or werkzeug fallback."""
    if _USE_ARGON2:
        return _HASHER.hash(password)
    return generate_password_hash(password)


def verify_password(stored_hash: str, password: str) -> bool:
    """Verify password against stored hash."""
    if not stored_hash or not password:
        return False
    if _USE_ARGON2:
        try:
            return _HASHER.verify(stored_hash, password)
        except Exception:
            # Fallback check in case stored hash was generated with werkzeug
            from werkzeug.security import check_password_hash
            try:
                return check_password_hash(stored_hash, password)
            except Exception:
                return False
    else:
        from werkzeug.security import check_password_hash
        try:
            return check_password_hash(stored_hash, password)
        except Exception:
            return False


def validate_password_strength(password: str) -> Tuple[bool, str]:
    """Validate password has at least 10 characters."""
    if not password or len(password.strip()) < MIN_PASSWORD_LENGTH:
        return False, f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
    return True, ""


def check_login_lockout(identity: str) -> Tuple[bool, float]:
    """Check if an account or IP identity is currently locked out."""
    identity = identity.strip().casefold()
    db = SessionLocal()
    try:
        stmt = select(LoginAttempt).where(LoginAttempt.identity == identity)
        attempt = db.scalars(stmt).first()
        if not attempt:
            return False, 0.0

        now = time.time()
        if attempt.attempts >= MAX_FAILED_ATTEMPTS:
            if now < attempt.locked_until:
                remaining = attempt.locked_until - now
                return True, remaining
            else:
                # Lockout expired, reset attempts
                attempt.attempts = 0
                attempt.locked_until = 0.0
                db.commit()
                return False, 0.0
        return False, 0.0
    finally:
        db.close()


def record_login_failure(identity: str) -> Tuple[int, bool, float]:
    """Record a failed login attempt and trigger lockout if limit reached."""
    identity = identity.strip().casefold()
    db = SessionLocal()
    try:
        stmt = select(LoginAttempt).where(LoginAttempt.identity == identity)
        attempt = db.scalars(stmt).first()
        if not attempt:
            attempt = LoginAttempt(identity=identity, attempts=1, locked_until=0.0)
            db.add(attempt)
        else:
            attempt.attempts += 1

        now = time.time()
        locked = False
        remaining = 0.0
        if attempt.attempts >= MAX_FAILED_ATTEMPTS:
            attempt.locked_until = now + LOCKOUT_DURATION_SECONDS
            locked = True
            remaining = LOCKOUT_DURATION_SECONDS

        db.commit()
        return attempt.attempts, locked, remaining
    finally:
        db.close()


def reset_login_attempts(identity: str) -> None:
    """Reset failed attempts on successful login."""
    identity = identity.strip().casefold()
    db = SessionLocal()
    try:
        stmt = select(LoginAttempt).where(LoginAttempt.identity == identity)
        attempt = db.scalars(stmt).first()
        if attempt:
            attempt.attempts = 0
            attempt.locked_until = 0.0
            db.commit()
    finally:
        db.close()


def register_user(username: str, password: str) -> Tuple[Optional[User], str]:
    """Register a new user."""
    username = username.strip()
    if not username or len(username) < 3:
        return None, "Username must be at least 3 characters long."

    valid_pw, err = validate_password_strength(password)
    if not valid_pw:
        return None, err

    db = SessionLocal()
    try:
        stmt = select(User).where(User.username.ilike(username))
        existing = db.scalars(stmt).first()
        if existing:
            return None, f"Username '{username}' is already taken."

        p_hash = hash_password(password)
        user = User(username=username, password_hash=p_hash)
        db.add(user)
        db.commit()
        db.refresh(user)
        return user, ""
    finally:
        db.close()


def authenticate_user(username: str, password: str) -> Tuple[Optional[dict], str]:
    """Authenticate a user by username and password, respecting lockouts."""
    username = username.strip()
    if not username or not password:
        return None, "Username and password are required."

    db = SessionLocal()
    try:
        stmt = select(User).where(User.username.ilike(username))
        user = db.scalars(stmt).first()

        if not user:
            return None, "Invalid username or password."

        is_locked, remaining = check_login_lockout(user.username)
        if is_locked:
            minutes = int(remaining // 60) + 1
            return None, f"Account is locked due to multiple failed login attempts. Please try again in {minutes} minutes."

        user_dict = {"id": user.id, "username": user.username}
        p_hash = user.password_hash

        if not verify_password(p_hash, password):
            attempts, locked, rem = record_login_failure(username)
            if locked:
                return None, f"Account locked for 15 minutes after {MAX_FAILED_ATTEMPTS} failed attempts."
            remaining_attempts = MAX_FAILED_ATTEMPTS - attempts
            return None, f"Invalid username or password. ({remaining_attempts} attempts remaining)"

        # Reset login attempts directly in this session
        identity = username.strip().casefold()
        attempt = db.scalars(select(LoginAttempt).where(LoginAttempt.identity == identity)).first()
        if attempt:
            attempt.attempts = 0
            attempt.locked_until = 0.0
            db.commit()

        return user_dict, ""
    finally:
        db.close()


def validate_admin_password_policy(password: str) -> Tuple[bool, str]:
    """Validate admin password: >= 12 chars with at least one letter, digit, and symbol."""
    pw = (password or "").strip()
    if len(pw) < 12:
        return False, "Admin password must be at least 12 characters long."
    if not any(ch.isalpha() for ch in pw):
        return False, "Admin password must include at least one letter."
    if not any(ch.isdigit() for ch in pw):
        return False, "Admin password must include at least one digit."
    if not any(not ch.isalnum() for ch in pw):
        return False, "Admin password must include at least one symbol."
    return True, ""


def ensure_default_user() -> None:
    """Create the initial admin account from REQVERIFY_ADMIN_USER and REQVERIFY_ADMIN_PASSWORD."""
    import logging
    import os

    logger = logging.getLogger(__name__)
    username = os.environ.get("REQVERIFY_ADMIN_USER", "").strip()
    password = os.environ.get("REQVERIFY_ADMIN_PASSWORD", "").strip()
    if not username or not password:
        logger.warning("Set REQVERIFY_ADMIN_USER and REQVERIFY_ADMIN_PASSWORD to create the admin account.")
        return
    valid_pw, reason = validate_admin_password_policy(password)
    if not valid_pw:
        logger.warning("Admin account not created: %s", reason)
        return
    db = SessionLocal()
    try:
        stmt = select(User).where(User.username == username)
        if not db.scalars(stmt).first():
            db.add(User(username=username, password_hash=hash_password(password)))
            db.commit()
    finally:
        db.close()
