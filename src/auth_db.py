from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
SQLITE_PATH = BASE_DIR / "data" / "agrisense.db"

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # pragma: no cover
    psycopg = None
    dict_row = None


def _get_database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def _get_pepper() -> bytes:
    pepper = os.getenv("AUTH_PEPPER", "")
    if not pepper:
        pepper = "agrisense-dev-pepper-change-in-prod"
    return pepper.encode("utf-8")


def _is_postgres_url(url: str) -> bool:
    return url.startswith(("postgres://", "postgresql://"))


def hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    peppered = password.encode("utf-8") + _get_pepper()
    digest = hashlib.pbkdf2_hmac("sha256", peppered, salt, iterations=260_000)
    return salt.hex(), digest.hex()


def verify_password(password: str, salt_hex: str, expected_hash_hex: str) -> bool:
    if not expected_hash_hex:
        return False

    # Legacy support if an older row stored "salt$hash" inside password_hash
    if not salt_hex and "$" in expected_hash_hex:
        legacy_salt, legacy_hash = expected_hash_hex.split("$", 1)
        _, computed_legacy = hash_password(password, salt_hex=legacy_salt)
        return hmac.compare_digest(computed_legacy, legacy_hash)

    if not salt_hex:
        return False

    _, computed_hex = hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(computed_hex, expected_hash_hex)


@contextmanager
def get_db_connection():
    db_url = _get_database_url()
    if db_url and _is_postgres_url(db_url) and psycopg is not None:
        conn = psycopg.connect(db_url, row_factory=dict_row)
        try:
            yield ("pg", conn)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return

    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield ("sqlite", conn)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_sqlite_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cols = {row["name"] for row in cur.execute("PRAGMA table_info(users)").fetchall()}
    if "password_salt" not in cols:
        cur.execute("ALTER TABLE users ADD COLUMN password_salt TEXT NOT NULL DEFAULT ''")
    if "password_hash" not in cols:
        cur.execute("ALTER TABLE users ADD COLUMN password_hash TEXT NOT NULL DEFAULT ''")
    if "created_at" not in cols:
        cur.execute("ALTER TABLE users ADD COLUMN created_at TEXT NOT NULL DEFAULT ''")


def init_db() -> None:
    with get_db_connection() as (kind, conn):
        cur = conn.cursor()
        if kind == "pg":
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    full_name VARCHAR(120) NOT NULL,
                    email VARCHAR(180) UNIQUE NOT NULL,
                    password_salt VARCHAR(64) NOT NULL DEFAULT '',
                    password_hash VARCHAR(128) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                ALTER TABLE users
                ADD COLUMN IF NOT EXISTS password_salt VARCHAR(64) NOT NULL DEFAULT '';
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id SERIAL PRIMARY KEY,
                    user_email VARCHAR(180),
                    inputs_json JSONB NOT NULL,
                    recommended_crop VARCHAR(80) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
        else:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_salt TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            _migrate_sqlite_schema(conn)
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_email TEXT,
                    inputs_json TEXT NOT NULL,
                    recommended_crop TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )


def signup_user(full_name: str, email: str, password: str) -> tuple[bool, str]:
    name = (full_name or "").strip()
    norm_email = (email or "").strip().lower()
    if len(name) < 2:
        return False, "Please enter a valid full name or farm name."
    if "@" not in norm_email or "." not in norm_email.split("@")[-1]:
        return False, "Please enter a valid email address."
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters."

    salt_hex, hash_hex = hash_password(password)
    now_iso = datetime.now(timezone.utc).isoformat()

    try:
        with get_db_connection() as (kind, conn):
            cur = conn.cursor()
            if kind == "pg":
                cur.execute(
                    """
                    INSERT INTO users (full_name, email, password_salt, password_hash)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (name, norm_email, salt_hex, hash_hex),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO users (full_name, email, password_salt, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (name, norm_email, salt_hex, hash_hex, now_iso),
                )
        return True, "Account created successfully."
    except Exception as exc:
        err_text = str(exc).lower()
        if "unique" in err_text or "duplicate" in err_text:
            return False, "An account with this email already exists."
        return False, f"Database error during sign up: {exc}"


def login_user(email: str, password: str) -> tuple[bool, str, dict[str, Any] | None]:
    norm_email = (email or "").strip().lower()
    if not norm_email or not password:
        return False, "Email and password are required.", None

    try:
        with get_db_connection() as (kind, conn):
            cur = conn.cursor()
            if kind == "pg":
                cur.execute(
                    "SELECT id, full_name, email, password_salt, password_hash FROM users WHERE email = %s",
                    (norm_email,),
                )
                row = cur.fetchone()
            else:
                cur.execute(
                    "SELECT id, full_name, email, password_salt, password_hash FROM users WHERE email = ?",
                    (norm_email,),
                )
                row = cur.fetchone()

        if not row:
            return False, "Invalid email or password.", None

        row_dict = dict(row)
        salt_hex = row_dict.get("password_salt") or ""
        hash_hex = row_dict.get("password_hash") or ""
        if not verify_password(password, salt_hex, hash_hex):
            return False, "Invalid email or password.", None

        return (
            True,
            "Login successful.",
            {
                "id": row_dict["id"],
                "full_name": row_dict["full_name"],
                "email": row_dict["email"],
            },
        )
    except Exception as exc:
        return False, f"Database error during login: {exc}", None


def save_prediction_record(
    user_email: str | None,
    inputs: dict[str, float],
    recommended_crop: str,
) -> None:
    payload = json.dumps(inputs)
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        with get_db_connection() as (kind, conn):
            cur = conn.cursor()
            if kind == "pg":
                cur.execute(
                    """
                    INSERT INTO prediction_logs (user_email, inputs_json, recommended_crop)
                    VALUES (%s, %s::jsonb, %s)
                    """,
                    (user_email, payload, recommended_crop),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO prediction_logs (user_email, inputs_json, recommended_crop, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (user_email, payload, recommended_crop, now_iso),
                )
    except Exception:
        pass