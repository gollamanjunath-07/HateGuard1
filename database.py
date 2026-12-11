import os
import sqlite3
from datetime import datetime
from werkzeug.security import generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, "hate_speech.db")


def get_connection():
    """Return a SQLite connection with dictionary-style row access."""
    conn = sqlite3.connect(DATABASE, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def create_database():
    """Create or migrate tables and ensure default moderator account exists."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            created_at TEXT
        )
    """)

    cursor.execute("PRAGMA table_info(users)")
    user_columns = {row["name"] for row in cursor.fetchall()}

    if "email" not in user_columns:
        cursor.execute("ALTER TABLE users ADD COLUMN email TEXT")
    if "created_at" not in user_columns:
        cursor.execute("ALTER TABLE users ADD COLUMN created_at TEXT")
    if "role" not in user_columns:
        cursor.execute(
            "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'"
        )

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            text TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL,
            created_at TEXT,
            status TEXT DEFAULT 'Safe'
        )
    """)

    cursor.execute("PRAGMA table_info(predictions)")
    prediction_columns = {row["name"] for row in cursor.fetchall()}

    if "username" not in prediction_columns:
        cursor.execute("ALTER TABLE predictions ADD COLUMN username TEXT")
    if "confidence" not in prediction_columns:
        cursor.execute("ALTER TABLE predictions ADD COLUMN confidence REAL")
    if "created_at" not in prediction_columns:
        cursor.execute("ALTER TABLE predictions ADD COLUMN created_at TEXT")
    if "status" not in prediction_columns:
        cursor.execute(
            "ALTER TABLE predictions ADD COLUMN status TEXT DEFAULT 'Safe'"
        )

    cursor.execute("""
        UPDATE predictions
        SET status = CASE
            WHEN prediction IN ('Hate Speech', 'Offensive') THEN 'Flagged'
            ELSE 'Safe'
        END
        WHERE status IS NULL OR status = ''
    """)

    admin = cursor.execute(
        "SELECT id FROM users WHERE username = ?", ("admin",)
    ).fetchone()

    if admin is None:
        hashed_password = generate_password_hash(
            "admin123", method="pbkdf2:sha256"
        )
        cursor.execute(
            """
            INSERT INTO users (username, email, password, role, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "admin",
                "admin@hateguard.local",
                hashed_password,
                "moderator",
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        print("Default moderator account created (admin / admin123).")
    else:
        cursor.execute(
            "UPDATE users SET role = 'moderator' WHERE username = 'admin'"
        )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    create_database()
    print("Database created successfully.")
