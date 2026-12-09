
import sqlite3
from pathlib import Path


# Database location
DATABASE_PATH = Path("data/medidoc_memory.db")


def get_database_connection():
    """Create and return a SQLite database connection."""

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    return connection


def initialize_database():
    """Create the sessions and messages tables if they do not exist."""

    connection = get_database_connection()

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        connection.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id)
                    REFERENCES sessions(session_id)
                    ON DELETE CASCADE
            );
        """)

        connection.commit()

    finally:
        connection.close()


def create_session(session_id: str):
    """Create a new conversation session."""

    if not session_id.strip():
        raise ValueError("Session ID cannot be empty.")

    connection = get_database_connection()

    try:
        connection.execute(
            """
            INSERT OR IGNORE INTO sessions (session_id)
            VALUES (?)
            """,
            (session_id,)
        )

        connection.commit()

    finally:
        connection.close()


def save_message(session_id: str, role: str, content: str):
    """Save a user or assistant message to a conversation."""

    if role not in ("user", "assistant"):
        raise ValueError("Role must be 'user' or 'assistant'.")

    if not content.strip():
        raise ValueError("Message content cannot be empty.")

    connection = get_database_connection()

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        connection.execute(
            """
            INSERT INTO messages (session_id, role, content)
            VALUES (?, ?, ?)
            """,
            (session_id, role, content)
        )

        connection.execute(
            """
            UPDATE sessions
            SET updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
            """,
            (session_id,)
        )

        connection.commit()

    finally:
        connection.close()


def get_chat_history(session_id: str, limit: int = 20) -> list[dict]:
    """Retrieve recent messages from a conversation."""

    if not session_id.strip():
        raise ValueError("Session ID cannot be empty.")

    if limit <= 0:
        raise ValueError("Limit must be greater than zero.")

    connection = get_database_connection()

    try:
        rows = connection.execute(
            """
            SELECT role, content, created_at
            FROM messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit)
        ).fetchall()

        # Reverse the results to get oldest-first order.
        rows.reverse()

        history = [
            {
                "role": row[0],
                "content": row[1],
                "created_at": row[2]
            }
            for row in rows
        ]

        return history

    finally:
        connection.close()


def clear_chat_history(session_id: str):
    """Delete all messages belonging to a conversation."""

    if not session_id.strip():
        raise ValueError("Session ID cannot be empty.")

    connection = get_database_connection()

    try:
        connection.execute(
            "DELETE FROM messages WHERE session_id = ?",
            (session_id,)
        )

        connection.execute(
            """
            UPDATE sessions
            SET updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
            """,
            (session_id,)
        )

        connection.commit()

    finally:
        connection.close()
