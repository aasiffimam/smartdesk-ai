"""Long-term, cross-session memory keyed by employee email.

LangGraph's checkpointer (agent/graph.py) persists one conversation
thread's state across a restart, but a brand-new session gets a brand-new
thread by default -- it has no way to recognise a *returning* employee
across separate sessions, since nothing identifies who a session belongs
to until an email happens to come up. This module is the other half: a
small SQLite table, keyed by email rather than thread_id, that survives
across every session and every thread, so a returning employee can be
greeted with what the agent remembers once they identify themselves.

Usage:
    from agent.employee_memory import recall, remember
"""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMORY_DB_PATH = PROJECT_ROOT / "employee_memory.db"


@dataclass
class EmployeeMemory:
    """What is remembered about one employee across sessions."""

    email: str
    first_seen: str
    last_seen: str
    questions_asked: int
    last_question: Optional[str]


def _connect() -> sqlite3.Connection:
    """Open the memory database, creating its table on first use."""
    conn = sqlite3.connect(MEMORY_DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS employee_memory (
            email TEXT PRIMARY KEY,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            questions_asked INTEGER NOT NULL DEFAULT 0,
            last_question TEXT
        )
        """
    )
    return conn


def recall(email: str) -> Optional[EmployeeMemory]:
    """Look up what is remembered about this employee from past sessions.

    Args:
        email: The employee's email address.

    Returns:
        An EmployeeMemory if this employee has been seen before (in this
        session or any previous one), else None.
    """
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT email, first_seen, last_seen, questions_asked, last_question "
            "FROM employee_memory WHERE email = ?",
            (email,),
        ).fetchone()
    return EmployeeMemory(*row) if row else None


def remember(email: str, question: Optional[str] = None) -> None:
    """Record that this employee was seen, updating their running history.

    Args:
        email: The employee's email address.
        question: The question they just asked, if there is one worth
            recording (a status-check turn has none). Kept as the most
            recent question regardless of how long ago it was asked.
    """
    now = datetime.now(timezone.utc).isoformat()
    with closing(_connect()) as conn:
        existing = conn.execute(
            "SELECT 1 FROM employee_memory WHERE email = ?", (email,)
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO employee_memory "
                "(email, first_seen, last_seen, questions_asked, last_question) "
                "VALUES (?, ?, ?, ?, ?)",
                (email, now, now, 1 if question else 0, question),
            )
        else:
            conn.execute(
                "UPDATE employee_memory SET last_seen = ?, "
                "questions_asked = questions_asked + ?, "
                "last_question = COALESCE(?, last_question) WHERE email = ?",
                (now, 1 if question else 0, question, email),
            )
        conn.commit()
