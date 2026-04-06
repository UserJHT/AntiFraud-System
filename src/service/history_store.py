import json
import sqlite3
from pathlib import Path


def init_history_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mode TEXT NOT NULL,
                input_text TEXT,
                probability REAL,
                risk_level TEXT,
                evidences_json TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def save_history_record(
    db_path: Path,
    mode: str,
    input_text: str,
    probability: float,
    risk_level: str,
    evidences: list,
) -> int:
    evidences_json = json.dumps(evidences or [], ensure_ascii=False)
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.execute(
            """
            INSERT INTO detection_history (mode, input_text, probability, risk_level, evidences_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (mode, input_text, float(probability), risk_level, evidences_json),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_history_records(db_path: Path, limit: int = 20, mode: str | None = None) -> list[dict]:
    safe_limit = max(1, min(int(limit), 100))
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        if mode:
            rows = conn.execute(
                """
                SELECT id, mode, input_text, probability, risk_level, evidences_json, created_at
                FROM detection_history
                WHERE mode = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (mode, safe_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, mode, input_text, probability, risk_level, evidences_json, created_at
                FROM detection_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()

    out = []
    for row in rows:
        try:
            evidences = json.loads(row["evidences_json"] or "[]")
        except Exception:
            evidences = []
        out.append(
            {
                "id": int(row["id"]),
                "mode": row["mode"],
                "input_text": row["input_text"] or "",
                "probability": float(row["probability"] or 0.0),
                "risk_level": row["risk_level"] or "Low",
                "evidences": evidences,
                "created_at": row["created_at"],
            }
        )
    return out
