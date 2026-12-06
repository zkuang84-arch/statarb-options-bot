"""
Persistent state for the live / paper hybrid bot (local SQLite, never on a synced drive).

Tables:
  spreads   - one row per vertical spread position (PENDING_OPEN -> OPEN -> PENDING_CLOSE -> CLOSED,
              or CANCELLED if an entry order never fills)
  cooldowns - per ticker / pair, measured in completed trading sessions
  meta      - small key/value store (e.g. last processed session date)
"""

import datetime
import json
import os
import sqlite3
import uuid
from contextlib import closing

from logger import local_data_dir

SPREAD_COLUMNS = (
    "id", "status", "engine", "setup", "pair_id", "pair_dir", "ticker", "direction", "option_type",
    "occ_long", "occ_short", "k_long", "k_short", "expiration", "contracts",
    "entry_limit", "entry_fill", "entry_cost_total", "entry_order_id", "decision_date", "entry_date",
    "peak_pnl_pct", "bars_held", "entry_alpha", "entry_beta", "entry_mu", "entry_sigma",
    "exit_reason", "exit_limit", "exit_fill", "exit_value_total", "exit_order_id", "exit_date",
    "realized_pnl", "quote_source", "notes", "last_mark_value",
)
REAL_COLUMNS = {
    "k_long", "k_short", "entry_limit", "entry_fill", "entry_cost_total", "peak_pnl_pct", "entry_alpha",
    "entry_beta", "entry_mu", "entry_sigma", "exit_limit", "exit_fill", "exit_value_total", "realized_pnl",
    "last_mark_value",
}
INT_COLUMNS = {"contracts", "bars_held"}


class PositionStore:
    def __init__(self, db_file="hybrid_positions.db"):
        if not os.path.isabs(db_file):
            db_file = os.path.join(local_data_dir(), db_file)
        self.db_file = db_file
        self._init()

    def _conn(self):
        c = sqlite3.connect(self.db_file, timeout=15.0)
        c.row_factory = sqlite3.Row
        return c

    def _init(self):
        def typ(c):
            if c == "id":
                return "TEXT PRIMARY KEY"
            return "REAL" if c in REAL_COLUMNS else ("INTEGER" if c in INT_COLUMNS else "TEXT")

        cols = ",\n".join(f"{c} {typ(c)}" for c in SPREAD_COLUMNS)
        with closing(self._conn()) as conn:
            conn.execute(f"CREATE TABLE IF NOT EXISTS spreads (\n{cols}\n)")
            conn.execute("CREATE TABLE IF NOT EXISTS cooldowns (key TEXT PRIMARY KEY, until_session TEXT)")
            conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_spreads_status ON spreads(status)")
            conn.commit()

    # ------------------------------------------------------------ spreads
    def add_pending_open(self, spec):
        sid = spec.get("id") or f"sp_{uuid.uuid4().hex[:12]}"
        row = {c: spec.get(c) for c in SPREAD_COLUMNS}
        row.update({"id": sid, "status": "PENDING_OPEN", "peak_pnl_pct": -1.0, "bars_held": 0})
        with closing(self._conn()) as conn:
            conn.execute(
                f"INSERT INTO spreads ({','.join(SPREAD_COLUMNS)}) VALUES ({','.join('?' * len(SPREAD_COLUMNS))})",
                [row[c] for c in SPREAD_COLUMNS],
            )
            conn.commit()
        return sid

    def update(self, sid, **fields):
        if not fields:
            return
        bad = set(fields) - set(SPREAD_COLUMNS)
        if bad:
            raise KeyError(f"Unknown spread fields: {bad}")
        sets = ", ".join(f"{k} = ?" for k in fields)
        with closing(self._conn()) as conn:
            conn.execute(f"UPDATE spreads SET {sets} WHERE id = ?", [*fields.values(), sid])
            conn.commit()

    def get(self, sid):
        with closing(self._conn()) as conn:
            r = conn.execute("SELECT * FROM spreads WHERE id = ?", (sid,)).fetchone()
            return dict(r) if r else None

    def by_status(self, *statuses):
        q = ",".join("?" * len(statuses))
        with closing(self._conn()) as conn:
            return [dict(r) for r in conn.execute(f"SELECT * FROM spreads WHERE status IN ({q})", statuses)]

    def active(self):
        """Positions that occupy capital / a slot (including unfilled entries and pending exits)."""
        return self.by_status("PENDING_OPEN", "OPEN", "PENDING_CLOSE")

    def closed(self):
        return self.by_status("CLOSED")

    # ---------------------------------------------------------- cooldowns
    def set_cooldown(self, key, until_session_date):
        with closing(self._conn()) as conn:
            conn.execute("INSERT OR REPLACE INTO cooldowns (key, until_session) VALUES (?, ?)",
                         (key, str(until_session_date)))
            conn.commit()

    def in_cooldown(self, key, session_date):
        with closing(self._conn()) as conn:
            r = conn.execute("SELECT until_session FROM cooldowns WHERE key = ?", (key,)).fetchone()
        return bool(r) and str(session_date) < r["until_session"]

    # --------------------------------------------------------------- meta
    def get_meta(self, key, default=None):
        with closing(self._conn()) as conn:
            r = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(r["value"]) if r else default

    def set_meta(self, key, value):
        with closing(self._conn()) as conn:
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, json.dumps(value)))
            conn.commit()
