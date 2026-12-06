from contextlib import closing
import datetime
import json
import logging
import logging.handlers
import os
import sqlite3
import sys
import urllib.request


def local_data_dir():
    """
    Local (non-synced) folder for SQLite databases and logs. Google Drive / OneDrive sync can
    lock or corrupt SQLite files, so runtime state never lives in the synced project folder.
    Override with STATARB_DATA_DIR.
    """
    base = os.getenv("STATARB_DATA_DIR") or os.path.join(
        os.getenv("LOCALAPPDATA") or os.path.expanduser("~"), "StatArbBot"
    )
    os.makedirs(base, exist_ok=True)
    return base


def setup_logging():
    root_logger = logging.getLogger("StatArb")
    if not root_logger.handlers:
        root_logger.setLevel(logging.INFO)
        formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        try:
            log_file = os.path.join(local_data_dir(), "stat_arb_bot.log")
            file_handler = logging.handlers.RotatingFileHandler(
                log_file, maxBytes=10 * 1024 * 1024, backupCount=20, encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except Exception:
            pass
        root_logger.propagate = False


def get_logger(name):
    setup_logging()
    return logging.getLogger(f"StatArb.{name}")


def push_webhook(event_type, message, status="INFO"):
    """Dispatches optional Discord/Slack webhook alerts if WEBHOOK_URL is configured."""
    webhook_url = os.getenv("WEBHOOK_URL", "").strip()
    if not webhook_url or "your_webhook" in webhook_url.lower():
        return False

    payload = {
        "content": f"**[{status}] [{event_type}]**\n{message}"
    }
    try:
        req = urllib.request.Request(
            webhook_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "StatArbBot/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return 200 <= resp.status < 300
    except Exception as e:
        get_logger("Webhook").warning(f"Webhook dispatch failed: {e}")
        return False


class StatArbLogger:
    """
    SQLite telemetry & audit trail. Stored in local_data_dir() (not the synced project folder).
    """

    def __init__(self, db_file="stat_arb_snapshots.db"):
        if not os.path.isabs(db_file):
            db_file = os.path.join(local_data_dir(), db_file)
        self.db_file = db_file
        self._init_db()

    def _init_db(self):
        with closing(sqlite3.connect(self.db_file, timeout=15.0)) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS pair_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    pair_id TEXT,
                    ticker_a TEXT,
                    ticker_b TEXT,
                    price_a REAL,
                    price_b REAL,
                    beta_kalman REAL,
                    adf_pvalue REAL,
                    half_life REAL,
                    hurst REAL,
                    composite_z REAL,
                    signal_action TEXT,
                    reason TEXT
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS pair_trades (
                    trade_id TEXT PRIMARY KEY,
                    pair_id TEXT,
                    ticker_a TEXT,
                    ticker_b TEXT,
                    direction TEXT,
                    execution_mode TEXT,
                    status TEXT,
                    entry_timestamp TEXT,
                    exit_timestamp TEXT,
                    qty_a INTEGER,
                    qty_b INTEGER,
                    side_a TEXT,
                    side_b TEXT,
                    entry_price_a REAL,
                    entry_price_b REAL,
                    exit_price_a REAL,
                    exit_price_b REAL,
                    entry_beta REAL,
                    entry_z REAL,
                    exit_z REAL,
                    half_life REAL,
                    notional_allocated REAL,
                    realized_pnl REAL,
                    realized_pnl_pct REAL,
                    exit_reason TEXT
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS active_pair_state (
                    pair_id TEXT PRIMARY KEY,
                    trade_id TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    execution_mode TEXT NOT NULL,
                    ticker_a TEXT NOT NULL,
                    ticker_b TEXT NOT NULL,
                    qty_a INTEGER NOT NULL,
                    qty_b INTEGER NOT NULL,
                    side_a TEXT NOT NULL,
                    side_b TEXT NOT NULL,
                    entry_price_a REAL NOT NULL,
                    entry_price_b REAL NOT NULL,
                    entry_beta REAL NOT NULL,
                    entry_z REAL NOT NULL,
                    best_z REAL NOT NULL,
                    half_life REAL NOT NULL,
                    entry_timestamp TEXT NOT NULL,
                    bars_held INTEGER DEFAULT 0
                )
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_pair_eval_ts ON pair_evaluations(timestamp, pair_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_pair_trades_status ON pair_trades(status, pair_id)")
            conn.commit()

    def log_evaluation(
        self,
        pair_id,
        ticker_a,
        ticker_b,
        price_a,
        price_b,
        beta_kalman,
        adf_pvalue,
        half_life,
        hurst,
        composite_z,
        signal_action,
        reason="",
    ):
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        def _clean(val):
            try:
                f = float(val)
                return f if (f == f and abs(f) != float("inf")) else None
            except (TypeError, ValueError):
                return None

        with closing(sqlite3.connect(self.db_file, timeout=15.0)) as conn:
            conn.execute(
                """
                INSERT INTO pair_evaluations (
                    timestamp, pair_id, ticker_a, ticker_b, price_a, price_b,
                    beta_kalman, adf_pvalue, half_life, hurst, composite_z,
                    signal_action, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    pair_id,
                    ticker_a,
                    ticker_b,
                    _clean(price_a),
                    _clean(price_b),
                    _clean(beta_kalman),
                    _clean(adf_pvalue),
                    _clean(half_life),
                    _clean(hurst),
                    _clean(composite_z),
                    str(signal_action),
                    str(reason),
                ),
            )
            conn.commit()

    def log_pair_open(
        self,
        trade_id,
        pair_id,
        ticker_a,
        ticker_b,
        direction,
        execution_mode,
        qty_a,
        qty_b,
        side_a,
        side_b,
        entry_price_a,
        entry_price_b,
        entry_beta,
        entry_z,
        half_life,
        notional_allocated,
    ):
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with closing(sqlite3.connect(self.db_file, timeout=15.0)) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO pair_trades (
                    trade_id, pair_id, ticker_a, ticker_b, direction, execution_mode,
                    status, entry_timestamp, qty_a, qty_b, side_a, side_b,
                    entry_price_a, entry_price_b, entry_beta, entry_z, half_life, notional_allocated
                ) VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(trade_id),
                    pair_id,
                    ticker_a,
                    ticker_b,
                    direction,
                    execution_mode,
                    ts,
                    int(qty_a),
                    int(qty_b),
                    side_a,
                    side_b,
                    float(entry_price_a),
                    float(entry_price_b),
                    float(entry_beta),
                    float(entry_z),
                    float(half_life) if half_life != float("inf") else 15.0,
                    float(notional_allocated),
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO active_pair_state (
                    pair_id, trade_id, direction, execution_mode, ticker_a, ticker_b,
                    qty_a, qty_b, side_a, side_b, entry_price_a, entry_price_b,
                    entry_beta, entry_z, best_z, half_life, entry_timestamp, bars_held
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    pair_id,
                    str(trade_id),
                    direction,
                    execution_mode,
                    ticker_a,
                    ticker_b,
                    int(qty_a),
                    int(qty_b),
                    side_a,
                    side_b,
                    float(entry_price_a),
                    float(entry_price_b),
                    float(entry_beta),
                    float(entry_z),
                    float(entry_z),
                    float(half_life) if half_life != float("inf") else 15.0,
                    ts,
                ),
            )
            conn.commit()

    def log_pair_closed(
        self,
        pair_id,
        trade_id,
        exit_price_a,
        exit_price_b,
        exit_z,
        realized_pnl,
        realized_pnl_pct,
        exit_reason,
    ):
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with closing(sqlite3.connect(self.db_file, timeout=15.0)) as conn:
            conn.execute(
                """
                UPDATE pair_trades SET
                    status = 'CLOSED',
                    exit_timestamp = ?,
                    exit_price_a = ?,
                    exit_price_b = ?,
                    exit_z = ?,
                    realized_pnl = ?,
                    realized_pnl_pct = ?,
                    exit_reason = ?
                WHERE trade_id = ?
                """,
                (
                    ts,
                    float(exit_price_a),
                    float(exit_price_b),
                    float(exit_z),
                    float(realized_pnl),
                    float(realized_pnl_pct),
                    str(exit_reason),
                    str(trade_id),
                ),
            )
            conn.execute("DELETE FROM active_pair_state WHERE pair_id = ?", (pair_id,))
            conn.commit()

    def get_active_pairs(self):
        with closing(sqlite3.connect(self.db_file, timeout=15.0)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM active_pair_state").fetchall()
            return [dict(r) for r in rows]

    def update_active_pair_progress(self, pair_id, best_z, bars_held):
        with closing(sqlite3.connect(self.db_file, timeout=15.0)) as conn:
            conn.execute(
                """
                UPDATE active_pair_state
                SET best_z = ?, bars_held = ?
                WHERE pair_id = ?
                """,
                (float(best_z), int(bars_held), pair_id),
            )
            conn.commit()

    def prune_evaluations(self, days_to_keep=14):
        cutoff = (datetime.datetime.now() - datetime.timedelta(days=days_to_keep)).strftime("%Y-%m-%d %H:%M:%S")
        with closing(sqlite3.connect(self.db_file, timeout=15.0)) as conn:
            cur = conn.execute("DELETE FROM pair_evaluations WHERE timestamp < ?", (cutoff,))
            conn.commit()
            return cur.rowcount
