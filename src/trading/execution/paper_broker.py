"""Paper broker for simulated MIS fills.

The timing, sizing, and Zerodha charges are the same ones the backtester uses.
A decision at the close of a bar is filled at the next bar's open and closed at
the horizon's bar, or at 15:15. State lives in SQLite so a restart continues
from the last committed fill. Importing this module does not open a database.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from trading.config import resolve_path
from trading.eval.backtest import TRADE_COLUMNS, _at_clock, _schedule, predictions_to_positions
from trading.eval.costs import Order, zerodha_intraday_costs
from trading.models.champion import active_model_name

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    horizon TEXT NOT NULL,
    decision_time TEXT NOT NULL,
    PRIMARY KEY (horizon, decision_time)
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    horizon TEXT NOT NULL,
    decision_time TEXT NOT NULL,
    position_side TEXT NOT NULL,
    order_side TEXT NOT NULL,
    intent TEXT NOT NULL,
    quantity REAL,
    weight REAL NOT NULL,
    notional REAL NOT NULL,
    scheduled_time TEXT NOT NULL,
    status TEXT NOT NULL,
    fill_time TEXT,
    fill_price REAL,
    slippage REAL,
    cost REAL
);
CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    horizon TEXT NOT NULL,
    decision_time TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity REAL,
    weight REAL NOT NULL,
    notional REAL NOT NULL,
    entry_time TEXT NOT NULL,
    exit_time TEXT NOT NULL,
    entry_price REAL,
    exit_price REAL,
    entry_cost REAL,
    exit_cost REAL,
    entry_slippage REAL,
    exit_slippage REAL,
    status TEXT NOT NULL,
    UNIQUE (symbol, horizon, decision_time)
);
"""


class PaperBroker:
    """Simulated broker. Fills, positions, and P&L survive a process restart."""

    def __init__(self, config: dict[str, Any], db_path: str | Path | None = None) -> None:
        self._config = config
        self._model = active_model_name(config)
        self._path = Path(db_path) if db_path is not None else resolve_path(config, "db_path")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self._path)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def submit(self, predictions: pd.DataFrame, horizon: str) -> None:
        """Queue entry orders for one decision time. A repeat of the same hour is ignored."""
        _schedule(self._config, horizon)
        _require(predictions, ["symbol", "timestamp", "prediction"])
        if predictions.empty:
            return
        stamps = pd.to_datetime(predictions["timestamp"])
        if stamps.nunique() != 1:
            raise ValueError("submit needs predictions for one decision time")
        decision = pd.Timestamp(stamps.iloc[0])
        clock = decision.strftime("%H:%M")
        if clock not in self._config["market"]["decision_times"]:
            raise ValueError(f"{clock} is not a decision time")
        key = _stamp_text(decision)
        if self._seen(horizon, key):
            return

        book = predictions_to_positions(predictions, self._config, horizon=horizon, model=self._model)
        schedule = _schedule(self._config, horizon)
        if book.empty or clock not in schedule["entry_for"]:
            self._mark_seen(horizon, key)
            self._db.commit()
            return

        entry_time = _clock_on(decision, schedule["entry_for"][clock])
        exit_time = _clock_on(decision, schedule["exit_for"][clock])
        slot = float(self._config["portfolio"]["capital"]) / schedule["max_concurrent"]
        for row in book.itertuples(index=False):
            notional = abs(float(row.weight)) * slot
            order_side = "buy" if row.side == "long" else "sell"
            self._db.execute(
                """
                INSERT INTO positions (
                    symbol, horizon, decision_time, side, quantity, weight, notional,
                    entry_time, exit_time, status
                ) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, 'pending_entry')
                """,
                (
                    row.symbol,
                    horizon,
                    key,
                    row.side,
                    float(row.weight),
                    notional,
                    _stamp_text(entry_time),
                    _stamp_text(exit_time),
                ),
            )
            self._db.execute(
                """
                INSERT INTO orders (
                    symbol, horizon, decision_time, position_side, order_side, intent,
                    quantity, weight, notional, scheduled_time, status
                ) VALUES (?, ?, ?, ?, ?, 'entry', NULL, ?, ?, ?, 'pending')
                """,
                (
                    row.symbol,
                    horizon,
                    key,
                    row.side,
                    order_side,
                    float(row.weight),
                    notional,
                    _stamp_text(entry_time),
                ),
            )
        self._mark_seen(horizon, key)
        self._db.commit()

    def on_bar(self, bars: pd.DataFrame) -> None:
        """Fill entries at this bar's open, then exits at this bar's close."""
        stamp = _bar_stamp(bars)
        self._fill_entries(bars, stamp)
        self._fill_exits(bars, stamp)
        if stamp.strftime("%H:%M") == self._config["market"]["forced_exit"]:
            self.square_off(bars)
        self._db.commit()

    def square_off(self, bars: pd.DataFrame) -> None:
        """Close every still-open position at the 15:15 close. Already-flat books stay flat."""
        stamp = _bar_stamp(bars)
        if stamp.strftime("%H:%M") != self._config["market"]["forced_exit"]:
            raise ValueError("MIS square-off is only at the forced exit")
        open_rows = self._db.execute(
            "SELECT * FROM positions WHERE status = 'open'"
        ).fetchall()
        prices = _price_map(bars)
        for row in open_rows:
            if row["symbol"] not in prices:
                raise ValueError(f"No square-off bar for {row['symbol']}")
            self._close_position(row, stamp, prices[row["symbol"]]["close"])
        self._db.commit()

    def orders(self) -> pd.DataFrame:
        return _read(self._db, "SELECT * FROM orders ORDER BY id")

    def positions(self) -> pd.DataFrame:
        return _read(self._db, "SELECT * FROM positions ORDER BY id")

    def fills(self) -> pd.DataFrame:
        return _read(self._db, "SELECT * FROM orders WHERE status = 'filled' ORDER BY id")

    def trades(self) -> pd.DataFrame:
        """Closed round trips, with the same columns as the backtester."""
        rows = self._db.execute(
            "SELECT * FROM positions WHERE status = 'closed' ORDER BY decision_time, symbol"
        ).fetchall()
        if not rows:
            return pd.DataFrame(columns=TRADE_COLUMNS)
        records = []
        for row in rows:
            quantity = float(row["quantity"])
            entry = float(row["entry_price"])
            exit_ = float(row["exit_price"])
            direction = 1.0 if row["side"] == "long" else -1.0
            gross = direction * quantity * (exit_ - entry)
            cost = float(row["entry_cost"]) + float(row["exit_cost"])
            records.append({
                "symbol": row["symbol"],
                "timestamp": _parse_stamp(row["decision_time"]),
                "horizon": row["horizon"],
                "side": row["side"],
                "weight": float(row["weight"]),
                "quantity": quantity,
                "entry_time": _parse_stamp(row["entry_time"]),
                "exit_time": _parse_stamp(row["exit_time"]),
                "entry_price": entry,
                "exit_price": exit_,
                "notional": float(row["notional"]),
                "gross_pnl": gross,
                "slippage": float(row["entry_slippage"]) + float(row["exit_slippage"]),
                "cost": cost,
                "net_pnl": gross - cost,
            })
        return pd.DataFrame(records).loc[:, TRADE_COLUMNS]

    def realized_pnl(self) -> float:
        trades = self.trades()
        return 0.0 if trades.empty else float(trades["net_pnl"].sum())

    def _seen(self, horizon: str, decision_time: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM decisions WHERE horizon = ? AND decision_time = ?",
            (horizon, decision_time),
        ).fetchone()
        return row is not None

    def _mark_seen(self, horizon: str, decision_time: str) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO decisions (horizon, decision_time) VALUES (?, ?)",
            (horizon, decision_time),
        )

    def _fill_entries(self, bars: pd.DataFrame, stamp: pd.Timestamp) -> None:
        pending = self._db.execute(
            "SELECT * FROM orders WHERE status = 'pending' AND intent = 'entry' AND scheduled_time = ?",
            (_stamp_text(stamp),),
        ).fetchall()
        prices = _price_map(bars)
        for order in pending:
            if order["symbol"] not in prices:
                continue
            price = float(prices[order["symbol"]]["open"])
            if price <= 0:
                continue
            quantity = float(order["notional"]) / price
            costs = zerodha_intraday_costs(
                Order(order["order_side"], quantity, price, order["symbol"]),
                self._config,
            )
            self._db.execute(
                """
                UPDATE orders
                SET status = 'filled', quantity = ?, fill_time = ?, fill_price = ?, slippage = ?, cost = ?
                WHERE id = ?
                """,
                (quantity, _stamp_text(stamp), price, costs.slippage, costs.total, order["id"]),
            )
            self._db.execute(
                """
                UPDATE positions
                SET status = 'open', quantity = ?, entry_price = ?, entry_cost = ?, entry_slippage = ?
                WHERE symbol = ? AND horizon = ? AND decision_time = ?
                """,
                (
                    quantity,
                    price,
                    costs.total,
                    costs.slippage,
                    order["symbol"],
                    order["horizon"],
                    order["decision_time"],
                ),
            )
            exit_side = "sell" if order["position_side"] == "long" else "buy"
            position = self._db.execute(
                """
                SELECT exit_time FROM positions
                WHERE symbol = ? AND horizon = ? AND decision_time = ?
                """,
                (order["symbol"], order["horizon"], order["decision_time"]),
            ).fetchone()
            self._db.execute(
                """
                INSERT INTO orders (
                    symbol, horizon, decision_time, position_side, order_side, intent,
                    quantity, weight, notional, scheduled_time, status
                ) VALUES (?, ?, ?, ?, ?, 'exit', ?, ?, ?, ?, 'pending')
                """,
                (
                    order["symbol"],
                    order["horizon"],
                    order["decision_time"],
                    order["position_side"],
                    exit_side,
                    quantity,
                    order["weight"],
                    order["notional"],
                    position["exit_time"],
                ),
            )

    def _fill_exits(self, bars: pd.DataFrame, stamp: pd.Timestamp) -> None:
        pending = self._db.execute(
            "SELECT * FROM orders WHERE status = 'pending' AND intent = 'exit' AND scheduled_time = ?",
            (_stamp_text(stamp),),
        ).fetchall()
        prices = _price_map(bars)
        for order in pending:
            if order["symbol"] not in prices:
                continue
            price = float(prices[order["symbol"]]["close"])
            if price <= 0:
                continue
            position = self._db.execute(
                """
                SELECT * FROM positions
                WHERE symbol = ? AND horizon = ? AND decision_time = ?
                """,
                (order["symbol"], order["horizon"], order["decision_time"]),
            ).fetchone()
            self._close_position(position, stamp, price, order_id=order["id"])

    def _close_position(
        self,
        position: sqlite3.Row,
        stamp: pd.Timestamp,
        price: float,
        order_id: int | None = None,
    ) -> None:
        if position["status"] != "open":
            return
        exit_side = "sell" if position["side"] == "long" else "buy"
        costs = zerodha_intraday_costs(
            Order(exit_side, float(position["quantity"]), price, position["symbol"]),
            self._config,
        )
        if order_id is None:
            self._db.execute(
                """
                INSERT INTO orders (
                    symbol, horizon, decision_time, position_side, order_side, intent,
                    quantity, weight, notional, scheduled_time, status,
                    fill_time, fill_price, slippage, cost
                ) VALUES (?, ?, ?, ?, ?, 'exit', ?, ?, ?, ?, 'filled', ?, ?, ?, ?)
                """,
                (
                    position["symbol"],
                    position["horizon"],
                    position["decision_time"],
                    position["side"],
                    exit_side,
                    position["quantity"],
                    position["weight"],
                    position["notional"],
                    _stamp_text(stamp),
                    _stamp_text(stamp),
                    price,
                    costs.slippage,
                    costs.total,
                ),
            )
            self._db.execute(
                """
                UPDATE orders SET status = 'cancelled'
                WHERE symbol = ? AND horizon = ? AND decision_time = ?
                  AND intent = 'exit' AND status = 'pending'
                """,
                (position["symbol"], position["horizon"], position["decision_time"]),
            )
        else:
            self._db.execute(
                """
                UPDATE orders
                SET status = 'filled', fill_time = ?, fill_price = ?, slippage = ?, cost = ?
                WHERE id = ?
                """,
                (_stamp_text(stamp), price, costs.slippage, costs.total, order_id),
            )
        self._db.execute(
            """
            UPDATE positions
            SET status = 'closed', exit_price = ?, exit_cost = ?, exit_slippage = ?, exit_time = ?
            WHERE id = ?
            """,
            (price, costs.total, costs.slippage, _stamp_text(stamp), position["id"]),
        )


def replay_day(
    predictions: pd.DataFrame,
    bars: pd.DataFrame,
    horizon: str,
    config: dict[str, Any],
    db_path: str | Path | None = None,
) -> pd.DataFrame:
    """Walk one session through the paper broker and return the closed trades."""
    if predictions.empty and bars.empty:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    _require(bars, ["symbol", "timestamp", "open", "close"])
    stamps = pd.to_datetime(bars["timestamp"])
    days = stamps.dt.normalize().unique()
    if len(days) != 1:
        raise ValueError("replay_day needs bars from one session")
    broker = PaperBroker(config, db_path)
    try:
        decisions = set(config["market"]["decision_times"])
        pred_stamps = pd.to_datetime(predictions["timestamp"]) if not predictions.empty else pd.Series(dtype="datetime64[ns]")
        for stamp in sorted(stamps.unique()):
            clock = pd.Timestamp(stamp).strftime("%H:%M")
            broker.on_bar(bars.loc[stamps == stamp])
            if clock in decisions and not predictions.empty:
                hour = predictions.loc[pred_stamps == stamp]
                if not hour.empty:
                    broker.submit(hour, horizon)
        return broker.trades()
    finally:
        broker.close()


def _bar_stamp(bars: pd.DataFrame) -> pd.Timestamp:
    _require(bars, ["symbol", "timestamp", "open", "close"])
    if bars.empty:
        raise ValueError("bars are empty")
    stamps = pd.to_datetime(bars["timestamp"])
    if stamps.nunique() != 1:
        raise ValueError("on_bar needs bars for one timestamp")
    if bars["symbol"].duplicated().any():
        raise ValueError("bars has duplicate symbols")
    return pd.Timestamp(stamps.iloc[0])


def _price_map(bars: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        str(row.symbol): {"open": float(row.open), "close": float(row.close)}
        for row in bars.itertuples(index=False)
    }


def _clock_on(decision: pd.Timestamp, clock: str) -> pd.Timestamp:
    stamps = pd.Series([decision])
    clocks = pd.Series([clock])
    return pd.Timestamp(_at_clock(stamps, clocks).iloc[0])


def _stamp_text(stamp: pd.Timestamp) -> str:
    return pd.Timestamp(stamp).isoformat()


def _parse_stamp(value: str) -> pd.Timestamp:
    return pd.Timestamp(value)


def _read(db: sqlite3.Connection, sql: str) -> pd.DataFrame:
    return pd.read_sql_query(sql, db)


def _require(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
