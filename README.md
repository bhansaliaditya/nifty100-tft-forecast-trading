# Nifty 100 hourly paper trading

End-to-end research system that forecasts short-term returns for Nifty 100 stocks every hour, paper-trades a long/short MIS book of ₹1,00,000 with Zerodha costs, and retrains a champion model each month. This is a research project. It does not trade real money. 

## Architecture

```mermaid
flowchart LR
    Upstox[Upstox hourly bars] --> Features[Features and targets]
    Features --> Models[LightGBM / PatchTST / TFT]
    Models --> Backtest[Walk-forward backtest after costs]
    Backtest --> Champion[Champion TFT]
    Champion --> Live[Hourly paper loop]
    Live --> SQLite[(SQLite paper book)]
    Live --> Dashboard[Streamlit dashboard]
    SQLite --> Dashboard
    Backtest --> Dashboard
    Live --> Retrain[Monthly challenger]
    Retrain --> Champion
```

Hourly bars run from 09:15 to 15:15 IST. Decisions are at 10:15, 11:15, 12:15, 13:15, and 14:15. A decision fills at the next bar's open and is flat by 15:15. Horizons are the next 3 hours and until the close. A name trades only when its forecast clears a 0.5% cost hurdle. Next 3 hours, LightGBM, and PatchTST skip the hour if either side is empty. TFT until close can trade longs, shorts, or both. Unused slots stay cash.

Walk-forward uses 12 months of training, 1 month of testing, a 1-day embargo, and a 3-month lockbox. The lockbox is scored once after the champion is chosen.

## Results

Walk-forward P&L, both horizons, with the current trade rules:

| Model | IC | Hit rate | Sharpe | Max drawdown | Gross P&L | Costs | Net P&L |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.018 | 50.5% | -4.63 | -1.27% | +₹3,521 | ₹6,538 | −₹3,017 |
| PatchTST | 0.019 | 50.7% | -9.04 | -2.58% | +₹9,054 | ₹23,041 | −₹13,987 |
| TFT | 0.073 | 52.0% | -1.00 | -3.87% | +₹55,548 | ₹50,430 | +₹5,118 |

TFT was selected on walk-forward P&L. Until close made **+₹7,376**; next 3 hours made **−₹2,259**. TFT vs LightGBM on both horizons is not statistically distinguishable (p = 0.18). PatchTST is worse than TFT on until-close and both-horizon P&L.

The lockbox was scored once after TFT was chosen. Champion v1 made **+₹880** after ₹3,661 of costs. Until-close lockbox Sharpe was **1.93**.

A later champion/challenger pass kept champion v1 in October and November, then used the walk-forward challenger in December because it lost less that week. October made **+₹11**, November **+₹1,228**, and December **−₹126**, for **+₹1,114** after costs. That sequential book had Sharpe **2.22** on both horizons and **2.55** until close. Walk-forward Sharpe is **−1.00** over 44 months. The lockbox Sharpe is over 42 trading days from 1 Oct to 7 Dec 2026.

![Walk-forward equity after costs](docs/walkforward_equity.png)

LightGBM made no trades after March 2025, so its equity stays flat through September 2026.

![Dashboard live signals](docs/dashboard_signals.png)

![Dashboard model leaderboard](docs/dashboard_leaderboard.png)

## Run locally

```bash
pip install -e ".[dev]"
python -m trading.execution.live
```

The live loop handles the latest closed bar clock. Run it again after each later hourly bar. It is safe to run twice for the same clock.

Private dashboard, password protected:

```bash
export DASHBOARD_PASSWORD=choose-a-password
streamlit run dashboard/app.py
```

Seven pages: live signals, paper portfolio, model leaderboard, backtest explorer, live vs backtest, model history, and data health. Live signals show the top 5 and bottom 5 names.

Public read-only demo: set `DASHBOARD_PUBLIC=1` and point the app at `dashboard/app.py`. The demo reads the committed snapshot in `dashboard/demo/`, because `data/` is gitignored. That snapshot includes 23 Dec 2026 signals. The saved paper session closed no trades.

Rebuild the snapshot after new reports:

```bash
python -m trading.dashboard.snapshot
```

Monthly retrain, when you want a new challenger:

```bash
python -m trading.pipelines.weekly_retrain
```

## Limitations

- The universe is today's Nifty 100 list, so the history has survivorship bias.
- Paper fills use 3 bps slippage per side. That is optimistic for larger size.
- Walk-forward TFT P&L is positive after costs, but Sharpe is still negative and the LightGBM gap is not statistically significant.
- TFT's published files are point forecasts. Dashboard bands are historical residual ranges, not model quantiles.
- The live loop does not run by itself. Each hour has to be started.
- The public demo is a saved snapshot, not a live feed.
- This system is for research. Paper trade for months and match the backtest before any real capital.

## Tests

```bash
pytest
```

Network tests are skipped by default. Run them with `pytest -m network`.
