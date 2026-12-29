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

Hourly bars run from 09:15 to 15:15 IST. Decisions are at 10:15, 11:15, 12:15, 13:15, and 14:15. A decision fills at the next bar's open and is flat by 15:15. The forecast horizon is until the close. A name trades only when its forecast clears a 0.5% cost hurdle. LightGBM and PatchTST skip the hour if either side is empty. TFT until close can trade longs, shorts, or both. Unused slots stay cash.

Walk-forward uses 12 months of training, 1 month of testing, a 1-day embargo, and a 3-month lockbox. The lockbox is scored after the champion is chosen. Champion v1 is the one fit on the pre-lockbox window. Each lockbox month also trains a challenger the same way as the walk-forward sequence models, and the challenger is kept only when it beats the champion after costs.

## Results

Walk-forward P&L until close, with the current trade rules:

| Model | IC | Hit rate | Sharpe | Max drawdown | Gross P&L | Costs | Net P&L |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.023 | 50.5% | -1.21 | -1.27% | +₹3,370 | ₹3,555 | −₹185 |
| PatchTST | 0.023 | 50.7% | -2.86 | -2.58% | +₹6,054 | ₹13,328 | −₹7,274 |
| TFT | 0.098 | 53.0% | 0.36 | -3.87% | +₹47,979 | ₹40,602 | +₹7,376 |

TFT was selected on walk-forward P&L. TFT vs LightGBM is not statistically distinguishable (p = 0.27). PatchTST is worse than TFT on until-close P&L, and that gap is also not distinguishable at 5% (p = 0.09).

The lockbox was scored after TFT was chosen. Champion v1, trained through September, made **+₹881** after ₹2,574 of costs, with until-close Sharpe **1.93**. The monthly walk-forward challenger made **+₹785** after ₹2,540 of costs, Sharpe **2.07**. On the full lockbox the challenger trailed by **₹96**, so champion v1 stays.

The monthly gate kept champion v1 in October (**+₹104** vs **+₹104**) and November (**+₹1,136** vs **+₹807**). In December 1–7 the challenger lost less (**−₹126** vs **−₹360**), so the sequential book uses the challenger that week. October **+₹104**, November **+₹1,136**, and December **−₹126** combine to **+₹1,115** after ₹2,434 of costs. Sequential until-close Sharpe was **2.55** over 42 trading days from 1 Oct to 7 Dec 2026. Walk-forward Sharpe is **0.36** over 44 months. The monthly comparison is in `docs/lockbox_champion_challenger.csv`.

![Walk-forward equity after costs](docs/equity_curve.png)

![Sequential lockbox equity after costs](docs/lockbox_equity.png)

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

Lockbox champion versus monthly challenger, using the saved prediction files:

```bash
python -m trading.eval.champion_challenger
```

## Limitations

- The universe is today's Nifty 100 list, so the history has survivorship bias.
- Paper fills use 3 bps slippage per side. That is optimistic for larger size.
- Walk-forward TFT P&L is positive after costs, and the LightGBM gap is not statistically significant.
- TFT's published files are point forecasts. Dashboard bands are historical residual ranges, not model quantiles.
- The live loop does not run by itself. Each hour has to be started on this Mac.
- The public demo is a saved snapshot, not a live feed.
- This system is for research. Paper trade for months and match the backtest before any real capital.

## Tests

```bash
pytest
```

Network tests are skipped by default. Run them with `pytest -m network`.
