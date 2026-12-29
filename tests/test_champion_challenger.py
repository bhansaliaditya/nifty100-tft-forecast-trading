import pandas as pd

from trading.eval.champion_challenger import compare_lockbox_champion_challenger
from trading.eval.leaderboard import lockbox_month_splits, lockbox_split
from test_leaderboard import _ready


def _lockbox_predictions(bars, dataset, config, scale, fold_id, seed=0):
    months = lockbox_month_splits(bars, config)
    rows = []
    for fold in months:
        month = dataset[
            dataset["symbol"].isin(fold.symbols)
            & (dataset["timestamp"] >= fold.test_start)
            & (dataset["timestamp"] < fold.test_end)
            & dataset["is_decision"].astype(bool)
        ]
        for horizon in config["targets"]["horizons"]:
            part = month.loc[month[f"target_{horizon}"].notna(), ["symbol", "timestamp"]].copy()
            if part.empty:
                continue
            part["prediction"] = scale * month.loc[part.index, "oc_0"].to_numpy()
            part["horizon"] = horizon
            part["fold"] = fold_id
            rows.append(part)
    if not rows:
        return pd.DataFrame(columns=["symbol", "timestamp", "prediction", "horizon", "fold"])
    return pd.concat(rows, ignore_index=True)


def test_lockbox_gate_keeps_champion_unless_challenger_pnl_is_higher(config):
    bars, dataset = _ready(config)
    config["retrain"]["min_improvement"] = 0.0
    champion = _lockbox_predictions(bars, dataset, config, scale=-1.0, fold_id=-1)
    weaker = _lockbox_predictions(bars, dataset, config, scale=-1.0, fold_id=0)
    stronger = _lockbox_predictions(bars, dataset, config, scale=1.0, fold_id=0)

    kept = compare_lockbox_champion_challenger(
        config, champion, weaker, bars=bars, dataset=dataset, champion="tft", write=True
    )
    assert kept["full_lockbox"]["promoted"] is False
    assert kept["months"][0]["decision"] == "keep_champion"
    assert kept["months"][0]["model_used"] == "champion_v1"

    promoted = compare_lockbox_champion_challenger(
        config, champion, stronger, bars=bars, dataset=dataset, champion="tft", write=False
    )
    assert promoted["months"][0]["challenger_pnl"] > promoted["months"][0]["champion_pnl"]
    assert promoted["months"][0]["decision"] == "promote_challenger"
    assert promoted["sequential"]["pnl"] == promoted["months"][0]["challenger_pnl"]

    reports = config["paths"]["reports_dir"]
    saved = pd.read_csv(f"{reports}/lockbox_champion_challenger.csv")
    assert list(saved["month"])[-1] == "lockbox"
    fold = lockbox_split(bars, config)
    champ_saved = pd.read_parquet(f"{reports}/champion_v1_lockbox_predictions.parquet")
    assert set(champ_saved["fold"]) == {-1}
    assert champ_saved["timestamp"].min() >= fold.test_start
