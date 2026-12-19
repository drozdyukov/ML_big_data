"""Chronological anomaly detection on closed five-minute windows."""

import json
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

EVENTS = [
    (pd.Timestamp("2020-" + a), pd.Timestamp("2020-" + b))
    for a, b in [
        ("04-18 00:00", "04-18 23:59"),
        ("05-29 23:30", "05-30 06:00"),
        ("06-05 10:00", "06-07 14:30"),
        ("07-15 14:30", "07-15 19:00"),
    ]
]
TRANSFER_EVENTS = [
    (pd.Timestamp("2022-06-04 10:19:24.300"), pd.Timestamp("2022-06-04 14:22:39.188")),
    (pd.Timestamp("2022-07-11 10:10:18.948"), pd.Timestamp("2022-07-14 10:22:08.046")),
]
HOUR = pd.Timedelta(hours=1)
STEP = pd.Timedelta(minutes=5)


def features(frame):
    x = frame.drop(columns="samples").copy()
    for col in ["pressure", "current", "comp"]:
        x[col + "_30"] = x[col].rolling("30min", min_periods=6).mean()
    return x.dropna()


def evaluate(score, threshold, journal=EVENTS):
    test = score.loc["2020-04-01":]
    active = test[test > threshold].index
    # Notify once per cluster, allowing up to 30 minutes between exceedances.
    alarms = active[active.to_series().diff().fillna(HOUR) > HOUR / 2]
    false = alarms
    events = []
    for start, end in journal:
        early = alarms[(alarms >= start - HOUR) & (alarms < start)]
        during = alarms[(alarms >= start) & (alarms <= end)]
        false = false[(false < start - HOUR) | (false > end)]
        events.append(
            dict(
                start=str(start),
                end=str(end),
                lead_min=round((start - early[0]).total_seconds() / 60, 2)
                if len(early)
                else None,
                delay_min=round((during[0] - start).total_seconds() / 60, 2)
                if len(during)
                else None,
                observed=int(((test.index >= start) & (test.index <= end)).sum()),
            )
        )
    return dict(
        threshold=float(threshold),
        events=events,
        alarms=len(alarms),
        false=len(false),
        false_per_day=len(false) * 288 / len(test),
        early=sum(e["lead_min"] is not None for e in events),
        detected=sum(e["delay_min"] is not None for e in events),
    ), alarms


def main():
    etl = json.loads(Path("reports/etl.json").read_text())
    frames = {}
    profiles = {}
    for year in ["2020", "2022"]:
        frame = pd.read_parquet("data/windows/" + year).set_index("time").sort_index()
        assert (
            frame.index.is_unique
            and frame.samples.sum() == etl["by_year"][year]["rows"]
        )
        frames[year] = features(frame)
        profiles[year] = dict(
            start=str(frame.index.min()),
            end=str(frame.index.max()),
            median_samples=float(frame.samples.median()),
            valid=len(frames[year]),
        )
    x = frames["2020"]
    train = x.loc["2020-02"]
    model = IsolationForest(
        n_estimators=150, max_samples=256, random_state=42, n_jobs=1
    )
    start = perf_counter()
    model.fit(train)
    stats = dict(
        train_s=perf_counter() - start,
        train=len(train),
        val=len(x.loc["2020-03"]),
        features=list(x.columns),
        profiles=profiles,
    )
    scores = pd.concat(frames.values()).sort_index()
    methods = {
        "forest": pd.Series(-model.score_samples(scores), index=scores.index),
        "rule": -scores.p_min,
    }
    for year, journal in [("2020", EVENTS), ("2022", TRANSFER_EVENTS)]:
        results = dict(test=len(frames[year].loc["2020-04-01":]))
        for key, score in methods.items():
            limit = score.loc["2020-03"].quantile(0.995)
            result, alarms = evaluate(score.loc[year], limit, journal)
            for i, event in enumerate(result["events"]):
                event["type"] = "oil" if year == "2022" and i == 1 else "air"
            results[key] = result
            scores.loc[frames[year].index, key] = score.loc[year]
            scores.loc[alarms, key + "_alarm"] = True
        stats[year] = results
    for key in methods:
        scores[key + "_alarm"] = scores[key + "_alarm"].eq(True)
    # Descriptive shift only. Neither threshold is estimated from target data.
    from scipy.stats import ks_2samp

    reference = x.loc["2020-04-01":]
    target = frames["2022"]
    stats["drift"] = {
        k: dict(
            median20=float(reference[k].median()),
            median22=float(target[k].median()),
            ks=float(ks_2samp(reference[k], target[k]).statistic),
        )
        for k in x.columns
    }
    joblib.dump(
        (model, stats["2020"]["forest"]["threshold"]),
        "reports/model.joblib",
        compress=3,
    )
    scores.to_parquet("reports/scores.parquet", compression="zstd")
    Path("reports/metrics.json").write_text(json.dumps(stats, indent=2))
    print(stats["profiles"], flush=True)


if __name__ == "__main__":
    main()
