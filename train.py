"""Chronological anomaly detection on closed five-minute windows."""
import json
from pathlib import Path
from time import perf_counter
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

EVENTS = [(pd.Timestamp("2020-"+a), pd.Timestamp("2020-"+b)) for a,b in [
    ("04-18 00:00","04-18 23:59"), ("05-29 23:30","05-30 06:00"),
    ("06-05 10:00","06-07 14:30"), ("07-15 14:30","07-15 19:00")]]
HOUR = pd.Timedelta(hours=1)
STEP = pd.Timedelta(minutes=5)


def features(frame):
    x = frame.drop(columns="samples").copy()
    for col in ["pressure","current","comp"]:
        x[col+"_30"] = x[col].rolling("30min", min_periods=6).mean()
    return x.dropna()


def evaluate(score, threshold):
    test = score.loc["2020-04-01":]
    active = test[test > threshold].index
    # Notify once per cluster, allowing up to 30 minutes between exceedances.
    alarms = active[active.to_series().diff().fillna(HOUR) > HOUR/2]
    false = alarms
    events = []
    for start, end in EVENTS:
        early = alarms[(alarms>=start-HOUR) & (alarms<start)]
        during = alarms[(alarms>=start) & (alarms<=end)]
        false = false[(false<start-HOUR) | (false>end)]
        events.append(dict(start=str(start),end=str(end),
            lead_min=int((start-early[0]).total_seconds()/60) if len(early) else None,
            delay_min=int((during[0]-start).total_seconds()/60) if len(during) else None,
            observed=int(((test.index>=start)&(test.index<=end)).sum())))
    return dict(threshold=float(threshold),events=events, alarms=len(alarms),
                false=len(false), false_per_day=len(false)*288/len(test),
                early=sum(e["lead_min"] is not None for e in events),
                detected=sum(e["delay_min"] is not None for e in events)), alarms


def main():
    frame = pd.read_parquet("data/bins").set_index("time").sort_index()
    assert frame.index.is_unique and frame.samples.sum()==1516948
    x = features(frame)
    train = x.loc["2020-02"]
    model = IsolationForest(n_estimators=150,max_samples=256,random_state=42,n_jobs=1)
    start = perf_counter()
    model.fit(train)
    stats = dict(train_s=perf_counter()-start,train=len(train),val=len(x.loc["2020-03"]),
                 test=len(x.loc["2020-04-01":]),features=list(x.columns))
    scores = {"forest":pd.Series(-model.score_samples(x),index=x.index),"rule":-x.p_min}
    for key,score in scores.items():
        limit = score.loc["2020-03"].quantile(.995)
        stats[key], alarms = evaluate(score,limit)
        x[key] = score
        x[key+"_alarm"] = x.index.isin(alarms)
    joblib.dump((model,stats["forest"]["threshold"]), "reports/model.joblib",compress=3)
    x.to_parquet("reports/scores.parquet",compression="zstd")
    Path("reports/metrics.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=="__main__":
    main()
