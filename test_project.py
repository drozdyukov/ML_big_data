import unittest
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from train import features, evaluate, EVENTS, STEP, HOUR


class TestPipeline(unittest.TestCase):
    def test_clusters_and_boundaries(self):
        start,end = EVENTS[0]
        times = [start-HOUR, start-HOUR+STEP, start, end+HOUR]
        m, alarms = evaluate(pd.Series([1]*4,index=times),.5)
        self.assertEqual((len(alarms),m["early"],m["detected"],m["false"]),(3,1,1,1))
        self.assertEqual(m["events"][0]["delay_min"],0)

    def test_no_future_or_gap_fill(self):
        dates = pd.date_range("2020-02-01",periods=14,freq="5min")
        df = pd.DataFrame(1.,index=dates,columns=["pressure","current","comp","samples"])
        df.loc[dates[6],"pressure"]=90
        df = df.drop(dates[7])
        result = features(df)
        self.assertEqual(result.iloc[0].pressure_30,1)
        self.assertEqual(list(result.index),[dates[5],dates[6],dates[13]])

    def test_replay(self):
        df = pd.read_parquet("reports/scores.parquet")
        model,t = joblib.load("reports/model.joblib")
        m = json.loads(Path("reports/metrics.json").read_text())
        np.testing.assert_allclose(-model.score_samples(df[m["features"]]),df.forest)
        self.assertEqual(t,df.forest.loc["2020-03"].quantile(.995))
        self.assertEqual(evaluate(df.forest,t)[0],m["forest"])
