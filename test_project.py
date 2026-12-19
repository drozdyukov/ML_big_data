import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train import EVENTS, HOUR, STEP, TRANSFER_EVENTS, evaluate, features


class TestPipeline(unittest.TestCase):
    def test_clusters_and_boundaries(self):
        start, end = EVENTS[0]
        times = [start - HOUR, start - HOUR + STEP, start, end + HOUR]
        m, alarms = evaluate(pd.Series([1] * 4, index=times), 0.5)
        self.assertEqual(
            (len(alarms), m["early"], m["detected"], m["false"]), (3, 1, 1, 1)
        )
        self.assertEqual(m["events"][0]["delay_min"], 0)

    def test_no_future_or_gap_fill(self):
        dates = pd.date_range("2020-02-01", periods=14, freq="5min")
        df = pd.DataFrame(
            1.0, index=dates, columns=["pressure", "current", "comp", "samples"]
        )
        df.loc[dates[6], "pressure"] = 90
        df = df.drop(dates[7])
        result = features(df)
        self.assertEqual(result.iloc[0].pressure_30, 1)
        self.assertEqual(list(result.index), [dates[5], dates[6], dates[13]])

    def test_replay(self):
        df = pd.read_parquet("reports/scores.parquet")
        model, t = joblib.load("reports/model.joblib")
        m = json.loads(Path("reports/metrics.json").read_text())
        np.testing.assert_allclose(-model.score_samples(df[m["features"]]), df.forest)
        self.assertEqual(t, df.forest.loc["2020-03"].quantile(0.995))
        for year, journal in [("2020", EVENTS), ("2022", TRANSFER_EVENTS)]:
            for method in ["forest", "rule"]:
                expected = m[year][method]
                self.assertEqual(expected["threshold"], m["2020"][method]["threshold"])
                actual, alarms = evaluate(
                    df[method].loc[year], expected["threshold"], journal
                )
                for event in expected["events"]:
                    event.pop("type")
                self.assertEqual(actual, expected)
                self.assertTrue(
                    df.loc[year].index[df.loc[year, method + "_alarm"]].equals(alarms)
                )

    def test_fractional_time(self):
        start, _ = TRANSFER_EVENTS[0]
        s = pd.Series(
            [1.0, 1.0], index=[start - pd.Timedelta(minutes=40), start.ceil("5min")]
        )
        r, _ = evaluate(s, 0.5, TRANSFER_EVENTS)
        self.assertEqual(r["events"][0]["delay_min"], 0.60)
        self.assertEqual(r["events"][0]["lead_min"], 40)

    def test_both_sources(self):
        etl = json.loads(Path("reports/etl.json").read_text())
        self.assertEqual(etl["rows"], 8633888)
        self.assertEqual(etl["by_year"]["2022"]["rows"], 7116940)
        m = json.loads(Path("reports/metrics.json").read_text())
        self.assertEqual(m["2020"]["forest"]["detected"], 4)
        self.assertEqual(m["2020"]["forest"]["false"], 14)
        self.assertEqual(
            [e["type"] for e in m["2022"]["forest"]["events"]], ["air", "oil"]
        )
