"""Exercise the revised CLI through selection, frozen masks and Test scoring."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "80-20"))
import run_gnb_comparison as comparison
from prepare_data import sha
from run_pilot import score_test
from study import MAIN, TIDE


class RevisedPipelineTest(unittest.TestCase):
    def test_smoke_and_resume(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "benchmark"
            arrays = data / "data" / "npz"
            splits = data / "splits"
            arrays.mkdir(parents=True)
            splits.mkdir()
            dataset = "synthetic"
            number_features = 20
            rng = np.random.default_rng(42)
            y = np.tile([0, 1], 60)
            X = rng.normal(size=(len(y), number_features))
            X[:, 0] += 1.5 * y
            prepared = arrays / f"{dataset}.npz"
            partition = splits / f"{dataset}.npz"
            np.savez(prepared, X=X, y=y)
            np.savez(partition, r00_train=np.arange(72), r00_validation=np.arange(72, 96),
                     r00_test=np.arange(96, 120))
            entry = {"id": dataset, "p": number_features, "prepared_sha256": sha(prepared),
                     "splits_sha256": sha(partition)}
            runs = root / "runs"
            output = runs / "smoke/synthetic-budget-200/lambda0-comparison/gnb"
            plan_path = output / "selection_plan.csv"
            result_path = output / "results.csv"
            selections_at_test = []

            def score_frozen_mask(data_root, row):
                plan = pd.read_csv(plan_path, dtype={"candidate": str}).set_index("method")
                self.assertEqual(set(plan.index), set(MAIN))
                self.assertEqual(plan.loc[row["method"], "candidate"], row["candidate"])
                self.assertNotIn("test_ba", plan.columns)
                selections_at_test.append(row["method"])
                return score_test(data_root, row)

            command = ["run_gnb_comparison.py", "--dataset", dataset, "--learners", "GNB",
                       "--budget", "200", "--workers", "1"]
            # Keep two registered datasets to exercise CLI dataset filtering.
            other = {**entry, "id": "unprepared"}
            with patch.object(comparison, "dataset_entries", return_value=[entry, other]), \
                 patch.object(comparison, "BENCHMARK", data), \
                 patch.object(comparison, "RUNS", runs), \
                 patch.object(comparison, "score_test", side_effect=score_frozen_mask), \
                 patch.object(sys, "argv", command):
                comparison.main()
                self.assertCountEqual(selections_at_test, MAIN)
                results = pd.read_csv(result_path, dtype={"candidate": str}).set_index("method")
                self.assertEqual(len(results), len(MAIN))
                self.assertTrue(results.test_ba.between(0, 1).all())
                self.assertTrue(results.n_train.eq(96).all())
                self.assertTrue(results.n_test.eq(24).all())
                self.assertEqual(results.loc[TIDE, "unique_evaluations"], 200)
                self.assertTrue(results.unique_evaluations.between(0, 200).all())
                self.assertEqual(results.fold_seed.nunique(), 1)
                self.assertEqual(results.loc["all", "cardinality"], number_features)
                self.assertEqual(results.loc["all", "test_ba"], results.loc["all", "all_test_ba"])
                self.assertTrue(results["lambda"].eq(0).all())
                self.assertTrue(results.repeat.eq(1).all())
                protocol = json.loads((output / "protocol.json").read_text())
                self.assertEqual(protocol["folds"], 5)
                before = result_path.read_bytes()
                comparison.main()
                self.assertEqual(result_path.read_bytes(), before)
                self.assertCountEqual(selections_at_test, MAIN)


if __name__ == "__main__":
    unittest.main()
