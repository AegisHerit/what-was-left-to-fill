"""Synthetic fixtures only. Run python3 -B test_contrasts.py near contrasts.py."""
import csv
import tempfile
import unittest
from pathlib import Path
from math import comb
import contrasts as c
import numpy as np


def fixture():
    rows = []
    for j in range(4):
        for name in sorted(c.RUN_NAMES):
            hits = 2
            if name.startswith("bert_brier_"):
                # By seed, changes in pair counts from the linear arm:
                # [+5,-1,+2,0], [+2,-1,+2,0], [0,-1,+2,0].
                h = {"11": 4, "23": 3, "37": 2}[name.rsplit("_", 1)[1]]
                hits = (h, 1, 3, 2)[j]
            if name.startswith("bert_base_"):
                hits = (2, 2, 3, 2)[j]
            rows.append(dict(split="H", family=f"H{j+1:03d}", method=name, before_hits=4,
                             after_hits=hits, after_all4=int(hits == 4), after_pairs=comb(hits, 2)))
    extra = dict(rows[-1], method="unrelated")
    return [extra] + rows[::-1]


class TestContrasts(unittest.TestCase):
    def test_complete_factorial(self):
        with tempfile.TemporaryDirectory() as d:
            wd = Path(d)
            c.write(wd / "groups.csv", fixture())
            means, seeds, results = c.run(wd)
            for name, rows in zip(("means", "byseed", "contrasts"), (means, seeds, results)):
                with (wd / f"{name}.csv").open(encoding="utf-8") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), len(rows))
        self.assertEqual(len(means), 13)
        self.assertEqual(len(seeds), 33)
        self.assertEqual(sum(r["method"] == "fixed" for r in seeds), 1)
        self.assertEqual(sum(r["method"] == "bert_base" for r in seeds), 3)
        diffs = {r["contrast"]: r for r in results if r["metric"] == "after_pairs"}
        ab = diffs["bert_brier-lin_brier"]
        interaction = diffs["(bert_brier-bert_base)-(lin_brier-lin_base)"]
        self.assertAlmostEqual(ab["delta_pp"], 100*10/72)
        self.assertAlmostEqual(interaction["delta_pp"], 100*4/72)
        self.assertAlmostEqual(diffs["bert_brier-bert_base"]["delta_pp"], 100*4/72)
        self.assertAlmostEqual(diffs["lin_brier-lin_base"]["delta_pp"], 0)
        self.assertEqual([ab[k] for k in ("win_groups","loss_groups","tie_groups")], [2,1,1])
        self.assertEqual([interaction[k] for k in ("win_groups","loss_groups","tie_groups")], [1,1,2])
        for seed, delta in zip(c.SEEDS, (6,3,1)):
            self.assertAlmostEqual(ab[f"seed{seed}_pp"], 100*delta/24)
        # Independent direct resampling of the four known family effects.
        idx = np.random.default_rng(c.BOOT_SEED).integers(0, 4, (10000,4), dtype=np.int32)
        for row, scale in ((ab, [7,-3,6,0]), (interaction, [7,-3,0,0])):
            expected = np.asarray(scale)[idx].mean(axis=1) * 100/18
            low, high = np.percentile(expected, (2.5,97.5))
            self.assertAlmostEqual(row["ci_low_pp"], low)
            self.assertAlmostEqual(row["ci_high_pp"], high)
        self.assertTrue(all(r["groups"] == 4 for r in results))
        self.assertTrue(all(r["delta_pp"] == 0 for r in results if r["metric"] == "before_hits"))
        self.assertTrue(all(r["ci_low_pp"] == 0 == r["ci_high_pp"] for r in results
                            if r["metric"] == "before_hits"))

    def test_bad_data(self):
        rows = fixture()
        bad_pair = dict(rows[-1], after_pairs=5)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "groups.csv"
            for items in [rows[:-1], rows+[rows[-1]], rows[:-1]+[bad_pair]]:
                c.write(path, items)
                with self.assertRaises(ValueError):
                    c.load(path)


if __name__ == "__main__":
    unittest.main()
