"""Paired analysis of the crossed architecture × objective experiment.

Run python3 -B contrasts.py in the study directory. The only input is
results/groups.csv. No access to training logs or future source notices is needed.
"""
from pathlib import Path
import argparse
import csv
from math import comb
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np


SEEDS = (11, 23, 37)
ARCHS = ("lin", "bert")
OBJECTIVES = ("base", "brier", "cited", "single", "paired")
CONTROLS = ("fixed", "old_single", "old_paired")
MAXIMA = {"after_pairs": 6, "after_hits": 4, "before_hits": 4, "after_all4": 1}
METRICS = tuple(MAXIMA)
DATACOLS = ("split", "family", "method", *METRICS)
N_BOOT = 10000
BOOT_SEED = 612092
STEPS = (
    ("brier", "base"), ("cited", "brier"), ("single", "cited"),
    ("paired", "cited"), ("paired", "single"), ("single", "base"),
    ("paired", "base"),
)
# Each fitted model gets one vote per family per seed. Each fixed comparison
# has a single value per family. Repeating it in arithmetic gives it no extra n.
PARTS = {f"{a}_{o}": (a, o) for o in OBJECTIVES for a in ARCHS}
ARMS = tuple(PARTS) + CONTROLS
RUNS = {m: tuple(f"{m}_{s}" for s in SEEDS) if m in PARTS else (m,) for m in ARMS}
RUN_NAMES = frozenset(r for runs in RUNS.values() for r in runs)


def design():
    """Each contrast has a human-readable sign and integer coefficients."""
    specs = []

    def compare(kind, left, right, pos=None, neg=None):
        w = np.zeros(len(ARMS), dtype=np.int8)
        for arm in pos if pos is not None else [left]:
            w[ARMS.index(arm)] += 1
        for arm in neg if neg is not None else [right]:
            w[ARMS.index(arm)] -= 1
        if w.sum() or not w.any():
            raise ValueError("Bad contrast weights")
        specs.append((dict(kind=kind, contrast=left + "-" + right,
                           left=left, right=right), w))

    for obj in OBJECTIVES:
        compare("architecture", f"bert_{obj}", f"lin_{obj}")
    for new, old in STEPS:
        for a in ARCHS:
            compare("objective", f"{a}_{new}", f"{a}_{old}")
        # A positive interaction means the switch changes BERT's score more
        # favorably. It is possible for both architectures to lose accuracy.
        compare("interaction", f"(bert_{new}-bert_{old})", f"(lin_{new}-lin_{old})",
                [f"bert_{new}", f"lin_{old}"], [f"bert_{old}", f"lin_{new}"])
    for arm in ARMS:
        if arm != "fixed":
            compare("baseline", arm, "fixed")
    for obj in ("single", "paired"):
        for a in ARCHS:
            compare("historical", f"{a}_{obj}", f"old_{obj}")
    compare("historical", "old_paired", "old_single")
    return [s for s, w in specs], np.stack([w for s, w in specs])


def load(path):
    """A family enters the analysis only as a whole, complete across all arms."""
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(DATACOLS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        for row in reader:
            run = row["method"]
            if run not in RUN_NAMES:
                continue
            split, family = row["split"], row["family"]
            if not split or not family:
                raise ValueError("Blank split or family")
            slot = result.setdefault(split, {}).setdefault(family, {})
            if run in slot:
                raise ValueError(f"Duplicate {split} {family} {run}")
            x = tuple(int(row[k]) for k in METRICS)
            pairs, after, before, complete = x
            if not (0 <= before <= 4 and 0 <= after <= 4 and pairs == comb(after, 2)
                    and complete == int(after == 4)):
                raise ValueError(f"Inconsistent counts {split} {family} {run}: {x}")
            slot[run] = x
    if not result:
        raise ValueError("No study arms found")
    for split, families in result.items():
        for family, slot in families.items():
            missing = RUN_NAMES.difference(slot)
            if missing:
                raise ValueError(f"Missing {split} {family}: {sorted(missing)}")
    return result


def sample_bounds(matrix, draws, seed):
    """Paired percentile intervals on all columns using the same family draws.

    matrix has one row per family. Drawing indices with replacement and then
    counting each index is equivalent to resampling the full rows. Batches
    prevent materializing a draws × families × metrics × methods array.
    """
    n, width = matrix.shape
    rng = np.random.default_rng(seed)
    means = np.empty((draws, width), dtype=np.float64)
    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    for start in range(0, draws, 128):
        size = min(128, draws - start)
        ids = rng.integers(0, n, (size, n), dtype=np.int32)
        ids += np.arange(size, dtype=np.int32)[:, None] * n
        count = np.bincount(ids.ravel(), minlength=n * size).reshape(size, n)
        means[start:start + size] = count @ matrix / n
    return np.percentile(means, [2.5, 97.5], axis=0)


def rounded(x):
    value = round(float(x), 8)
    return value if value else 0.0


def analyze(split, families, draws=N_BOOT, seed=BOOT_SEED):
    keys = sorted(families)
    n = len(keys)
    desc, weights = design()
    m, k = len(ARMS), len(METRICS)
    denom = np.asarray(list(MAXIMA.values()), dtype=np.float64)
    # axes: family, method, seed, metric. Controls have one empirical value.
    blocks = []
    for arm in ARMS:
        names = RUNS[arm]
        if arm in CONTROLS:
            names = names * len(SEEDS)
        blocks.append([[families[f][name] for name in names] for f in keys])
    x = np.asarray(blocks, dtype=np.int64).transpose(1, 0, 2, 3)
    diffs = np.einsum("ca,fask->fcsk", weights, x)
    # Sum integer ticks across seeds before classifying family ties. This
    # avoids false wins/losses from roundoff at equal average performance.
    values = np.concatenate((x, diffs), axis=1).sum(axis=2)
    bounds = sample_bounds(values.reshape(n, -1), draws, seed)
    bounds = bounds.reshape(2, m + len(desc), k) * (100 / (len(SEEDS) * denom))
    common = dict(split=split, groups=n, histories=4*n, pairs=6*n)
    boot = dict(replicates=draws, bootstrap_seed=seed)
    means, runs, contrasts = [], [], []

    def scores(counts, integer):
        row = {}
        for j, met in enumerate(METRICS):
            rate = counts[j] / (denom[j] * n)
            row[met] = int(counts[j]) if integer else rounded(counts[j])
            row[met + "_rate"] = rounded(rate)
            row[met + "_pct"] = rounded(100 * rate)
        return row

    for ai, arm in enumerate(ARMS):
        a, obj = PARTS.get(arm, ("control", arm))
        base = dict(**common, method=arm, architecture=a, objective=obj)
        totals = x[:, ai].sum(axis=0)
        changes = dict(**base, seed_count=len(RUNS[arm]) if arm in PARTS else 0,
                       **scores(totals.mean(axis=0), False), **boot)
        for j, met in enumerate(METRICS):
            changes[met + "_ci_low_pct"] = rounded(bounds[0, ai, j])
            changes[met + "_ci_high_pct"] = rounded(bounds[1, ai, j])
        means.append(changes)
        for si, run_id in enumerate(RUNS[arm]):
            runs.append(dict(**base, run=run_id, seed=SEEDS[si] if arm in PARTS else "",
                             **scores(totals[si], True)))

    for ci, d in enumerate(desc):
        per_seed = diffs[:, ci].sum(axis=0) * 100.0 / (n * denom)
        for j, met in enumerate(METRICS):
            tick = values[:, m + ci, j]
            row = dict(**common, metric=met, **d,
                       delta_pp=rounded(per_seed[:, j].mean()),
                       ci_low_pp=rounded(bounds[0, m + ci, j]),
                       ci_high_pp=rounded(bounds[1, m + ci, j]),
                       win_groups=int((tick > 0).sum()), loss_groups=int((tick < 0).sum()),
                       tie_groups=int((tick == 0).sum()), **boot)
            row.update({f"seed{s}_pp": rounded(per_seed[si, j])
                        for si, s in enumerate(SEEDS)})
            contrasts.append(row)
    return means, runs, contrasts


def write(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(folder):
    folder = Path(folder)
    data = load(folder / "groups.csv")
    all_rows = [[], [], []]
    for split in sorted(data, key=lambda s: (s != "X", s)):
        groups = data[split]
        print(f"{split}: {len(groups)} quartets, {len(groups)*6} pairs")
        for table, rows in zip(all_rows, analyze(split, groups)):
            table.extend(rows)
    for name, rows in zip(("means", "byseed", "contrasts"), all_rows):
        write(folder / (name + ".csv"), rows)
        print(name, len(rows), "rows")
    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    run(parser.parse_args().results)
