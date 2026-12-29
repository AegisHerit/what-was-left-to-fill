"""Replay the paired and bundle training preferences. No model or test data needed."""
import csv
import math
import random
from collections import Counter, defaultdict
from itertools import combinations, product

import numpy as np

from recheck import ROOT, judgment, load, parse, require


def training_rows():
    """Check stage labels from the raw observations and the text of each note."""
    histories = load("inputs/D.json")
    events = load("inputs/D_events.json")
    direct = {h["id"]: {r["id"]: (r["z"], r["year"], r["v"], r["err"])
                        for r in h["obs"] if "parent" not in r} for h in histories}
    drafts = load("inputs/D_drafts.json")
    candidates = defaultdict(list)
    exact, cited = [], []
    for i, d in enumerate(drafts):
        key = d["id"]
        note = parse(d["text"])
        require(i == d["idx"] and note.items() <= direct[key].items(), (key, i))
        stages = ([], events[key[:-1]])
        pre, post = [int(judgment(note, e) == judgment(direct[key], e)) for e in stages]
        a, b = d["a"], d["b"]
        require((pre, post) == (a["exact"], b["exact"]), (key, i, "stages"))
        require(d["miss"] == 1 - post and d["base"] == 2 - pre - post, (key, i, "miss"))
        loss = (a["brier"] + b["brier"]) / 2 + 0.25 * (1 - (a["cites"] + b["cites"]) / 2)
        require(abs(loss - d["cited"]) < 1e-14, (key, i, "cited"))
        candidates[key].append(i)
        exact.append(post)
        cited.append(loss)
    require(set(candidates) == set(direct) and len(direct) == 864, "training histories")
    return candidates, exact, cited


def main():
    specs = load("plan.json")["specs"]
    require(all(specs[t] == ["cited", t] for t in ("paired", "bundle")), "objective terms")
    candidates, exact, cited = training_rows()
    families = sorted({k[:-1] for k in candidates})
    require(len(families) == 216, "training groups")
    rng = random.Random(775233)
    terms, draws, outcomes = defaultdict(list), Counter(), Counter()
    for g, family in enumerate(families):
        for key in [family + s for s in "abcd"]:
            ids = candidates[key]
            for i, j in combinations(ids, 2):
                draws["cited"] += 1
                if abs(cited[i] - cited[j]) > 1e-10:
                    best, worst = sorted((i, j), key=cited.__getitem__)
                    weight = 1 / (len(candidates) * math.comb(len(ids), 2))
                    terms["cited"].append((g, best, -1, worst, -1, weight))
        for left, right in combinations("abcd", 2):
            pool = list(product(candidates[family + left], candidates[family + right]))
            if len(pool) < 2:
                continue
            for _ in range(48):
                a, b = rng.sample(pool, 2)
                x, y = (sum(exact[i] for i in side) for side in (a, b))
                outcomes[tuple(sorted((x, y)))] += 1
                # Higher post-correction recovery wins. Paired only separates 2 from <2.
                for name, scores in (("paired", (x == 2, y == 2)), ("bundle", (x / 2, y / 2))):
                    draws[name] += 1
                    if scores[0] != scores[1]:
                        winner, loser = (a, b) if scores[0] > scores[1] else (b, a)
                        terms[name].append((g, *winner, *loser))
    mass = len(terms["paired"]) / (len(families) * 6 * 48)
    require(len(terms["bundle"]) - len(terms["paired"]) == outcomes[0, 1], "extra preferences")
    with (ROOT / "checks/terms.csv").open(encoding="utf-8") as f:
        report = {r["term"]: r for r in csv.DictReader(f)}
    with np.load(ROOT / "inputs/preferences.npz", allow_pickle=False) as data:
        for name, rows in terms.items():
            expected = np.array(rows, dtype=float)
            if name != "cited":
                expected = np.column_stack((expected, np.full(len(rows), mass / len(rows))))
            actual = data[name]
            np.testing.assert_array_equal(actual[:, :5], expected[:, :5])
            np.testing.assert_allclose(actual[:, 5], expected[:, 5], rtol=1e-14, atol=0)
            weight = math.fsum(actual[:, 5])
            r = report[name]
            require(int(r["attempts"]) == draws[name] and int(r["used"]) == len(rows), name)
            require(int(r["quartets"]) == len(set(actual[:, 0])) and
                    abs(float(r["weight"]) - weight) < 1e-13, name)
            print(f"{name}: draws={draws[name]} ties={draws[name]-len(rows)} "
                  f"strict={len(rows)} mass={weight:.15f}")
    print("Shared draws by post-correction successes on each side:", dict(sorted(outcomes.items())))
    print("Bundle-only preferences (zero versus one):", outcomes[0, 1])
    print("Bundle / paired weight per strict row:", len(terms["paired"]) / len(terms["bundle"]))


if __name__ == "__main__":
    main()
