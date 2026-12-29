"""Independently check saved selections and scores using only the standard library."""
import csv
import json
import re
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def require(ok, context):
    if not ok:
        raise ValueError(f"Verification failed: {context}")


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def parse(text):
    """Recover (feature, year, value, error) from the five columns alone."""
    cells = text.split("|")
    require(len(cells) == 5 and len(re.findall(r"[A-Za-z0-9]+", text)) <= 30, text)
    facts = {}
    for i, cell in enumerate(cells):
        if not cell.strip():
            continue
        for entry in cell.split(","):
            pattern = r"(R\d{4}) (\d+)±(\d+) (\d{4})" if i == 0 else r"(R\d{4}) (\d{4})"
            match = re.fullmatch(pattern, entry.strip())
            require(match and match[1] not in facts, entry)
            value, error = (int(match[2]), int(match[3])) if i == 0 else ((i - 1) % 2, 0)
            facts[match[1]] = ("PLLMM"[i], int(match.groups()[-1]), value, error)
    return facts


def judgment(facts, edits):
    """Compute the set of supported alternatives. Both or neither can be supported."""
    items = facts.copy()
    cutoff = {"P": 1978, "L": 1989, "M": 2001}
    for action, key, change in edits:
        if action == "scope":
            cutoff[key] = change
        elif action in ("drop", "copy"):
            items.pop(key, None)
        elif action in ("date", "offset"):
            if key in items:  # An update cannot supply an omitted measurement.
                z, year, value, error = items[key]
                if action == "date":
                    year = change
                else:
                    value += change
                items[key] = z, year, value, error
        else:
            raise ValueError(action)
    support = set()
    for z, year, value, error in items.values():
        if year >= cutoff[z]:
            continue
        if z == "P":
            if value - error < 10 <= value + error:
                continue
            value = int(value >= 10)
        support.add((z, value))
    return frozenset(support)


def verify(splits="XY"):
    choices = load("results/selection.json")
    drafts = load("inputs/test_candidates.json")
    models = sorted(choices[splits[0] + "001a"])
    require(models, "no models")
    groups, totals = {}, {}
    for split in splits:
        cases = load(f"inputs/{split}.json")
        events = load(f"inputs/{split}_events.json")
        require(set(events) == {f"{split}{i:03d}" for i in range(1, 217)}, split)
        ids = {g + suffix for g in events for suffix in "abcd"}
        require(len(cases) == len(ids) and {c["id"] for c in cases} == ids, split)
        for data in (choices, drafts):
            require({k for k in data if k.startswith(split)} == ids, split)
        hits = {}
        for case in cases:
            key, obs = case["id"], case["obs"]
            require(sorted(choices[key]) == models, key)
            require(len({r["id"] for r in obs}) == len(obs), key)
            full = {r["id"]: (r["z"], r["year"], r["v"], r["err"])
                    for r in obs if "parent" not in r}
            stages = ([], events[key[:-1]])
            gold = [judgment(full, edits) for edits in stages]
            # Multiple models can choose the same note. Score each distinct choice once.
            for index in set(choices[key].values()):
                require(type(index) is int and 0 <= index < len(drafts[key]), (key, index))
                note = parse(drafts[key][index]["text"])
                require(note.items() <= full.items(), (key, index, "source mismatch"))
                hits[key, index] = [judgment(note, e) == g for e, g in zip(stages, gold)]
        for model in models:
            counts = []
            for group in sorted(events):
                keys = [group + s for s in "abcd"]
                pre, post = zip(*(hits[k, choices[k][model]] for k in keys))
                pairs = sum(a and b for a, b in combinations(post, 2))
                missed = " ".join(k for k, ok in zip(keys, post) if not ok)
                groups[split, model, group] = sum(pre), sum(post), pairs, missed
                counts.append((sum(pre), sum(post), pairs, int(all(post))))
            totals[split, model] = tuple(map(sum, zip(*counts)))

    for name, expected in (("groups", groups), ("scores", totals)):
        seen = set()
        with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["split"] not in splits:
                    continue
                key = (row["split"], row["method"])
                values = tuple(int(row[c]) for c in ("before_hits", "after_hits", "after_pairs"))
                if name == "groups":
                    key += (row["family"],)
                    values += (row["miss_ids"],)
                else:
                    values += (int(row["after_all4"]),)
                require(key not in seen and expected.get(key) == values, (name, key, values))
                seen.add(key)
        require(seen == expected.keys(), f"incomplete {name}")

    with (RESULTS / "rechecked.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("split", "model", "group", "before", "after", "pairs"))
        writer.writerows((*key, *result[:3]) for key, result in groups.items())
    print(f"Verified {len(groups)*4:,} selections, {len(groups):,} group rows, "
          f"and {len(totals):,} model totals.")


if __name__ == "__main__":
    verify()
