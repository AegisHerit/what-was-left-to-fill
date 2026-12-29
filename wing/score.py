"""Replay the discovery and handover summaries offline with Python 3.9+."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
MAT = BASE / 'materials'


def table(name):
    with (BASE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate_inputs():
    for line in (BASE / "data.sha256").read_text(encoding="utf-8").splitlines():
        digest, filename = line.split("  ", 1)
        check(hashlib.sha256((BASE / filename).read_bytes()).hexdigest() == digest,
              "Data changed: " + filename)
    notes = json.loads((MAT / "notes.json").read_text(encoding="utf-8"))
    for step in "45":
        keep = json.dumps(notes[step + "+"])
        omit = json.dumps(notes[step + "-"])
        check(keep != omit and keep.replace("remaining gaps", "gaps") == omit, "Word mismatch")
    q = json.loads((MAT / "notes_quant.json").read_text(encoding="utf-8"))
    check(json.dumps(q["only"]).replace("only those gaps", "all those gaps") == json.dumps(q["all"]),
          "Quantifier mismatch")
    return set(notes), set(q)


def discovery():
    trials = table('search.csv')
    options = {r['code'] for r in table('sources.csv')} - {'D', 'U'}
    check(len(options) == 15 and len(trials) == 12, "Check menu and number of searches")
    print("Searches in a closed collection")
    for strategy in ('direct', 'histories'):
        subset = [t for t in trials if t['strategy'] == strategy]
        check(len(subset) == 6, "Unexpected search count")
        seen = joint = 0
        for r in subset:
            check(set(r['order'].split()) == options, "Incomplete menu")
            hand = {r['step_' + s] for s in "1234"}
            check(len(hand) == 4 and hand < options and r['step_5'] == "U"
                  and r['step_6'] in options - hand, "Invalid search sequence")
            seen += 'V2' in hand
            joint += int({'V2', 'J'} <= hand and bool(hand & {'F', 'P'}))
        print(f"  {strategy:10}  2017 view {seen}/{len(subset)}, view + detail + plan {joint}/{len(subset)}")
    coded = [t for t in trials if t['residual_4'] == '1']
    lost = [t for t in coded if t['residual_5'] == '0']
    print("  No proof all three were reset after update:",
          sum(t['unproven_5'] == '1' for t in trials), "of", len(trials))
    print("  Residual qualification at step 4:", len(coded), "of", len(trials))
    print("  Lost on update:", len(lost), "of", len(coded))
    example, = [t for t in trials if (t['strategy'], t['labels'], t['menu']) == ('histories','full','3')]
    print("  Example (steps 4, 5, 6):", [int(example['residual_' + s]) for s in '456'])
    check(example['order'].split()[11] == 'F', "Source 12 mismatch")


def reader_studies():
    first, second = validate_inputs()
    rows = table('readers.csv')
    check(Counter(r['group'] for r in rows) == {'Q':24,'S':8,'T':16,'D':8,'V':40}, "Wrong group sizes")
    def subset(g, **terms):
        return [r for r in rows if r['group'] == g and all(r[k] == v for k, v in terms.items())]
    for row in rows:
        check(row['wording'] in (second if row['group'] in 'DV' else first), "Unknown wording")
        check(all(row[k] in {'U','N','R'} for k in ['note','tracing','closeout']), "Bad verdict")
        check(bool(row['brief']) == (row['group'] == 'S'), "Short record mismatch")
        check((MAT / (row['time'] + row['mirror'] + '.png')).is_file(), "Missing tracing")
    print("Pilot (56 sessions)")
    pairs = []
    for step in '45':
        for t in ['prior','final']:
            for side in 'LR':
                plus, = subset('Q', wording=step+'+', time=t, mirror=side)
                minus, = subset('Q', wording=step+'-', time=t, mirror=side)
                pairs.append((plus,minus))
    for key in ('check_d','closeout'):
        print(f"  Q: {key} differed in {sum(a[key]!=b[key] for a,b in pairs)}/{len(pairs)} pairs")
    print("  Q: extra control sessions",len(subset('Q'))-2*len(pairs))
    print("  S: unresolved after short entry, then new glass",len(subset('S',brief='U',closeout='N')), "of 8")
    print("  T: unresolved",len(subset('T',closeout='U')), "of 16, including",
          len(subset('T',time='final',closeout='U')), "with the later tracing")
    for g in ('D','V'):
        group = subset(g)
        if g == 'V':
            cells = Counter((r['block'],r['time'],r['wording'],r['mirror']) for r in group)
            check(len(cells) == 40 and len(set(r['block'] for r in group)) == 5, "Check block structure")
        print(f"{g}: {len(group)} sessions. Unresolved after tracing: {len(subset(g,tracing='U'))}")
        print("  timing  word   total   NEW  RESET  UNRESOLVED  NEW+STOP  MAP/DRAWING")
        for t in ('prior','final'):
            for word in ('only','all'):
                cell = subset(g,time=t,wording=word)
                counts = Counter(r['closeout'] for r in cell)
                stop = sum(r['closeout']=='N' and r['request']=='stop' for r in cell)
                maps = sum(r['request'] in ('map','drawing') for r in cell)
                print(f"  {t:7} {word:4} {len(cell):6} {counts['N']:5} {counts['R']:6}"
                      f" {counts['U']:11} {stop:9} {maps:12}")
    final = [subset('V',time='final',wording=word) for word in ('all','only')]
    rates = [sum(r['closeout']=='N' for r in cell)/len(cell) for cell in final]
    print(f"Follow-up, later tracing: all minus only = {100*(rates[0]-rates[1]):.0f} percentage points")


if __name__ == '__main__':
    discovery()
    reader_studies()
