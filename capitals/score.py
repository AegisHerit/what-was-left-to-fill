"""Reconstruct decisions directly from the five fields of each synthetic note."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import argparse
import csv
import json
import re

ROOT = Path(__file__).resolve().parent
METHODS = ('table', 'tabsingle', 'tabpair')
EXPECTED = {'table': (392, 546), 'tabsingle': (426, 633), 'tabpair': (428, 638)}


def load(name):
    return json.loads((ROOT / 'data' / (name + '.json')).read_text(encoding='utf8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_note(text):
    """Decode the note by itself. Never retrieve omitted readings by ID."""
    cells = text.split('|')
    require(len(cells) == 5 and len(re.findall('[a-zA-Z0-9]+', text)) <= 30, text)
    entries = {}
    for col, cell in enumerate(cells):
        if not cell.strip():
            continue
        for entry in cell.split(','):
            fields = entry.split()
            require(len(fields) == (3 if col == 0 else 2), entry)
            uid = fields[0]
            require(uid not in entries, 'Duplicate ID in ' + text)
            if col == 0:
                value, error = map(int, fields[1].split('±'))
                kind = 'P'
            else:
                kind = 'L' if col < 3 else 'M'
                value, error = (col - 1) % 2, 0
            entries[uid] = dict(id=uid, z=kind, year=int(fields[-1]), v=value, err=error)
    return entries


def state(records, changes):
    """Return three sets of supported values using only the records supplied."""
    cutoff = dict(P=1978, L=1989, M=2001)
    excluded, dates, shift = set(), {}, {}
    for op, key, value in changes:
        if op == 'scope':
            cutoff[key] = value
        elif op in ('drop', 'copy'):
            excluded.add(key)
        elif op == 'date':
            dates[key] = value
        elif op == 'offset':
            shift[key] = value
        else:
            raise ValueError(op)
    votes = {k: set() for k in 'PLM'}
    for uid, row in records.items():
        if uid in excluded or 'parent' in row:
            continue
        kind = row['z']
        if dates.get(uid, row['year']) >= cutoff[kind]:
            continue
        val = row['v']
        if kind == 'P':
            val += shift.get(uid, 0)
            if val - row['err'] >= 10:
                val = 1
            elif val + row['err'] < 10:
                val = 0
            else:
                continue
        votes[kind].add(val)
    labels = {(): '0', (0,): '1', (1,): '2', (0, 1): '3'}
    return ''.join(labels[tuple(sorted(votes[k]))] for k in 'PLM')


def notes():
    with (ROOT / 'data/notes.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    mapping = {(r['id'], r['method']): r['text'] for r in rows}
    require(len(mapping) == len(rows) == 1296, 'Missing or repeated notes')
    return mapping


def main(example=None):
    cases, events, texts = load('histories'), load('updates'), notes()
    require(len(cases) == 432 and len(events) == 108, 'Unexpected corpus size')
    if example:
        require(example in cases, 'Unknown ID')
    pre, post, pairs, changes_by_group = Counter(), Counter(), Counter(), {}
    for group, edits in events.items():
        ids = [group + letter for letter in 'abcd']
        first, last = set(), set()
        hits = {name: [] for name in METHODS}
        for i in ids:
            full = {r['id']: r for r in cases[i]}
            require(len(full) == len(cases[i]) and 12 <= len(full) <= 20, i)
            before, after = state(full, []), state(full, edits)
            first.add(before)
            last.add(after)
            if example == i:
                print(i, 'full archive', before, '->', after, 'updates', edits)
            for method in METHODS:
                text = texts[i, method]
                short = read_note(text)
                require(all(full[key] == r for key, r in short.items()), 'Invalid entry ' + i)
                pre[method] += state(short, []) == before
                result = state(short, edits)
                hits[method].append(result == after)
                post[method] += result == after
                if example == i:
                    print(method, result, 'pass' if result == after else 'miss')
                    print(text)
        require(len(first) == 1 and len(last) == 4, group)
        counts = {m: sum(a and b for a,b in combinations(hits[m], 2)) for m in METHODS}
        pairs.update(counts)
        delta = counts['tabpair'] - counts['tabsingle']
        if delta:
            changes_by_group[group] = delta
    print('Method       Initial cases   Revised cases   Revised pairs')
    for m in METHODS:
        print(f'{m:<12} {pre[m]:3}/432         {post[m]:3}/432         {pairs[m]:3}/648')
        require(pre[m] == 432 and (post[m], pairs[m]) == EXPECTED[m], m)
    print('Paired minus individual, groups with a nonzero difference:', changes_by_group)
    require(changes_by_group == {'T108': 5}, 'Unexpected group results')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', help='Print a case, e.g. T050a')
    main(parser.parse_args().example)
