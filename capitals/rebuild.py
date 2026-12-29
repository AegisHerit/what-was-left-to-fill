"""Verify the original generator and regenerate all archived notes. Optional refit."""
import argparse
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path
from score import ROOT, load, notes, require, main as score

sys.path.insert(0, str(ROOT / 'original'))
import data
from notes import pool


def choose(drafts, weights):
    # Match the original ten-place rounding and first-in-order tie break.
    def value(note):
        return round(sum(x * w for x, w in zip(note['x'], weights)), 10)
    return max(drafts, key=value)['text']


def run(fit):
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    weights = load('weights')
    with tempfile.TemporaryDirectory() as td:
        data.ROOT = Path(td)
        for name in ('held', 'train'):
            (data.ROOT / name).mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            data.make()
        cases = data.get('held/test.json')
        updates = data.get('held/test_events.json')
        require({r['id']: r['obs'] for r in cases} == load('histories'), 'Generator mismatch')
        require({r['family']: r['ops'] for r in updates} == load('updates'), 'Update mismatch')
        print('Regenerated all held-out observations and corrections.')
        if fit:
            for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
                os.environ[k] = '1'
            import learn
            with contextlib.redirect_stdout(io.StringIO()):
                learn.fit(learn.make())
            models = data.get('train/models.json')
            for method, old in weights.items():
                new = models[method]['weights']
                require(len(new) == len(old) == 16 and max(abs(x-y) for x,y in zip(old,new)) < 1e-5, method)
                weights[method] = new
            print('Recalibrated and refit both selectors. Coefficients match within 1e-5.')
        archived = notes()
        for case in cases:
            options = pool(case, True)
            selected = {'table': options[0]['text'],
                        'tabsingle': choose(options, weights['single']),
                        'tabpair': choose(options, weights['paired'])}
            for method, text in selected.items():
                require(archived[case['id'], method] == text, case['id'] + ' ' + method)
        print('Matched all 1,296 notes exactly.')
    score()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true', help='Refit using NumPy and SciPy')
    run(parser.parse_args().refit)
