"""Audit selected checkpoints and stored scores without importing torch."""
import numpy as np,csv,hashlib,math
from prepare import ROOT,read
from evaluate import rows,check
def run():
    check()
    plan=read('plan.json')
    checked=0
    for arch in plan['architectures']:
        for key in plan['specs']:
            for seed in plan['seeds']:
                method=f'{arch}_{key}_{seed}'
                meta=read('models/'+method+'.json')
                assert meta['sha256']==hashlib.sha256((ROOT/'models'/(method+'.safetensors')).read_bytes()).hexdigest()
                assert len(meta['log'])==plan['epochs']
                assert sum(epoch['steps'] for epoch in meta['log'])==24
                best=max(meta['log'],key=lambda r:r['validation'])
                assert best['epoch']==meta['best_epoch'] and best['validation']==meta['best']
                assert all(v>0 for v in meta['parameter_l2_change'].values())
                assert len(meta['parameter_l2_change'])==(38 if arch=='bert' else 1)
                checked+=1
    print('Matched runs with selected checkpoints, verified weight files and deltas:',checked)
    candidates=read('inputs/test_candidates.json')
    selected=read('results/selection.json')
    X=dict(np.load(ROOT/'inputs/test_features.npz'))
    vals=dict(np.load(ROOT/'results/model_scores.npz'))
    x=X['x'][X['index']];start=0;total=0
    for k,opts in candidates.items():
        n=len(opts);sub=slice(start,start+n)
        assert np.array_equal(x[sub],np.array([o['x'] for o in opts]))
        assert selected[k]['fixed']==0 and len(vals)+1==len(selected[k])
        for method,v in vals.items():
            assert int(np.argmax(v[X['index'][sub]]))==selected[k][method]
        total+=len(selected[k]);start+=n
    assert start==len(x)
    print('Reconstructed argmax choices including fixed rule:',total)
    gr=rows('results/groups.csv')
    assert sum(4 for r in gr)==total
    for r in gr:
        assert int(r['after_pairs'])==math.comb(int(r['after_hits']),2)
    for split in ('T','N','X','Y'):
        for key in ('single','paired'):
            paths=[x for x in rows('results/paths.csv') if x['split']==split and x['goal']==key]
            for p in [paths[:6],paths[6:]]:
                assert abs(sum(float(x['delta_pp']) for x in p[:5])-float(p[5]['delta_pp']))<1e-6
            assert abs(float(paths[5]['delta_pp'])-float(paths[-1]['delta_pp']))<1.e-6
    print('Verified pair counts and both decompositions across four splits.')
if __name__=='__main__':run()
