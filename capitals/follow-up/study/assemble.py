"""Assemble the fresh forecast_parallel.py outputs. Use predict.py for a normal rerun."""
from match import *
import json
from pathlib import Path
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def predict(watch=False):
    ds=np.load(ROOT/'inputs/test_features.npz')
    a=ds['x'];inv=ds['index'];n=ds['n']
    bx=enc(a);lx=tensor('lin',a)
    print('distinct x, total drafts, cases',a.shape,len(inv),len(n),flush=True)
    def oracle(w):return np.array([round(sum(x*y for x,y in zip(row,w)),10) for row in a.tolist()])
    scores={'old_'+k:oracle(w) for k,w in read('archive/data/weights.json').items()}
    scores.update({'fit_'+k:oracle(m['weights']) for k,m in read('models/converged.json').items()})
    bmodel=initialize('bert');lmodel=initialize('lin')
    checked=False
    for arch in ('lin','prior','bert'):
        for seed in plan['seeds']:
            for goal in ([''] if arch=='prior' else list(plan['specs'])):
                name=f'prior_{seed}' if arch=='prior' else f'{arch}_{goal}_{seed}'
                folder=ROOT/('previous' if arch=='prior' else 'models')
                path=folder/(name+'.safetensors')
                info=folder/(name+'.json')
                if watch:
                    while not info.exists() or not info.stat().st_size:
                        if 'Traceback' in (ROOT/'checks/training.log').read_text():raise RuntimeError('Training failed')
                        time.sleep(5)
                meta=read(info)
                assert digest(path)==meta['compact_sha256' if arch=='prior' else 'sha256']
                model=lmodel if arch=='lin' else bmodel
                model.load_state_dict(load_file(str(path)))
                if arch=='lin':
                    scores[name]=infer(model,lx)
                else:
                    scores[name]=np.load(ROOT/'inference_cache'/(name+'.npy'),allow_pickle=False)
                    assert scores[name].shape==(len(a),)
                    assert np.array_equal(scores[name][:192],infer(model,bx[:192]))
                assert np.isfinite(scores[name]).all()
                if arch=='bert' and not checked:
                    # The encoder never receives any pad tokens. Verify compact inference
                    # against the expanded WordPiece matrix on a full inference batch.
                    other=restore(name,expanded=True)
                    delta=np.abs(scores[name][:192]-infer(other,encode(a[:192])))
                    print('Compact vs full max abs score difference',max(delta),flush=True)
                    assert max(delta)<1e-5;checked=True
                    del other
                print('Scored',name,flush=True)
    assert len(scores)==47
    np.savez_compressed(ROOT/'results/model_scores.npz',**scores)
    starts=np.insert(np.cumsum(n),0,0)
    opts=read('inputs/test_candidates.json')
    selections={k:{'fixed':0} for k in opts}
    for mode,values in scores.items():
        vect=values[inv]
        for k,i,j in zip(opts,starts,starts[1:]):
            selections[k][mode]=int(np.argmax(vect[i:j]))
    dump('results/selection.json',selections)
    print('Selected all notes',digest(ROOT/'results/selection.json'),flush=True)
    # Predictions depend on the candidates as well as the choice of index.
    with (ROOT/'checks/prediction.sha256').open('w') as f:
        for p in ['inputs/test_candidates.json','inputs/test_features.npz','results/model_scores.npz','results/selection.json']:
            print(digest(ROOT/p)+'  '+p,file=f)
if __name__=='__main__':predict('--watch' in sys.argv)
