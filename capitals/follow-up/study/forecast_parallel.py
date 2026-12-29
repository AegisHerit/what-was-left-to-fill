"""Optional parallel execution of the identical scoring batches in predict.py on Linux."""
from predict import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, tempfile, os
def work(name):
    arch=name.split('_')[0]
    folder=ROOT/('previous' if arch=='prior' else 'models')
    path=folder/(name+'.safetensors')
    meta=read(folder/(name+'.json'))
    assert digest(path)==meta['compact_sha256' if arch=='prior' else 'sha256']
    model=initialize('bert')
    model.load_state_dict(load_file(str(path)))
    values=infer(model,bx)
    assert np.isfinite(values).all()
    np.save(temp/(name+'.npy'),values)
    print('Scored',name,flush=True)
    return name
if __name__=='__main__':
    ds=np.load(ROOT/'inputs/test_features.npz')
    a=ds['x']
    bx=enc(a)
    temp=ROOT/'inference_cache';temp.mkdir(exist_ok=True)
    names=['prior_'+str(k) for k in plan['seeds']]+['bert_'+g+'_'+str(k) for k in plan['seeds'] for g in plan['specs']]
    print('Scoring',len(names),'BERT checkpoints on',len(a),'vectors',flush=True)
    jobs=int(os.environ.get('JOBS','6'))
    with ProcessPoolExecutor(max_workers=jobs,mp_context=mp.get_context('fork')) as executor:
        assert list(executor.map(work,names))==names
    print('All encoder outputs recorded',flush=True)
