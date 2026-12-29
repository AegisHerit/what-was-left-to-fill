"""Seal the fitted checkpoints, the model selection log and the design before generating X or Y."""
from prepare import read,ROOT
import hashlib
plan=read('plan.json')
files=['plan.json','ranker.py','labels.py','generate.py','match.py','prepare.py','prior_protocol.json','inputs/preferences.npz','inputs/D_drafts.json','inputs/V_drafts.json','models/converged.json','archive/data/weights.json','predict.py','make_test.py','evaluate.py','contrasts.py','diagnose.py','linear.py','bridge.py','archive/original/learn.py','archive/original/data.py','archive/original/notes.py']
for a in plan['architectures']:
    for k in plan['specs']:
        for s in plan['seeds']:
            name=f'models/{a}_{k}_{s}'
            meta=read(name+'.json')
            assert len(meta['log'])==3 and meta['best_epoch']==max(meta['log'],key=lambda r:r['validation'])['epoch']
            assert hashlib.sha256((ROOT/(name+'.safetensors')).read_bytes()).hexdigest()==meta['sha256']
            assert all(x>0 for x in meta['parameter_l2_change'].values())
            files.extend([name+'.safetensors',name+'.json'])
for s in plan['seeds']: files.extend([f'previous/prior_{s}.safetensors',f'previous/prior_{s}.json'])
with (ROOT/'checks/freeze.sha256').open('w') as f:
    for p in files: print(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()+'  '+p,file=f)
print('Fitted checkpoints and plan verified, recorded',len(files),'file digests.')
