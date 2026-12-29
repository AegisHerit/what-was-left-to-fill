"""Read one archive, selected inputs and results using only the Python standard library."""
from prepare import ROOT,read,data,parse
import sys
def report(h):
    s=h[0];source=next(r for r in read(f'inputs/{s}.json') if r['id']==h)
    edits=read(f'inputs/{s}_events.json')[h[:-1]]
    def show(obs):return ' -> '.join(''.join(map(str,data.vector(data.apply_obs(obs,u)))) for u in [[],edits])
    print(h, 'Full record:',show(source['obs']))
    print('Edits',edits)
    if s in ('D','V'):
        ds=[r for r in read(f'inputs/{s}_drafts.json') if r['id']==h]
        for r in ds:print(r['rule'],show(parse(r['text'])),'Brier %.6f, coverage %.4f, cost %.6f'%(r['brier'],r['cover'],r['cited']),'\n ',r['text'])
    else:
        options=read('inputs/test_candidates.json')[h]
        chosen=read('results/selection.json')[h]
        for j,opt in enumerate(options):
            print(j,opt['rule'],show(parse(opt['text'])),'\n ',opt['text'],'\n ',','.join(m for m,i in chosen.items() if i==j))
if __name__=='__main__':report(sys.argv[1] if len(sys.argv)>1 else 'D001a')
