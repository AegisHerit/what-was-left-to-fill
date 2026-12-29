"""Exploratory re-scoring, after primary evaluation. Never changes selections.
Do the same X notes still work when only a subset of edits arrives?"""
import numpy as np,math
from prepare import read,ROOT
from evaluate import save,check
from archive.score import state,read_note
from contrasts import sample_bounds
def diagnose():
    check()
    obs=read('inputs/X.json');events=read('inputs/X_events.json')
    table=read('inputs/test_candidates.json');sel=read('results/selection.json')
    gen=['base','brier','cited','single','paired']
    arms={'fixed':['fixed'],**{a+'_'+g:[a+'_'+g+'_'+str(s) for s in [11,23,37]] for a in ('bert','lin') for g in gen}}
    stats=[];effects=[];audit=[];detail=[]
    opts={k:[read_note(o['text']) for o in v] for k,v in table.items() if k[0]=='X'}
    for condition in ['none','copy_drop','forward_only','other_only','all_but_copy_drop','all']:
        hits={}
        for r in obs:
            key=r['id'];ed=events[key[:-1]]
            copy=[op for op in ed if op[0]=='copy']
            parents={p for k,x,p in copy}
            bd=[op for op in ed if op[0]=='copy' or (op[0]=='drop' and op[1] in parents)]
            assert len(bd)==2*len(copy)>0 and ed[-1][0]=='date'
            rest=[op for op in ed if op not in bd]
            now={'none':[],'copy_drop':bd,'forward_only':ed[-1:],'other_only':rest[:-1],
                  'all_but_copy_drop':rest,'all':ed}[condition]
            gold=state({x['id']:x for x in r['obs']},now)
            hits[key]=[int(state(note,now)==gold) for note in opts[key]]
        scores={}
        for arm,runs in arms.items():
            m=np.array([[hits[k][sel[k][run]] for k in hits] for run in runs])
            n=m.reshape(len(runs),-1,4).sum(axis=2)
            pairs=(n*(n-1)//2)
            scores[arm]=pairs.mean(axis=0)*100/6
            stats.append(dict(condition=condition,method=arm,hits=m.sum(axis=1).mean(),pairs=pairs.sum(axis=1).mean(),pair_pct=scores[arm].mean()))
        for a,b in [('bert_cited','bert_brier'),('bert_paired','bert_cited'),('lin_cited','lin_brier')]:
            diff=scores[a]-scores[b]
            ci=sample_bounds(diff.reshape(-1,1),10000,612092)
            effects.append(dict(condition=condition,left=a,right=b,pp=diff.mean(),lo=ci[0,0],hi=ci[1,0]))
    save('ablation',stats);save('ablation_contrasts',effects)
    for d in stats:
        if d['method'] in ('bert_brier','bert_cited','bert_paired'):print(d['condition'],d['method'],round(d['hits'],2),round(d['pair_pct'],2))
    for d in effects:
        if d['right']=='bert_brier':print(d['condition'],*[round(d[x],2) for x in ['pp','lo','hi']])
if __name__=='__main__':diagnose()
