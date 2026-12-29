"""Publish seed ranges, the additional matched comparison and the first diagnostic reversals."""
from prepare import ROOT,read,dump
from evaluate import rows,save,check
from contrasts import sample_bounds
import numpy as np
from collections import defaultdict
import hashlib
def main():
    check()
    plan=read('plan.json')
    for manifest in ['checks/freeze.sha256']:
        for row in (ROOT/manifest).read_text().splitlines():
            want,path=row.split('  ')
            assert want==hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),path
    seeds=plan['seeds']
    bysplit=defaultdict(lambda:defaultdict(dict))
    for r in rows('results/groups.csv'):
        bysplit[r['split']][r['method']][r['family']]=int(r['after_pairs'])
    assert len(rows('results/rechecked.csv'))==2*216*48
    rec=[];extra=[]
    for split in 'XYNT':
        block=bysplit[split]
        keys=sorted(block['fixed']);n=len(keys)
        assert len(block)==48 and all(sorted(d)==keys for d in block.values())
        def counts(stem):
            names=[stem+'_'+str(seed) for seed in seeds]
            return np.array([[block[m][k] for k in keys] for m in names])
        for arch in plan['architectures']:
            for goal in plan['specs']:
                stem=arch+'_'+goal
                x=counts(stem)
                y=x.mean(1)*100/6
                rec.append(dict(split=split,method=stem,mean_pct=y.mean(),min_pct=y.min(),max_pct=y.max(),
                    **{'pairs_'+str(k):int(v) for k,v in zip(seeds,x.sum(1))},denom=6*n))
            delta=counts(arch+'_paired')-counts(arch+'_bundle')
            d=delta.mean(0)*100/6
            lo,hi=sample_bounds(d[:,None],10000,612092)[:,0]
            extra.append(dict(split=split,contrast=arch+'_paired-'+arch+'_bundle',
                delta_pp=d.mean(),ci_low_pp=lo,ci_high_pp=hi,
                wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()),
                **{'seed'+str(k)+'_pp':v for k,v in zip(seeds,delta.mean(1)*100/6)}))
    save('ranges',rec);save('supplement',extra)
    for r in rows('results/means.csv'):
        if r['architecture']=='control':continue
        matches=[v for v in rec if v['split']==r['split'] and v['method']==r['method']]
        assert len(matches)==1 and abs(float(r['after_pairs_pct'])-matches[0]['mean_pct'])<1e-7
    for r in rows('results/scores.csv'):
        if r['split']=='T' and r['method'] in ['fixed','old_single','old_paired']:
            assert (int(r['before_hits']),int(r['after_hits']),int(r['after_pairs']))==dict(
                   fixed=(432,392,546),old_single=(432,426,633),old_paired=(432,428,638))[r['method']]
    sel=read('results/selection.json');opts=read('inputs/test_candidates.json')
    drafts={(r['id'],int(r['index'])):r for r in rows('results/drafts.csv')}
    byid={r['id']:r['obs'] for r in read('inputs/X.json')};events=read('inputs/X_events.json')
    examples={};wins=[];losses=[]
    for k in sorted(byid):
        def outcome(goal,seed):
            j=sel[k]['bert_'+goal+'_'+str(seed)]
            d=drafts[k,j]
            return dict(**d,text=opts[k][j]['text'],pass_after=d['after_note']==d['after_gold'])
        versions={goal:[outcome(goal,s) for s in seeds] for goal in ('brier','cited')}
        a,b=([x['pass_after'] for x in versions[goal]] for goal in versions)
        if all(b) and not any(a): sign='win';wins.append(k)
        elif all(a) and not any(b): sign='loss';losses.append(k)
        else:continue
        if sign not in examples:
            examples[sign]=dict(id=k,observations=byid[k],edits=events[k[:-1]],seeds=seeds,**versions)
    dump('results/examples.json',dict(first=examples,unanimous_wins=wins,unanimous_losses=losses))
    print('X histories with same switch at all seeds:',len(wins),'wins',len(losses),'losses.')
    print('First IDs:',[(s,t['id']) for s,t in examples.items()])
    for r in rec[:12]:print(r['method'],round(r['mean_pct'],2),[r['pairs_'+str(s)] for s in seeds])
    print('Matched reported seed means, original score totals, frozen artifacts and selected-note digests.')
if __name__=='__main__':main()
