"""Build matched candidate tables, original signed preferences, and training weights.
Only R/D/V are used. Indices are local to the split; paired comparisons join two histories."""
from prepare import ROOT, read, dump, data, pool, parse
import itertools,math,random,csv,hashlib
from collections import Counter
import learn,numpy as np
def tocsv(name,rows):
    with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def make(s):
    assert s in ('D','V')
    cal=read('inputs/calibration.json')
    events=read('inputs/'+s+'_events.json')
    cases=read('inputs/'+s+'.json')
    docs=[];byid={};j=0
    for r in cases:
        key=r['id'];ops=events[key[:-1]]
        opts=pool({'obs':r['obs']},True)
        byid[key]=[]
        for o in opts:
            sub=parse(o['text'])
            ca,cb=[learn.grade(sub,learn.context(r,e),e,cal) for e in ([],ops)]
            b=(ca['brier']+cb['brier'])/2
            cover=(ca['cites']+cb['cites'])/2
            d=dict(idx=j,id=key,rule=o['rule'],x=o['x'],text=o['text'],a=ca,b=cb,
                   brier=b,cover=cover,cited=b+.25*(1-cover),miss=1-cb['exact'],base=2-ca['exact']-cb['exact'])
            docs.append(d);byid[key].append(d);j+=1
    dump('inputs/'+s+'_drafts.json',docs)
    return byid,docs
def compile_terms(d):
    names=['base','brier','cited','miss','paired','bundle']
    terms={k:[] for k in names};attempt=Counter()
    informative={}
    for k,ls in d.items():
        informative[k]=[(a,b) for a,b in itertools.combinations(ls,2) if a['base']!=b['base'] and a['x']!=b['x']]
    active=sum(bool(v) for v in informative.values())
    def add(name,g,indices,delta,weight):
        attempt[name]+=1
        if abs(delta)<=1e-10: return
        a,b,c,e=indices
        pos=[a,b,c,e] if delta>0 else [c,e,a,b]
        terms[name].append([g]+pos+[weight])
    for h,ls in sorted(d.items()):
        if len(ls)<2:continue
        g=int(h[1:4])-1
        for a,b in informative[h]:
            add('base',g,[a['idx'],-1,b['idx'],-1],b['base']-a['base'],1/(active*len(informative[h])))
        w=1/(len(d)*math.comb(len(ls),2))
        for a,b in itertools.combinations(ls,2):
            for t in ('brier','cited','miss'):
                add(t,g,[a['idx'],-1,b['idx'],-1],b[t]-a[t],w)
    rng=random.Random(775233);families=sorted(set(k[:-1] for k in d));n=48
    for g,key in enumerate(families):
        for p,q in itertools.combinations('abcd',2):
            left,right=d[key+p],d[key+q];N=len(left)*len(right)
            if N==1:continue
            for _ in range(n):
                u,v=rng.sample(range(N),2)
                a,b=left[u//len(right)],right[u%len(right)]
                c,e=left[v//len(right)],right[v%len(right)]
                delta=max(c['miss'],e['miss'])-max(a['miss'],b['miss'])
                add('paired',g,[a['idx'],b['idx'],c['idx'],e['idx']],delta,1/(len(families)*6*n))
                diff=(c['miss']+e['miss']-a['miss']-b['miss'])/2
                add('bundle',g,[a['idx'],b['idx'],c['idx'],e['idx']],diff,1/(len(families)*6*n))
    ratio=len(terms['paired'])/len(terms['bundle'])
    for row in terms['bundle']: row[-1]*=ratio
    stats=[];out={}
    for name,rows in terms.items():
        out[name]=np.array(rows,dtype=np.float64)
        stats.append(dict(term=name,attempts=attempt[name],used=len(rows),weight=out[name][:,-1].sum(),
                          quartets=len(set(r[0] for r in rows))))
    tocsv('checks/terms.csv',stats)
    np.savez_compressed(ROOT/'inputs/preferences.npz',**out)
    print('Variants with a strict base preference:',active,flush=True);print(stats,flush=True)
if __name__=='__main__':
    d,doc=make('D');compile_terms(d);make('V')
