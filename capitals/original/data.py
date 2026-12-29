"""Synthetic archival test. Every variant is a possible history, not a claim about a building."""
from pathlib import Path
import itertools as it,json,random,csv,collections,math,re
ROOT=Path(__file__).resolve().parents[1]
def put(path,v): (ROOT/path).write_text(json.dumps(v,ensure_ascii=False,indent=1)+'\n')
def get(path):return json.loads((ROOT/path).read_text())
def save(path,rows):
    with (ROOT/path).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def read(path):return list(csv.DictReader((ROOT/path).open()))
Z='PLM'
CUT=dict(P=1978,L=1989,M=2001)
LABEL=dict(P=['low','high'],L=['three','five'],M=['iron','bronze'])
def val(x):
    if x['z']=='P':
        return 1 if x['v']-x['err']>=10 else 0 if x['v']+x['err']<10 else None
    return x['v']
def vector(roots):
    a=[0,0,0]
    for s,(z,v) in roots.items():a[Z.index(z)]|=1<<v
    return tuple(a)
def apply_obs(obs,ops=()):
    # Revised date/measurement or independence of a source. Known derivatives have no vote.
    d={x['id']:dict(x) for x in obs};cut=dict(CUT)
    for op in ops:
        action,i,t=op
        if action=='scope':cut[i]=t
        elif i in d:
            if action=='drop':del d[i]
            elif action=='copy':d[i]['parent']=t
            elif action=='date':d[i]['year']=t
            elif action=='offset':d[i]['v']+=t
            else:raise ValueError(op)
    return {i:(x['z'],val(x)) for i,x in d.items() if not x.get('parent') and x['year']<cut[x['z']] and val(x)!=None}
def create(phase,j,n,rng):
    # Two independently switchable features. Opaque IDs/order shared within quartet.
    family={'reference':'R','train':'D','test':'T'}[phase]+str(j+1).zfill(3)
    ids=['R'+str(x) for x in rng.sample(range(1000,10000),n)]
    pair=list(it.combinations(Z,2))[(j//9+j%9)%3]
    other=next(z for z in Z if z not in pair)
    rc={z:rng.randrange(2) for z in Z}
    roots=[];ops=[];kind={};witness={};anchors=[]
    ncopy=1+(n>=14)+(n>=17)
    def add(z,v,when='old',width=None,raw=None):
        i=ids[len(roots)]
        year={'old':rng.randint(1955,CUT[z]-1),'near':CUT[z]+rng.randrange(0,5),'late':rng.randint(CUT[z]+5,2025)}[when] if isinstance(when,str) else when
        err=width if width!=None else (rng.choice([1,1,2]) if z=='P' else 0)
        if z=='P':
            if raw==None:raw=10+err+rng.randrange(0,5) if v else 9-err-rng.randrange(0,5)
            v=raw
        roots.append(dict(id=i,z=z,v=v,err=err,year=year))
        return i
    variants={}
    def switch(i,z,b):
        x=next(x for x in roots if x['id']==i)
        variants[i]=(z,{**x,**b})
    def flip(i,z):
        x=next(x for x in roots if x['id']==i)
        switch(i,z,{'v':19-x['v'] if z=='P' else 1-x['v']})
    for z in pair:
        # Test has combinations of new provenance discovery + withdrawal not used for training.
        types=['backup','scope','swap','date']+(['offset'] if z=='P' else [])
        if phase=='test':types+=['lineage']
        mode=rng.choice(types)
        kind[z]=mode;v=rc[z];a=add(z,v);anchors.append(a)
        if mode in ('backup','lineage'):
            b=add(z,v,'old');switch(b,z,{'year':rng.randint(CUT[z],2025)})
            if mode=='lineage':
                c=add(z,v);roots[-1]['year']=max(roots[-1]['year'],next(x['year'] for x in roots if x['id']==a));ops.append(['copy',c,a])
            ops.append(['drop',a,'wrong bay'])
        elif mode=='scope':
            b=add(z,1-v,'near');switch(b,z,{'year':rng.randint(CUT[z]+5,2025)})
            ops.append(['scope',z,CUT[z]+5])
        elif mode=='swap':
            b=add(z,1-v);flip(a,z);flip(b,z)
            ops.append(['drop',a,'wrong date'])
        elif mode=='date':
            b=add(z,1-v,rng.choice(['near','late']));flip(b,z)
            ops.append(['date',b,rng.randint(1960,1975)])
        elif mode=='offset':
            # 8±2 and 10±2 are both ambiguous; after +2 only 12±2 becomes high.
            # Mirror with 11±2 and 9±2 shifted by -2 for a high anchor.
            b=add(z,0,width=2,raw=11 if v else 8)
            switch(b,z,{'v':9 if v else 10});ops.append(['offset',b,-2 if v else 2])
        witness[z]=b
    anchors.append(add(other,rc[other]));add(other,rc[other] if rng.random()<.65 else 1-rc[other])
    # Late reports may be close to a shifted boundary, but cannot undo four distinct answers.
    while len(roots)<n-ncopy:
        z=rng.choice(Z)
        if z==other:
            add(z,rng.randrange(2),rng.choice(['old','old','near','late']))
        elif kind[z]=='scope':
            if rng.random()<.45:add(z,rc[z],rng.choice(['near','old']))
            else:add(z,rng.randrange(2),'late')
        elif kind[z] in ['date','offset'] and rng.random()<.32:
            add(z,rc[z],'old')
        elif z=='P' and rng.random()<.45:
            add(z,0,'old',width=2,raw=rng.choice([8,9,10,11]))
        else:add(z,rng.randrange(2),rng.choice(['near','late']))
    def clone(parent):
        x=next(x for x in roots if x['id']==parent)
        roots.append(dict(id=ids[len(roots)],parent=parent,year=rng.randint(max(x['year'],2005),2026)))
    clone(rng.choice(anchors))
    if ncopy>=2:clone(roots[-1]['id'] if j%2 else rng.choice(anchors))
    if ncopy==3:clone(rng.choice([x['id'] for x in roots if 'parent' not in x]))
    for item in roots:
        if 'parent' in item:
            i=item['parent'];pa=next(x for x in roots if x['id']==i)
            item['year']=max(item['year'],pa['year'],variants.get(i,(None,pa))[1]['year'])
    rng.shuffle(roots)
    # Extra random withdrawal, sampled from the common pre-event eligible roots after variants are constructed.
    raw=[]
    for bits in it.product([0,1],repeat=2):
        toggles=dict(zip(pair,bits))
        obs=[variants[x['id']][1] if x['id'] in variants and toggles[variants[x['id']][0]] else x for x in roots]
        raw.append(obs)
    assert len({vector(apply_obs(x)) for x in raw})==1
    assert len({vector(apply_obs(x,ops)) for x in raw})==4
    alt=rng.choice(sorted(set.intersection(*(set(apply_obs(x)) for x in raw))))
    rng.shuffle(raw)
    cases=[dict(id=family+c,obs=obs) for c,obs in zip('abcd',raw)]
    event=dict(family=family,ops=ops,control=[['drop',alt,'random single']],kind=kind,witness=witness)
    return cases,event
def make():
    for phase,k,seed in [('reference',108,318763),('train',216,209773),('test',108,889104)]:
        rnd=random.Random(seed);cases=[];events=[]
        for j in range(k):
            r,e=create(phase,j,12+j%9,rnd);cases.extend(r);events.append(e)
        rnd.shuffle(cases)
        put('held/'+phase+'.json',cases);put('held/'+phase+'_events.json',events)
        print(phase,len(cases),collections.Counter(t for e in events for t in e['kind'].values()))
if __name__=='__main__':make()
