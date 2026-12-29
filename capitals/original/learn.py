"""Reader calibration and preference learning. Only train and reference splits."""
from notes import *
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
def context(r,ops):
    obs=r['obs'];roots=apply_obs(obs,ops)
    return roots,vector(roots)
def readerkey(j,mask,c):
    return str(j)+'/'+str(mask)+'/'+str(min(c,2))
def predictions(live,cal):
    vec=vector(live);ps=[]
    for j,z in enumerate(Z):
        k=readerkey(j,vec[j],sum(a==z for a,b in live.values()))
        h=cal.get(k,[0]*4)
        # Dirichlet smoothing within the set of possible supersets. Every observed root is truthful.
        t=[n+int(v&vec[j]==vec[j]) for v,n in enumerate(h)]
        ps.append([i/sum(t) for i in t])
    return ps
def calibrate():
    ev={x['family']:x for x in get('held/reference_events.json')}
    counts=collections.defaultdict(lambda:[0]*4)
    for r in get('held/reference.json'):
        ops=ev[r['id'][:4]]['ops']
        sels=[parse(o['text']) for o in pool(r)]+[parse(pool(r,True)[0]['text'])]
        for event in [[],ops]:
            roots,y=context(r,event)
            for x in sels:
                a=apply_obs(x,event);p=vector(a)
                for j,z in enumerate(Z):
                    k=readerkey(j,p[j],sum(u==z for u,v in a.values()))
                    counts[k][y[j]]+=1
    put('train/calibration.json',counts);return counts
def grade(sel,true,ops,cal):
    live=apply_obs(sel,ops);roots,y=true
    assert live.items()<=roots.items()
    p=vector(live)
    forecast=predictions(live,cal)
    bs=sum((float(v==y[j])-q)**2 for j,row in enumerate(forecast) for v,q in enumerate(row))/3
    cite=sum(all(s in live for s,(k,v) in roots.items() if k==z) for z in Z)/3
    return dict(brier=bs,cites=cite,exact=int(p==y),allroots=int(live==roots),ncorrect=sum(a==b for a,b in zip(p,y)),decision=''.join(map(str,p)))
def make():
    cal=calibrate()
    ev={x['family']:x for x in get('held/train_events.json')}
    d={}
    for r in get('held/train.json'):
        k=r['id'];d[k]=pool(r)
        ops=ev[k[:4]]['ops']
        curr=context(r,[]);post=context(r,ops)
        for u in d[k]:
            sel=parse(u['text']);a=grade(sel,curr,[],cal);b=grade(sel,post,ops,cal)
            u['brier']=(a['brier']+b['brier'])/2
            u['cited']=u['brier']+.25*(1-(a['cites']+b['cites'])/2)
            u['miss']=1-b['exact']
    put('train/drafts.json',d);return d
def fit(d):
    # Compare all within-note options; sampled bundle comparisons on every pair of histories.
    W=collections.defaultdict(list);norm=collections.Counter()
    def log(key,xi,xj,delta,wt):
        norm[key]+=1
        if abs(delta)>1e-10:
            W[key].append((np.subtract(xi,xj)*(1 if delta>0 else -1),wt))
    fam=sorted(set(k[:4] for k in d))
    for k,opts in sorted(d.items()):
        if len(opts)<2:continue
        wt=1/(len(d)*math.comb(len(opts),2))
        for a,b in it.combinations(opts,2):
            for t in ('brier','cited','miss'):log(t,a['x'],b['x'],b[t]-a[t],wt)
    # Pair the same two index positions across unrelated families of the same length for a negative control.
    ncmp=48
    for term in ('paired','shuffle'):
        rng=random.Random(775233)
        for i,f in enumerate(fam):
            for p,q in it.combinations('abcd',2):
                left=d[f+p];right=d[(f if term=='paired' else fam[(i+9)%len(fam)])+q]
                N=len(left)*len(right)
                if N==1:continue
                for _ in range(ncmp):
                    s,t=rng.sample(range(N),2)
                    a,b=left[s//len(right)],right[s%len(right)]
                    c,e=left[t//len(right)],right[t%len(right)]
                    u=max(a['miss'],b['miss']);v=max(c['miss'],e['miss'])
                    log(term,np.add(a['x'],b['x']),np.add(c['x'],e['x']),v-u,1/(len(fam)*6*ncmp))
    stats=[];blocks={}
    for key,vals in W.items():
        X=np.asarray([x for x,w in vals],float);a=np.asarray([w for x,w in vals])
        stats.append(dict(term=key,non_ties=len(vals),comparisons=norm[key],mass=a.sum()))
        blocks[key]=X,a
    save('train/counts.csv',stats);print(stats)
    def optimize(spec):
        def obj(w):
            cost=.01*(w@w);g=.02*w
            for key,scale in spec.items():
                X,a=blocks[key];z=X@w
                cost+=scale*a@np.logaddexp(0.,-z);g-=scale*(X.T@(a*expit(-z)))
            return cost,g
        result=minimize(obj,np.zeros(len(FEATS)),jac=True,method='L-BFGS-B',options={'ftol':1e-15,'gtol':1e-10})
        assert max(abs(result.jac))<2e-6
        return dict(weights=result.x.tolist(),terms=spec,objective=float(result.fun),maxgrad=float(max(abs(result.jac))))
    specs={'brier':{'brier':1},'cited':{'cited':1},'single':{'cited':1,'miss':1},'paired':{'cited':1,'paired':1},'shuffle':{'cited':1,'shuffle':1}}
    for lam in [.25,.5,2,4]:specs['p'+str(lam)]={'cited':1,'paired':lam}
    m={k:optimize(v) for k,v in specs.items()}
    put('train/models.json',m)
    save('train/coefficients.csv',[dict(feature=f,**{k:v['weights'][j] for k,v in m.items()}) for j,f in enumerate(FEATS)])
if __name__=='__main__':fit(make())
