"""Verify matched 30-word table objectives against the unchanged archive/original/learn.py.
Run from the experiment folder with 'python -B audit_rewards.py'. No test data are used.
Uses only Python 3.12, NumPy and SciPy. Temporary files are private to this script.
"""
import csv, json, math, tempfile, io, contextlib, os, random, sys
from collections import defaultdict, Counter
from pathlib import Path
from itertools import combinations, product

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
from scipy.special import expit

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT/'archive/original'))
import data, notes, learn

def read(name):
    return json.loads((ROOT/'inputs'/(name+'.json')).read_text(encoding='utf8'))

def regenerate(phase, groups, seed):
    rng = random.Random(seed)
    rows,events = [],[]
    for index in range(groups):
        r,e = data.create(phase,index,12+index%9,rng)
        rows.extend(r)
        events.append(e)
    return rows, events

def live(source, edits):
    """Independent implementation: scope of an event, direct observations and error intervals."""
    stop = dict(P=1978,L=1989,M=2001)
    changes, excluded = {},set()
    for op,key,val in edits:
        if op == 'scope':
            stop[key] = val
        elif op in ('copy','drop'):
            excluded.add(key)
        else:
            assert op in ('date','offset')
            changes[key,op] = val
    kept = [set() for _ in range(3)]
    answers = [0]*3
    for entry in source:
        uid = entry['id']
        if 'parent' in entry or uid in excluded: continue
        name = entry['z']
        when = changes.get((uid,'date'),entry['year'])
        if when>=stop[name]: continue
        reading = entry['v'] + changes.get((uid,'offset'),0)
        j = 'PLM'.index(name)
        if name=='P':
            if reading-entry['err']<10<=reading+entry['err']:continue
            reading = int(reading>=10)
        kept[j].add(uid)
        answers[j] |= (1<<reading)
    return kept,answers

def bins(kept,answers):
    return ['%d/%d/%d'%(j,answers[j],min(len(kept[j]),2)) for j in range(3)]

def calibration(rows,events):
    hist = defaultdict(lambda:[0]*4)
    for r in rows:
        selections = [notes.parse(o['text']) for o in notes.pool(r)]
        selections.append(notes.parse(notes.pool(r,True)[0]['text']))
        for edits in [[],events[r['id'][:-1]]]:
            _,truth = live(r['obs'],edits)
            for selection in selections:
                for idx,key in enumerate(bins(*live(selection,edits))):
                    hist[key][truth[idx]] += 1
    return dict(hist)

def one_score(source,target,updates,counts):
    gold_sources,gold = target
    kept,answers = live(source,updates)
    losses,coverage = [],[]
    for ix,key in enumerate(bins(kept,answers)):
        assert kept[ix] <= gold_sources[ix]
        coverage.append(int(kept[ix]==gold_sources[ix]))
        vector = counts.get(key,[0]*4)
        augmented = [count+int((mask|answers[ix])==mask) for mask,count in enumerate(vector)]
        den = sum(augmented)
        probs = [n/den for n in augmented]
        losses.append(sum((p-int(mask==gold[ix]))**2 for mask,p in enumerate(probs)))
    return (sum(losses)/3,sum(coverage)/3,int(answers==gold))

def training_drafts(rows,events,counts):
    drafts={}
    for r in rows:
        key=r['id']
        choices = notes.pool(r,True)
        drafts[key]=choices
        updates=events[key[:-1]]
        for c in choices:
            sel=notes.parse(c['text'])
            phase=[]
            for edits in [[],updates]:
                actual=one_score(sel,live(r['obs'],edits),edits,counts)
                ref=learn.grade(sel,learn.context(r,edits),edits,counts)
                assert abs(actual[0]-ref['brier'])<1e-12
                assert actual[1:]==(ref['cites'],ref['exact'])
                phase.append(ref)
            a,b=phase
            c['brier']=(a['brier']+b['brier'])/2
            c['cited']=c['brier']+.25*(1-(a['cites']+b['cites'])/2)
            c['miss']=1-b['exact']
    return drafts

def compare(drafts):
    """Repeat every single-table comparison and bundle draw using independent indexing."""
    counts=Counter()
    rows=defaultdict(list)
    def keep(name,first,second,weight):
        counts[name]+=1
        left=first[0][name] if len(first)==1 else int(any(o['miss'] for o in first))
        right=second[0][name] if len(second)==1 else int(any(o['miss'] for o in second))
        if abs(left-right)<=1e-10: return
        if left>right:first,second=second,first
        a=np.sum([o['x'] for o in first],axis=0)
        b=np.sum([o['x'] for o in second],axis=0)
        rows[name].append((a-b,weight))
    for key in sorted(drafts):
        sample=drafts[key]
        for a,b in combinations(sample,2):
            for term in ('brier','cited','miss'):
                keep(term,(a,),(b,),1/(len(drafts)*math.comb(len(sample),2)))
    families=sorted({k[:-1] for k in drafts})
    for term in ('paired','shuffle'):
        rng=random.Random(775233)
        for i,k in enumerate(families):
            for p,q in combinations('abcd',2):
                other=families[(i+9)%len(families)] if term=='shuffle' else k
                combos=list(product(drafts[k+p],drafts[other+q]))
                if len(combos)<2:continue
                for _ in range(48):
                    bundle_a,bundle_b=rng.sample(combos,2)
                    keep(term,bundle_a,bundle_b,1/(len(families)*6*48))
    return counts, {k:(np.stack([x for x,w in v]),np.array([w for x,w in v])) for k,v in rows.items()}

def audit():
    if not __debug__:raise ValueError('Assertions must be enabled')
    references,ref_events=regenerate('reference',108,318763)
    trains,train_events=regenerate('train',216,209773)
    def validate(tag,rows,events):
        obs=read(tag)
        assert {r['id']:r['obs'] for r in obs}=={r['id']:r['obs'] for r in rows}
        lookup={e['family']:e['ops'] for e in events}
        stored=read(tag+'_events')
        if isinstance(stored,list):stored={e['family']:e['ops'] for e in stored}
        stored={k:v['ops'] if isinstance(v,dict) else v for k,v in stored.items()}
        assert stored==lookup
        return lookup
    r_events=validate('R',references,ref_events)
    d_events=validate('D',trains,train_events)
    out=ROOT/'checks';out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        data.ROOT=Path(temp)
        for folder in ('held','train'): (data.ROOT/folder).mkdir()
        data.put('held/reference.json',references)
        data.put('held/reference_events.json',ref_events)
        counts=calibration(references,r_events)
        assert counts==learn.calibrate()==read('calibration')
        print('Calibration matched, including all',len(counts),'bins and',sum(sum(r) for r in counts.values()),'field labels.')
        drafts=training_drafts(trains,d_events,counts)
        print('Verified pre/post Brier, source coverage and exactness for',sum(map(len,drafts.values())),'tables.')
        with contextlib.redirect_stdout(io.StringIO()):
            learn.fit(drafts)
        fitted=data.get('train/models.json')
        stats=data.read('train/counts.csv')
        totals,design=compare(drafts)
        for row in stats:
            key=row['term']
            x,mass=design[key]
            assert int(row['non_ties'])==len(mass)
            assert int(row['comparisons'])==totals[key]
            assert abs(float(row['mass'])-mass.sum())<1e-11
            print(key,totals[key],len(mass),'mass',round(mass.sum(),9),'identical input differences',int((~x.any(axis=1)).sum()))
        largest=0
        for label,model in fitted.items():
            w=np.array(model['weights'])
            obj=.01*np.vdot(w,w)
            grad=.02*w
            for term,scale in model['terms'].items():
                x,mass=design[term]
                margin=x.dot(w)
                obj+=scale*np.sum(mass*np.logaddexp(0,-margin))
                grad-=scale*(mass*expit(-margin))@x
            err=np.max(np.abs(grad))
            largest=max(largest,float(err))
            assert abs(obj-model['objective'])<1e-10
            assert err<2e-6 and abs(err-model['maxgrad'])<1e-10
        print('Matched',len(fitted),'objectives and gradients. Maximum absolute gradient',largest)
        (out/'reference_fit.json').write_text(json.dumps(fitted,indent=2)+'\n',encoding='utf8')
        (out/'reference_counts.csv').write_bytes((data.ROOT/'train/counts.csv').read_bytes())
if __name__=='__main__':audit()
