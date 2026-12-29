"""Step 1. Reconstruct the original data and independently draw new test families."""
from pathlib import Path
import random,sys,json,collections,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'archive/original'))
import data
from notes import pool,parse
def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf-8'))
def dump(path,x):
    p=ROOT/path
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
cfg=read('prior_protocol.json')

def draw(split):
    rng=random.Random(cfg[split]['seed'])
    rows,events=[],{}
    for j in range(cfg[split]['groups']):
        name=f'{split}{j+1:03d}'
        phase='test' if split in ('T','N') else 'train'
        while True:
            family,event=data.create(phase,j,12+j%9,rng)
            if split!='N' or 'lineage' in event['kind'].values(): break
        ops=list(event['ops'])
        if split=='N':
            # Third (non-switching) feature: a reading formerly considered pre-repair
            # is discovered to be post-repair. Use only initially eligible direct roots.
            z=next(i for i in 'PLM' if i not in event['kind'])
            chosen=rng.choice(sorted(i for i,(feature,_) in data.apply_obs(family[0]['obs']).items() if feature==z))
            ops.append(['date',chosen,data.CUT[z]+rng.randint(1,8)])
        assert len({data.vector(data.apply_obs(x['obs'])) for x in family})==1
        assert len({data.vector(data.apply_obs(x['obs'],ops)) for x in family})==4
        for c,case in zip('abcd',family):
            case['id']=name+c
            rows.append(case)
        events[name]=ops
    return rows,events

def strip_ids(case):
    return tuple(sorted((r['z'],r['year'],r['v'],r['err']) for r in case['obs'] if 'parent' not in r))

def main():
    contents={};audit={}
    for s in 'DVTN':
        rows,events=draw(s)
        if s=='T':
            assert {e['id']:e['obs'] for e in rows}==read('archive/data/histories.json')
            assert events==read('archive/data/updates.json')
        ncopy=forward=0
        for k,u in events.items():
            obs=rows[(int(k[1:])-1)*4]['obs']
            d={x['id']:x for x in obs}
            ncopy+=int(any(action=='copy' and ['drop',par,'wrong bay'] in u for action,i,par in u))
            forward+=int(any(op=='date' and d[key]['year']<data.CUT[d[key]['z']]<=value for op,key,value in u))
        if s in 'DV':assert not (ncopy or forward)
        if s=='N':assert ncopy==forward==len(events)
        sig={strip_ids(c) for c in rows}
        overlap={k:len(sig&old) for k,old in contents.items()}
        assert not any(overlap.values())
        contents[s]=sig
        dump('inputs/'+s+'.json',rows)
        dump('inputs/'+s+'_events.json',events)
        audit[s]=dict(groups=len(events),histories=len(rows),copy_drop_groups=ncopy,forward_date_groups=forward,shared_direct_evidence_multisets=overlap)
        print(s,audit[s],flush=True)
    dump('checks/splits.json',audit)

if __name__=='__main__':main()
