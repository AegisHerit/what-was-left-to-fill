"""Reproduce the previous data, plus two fresh test splits. No model is loaded."""
from prepare import ROOT, cfg, read, dump, data, draw, strip_ids
from pathlib import Path
import random,copy,tempfile
import learn
def reset():
    # Called only on a fresh replication. The equally seeded T and N are only anchors.
    for s in 'DVTN':
        cases,ev=draw(s)
        dump('inputs/'+s+'.json',cases);dump('inputs/'+s+'_events.json',ev)
    r,e=[],{};rng=random.Random(318763)
    for i in range(108):
        f,v=data.create('reference',i,12+i%9,rng);r.extend(f);e[v['family']]=v['ops']
    dump('inputs/R.json',r);dump('inputs/R_events.json',e)
    old=data.ROOT
    with tempfile.TemporaryDirectory() as d:
        data.ROOT=Path(d)
        for s in ('held','train'):(data.ROOT/s).mkdir()
        data.make();cal=learn.calibrate()
    data.ROOT=old
    dump('inputs/calibration.json',cal)
def fresh(replicate=False):
    for code,base,seed in ([('X','N',91370241),('Y','T',73518729)] if replicate else [('H','N',55048631),('U','T',37812019)]):
        saved=cfg[base];cfg[base]=dict(groups=216,seed=seed)
        cases,ev=draw(base);cfg[base]=saved
        for r in cases:r['id']=code+r['id'][1:]
        ev={code+k[1:]:e for k,e in ev.items()}
        dump('inputs/'+code+'.json',cases);dump('inputs/'+code+'_events.json',ev)
def check():
    prior={};stats={}
    for s in 'RDVTNHUXY':
        rows=read(f'inputs/{s}.json');events=read(f'inputs/{s}_events.json')
        assert len(rows)==4*len(events)
        sig={strip_ids(r) for r in rows}
        overlaps={k:len(sig&old) for k,old in prior.items()}
        assert not any(overlaps.values())
        prior[s]=sig
        ncopy=ndate=0
        for k,ed in events.items():
            family=rows[4*(int(k[1:])-1):4*int(k[1:])]
            assert len(family)==4 and all(q['id'][:-1]==k for q in family)
            assert all(12<=len(q['obs'])<=20 for q in family)
            assert len({data.vector(data.apply_obs(q['obs'])) for q in family})==1
            assert len({data.vector(data.apply_obs(q['obs'],ed)) for q in family})==4
            obs={x['id']:x for x in family[0]['obs']}
            ncopy+=int(any(op=='copy' and ['drop',p,'wrong bay'] in ed for op,i,p in ed))
            ndate+=int(any(op=='date' and obs[i]['year']<data.CUT[obs[i]['z']]<=v for op,i,v in ed))
        if s in 'RDV':assert ncopy==ndate==0
        if s in 'NHX':assert ncopy==ndate==216
        stats[s]=dict(histories=len(rows),groups=len(events),copy_parent_withdrawal=ncopy,
                      forward_redate=ndate,shared_direct_source_multisets=overlaps)
        print(s,stats[s])
    dump('checks/splits.json',stats)
if __name__=='__main__':
    import sys
    if '--new-test' in sys.argv:
        import hashlib
        for line in (ROOT/'checks/freeze.sha256').read_text().splitlines():
            expected,path=line.split('  ')
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected
        fresh(True);check()
    else:
        reset();fresh()
