"""Independent standard-library reader. Verify locked selections before scoring."""
from prepare import ROOT, read, data, parse
from archive.score import read_note, state
import csv,itertools,math,hashlib,collections
def rows(filename):
    with (ROOT/filename).open(encoding='utf-8') as f: return list(csv.DictReader(f))
def save(name,seq):
    with (ROOT/'results'/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(seq[0]));wr.writeheader();wr.writerows(seq)
def code(doc,ed):
    return ''.join(map(str,data.vector(data.apply_obs(doc,ed))))
def check():
    for row in (ROOT/'checks/prediction.sha256').read_text().splitlines():
        expected,path=row.split('  ')
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected
def evaluation():
    check()
    selected=read('results/selection.json');opts=read('inputs/test_candidates.json')
    methods=list(next(iter(selected.values())))
    assert list(selected)==list(opts) and all(list(v)==methods for v in selected.values())
    ref=read('previous/reference_notes.json')
    diff=collections.Counter();prior_count=0
    for k,old in ref.items():
        for seed,text in old.items():
            m='prior_'+seed;prior_count+=1
            if opts[k][selected[k][m]]['text']!=text:diff[m]+=1
    print('Prior tables, re-inference discrepancies:',prior_count,dict(diff))
    mapping=dict(table='fixed',tabsingle='old_single',tabpair='old_paired')
    for row in rows('archive/data/notes.csv'):
        k=row['id']; assert opts[k][selected[k][mapping[row['method']]]]['text']==row['text']
    print('Matched 1,296 released T notes exactly.')
    matched=0; groups=[];allruns=[];patterns=[];changes=[];drafts=[];cases=[]
    for split in 'XYNT':
        # No notice loaded by predict.py
        histories=read('inputs/'+split+'.json');events=read('inputs/'+split+'_events.json')
        cache={}
        for r in histories:
            k=r['id'];ed=events[k[:-1]]
            full={i['id']:i for i in r['obs']}
            a,b=state(full,[]),state(full,ed)
            assert a==code(r['obs'],[]) and b==code(r['obs'],ed)
            verdicts=[]
            for ix,o in enumerate(opts[k]):
                short=read_note(o['text'])
                assert o['words']<=30 and all(full[i]==t and 'parent' not in t for i,t in short.items())
                sa,sb=state(short,[]),state(short,ed)
                assert sa==code(parse(o['text']),[]) and sb==code(parse(o['text']),ed)
                loss=[z for z,i,j in zip('PLM',sb,b) if i!=j]
                eligible=data.apply_obs(r['obs'],ed)
                omitted=' '.join(i for i,(z,v) in eligible.items() if z in loss and i not in short and
                                  not (int(sb['PLM'.index(z)]) & (1<<v)))
                if loss:assert omitted
                verdicts.append((int(sa==a),int(sb==b)))
                drafts.append(dict(id=k,index=ix,rule=o['rule'],before_gold=a,after_gold=b,before_note=sa,after_note=sb,
                     change=int(a!=b),lost=''.join(loss),omitted=omitted,words=o['words']))
            cache[k]=(a,b,verdicts)
            cases.append(dict(id=k,before=a,after=b,changed=int(a!=b),options=len(verdicts),
                       passes=sum(y for x,y in verdicts),both=sum(x*y for x,y in verdicts)))
        for family,ed in events.items():
            ids=[family+i for i in 'abcd']
            assert len({cache[k][0] for k in ids})==1 and len({cache[k][1] for k in ids})==4
            for m in methods:
                outcomes=[cache[k][2][selected[k][m]] for k in ids]
                before=sum(a for a,b in outcomes);after=sum(b for a,b in outcomes)
                groups.append(dict(split=split,family=family,method=m,before_hits=before,after_hits=after,
                    after_pairs=math.comb(after,2),after_all4=int(after==4),
                    lineage=int(any(o[0]=='copy' for o in ed)),miss_ids=' '.join(i for i,(a,b) in zip(ids,outcomes) if not b)))
                matched+=len(ids)
        for m in methods:
            sub=[g for g in groups if g['split']==split and g['method']==m]
            allruns.append(dict(split=split,method=m,groups=len(sub),histories=len(sub)*4,pairs=len(sub)*6,
                     **{metric:sum(row[metric] for row in sub) for metric in ['before_hits','after_hits','after_pairs','after_all4']}))
            for key,flag in [('changed',True),('stable',False)]:
                ks=[k for k,(a,b,vs) in cache.items() if (a!=b)==flag]
                out=[cache[k][2][selected[k][m]] for k in ks]
                if out:patterns.append(dict(split=split,condition=key,method=m,n=len(ks),before=sum(x for x,y in out),
                     after=sum(y for x,y in out),lost=sum(x*(1-y) for x,y in out),gained=sum((1-x)*y for x,y in out)))
        print(split,len(histories),'histories. Methods',len(methods))
    save('groups',groups);save('scores',allruns);save('cases',cases);save('drafts',drafts);save('patterns',patterns)
    print('Two readers checked',len(drafts),'candidates. Scored',matched,'case-method combinations.')
    for s in ('X','Y'):
        for g in allruns:
            if g['split']==s and g['method'] in ('fixed','old_single','old_paired','fit_single','fit_paired'):
                print(s,g['method'],g['after_pairs'],'/',g['pairs'])
if __name__=='__main__':evaluation()
