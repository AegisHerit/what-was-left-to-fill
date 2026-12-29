from data import *
def wc(s):return len(re.findall('[A-Za-z0-9]+',s))
def price(x,table=False):return 4 if x['z']=='P' else (2 if table else 3)
def emit(sel,table=False):
    parts=[[] for _ in range(5)]
    for x in sel:
        n=x['id'];z=x['z'];v=x['v'];y=x['year']
        j=0 if z=='P' else (1 if z=='L' else 3)+v
        raw=str(v)+'±'+str(x['err']) if z=='P' else LABEL[z][v]
        parts[j].append(n+' '+raw+' '+str(y) if not table or j==0 else n+' '+str(y))
    if table:t=' | '.join(', '.join(a) for a in parts)
    else:t=', '.join(q for a in parts for q in a)+'.'
    assert wc(t)==sum(price(x,table) for x in sel)<=30
    return t
def parse(t):
    # Pure text parse. Never retrieves original entries.
    table='|' in t;out=[]
    for j,cell in enumerate(t.rstrip('.').split('|')):
        for tok in cell.strip().split(','):
            if not tok.strip():continue
            a=tok.strip().split();year=int(a[-1]);i=a[0];err=0
            if table and j>0:z='L' if j<=2 else 'M';v=(j-1)%2
            elif '±' in a[1]:
                z='P';v,err=map(int,a[1].split('±'))
            else:
                z='L' if a[1] in LABEL['L'] else 'M';v=LABEL[z].index(a[1])
            out.append(dict(id=i,z=z,year=year,v=v,err=err))
    return out
# Evidence selection, no future information. 0 is deterministic strong baseline.
names=['present','newest','oldest','boundary','uncertain','diverse','backup','near1967','cheap','rare','gap','other','balance','inactive']
def describe(obs):
    direct=[x for x in obs if not x.get('parent')];active=apply_obs(obs)
    count=collections.Counter(active.values())
    roots={}
    for x in direct:
        i=x['id'];z=x['z'];a=active.get(i);e=val(x);yr=x['year'];dist=yr-CUT[z]
        roots[i]=(a,dist,yr,e,count[a],z)
    return direct,roots
def pool(r,tab=False):
    direct,d=describe(r['obs'])
    choices={};opts=[]
    for rule in range(len(names)):
        left=30;sel=[];seen=collections.Counter();cnt=collections.Counter()
        rem=list(direct)
        while rem:
            def score(x):
                i=x['id'];a,b,y,e,m,z=d[i];ca=price(x,tab)
                ac=int(bool(a));new=int(ac and not seen[a]);sec=int(ac and seen[a]==1)
                dist=abs(y-1967);late=int(b>=0);fuzz=int(e==None and b<0);near=int(0<=b<5 and e!=None)
                age=1-dist/65;unusual=int(e!=None and not seen[z,e])
                # Position tie breaker is the shuffled inventory order. No source numbers, family, events or variant labels.
                if rule==0:return (new,ac, -seen[a] if ac else 0,near+fuzz,age)
                if rule==1:return (new,ac,y)
                if rule==2:return (new,ac,-y)
                if rule==3:return (new,near,sec,ac,-abs(b))
                if rule==4:return (new,fuzz,near,sec,ac,age)
                if rule==5:return (new,unusual,sec,-cnt[z],near+fuzz,age)
                if rule==6:return (new,sec,ac,near,age)
                if rule==7:return (-dist,ac)
                if rule==8:return (new,-ca,ac,near+fuzz,age)
                if rule==9:return (new,int(0<m<=2),near+fuzz,unusual,age)
                if rule==10:return (new,unusual and near,fuzz,unusual,ac,age)
                if rule==11:return (new,late and unusual,sec,near,age)
                if rule==12:return (new,-cnt[z],ac,near+fuzz,age)
                return (new,near+fuzz,late,age)
            rem=[x for x in rem if price(x,tab)<=left]
            if not rem:break
            x=max(rem,key=score);rem.remove(x);sel.append(x);left-=price(x,tab)
            a,b,y,e,m,z=d[x['id']];seen[a]+=1;cnt[z]+=1
        ids={x['id'] for x in sel};key=tuple(sorted(ids))
        if key in choices:continue
        # Canonical inventory order for a chosen set.
        xs=[x for x in direct if x['id'] in ids];t=emit(xs,tab)
        assert sorted(parse(t),key=lambda x:x['id'])==sorted(xs,key=lambda x:x['id'])
        opts.append(dict(rule=names[rule],text=t,words=wc(t),x=features(xs,d)))
        choices[key]=1
    return opts
FEATS='coverage present second rare excess dormant opposite near opposite_near interval border active_border old_dates count balance PL_balance'.split()
def features(sel,d):
    h=[d[x['id']] for x in sel];s=collections.Counter(a for a,*_ in h if a)
    co=collections.Counter(z for *_,z in h)
    full=collections.Counter(a for a,*_ in d.values() if a)
    f=[len(s),sum(s.values()),sum(v>=2 for v in s.values()),sum(a!=None and m==2 for a,b,y,e,m,z in h),sum(max(0,k-2) for k in s.values())]
    q=[0]*8
    for a,b,y,e,m,z in h:
        l=b>=0;p=e!=None and (z,e) not in full;near=0<=b<5
        v=[l,l and p,near,near and p,b<0 and e==None,abs(b)<=5,a!=None and b>=-5,y<=1967]
        q=[k+int(x) for k,x in zip(q,v)]
    return f+q+[len(h),min(co[z] for z in Z),co['P']]
