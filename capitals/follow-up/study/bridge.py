"""How much does the choice of path matter? Read frozen scores, not weights.
Run after evaluate.py. All differences compare the same groups, without seed inflation."""
import numpy as np
from evaluate import rows,save,ROOT
from contrasts import sample_bounds
from collections import defaultdict
def compare():
    data=rows('results/groups.csv');out=[];paths=[];bench=[]
    for split in 'XYNT':
        vals=defaultdict(dict)
        for g in data:
            if g['split']==split:vals[g['method']][g['family']]=int(g['after_pairs'])
        keys=sorted(vals['fixed']);n=len(keys)
        def vec(s):
            names=[s] if s in vals else [s+'_'+str(k) for k in (11,23,37)]
            return np.array([[vals[name][k] for k in keys] for name in names],dtype=float).mean(0)*100/6
        for method in ['prior','fixed','old_single','old_paired']+['fit_'+k for k in ['base','brier','cited','single','paired']]:
            bench.append(dict(split=split,method=method,mean_pct=vec(method).mean(),groups=n))
        for goal in ('single','paired'):
            old='old_'+goal;fit='fit_'+goal;lin='lin_'+goal;bert='bert_'+goal
            for path,waypoints in [('change_goal_first',['prior','bert_base',bert,lin,fit,old]),
                                   ('change_model_first',['prior','bert_base','lin_base',lin,fit,old])]:
                blocks=[]
                for j,(a,b) in enumerate(list(zip(waypoints,waypoints[1:]))+[('prior',old)]):
                    paths.append(dict(split=split,goal=goal,path=path,step=j+1 if j<5 else 'total',
                                 start=a,end=b,start_pct=vec(a).mean(),end_pct=vec(b).mean()))
                    blocks.append(vec(b)-vec(a))
                assert np.allclose(np.sum(blocks[:5],axis=0),blocks[-1])
                ci=sample_bounds(np.stack(blocks,axis=1),10000,612092)
                for j,block in enumerate(blocks):paths[j-6].update(delta_pp=block.mean(),ci_low_pp=ci[0,j],ci_high_pp=ci[1,j])
        tests=[('fit_'+g,'bert_'+g) for g in ['base','brier','cited','single','paired']]
        tests+=[('fit_paired','fit_single'),('fit_single','fit_base'),('fit_paired','fit_base'),('fit_cited','fit_brier'),('fit_single','fit_cited'),('fit_paired','fit_cited')]
        tests+=[('bert_'+g,'prior') for g in ('single','paired','base')]
        matrix=np.stack([vec(a)-vec(b) for a,b in tests],axis=1)
        ci=sample_bounds(matrix,10000,612092)
        for i,(a,b) in enumerate(tests):
            out.append(dict(split=split,left=a,right=b,delta_pp=matrix[:,i].mean(),ci_low_pp=ci[0,i],ci_high_pp=ci[1,i]))
    save('paths',paths);save('benchmarks',bench);save('extra_contrasts',out)
    for r in paths[:6]:print(r['start'],r['end'],round(r['delta_pp'],2),np.round([r['ci_low_pp'],r['ci_high_pp']],2))
if __name__=='__main__':compare()
