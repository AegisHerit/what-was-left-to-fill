"""Compile test candidates without opening notices. Keep an exact source-index audit."""
import json,hashlib
from prepare import dump,read,pool,ROOT
import numpy as np
def compile():
    ordered={};uniq=[];ref={};idx=[]
    for split in 'XYNT':
        seq=read('inputs/'+split+'.json')
        for r in seq:
            opts=pool({'obs':r['obs']},True)
            for o in opts:
                x=tuple(o['x'])
                if x not in ref:ref[x]=len(uniq);uniq.append(x)
                idx.append(ref[x])
            ordered[r['id']]=opts
    dump('inputs/test_candidates.json',ordered)
    np.savez_compressed(ROOT/'inputs/test_features.npz',x=np.array(uniq),index=np.array(idx),
                     n=np.array([len(v) for v in ordered.values()]))
    print('Cases, candidates, distinct inputs',len(ordered),len(idx),len(uniq))
if __name__=='__main__':compile()
