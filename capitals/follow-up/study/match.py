"""Matched full-encoder fine-tuning. No held-out inputs or results used here."""
import numpy as np,random,hashlib,time,itertools,argparse,copy,sys
from prepare import ROOT,read,dump
from ranker import Ranker,encode,NAMES,vocab,torch,nn
from torch.nn.functional import softplus
from safetensors.torch import save_file,load_file
plan=read('plan.json')
torch.set_num_threads(plan['torch_threads']);torch.use_deterministic_algorithms(True)
EMB='encoder.embeddings.word_embeddings.weight'
# All possible WordPiece entries in this 30-word domain. Idle rows have zero gradient
# and no weight decay. Their omitted Adam states would all stay exactly zero.
use=torch.tensor(sorted({vocab[k] for k in ['[CLS]','[SEP]']+NAMES+[str(i) for i in range(31)]}))
lookup=torch.full((len(vocab),),-1,dtype=torch.long)
lookup[use]=torch.arange(len(use))
def enc(x):
    y=lookup[encode(x)]
    assert y.min()>=0
    return y
class Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Linear(16,1,bias=False)
    def forward(self,x):return self.head(x).flatten()
def initialize(arch):
    if arch=='bert':
        m=Ranker()
        table=m.encoder.embeddings.word_embeddings
        sub=nn.Embedding.from_pretrained(table.weight.detach()[use].clone(),freeze=False)
        m.encoder.embeddings.word_embeddings=sub
    else:m=Linear()
    nn.init.zeros_(m.head.weight)
    # Eval mode turns off stochastic dropout, not gradients.
    return m.eval()
def restore(name,expanded=False):
    arch=name.split('_')[0]
    state=load_file(str(ROOT/'models'/(name+'.safetensors')))
    if expanded and arch=='bert':
        m=Ranker().eval()
        full=m.state_dict()[EMB].clone();full[use]=state[EMB];state[EMB]=full
    else:m=initialize(arch)
    m.load_state_dict(state,strict=True)
    return m
def tensor(arch,x):
    return enc(x) if arch=='bert' else torch.as_tensor(x,dtype=torch.float32)
def xarr(rows):
    return np.array([r['x'] for r in rows],np.int64)
@torch.no_grad()
def infer(m,ids):
    return torch.cat([m(i) for i in ids.split(192)]).numpy()
def valpack(arch,rows):
    uniq,recon=np.unique(xarr(rows),axis=0,return_inverse=True)
    groups=[list(xs) for k,xs in itertools.groupby(rows,lambda r:r['id'])]
    return tensor(arch,uniq),recon.flatten(),groups
def validate(m,pack):
    ids,recon,groups=pack
    values=infer(m,ids)[recon]
    ix=0;bef=0;post=[]
    for group in groups:
        j=int(np.argmax(values[ix:ix+len(group)]));ix+=len(group)
        bef+=group[j]['a']['exact'];post.append(group[j]['b']['exact'])
    c=np.array(post).reshape(-1,4).sum(1)
    return [int((c*(c-1)//2).sum()),sum(post),bef]
def epoch_batches(terms,x,seed,ep):
    families=list(range(216));random.Random(1000*seed+ep).shuffle(families)
    for subset in np.reshape(families,(-1,plan['groups_per_batch'])):
        block=terms[np.isin(terms[:,0],subset)]
        ids=block[:,1:5].astype(np.int64)
        valid=ids>=0
        # Deduplicate identical feature vectors only within this update. Autograd
        # still adds each original (weighted) preference to the gradient.
        u,idx=np.unique(x[ids[valid]],axis=0,return_inverse=True)
        ref=np.full(ids.shape,len(u),dtype=np.int64);ref[valid]=idx.flatten()
        w=block[:,5]*(216/plan['groups_per_batch'])
        yield u,torch.tensor(ref.T),torch.tensor(w,dtype=torch.float32)
def pref_loss(score,ref,w):
    s=torch.cat([score,score.new_zeros(1)])
    a,b,c,d=ref
    gap=(s[a]+s[b])-(s[c]+s[d])
    return (w*softplus(-gap)).sum()
def run(init,arch,key,seed,X,block,pack):
    name=f'{arch}_{key}_{seed}'
    print('start',name,flush=True)
    torch.manual_seed(seed)
    m=copy.deepcopy(init)
    params=[{'params':m.head.parameters(),'lr':plan['lr_head']}]
    if arch=='bert':params.append({'params':m.encoder.parameters(),'lr':plan['lr_bert']})
    opt=torch.optim.Adam(params)
    log=[];best=None
    fn=ROOT/'models'/(name+'.safetensors')
    for ep in range(1,plan['epochs']+1):
        t=time.monotonic();losses=[];neval=0;pref=0
        for ux,ref,w in epoch_batches(block,X,seed,ep):
            opt.zero_grad(set_to_none=True)
            s=m(tensor(arch,ux))
            loss=pref_loss(s,ref,w)+plan['l2_head']*m.head.weight.square().sum()
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),plan['clip'],error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item());neval+=len(ux);pref+=len(w)
        assert pref==len(block)
        metric=validate(m,pack)
        log.append(dict(epoch=ep,train_minibatch_objective=np.mean(losses).item(),steps=len(losses),
             validation=metric,preferences=pref,distinct_in_batch_sum=neval))
        if best is None or metric>best:
            best=metric;chosen=ep
            save_file(m.state_dict(),str(fn),metadata={'run':name,'epoch':str(ep)})
        print(name,ep,'loss',round(np.mean(losses),7),'V',metric,'updates',len(losses),'elapsed',round(time.monotonic()-t,2),flush=True)
    delta={k:float(torch.linalg.vector_norm(v-init.state_dict()[k])) for k,v in load_file(str(fn)).items()}
    assert all(v>0 for v in delta.values())
    dump('models/'+name+'.json',dict(arch=arch,objective=key,seed=seed,best_epoch=chosen,best=best,log=log,
         sha256=hashlib.sha256(fn.read_bytes()).hexdigest(),parameter_l2_change=delta))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arch',nargs='+',default=plan['architectures'])
    parser.add_argument('--goal',nargs='+',default=list(plan['specs']))
    parser.add_argument('--seeds',type=int,nargs='+',default=plan['seeds'])
    parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    doc=read('inputs/D_drafts.json');dev=read('inputs/V_drafts.json')
    X=xarr(doc);P=dict(np.load(ROOT/'inputs/preferences.npz'))
    for arch in a.arch:
        init=initialize(arch);pack=valpack(arch,dev)
        for seed in a.seeds:
            for key in a.goal:
                if a.resume and (ROOT/'models'/f'{arch}_{key}_{seed}.json').is_file(): continue
                block=np.vstack([P[t] for t in plan['specs'][key]])
                run(init,arch,key,seed,X,block,pack)
if __name__=='__main__':main()
