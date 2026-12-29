"""Solve all five matched table objectives to convergence, then check our
preference tensors with the archived fit of the four original objectives."""
from labels import ROOT,read,dump,tocsv
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
def main():
    plan=read('plan.json')
    drafts=read('inputs/D_drafts.json')
    X=np.array([r['x'] for r in drafts]+[[0]*16],dtype=float)
    P=dict(np.load(ROOT/'inputs/preferences.npz'))
    fs=read('checks/reference_fit.json')
    models={}
    for key,parts in plan['specs'].items():
        rows=np.vstack([P[n] for n in parts])
        a,b,c,d=rows[:,1:5].astype(int).T
        xx=(X[a]+X[b])-(X[c]+X[d])
        w=rows[:,5]
        def objective(beta):
            z=xx@beta
            return .01*beta@beta+w@np.logaddexp(0,-z),.02*beta-(w*expit(-z))@xx
        fit=minimize(objective,np.zeros(16),jac=True,method='L-BFGS-B',options=dict(gtol=1e-10,ftol=1e-15))
        assert max(abs(fit.jac))<2e-6
        if key not in ('base','bundle'):
            err=max(abs(fit.x-np.asarray(fs[key]['weights'])))
            assert err<1.e-5 and abs(fit.fun-fs[key]['objective'])<1.e-10
            print('Original linear objective on matched candidates:',key,'maximum weight difference',err)
        models[key]=dict(weights=fit.x.tolist(),gradient=float(max(abs(fit.jac))),objective=float(fit.fun))
    dump('models/converged.json',models)
if __name__=='__main__':main()
