"""Bound the supplied parent-safe categorical proposal, and log every accepted child.
The fallback is a different conditional proposal, not a sampler uniform on a level set.
"""
import math, random
from collections import Counter
import numpy as np
AUDIT = []
LIMIT, EPS = 64, 1e-6

def _kl(p,q):
    return float(np.dot(p,np.log(p)-np.log(q)))

def _tilt(p,target):
    j=int(np.argmax(p)); a=float(p[j]); b=float(np.sum(np.delete(p,j)))
    # Work in log scale; use b from the remaining positive entries for accuracy.
    la,lb=math.log(a),math.log(b)
    def quantities(t):
        logz=float(np.logaddexp(lb,la+t))
        lq=np.log(p)-logz
        lq[j]+=t
        return logz-a*t, np.exp(lq)
    preferred=random.choice([-1,1])
    for s in (preferred,-preferred):
        hi=1.
        while hi < 131072. and quantities(s*hi)[0] < target:
            hi*=2.
        if quantities(s*hi)[0]<target: continue
        lo=0.
        for _ in range(90):
            mid=(lo+hi)/2
            if quantities(s*mid)[0] < target: lo=mid
            else: hi=mid
        _,q=quantities(s*((lo+hi)/2))
        q/=q.sum()
        if np.all(q>0) and np.all(np.isfinite(q)) and abs(_kl(p,q)-target)<1e-9:
            return q,j,s
    raise ArithmeticError('No floating-point positive tilt child reached the specified KL')

def derive(self,distance_scale):
    from distribution.general import CategoricalDistribution
    p=np.array(self.probabilities,dtype=float,copy=True)
    n=len(p); target=.3*distance_scale
    if not (n and np.all(np.isfinite(p)) and np.all(p>0) and abs(p.sum()-1)<1e-12 and math.isfinite(target) and target>=0): raise ValueError('Invalid categorical input')
    if n==1 and target>0: raise ValueError('Positive KL impossible on one-state support')
    attempted=0
    def accepted(q,mechanism,reason,j=None,sign=None):
        kl=_kl(p,q)
        if not (np.array_equal(self.probabilities,p) and np.all(q>0) and np.all(np.isfinite(q)) and abs(q.sum()-1)<1e-12 and abs(kl-target)<=2e-6):
            raise AssertionError('Child invariants failed')
        AUDIT.append(dict(n=n,d=distance_scale,target=target,actual=kl,residual=kl-target,mechanism=mechanism,reason=reason,attempts=attempted,pivot=j,sign=sign,p=p.tolist(),q=q.tolist()))
        return CategoricalDistribution(self.states.copy(),q)
    if target==0: return accepted(p.copy(),'identity','zero_target')
    c=target-sum(x*math.log(x) for x in p)
    # With two states the original first-stage proposal is deterministic; no
    # random draw can pass this initial screen if p_2 exp(-target/p_2)<0.01.
    impossible=(n==2 and math.log(p[-1])-target/p[-1]<math.log(.01))
    if not impossible:
        for attempted in range(1,LIMIT+1):
            ps=p.copy()
            raw=[random.uniform(0,1) for i in range(n-1)]
            if min(raw)<=0: continue
            factor=(1-ps[-1])/sum(raw)
            qs=[x*factor for x in raw]
            try:
                tn=c+sum(ps[i]*math.log(x) for i,x in enumerate(qs))
                if tn<0: continue
                qn=math.exp(-tn/ps[-1])
                if qn<.01 or abs(sum(qs)+qn-1)>.9: continue
                j=int(np.argmax(qs+[qn]))
                if j<n-1:
                    qn,qs[j]=qs[j],qn
                    ps[-1],ps[j]=ps[j],ps[-1]
                for _ in range(LIMIT):
                    qn=math.exp(-(c+sum(ps[i]*math.log(x) for i,x in enumerate(qs)))/ps[-1])
                    f=sum(qs)+qn-1
                    if abs(f)<=EPS:
                        if j<n-1: qn,qs[j]=qs[j],qn
                        q=np.array(qs+[qn]); q=q/q.sum()
                        if np.all(q>0) and np.isfinite(q).all() and abs(_kl(p,q)-target)<=2e-6:
                            return accepted(q,'legacy_newton','bounded_legacy_success')
                        break
                    grads=[1-qn*ps[i]/(ps[-1]*x) for i,x in enumerate(qs)]
                    for i in range(n-1):
                        if qs[i]<=.01 and f*grads[i]>0: grads[i]=0.
                    norm=np.sum(np.square(grads))
                    if not np.isfinite(norm) or norm==0: break
                    qs=[x-f*g/norm for x,g in zip(qs,grads)]
                    if not all(math.isfinite(x) and x>0 for x in qs): break
            except (ValueError,OverflowError,ZeroDivisionError,FloatingPointError):
                continue
    q,j,s=_tilt(p,target)
    return accepted(q,'fallback_logtilt','binary_infeasible_prescreen' if impossible else 'bounded_legacy_exhausted',j,s)

def install():
    from distribution.general import CategoricalDistribution
    CategoricalDistribution.derivate=derive
