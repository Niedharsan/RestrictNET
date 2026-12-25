"""Original numerical routines for the regularised binomial head."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit


def standardize(train,test):
    mean=train.mean(0);sd=train.std(0);sd[sd<1e-6]=1
    return (train-mean)/sd,(test-mean)/sd,mean,sd

def fit_binomial(x,low,high,penalty):
    d=np.column_stack([np.ones(len(x)),x]);total=low+high;count=total.sum()
    w=np.zeros(d.shape[1]);w[0]=logit(low.sum()/count)
    ridge=np.full(len(w),penalty);ridge[0]=0
    def obj(w,z):return (np.logaddexp(0,z)@total-z@low)/count+.5*(ridge@w**2)
    for _ in range(60):
        z=d@w;p=expit(z);g=d.T@((total*p-low)/count)+ridge*w
        if np.max(np.abs(g))<1e-8:return w
        h=d.T@(d*(p*(1-p)*total/count)[:,None])+np.diag(ridge)
        step=cho_solve(cho_factor(h),g);rate=1;start=obj(w,z)
        while obj(w-rate*step,z-rate*(d@step))>start-1e-4*rate*(g@step):
            rate*=.5
            if rate<1e-8:raise RuntimeError('line search')
        w-=rate*step
    raise RuntimeError('no convergence')

def binomial_nll(lo,hi,z):return float((np.logaddexp(0,z)@(lo+hi)-z@lo)/(lo+hi).sum())

