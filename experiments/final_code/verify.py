"""Run from the repository root with .venv/bin/python experiments/final_code/verify.py."""
import csv
from functools import partial

import numpy as np
from scipy.fft import dst, idst
from scipy.linalg import solve_banded
import main as m


def forward(v, steps):
    """Independent banded CN solve with time-dependent Dirichlet data."""
    a = m.T / (2*steps*m.h**2)
    ab = np.repeat([[-a], [1+2*a], [-a]], m.N-1, axis=1)
    y = v.copy()
    for j in range(1, steps+1):
        rhs = y[1:-1] + a*np.diff(y, n=2)
        y[[0,-1]] = m.u(m.x[[0,-1]], j*m.T/steps)
        rhs[[0,-1]] += a*y[[0,-1]]
        y[1:-1] = solve_banded((1,1), ab, rhs)
    return y


def check():
    for v in [m.v0, m.f]:
        np.testing.assert_allclose(forward(v,m.J), m.direct(v), atol=1e-12, rtol=0)
    np.testing.assert_allclose(m.SG15@np.ones(m.n), 1, atol=1e-6, rtol=0)
    print('Zero multipliers:', np.sum(m.rho==0))
    # Remove the second sine mode, leaving the boundaries unchanged.
    coeff = dst((m.f-m.v0)[1:-1], type=1, norm='ortho')
    coeff[1] = 0
    alt = m.v0.copy()
    alt[1:-1] += idst(coeff,type=1,norm='ortho')
    rows = []
    cases = [('uniform',200,g,1.5) for g in [1e-4,1e-3,1e-2]]
    cases += [('normal',200,g,1.5) for g in [1e-4,1e-3,1e-2]]
    cases += [('grid',j,.001,1.5) for j in [50,100,400]]
    cases += [('factor',200,.001,c) for c in [1.1,1.25,2.0]]
    cases += [('analytic',200,.001,1.5), ('gap',200,.001,1.5)]
    for case,j,g,c in cases:
        truth = alt if case=='gap' else m.f
        base = m.base if j==200 else forward(m.v0,j)
        w = m.w if j==200 and case!='gap' else forward(truth,j)
        target = m.u(m.x,m.T) if case=='analytic' else w
        d = m.mu*m.T/(2*j)
        rho = ((1-d)/(1+d))**j
        def op(p):
            return idst(rho*dst(p,type=1,norm='ortho'),type=1,norm='ortho')
        np.testing.assert_allclose(base[1:-1]+op((truth-m.v0)[1:-1]),w[1:-1],atol=1e-12,rtol=0)
        filters = {'raw': lambda y:y.copy(), 'SG':m.methods['SG cubic'][0],
                   'DST':partial(m.sine_cutoff,baseline=base,variance=g**2/12)}
        for name,func in filters.items():
            errors = []
            failures = 0
            for seed in m.SEEDS:
                rng = np.random.default_rng(seed)
                noise = rng.normal(0,1/np.sqrt(12),m.n) if case=='normal' else rng.uniform(-.5,.5,m.n)
                y = target+g*noise
                y[[0,-1]] = w[[0,-1]]
                z = func(y)
                z[[0,-1]] = w[[0,-1]]
                v,h,eps,r,status = m.recover(z,operator=op,baseline=base,reference=w,truth=truth,factor=c)
                actual = np.linalg.norm((z-base)[1:-1]-op((v-m.v0)[1:-1]))
                err = 100*np.linalg.norm(v-truth)/np.linalg.norm(truth)
                assert np.isfinite(err) and np.array_equal(v[[0,-1]],truth[[0,-1]])
                failed = status!='discrepancy' or actual>eps+1e-12
                failures += failed
                errors.append(err)
                rows.append([case,j,g,c,name,seed,err,len(h),eps,r,actual,status,int(failed)])
            print(case,j,g,c,name,*np.round([np.mean(errors),np.median(errors),max(errors)],3),failures)
    with (m.OUT/'stability.csv').open('w',newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow('case J gamma factor filter seed error_pct steps eps residual actual status failed'.split())
        writer.writerows(rows)


if __name__=='__main__':
    check()
