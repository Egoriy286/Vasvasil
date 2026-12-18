"""Tensor-grid refinement and constrained reconstruction for the paper."""
import csv
from pathlib import Path

import numpy as np
from scipy.fft import dst
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, cg

import main as m

SIZES = (50, 100, 200, 400, 800)
FIG = Path(__file__).resolve().parents[2]/'paper'/'figures'
norm = np.linalg.norm


def forward(v, steps, theta):
    n = len(v)-1
    dt = m.T/steps
    a = dt/(m.L/n)**2
    ab = np.repeat([[-theta*a], [1+2*theta*a], [-theta*a]], n-1, axis=1)
    y = v.copy()
    for j in range(1, steps+1):
        rhs = y[1:-1]+(1-theta)*a*np.diff(y, n=2)
        y[0], y[-1] = m.u(0, j*dt), m.u(m.L, j*dt)
        rhs[[0,-1]] += theta*a*y[[0,-1]]
        y[1:-1] = solve_banded((1,1), ab, rhs)
    return y


def sine(z):
    return dst(z, type=1, norm='ortho')


def quasi(b, h, rho, mu, radius):
    # Coordinates of z = (-D_h^2)^(1/2) p in the sine basis.
    s = rho/np.sqrt(mu)
    rhs = s*sine(b)
    def mismatch(lam):
        return np.sqrt(h)*norm(rhs/(s*s+lam))-radius
    # All noisy trials here have an active constraint.
    if mismatch(1e-24) <= 0:
        raise ValueError("Active constraint required for these experiments")
    lam = brentq(mismatch, 1e-24, 1., xtol=1e-25)
    diag = s*s+lam
    scale = np.sqrt(np.exp2(np.floor(np.log2(diag))))
    op = LinearOperator((len(b),len(b)), matvec=lambda p: (diag/scale**2)*p)
    y, status = cg(op, rhs/scale, rtol=1e-14, maxiter=500)
    z = y/scale
    if status:
        raise RuntimeError(status)
    exact = rhs/diag
    err = norm(z-exact)/norm(exact)
    p = np.r_[0., sine(z/np.sqrt(mu)), 0.]
    if err > 1e-5 or abs(norm(np.diff(p))/np.sqrt(h)-radius)>1e-5:
        raise ArithmeticError((err,lam))
    return p,lam,err


def grid():
    fields = ['theta','N','J','E','time_difference']
    rows, trials = [], []
    for theta in [.5, 1.]:
        for n in SIZES:
            x = np.linspace(0,m.L,n+1)
            f = m.u(x,0)
            v0 = np.linspace(f[0],f[-1],n+1)
            h = m.L/n
            mu = 4*np.sin(np.pi*np.arange(1,n)/(2*n))**2/h**2
            layers = {j:forward(f,j,theta) for j in (*SIZES,1600)}
            for j in SIZES:
                w = layers[j]
                rows.append([theta,n,j,max(abs(w-m.u(x,m.T))),max(abs(w-layers[2*j]))])
                if theta!=.5:
                    continue
                if n==j==200:
                    np.testing.assert_allclose(w,m.w,atol=1e-12,rtol=0)
                    w,base = m.w,m.base
                else:
                    base = forward(v0,j,theta)
                d = m.T*mu/(2*j)
                rho = ((1-d)/(1+d))**j
                np.testing.assert_allclose(sine((w-base)[1:-1]),rho*sine((f-v0)[1:-1]),atol=1e-10,rtol=0)
                for seed in m.SEEDS:
                    y = w + m.omega*np.random.default_rng(seed).uniform(-.5,.5,n+1)
                    y[[0,-1]] = w[[0,-1]]
                    radii = [1.15,1.2,1.3] if n==j==200 else [1.2]
                    for radius in radii:
                        p,lam,check = quasi((y-base)[1:-1],h,rho,mu,radius)
                        trials.append([n,j,seed,radius,100*norm(v0+p-f)/norm(f),lam,check])
    orders = []
    for theta in [.5,1.]:
        space, time = [], []
        for n in SIZES:
            coarse, fine = [forward(m.u(np.linspace(0,m.L,k+1),0),800,theta) for k in (n,2*n)]
            space.append(max(abs(coarse-fine[::2])))
            time.append(next(r[-1] for r in rows if r[:3]==[theta,200,n]))
        for i,n in enumerate(SIZES[:-1]):
            orders.append([theta,n,space[i],np.log2(space[i]/space[i+1]),time[i],np.log2(time[i]/time[i+1])])
    print(np.array(orders))
    for name,header,data in [('orders',['theta','size','dx','px','dt','pt'],orders),('refinement',fields,rows),('quasi',['N','J','seed','R','error_pct','lambda','check'],trials)]:
        with (m.OUT/(name+'.csv')).open('w',newline='') as out:
            wr = csv.writer(out)
            wr.writerow(header)
            wr.writerows(data)
    print("max CG relative difference",max(t[-1] for t in trials))
    for radius in [1.15,1.2,1.3]:
        vals = [t[4] for t in trials if t[0]==t[1]==200 and t[3]==radius]
        print(radius,np.mean(vals),max(vals))
    for theta in [.5,1.]:
        a = np.array([r[3:] for r in rows if r[0]==theta]).reshape(5,5,2)
        print(theta,'time differences, orders',a[2,:,1],-np.diff(np.log2(a[2,:,1])))
        if theta==.5:
            print('space',-np.diff(np.log2(a[:,-1,0])))
        table('cn' if theta==.5 else 'be',a[:,:,0],True)
    values = np.array([r[4] for r in trials if r[3]==1.2]).reshape(5,5,-1)
    table('quasi',values.mean(axis=2),False)


def table(name, a, scientific):
    print(name,a)
    def fmt(x):
        if scientific:
            v,e = f'{x:.2e}'.split('e')
            return '$'+v.replace('.','{,}')+r'\cdot10^{'+str(int(e))+'}$'
        return f'{x:.2f}'.replace('.',',')
    lines = [' & '.join([str(n),*map(fmt,row)])+r' \\' for n,row in zip(SIZES,a)]
    (FIG/(name+'.tex')).write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    grid()
