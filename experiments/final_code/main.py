"""Comparison of filters for the backward heat equation.
Crank–Nicolson + CG with the discrepancy rule from the corrected algorithm.
All output is written to results/ next to this script.
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.fft import dst, idst
from scipy.linalg import solve, cho_factor, cho_solve
from scipy.interpolate import make_smoothing_spline

OUT = Path(__file__).resolve().parent / "results"
N = J = 200
M = 100
L = 5.
T = 1.
omega = .001
psi = .4 * L
h = L / N
tau = T / J
R = 2 * h * h / tau
x = np.linspace(0, L, N + 1)
n = len(x)
SEEDS = range(42, 72)
EXAMPLE_SEED = 42
EPS_MIN = 1e-12
DISCREPANCY_FACTOR = 1.5


def u(x, t):
    return np.exp(-(x - psi)**2 / (1 + 4*t)) / np.sqrt(1 + 4*t)


f = u(x, 0)
v0 = np.linspace(f[0], f[-1], n)
al = np.zeros(N)
for i in range(1, N):
    al[i] = 1 / (R + 2 - al[i-1])


def direct(v):
    """Same sweep and boundary update order as the corrected algorithm."""
    y = v.copy()
    be = np.zeros(N)
    for j in range(1, J + 1):
        t = j*tau
        be[0] = u(0, t)
        # RHS uses both boundaries from the previous time level.
        for i in range(1, N):
            be[i] = al[i]*(R*y[i] + be[i-1] + y[i+1] - 2*y[i] + y[i-1])
        y[N] = u(L, t)
        for i in range(N-1, -1, -1):
            y[i] = al[i]*y[i+1] + be[i]
    return y


def homogeneous_sweep(p):
    """Reference homogeneous CN operator, literally using the second code."""
    z = np.r_[0., p, 0.]
    be = np.zeros(N)
    for j in range(1, J+1):
        for i in range(1, N):
            be[i] = al[i]*(R*z[i] + be[i-1] + z[i+1] - 2*z[i] + z[i-1])
        for i in range(N-1, -1, -1):
            z[i] = al[i]*z[i+1] + be[i]
    return z[1:-1]


w = direct(f)
base = direct(v0)
# The homogeneous CN operator is diagonal in the DST-I basis.
# This replaces repeated sweeps, not the numerical scheme or the CG algorithm.
mu = 4*np.sin(np.pi*np.arange(1, N)/(2*N))**2 / h**2
rho = ((1-tau*mu/2)/(1+tau*mu/2))**J


def A(p):
    return idst(rho*dst(p, type=1, norm="ortho"), type=1, norm="ortho")


def recover(data, noisy=True, max_iters=M, *, operator=A, baseline=base,
            reference=w, truth=f, factor=DISCREPANCY_FACTOR, initial=v0):
    """CG with the corrected stopping criterion; endpoints stay fixed.

    For this synthetic experiment w is available, so the discrepancy level
    is computed separately for each filtered dataset, exactly as in the
    second code. For real data replace ||data-w|| by an estimated noise norm.
    """
    eps = max(EPS_MIN, factor*np.linalg.norm(data-reference)) if noisy else EPS_MIN
    v = initial.copy()
    r = data[1:-1] - baseline[1:-1]
    p = r.copy()
    a = r @ r
    history = []
    status = "max_iters"
    for k in range(max_iters):
        if a <= eps**2:
            status = "discrepancy"
            break
        z = operator(p)
        den = p @ z
        if not np.isfinite(den) or den <= 0:
            status = "breakdown"
            break
        step = a / den
        v[1:-1] += step*p
        r -= step*z
        anew = r @ r
        history.append(np.linalg.norm(v-truth)/np.linalg.norm(truth))
        p = r + anew/a*p
        a = anew
    if a <= eps**2:
        status = "discrepancy"
    return v, np.array(history), eps, np.sqrt(a), status


def sg_matrix(degree, weighted=False):
    """Stable local polynomial fit via scaled coordinates and SVD."""
    matrix = np.zeros((n, n))
    m = 15
    for i in range(n):
        start = min(max(i-m, 0), n-2*m-1)
        ids = np.arange(start, start+2*m+1)
        t = (ids-i)/max(np.abs(ids-i))
        V = np.polynomial.legendre.legvander(t, degree)
        weights = ((.1+.9*np.cos(np.pi*(ids-(start+m))/(2*(m+1))))**2
                   if weighted else np.ones(len(ids)))
        matrix[i, ids] = (
            np.polynomial.legendre.legvander(np.array([0.]), degree)[0]
            @ np.linalg.pinv(V*np.sqrt(weights[:, None])) * np.sqrt(weights))
    return matrix


SG15 = sg_matrix(15)
SGW = sg_matrix(3, True)
D = np.diff(np.eye(n), n=2, axis=0)
B = D.T@D
lam = 1000.
WH = cho_factor(np.eye(n-2) + lam*B[1:-1, 1:-1])


def wh(y):
    z = y.copy()
    z[1:-1] = cho_solve(WH, y[1:-1] - lam*B[1:-1][:, [0, n-1]]@y[[0,-1]])
    return z


def ms(y, m=30):
    """Modified sinc filter with linear endpoint extrapolation."""
    t = np.arange(-m, m+1)/(m+1)
    a = 4.
    win = (np.exp(-a*t*t)+np.exp(-a*(t-2)**2)+np.exp(-a*(t+2)**2)
           - 2*np.exp(-a)-np.exp(-9*a))
    kernel = np.sinc(4*t)*win
    kernel /= kernel.sum()
    k0 = 10
    left = np.polyfit(np.arange(k0), y[:k0], 1)
    right = np.polyfit(np.arange(n-k0,n), y[-k0:], 1)
    return np.convolve(np.r_[np.polyval(left, np.arange(-m,0)), y,
                        np.polyval(right, np.arange(n,n+m))], kernel, mode="valid")


F = np.array([[1.,1,.5], [0,1,1], [0,0,1]])
q = 1e-11
var = omega**2/12
Q = q*np.array([[1/20,1/8,1/6], [1/8,1/3,1/2], [1/6,1/2,1.]])
P = np.diag([var,1e-4,1e-5])
Pp, Pf, K = [], [], []
for i in range(n):
    P = F@P@F.T+Q if i else P
    Pp.append(P.copy())
    k = P[:,0]/(P[0,0]+var)
    K.append(k)
    P = P-np.outer(k,P[0])
    Pf.append(P.copy())
G = [solve(Pp[i+1], F@Pf[i], assume_a="pos").T for i in range(n-1)]


def kalman(y, smooth=False):
    state = np.array([y[0], 0., 0.])
    X, Xp = [], []
    for i in range(n):
        state = F@state if i else state
        Xp.append(state.copy())
        state = state + K[i]*(y[i]-state[0])
        X.append(state.copy())
    X = np.array(X)
    if smooth:
        for i in range(n-2,-1,-1):
            X[i] += G[i]@(X[i+1]-Xp[i+1])
    return X[:,0]


def spectral(y):
    trend = np.linspace(y[0],y[-1],n)
    eig = 4*np.sin(np.pi*np.arange(1,N)/(2*N))**2
    z = (y-trend)[1:-1]
    return trend + np.r_[0, idst(dst(z,type=1,norm="ortho")/(1+lam*eig**2),
                                type=1,norm="ortho"), 0]


def sine_cutoff(y, baseline=base, variance=var):
    c = dst((y-baseline)[1:-1],type=1,norm="ortho")
    below = np.flatnonzero(np.abs(c) < 3*np.sqrt(variance))
    rank = int(below[0]) if len(below) else len(c)
    c[rank:] = 0
    z = baseline.copy()
    z[1:-1] += idst(c,type=1,norm="ortho")
    return z


# Store methods and parameters together to prevent parameter/name misalignment.
methods = {
    "No filter": (lambda y:y.copy(), "none"),
    "SG original": (lambda y:savgol_filter(y,31,3), "31,3; SciPy"),
    "SG stable": (lambda y:SG15@y, "31,15; scaled SVD"),
    "SG cubic": (lambda y:savgol_filter(y,31,3), "31,3; corrected algorithm"),
    "Weighted SG": (lambda y:SGW@y, "31,3; cosine weights"),
    "Kalman": (kalman, "q=1e-11; R=omega^2/12"),
    "Kalman RTS": (lambda y:kalman(y,True), "same + RTS"),
    "Modified sinc": (ms, "window=61; n=4; alpha=4"),
    "Whittaker": (wh, "lambda=1000; d=2"),
    # "DST sine": (spectral, "lambda=1000; d=2; detrend"),
    "Spline": (lambda y:make_smoothing_spline(x,y,lam=None)(x), "cubic; GCV"),
    "DST cutoff": (sine_cutoff, "subtract base; contiguous modes > 3 noise SD"),
}


def metrics(z, v):
    return [np.linalg.norm(z-w)/np.linalg.norm(w),
            np.linalg.norm(v-f)/np.linalg.norm(f),
            np.max(np.abs(v-f))]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def experiment():
    OUT.mkdir(parents=True, exist_ok=True)
    test = np.sin(np.pi*x/L)
    err = np.max(np.abs((direct(v0+test)-base)[1:-1]-A(test[1:-1])))
    rng = np.random.default_rng(1)
    p = rng.normal(size=N-1)
    sweep_error = np.max(np.abs(homogeneous_sweep(p)-A(p)))
    print("Forward operator check:", err)
    print("Homogeneous sweep / DST check:", sweep_error)
    print("Forward max exact error:", np.max(np.abs(w-u(x,T))))
    if max(err, sweep_error) > 1e-10:
        raise RuntimeError("DST operator does not agree with the reference sweep.")
    print("SciPy SG (31,15) diagnostic, constant gain:", savgol_filter(np.ones(n),31,15)[n//2])
    clean, clean_hist, clean_eps, clean_res, clean_status = recover(w, noisy=False)
    print("Clean data:", metrics(w, clean), "iterations:", len(clean_hist),
          "eps:", clean_eps, "residual:", clean_res, clean_status)

    data = {name:[] for name in methods}
    example = {}
    trial_rows = []
    for seed in SEEDS:
        y = w+omega*np.random.default_rng(seed).uniform(-.5,.5,n)
        y[[0,-1]] = w[[0,-1]]
        for name,(method,par) in methods.items():
            z = method(y)
            z[[0,-1]] = y[[0,-1]]
            v, history, eps, residual, status = recover(z)
            values = [*metrics(z,v), len(history), eps, residual]
            data[name].append(values)
            trial_rows.append([seed,name,par,*values,status])
            if seed == EXAMPLE_SEED:
                example[name] = (z,v,history,status)

    fields = ["rel_data", "rel_initial", "max_initial", "iterations", "eps", "residual"]
    rows = []
    for name,values in data.items():
        a = np.array(values)
        rows.append([name,methods[name][1],*a.mean(0),*a.std(0,ddof=1),*a[0]])
    with (OUT/"results.csv").open("w",newline="",encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["method","parameters",*[f"mean_{s}" for s in fields],
                     *[f"std_{s}" for s in fields],*[f"seed42_{s}" for s in fields]])
        wr.writerows(rows)
    with (OUT/"trials.csv").open("w",newline="",encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["seed","method","parameters",*fields,"status"])
        wr.writerows(trial_rows)
    for row in sorted(rows,key=lambda a:a[3]):
        print(f"{row[0]:15s} initial L2={100*row[3]:.4f}%  "
              f"max={row[4]:.6g}  mean CG iterations={row[5]:.2f}")

    # SG original duplicates SG cubic in this series.
    selected = ["No filter","SG stable","SG cubic","Kalman RTS",
                "Modified sinc","Whittaker","Spline","DST cutoff"]
    fig,ax = plt.subplots(figsize=(9,5))
    ax.plot(x,f,"k--",lw=2,label="Exact")
    for name in selected:
        ax.plot(x,example[name][1],label=name,lw=1.2)
    ax.set(xlabel="x",ylabel="Initial condition",
           title=f"Recovery, seed {EXAMPLE_SEED}, discrepancy rule")
    ax.legend(ncol=2)
    ax.grid(alpha=.25)
    save(fig,"recovery.png")

    for filename,idx,truth,ylabel in [
        ("initial_error.png",1,f,"Recovered minus exact"),
        ("data_error.png",0,w,"Filtered minus clean")]:
        fig,ax = plt.subplots(figsize=(9,5))
        for name in selected:
            ax.plot(x,example[name][idx]-truth,label=name,lw=1.1)
        ax.set(xlabel="x",ylabel=ylabel,
               title=f"Seed {EXAMPLE_SEED}; selected filters")
        ax.legend(ncol=2)
        ax.grid(alpha=.25)
        save(fig,filename)

    ordered = sorted(rows,key=lambda a:a[3])
    fig,ax = plt.subplots(figsize=(9,6))
    ax.barh([r[0] for r in ordered],[100*r[3] for r in ordered],
            xerr=[100*r[9] for r in ordered])
    ax.invert_yaxis()
    ax.set(xlabel=f"Relative L2 initial error (%) — mean ± SD, {len(SEEDS)} seeds",
           title="Same corrected CG solver and discrepancy rule")
    ax.grid(axis="x",alpha=.25)
    save(fig,"comparison.png")

    fig,ax = plt.subplots(figsize=(9,5))
    ax.plot(np.arange(1,len(clean_hist)+1),clean_hist*100,"k--",label="Clean data")
    for name in selected:
        hist = example[name][2]
        ax.plot(np.arange(1,len(hist)+1),100*hist,marker=".",label=name)
    ax.set(xlabel="CG iteration",ylabel="Relative L2 initial error (%)",
           yscale="log",title=f"Recovery error by iteration, seed {EXAMPLE_SEED}")
    ax.legend(ncol=2)
    ax.grid(alpha=.25)
    save(fig,"iterations.png")

    fig,ax = plt.subplots(figsize=(9,5))
    ax.plot(x,u(x,T)-w)
    ax.set(xlabel="x",ylabel="Exact minus numerical",title="Forward CN error")
    ax.grid(alpha=.25)
    save(fig,"forward_error.png")
    print("Results saved in:", OUT)


if __name__ == "__main__":
    experiment()
