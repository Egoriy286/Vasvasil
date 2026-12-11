import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.fft import dst,idst,dct,idct
from scipy.linalg import solve,cho_factor,cho_solve
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import make_smoothing_spline
from pathlib import Path
import csv

OUT=Path(__file__).resolve().parent
N=J=200; L=5.; T=1.; omega=.001; h=L/N; tau=T/J; R=2*h*h/tau
x=np.linspace(0,L,N+1); n=len(x); iters=7
u=lambda x,t: np.exp(-(x-2)**2/(1+4*t))/np.sqrt(1+4*t)
f=u(x,0); v0=np.linspace(f[0],f[-1],n)
# Preserve the sweep and boundary update order in PErKNSNoise.py.
al=np.zeros(N)
for i in range(1,N): al[i]=1/(R+2-al[i-1])
def direct(v):
    y=v.copy(); be=np.zeros(N)
    for j in range(1,J+1):
        be[0]=u(0,j*tau); y[-1]=u(L,j*tau)
        for i in range(1,N): be[i]=al[i]*(R*y[i]+be[i-1]+y[i+1]-2*y[i]+y[i-1])
        for i in range(N-1,-1,-1): y[i]=al[i]*y[i+1]+be[i]
    return y
w=direct(f); base=direct(v0)
# Same homogeneous CN propagation as the original sweeps, diagonalized by DST-I.
mu=4*np.sin(np.pi*np.arange(1,N)/(2*N))**2/h**2
rho=((1-tau*mu/2)/(1+tau*mu/2))**J
def A(p): return idst(rho*dst(p,type=1,norm='ortho'),type=1,norm='ortho')
def recover(data,k=iters):
    v=v0.copy(); r=data[1:-1]-base[1:-1]; p=r.copy(); a=r@r; hist=[]
    for _ in range(k):
        z=A(p); den=p@z
        if den<=0 or a<1e-28: break
        step=a/den; v[1:-1]+=step*p; r-=step*z; anew=r@r
        hist.append(np.linalg.norm(v-f)/np.linalg.norm(f))
        p=r+anew/a*p; a=anew
    return v,np.array(hist)
# stable equivalent of SG(31,15) with local scaled coordinates and SVD.
def sg_matrix(degree,weighted=False):
    M=np.zeros((n,n)); m=15
    for i in range(n):
        start=min(max(i-m,0),n-2*m-1); ids=np.arange(start,start+2*m+1)
        t=(ids-i)/max(np.abs(ids-i)); V=np.polynomial.legendre.legvander(t,degree)
        weights=(.1+.9*np.cos(np.pi*(ids-(start+m))/(2*(m+1)))**2) if weighted else np.ones(len(ids))
        M[i,ids]=np.polynomial.legendre.legvander(np.array([0.]),degree)[0]@np.linalg.pinv(V*np.sqrt(weights[:,None]))*np.sqrt(weights)
    return M
SG15=sg_matrix(15); SGW=sg_matrix(3,True)
# WH second differences, enforce measured (exact in original) endpoints.
D=np.diff(np.eye(n),n=2,axis=0); B=D.T@D; lam=1000.; WH=cho_factor(np.eye(n-2)+lam*B[1:-1,1:-1])
def wh(y):
    z=y.copy(); z[1:-1]=cho_solve(WH,y[1:-1]-lam*B[1:-1][:,[0,n-1]]@y[[0,-1]]); return z
# Modified sinc n=4 (no passband correction needed), Schmid et al. 2022, Eqs 3–6.
def ms(y,m=30):
    t=np.arange(-m,m+1)/(m+1); a=4.; win=np.exp(-a*t*t)+np.exp(-a*(t-2)**2)+np.exp(-a*(t+2)**2)-2*np.exp(-a)-np.exp(-9*a)
    k=np.sinc(4*t)*win; k/=k.sum(); k0=10
    left=np.polyfit(np.arange(k0),y[:k0],1); right=np.polyfit(np.arange(n-k0,n),y[-k0:],1)
    return np.convolve(np.r_[np.polyval(left,np.arange(-m,0)),y,np.polyval(right,np.arange(n,n+m))],k,mode='valid')
# State [value, first difference, second difference], white jerk, RTS smoother.
F=np.array([[1.,1,.5],[0,1,1],[0,0,1]]); H=np.array([1.,0,0]); q=1e-11; var=omega**2/12
Q=q*np.array([[1/20,1/8,1/6],[1/8,1/3,1/2],[1/6,1/2,1.]])
# Precompute covariance/gains once (independent of measurements).
P=np.diag([var,1e-4,1e-5]); Pp=[]; Pf=[]; K=[]
for i in range(n):
    P=F@P@F.T+Q if i else P; Pp.append(P.copy()); k=P[:,0]/(P[0,0]+var); K.append(k); P=P-np.outer(k,P[0]); Pf.append(P.copy())
G=[solve(Pp[i+1],F@Pf[i],assume_a='pos').T for i in range(n-1)]
def kalman(y,smooth=False):
    state=np.array([y[0],0.,0.]); X=[]; Xp=[]
    for i in range(n):
        state=F@state if i else state; Xp.append(state.copy()); state=state+K[i]*(y[i]-state[0]); X.append(state.copy())
    X=np.array(X)
    if smooth:
        for i in range(n-2,-1,-1): X[i]+=G[i]@(X[i+1]-Xp[i+1])
    return X[:,0]
def spectral(y,cosine=False):
    trend=np.linspace(y[0],y[-1],n); z=y-trend
    if cosine:
        # DCT of detrended data, second-order penalty on discrete Laplacian.
        eig=4*np.sin(np.pi*np.arange(n)/(2*n))**2
        return trend+idct(dct(z,norm='ortho')/(1+lam*eig**2),norm='ortho')
    eig=4*np.sin(np.pi*np.arange(1,N)/(2*N))**2
    return trend+np.r_[0,idst(dst(z[1:-1],type=1,norm='ortho')/(1+lam*eig**2),type=1,norm='ortho'),0]
def sine_cutoff(y):
    # Subtract known forward solution from initial guess, retain consecutive modes
    # above 3 standard deviations of the measurement noise. No exact solution used.
    c=dst((y-base)[1:-1],type=1,norm='ortho'); below=np.flatnonzero(np.abs(c)<3*np.sqrt(var))
    rank=int(below[0]) if len(below) else len(c); c[rank:]=0
    z=base.copy(); z[1:-1]+=idst(c,type=1,norm='ortho'); return z
methods={ 'No filter':lambda y:y.copy(), 'SG original':lambda y:savgol_filter(y,31,15), 'SG stable':lambda y:SG15@y, 'SG cubic':lambda y:savgol_filter(y,31,3), 'Weighted SG':lambda y:SGW@y, 'Kalman':kalman, 'Kalman RTS':lambda y:kalman(y,True), 'Gaussian':lambda y:gaussian_filter1d(y,3,mode='nearest'), 'Modified sinc':ms, 'Whittaker':wh, 'DCT':lambda y:spectral(y,True), 'DST sine':spectral, 'Spline':lambda y:make_smoothing_spline(x,y,lam=None)(x), 'DST cutoff':sine_cutoff}
params=['—','31,15; SciPy','31,15; scaled SVD','31,3','31,3; cosine weights','q=1e-11; R=omega²/12','same + RTS','sigma=3 samples','window=61; n=4; alpha=4','lambda=1000; d=2','lambda=1000; d=2; detrend','lambda=1000; d=2; detrend','cubic; GCV','subtract base; contiguous modes > 3 noise SD']
def metrics(z,v): return [np.linalg.norm(z-w)/np.linalg.norm(w),np.linalg.norm(v-f)/np.linalg.norm(f),np.max(np.abs(v-f))]
def experiment():
    # Verify exact linearized CN propagation against original sweep.
    test=np.sin(np.pi*x/L); err=np.max(np.abs((direct(v0+test)-base)[1:-1]-A(test[1:-1])))
    print('operator check',err,'forward max exact error',np.max(np.abs(w-u(x,T))))
    print('SG original constant gain',savgol_filter(np.ones(n),31,15)[n//2])
    clean,clean_hist=recover(w); print('clean seven',metrics(w,clean))
    data={name:[] for name in methods}; four={name:[] for name in methods}; example={}
    for seed in range(42,72):
        y=w+omega*np.random.default_rng(seed).uniform(-.5,.5,n); y[[0,-1]]=w[[0,-1]]
        for name,method in methods.items():
            z=method(y); z[[0,-1]]=y[[0,-1]]; v,history=recover(z)
            data[name].append(metrics(z,v)); v4,_=recover(z,4); four[name].append(metrics(z,v4))
            if seed==42: example[name]=(z,v4,history)
    rows=[]
    for (name,values),par in zip(data.items(),params):
        a=np.array(values); m=a.mean(0); sd=a.std(0,ddof=1)
        rows.append([name,par,*m,*sd,*data[name][0],np.mean(four[name],axis=0)[1],np.std(np.array(four[name])[:,1],ddof=1)])
    header=['method','parameters','mean_rel_data','mean_rel_initial','mean_max_initial','std_rel_data','std_rel_initial','std_max_initial','seed42_rel_data','seed42_rel_initial','seed42_max_initial','mean_rel_initial_4','std_rel_initial_4']
    with open(OUT/'results.csv','w') as fp:
        wr=csv.writer(fp); wr.writerow(header); wr.writerows(rows)
    for row in sorted(rows,key=lambda a:a[3]): print(row[0],*[f'{v:.6g}' for v in row[2:]])
    selected=['No filter','SG stable','SG cubic','Kalman RTS','Modified sinc','Whittaker','DST sine','Spline','DST cutoff']
    fig,ax=plt.subplots(figsize=(9,5)); ax.plot(x,f,'k--',lw=2,label='Exact');
    for name in selected: ax.plot(x,example[name][1],label=name,lw=1.2)
    ax.set(xlabel='x',ylabel='Initial condition',title='Recovery, seed 42, four CG iterations'); ax.legend(ncol=2); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT/'recovery.png',dpi=180); plt.close(fig)
    for filename,idx,truth,ylabel in [('initial_error',1,f,'Recovered minus exact'),('data_error',0,w,'Filtered minus clean')]:
        fig,ax=plt.subplots(figsize=(9,5))
        for name in selected: ax.plot(x,example[name][idx]-truth,label=name,lw=1.1)
        ax.set(xlabel='x',ylabel=ylabel,title='Seed 42; original SG omitted from plot (numerical failure)'); ax.legend(ncol=2); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT/(filename+'.png'),dpi=180); plt.close(fig)
    good=[r for r in sorted(rows,key=lambda a:a[-2]) if r[0]!='SG original']; fig,ax=plt.subplots(figsize=(9,6)); ax.barh([r[0] for r in good],[100*r[-2] for r in good],xerr=[100*r[-1] for r in good]); ax.invert_yaxis(); ax.set(xlabel='Relative L2 initial error (%) — mean ± SD, 30 seeds',title='Same solver and noise, four CG iterations'); ax.grid(axis='x',alpha=.25); fig.tight_layout(); fig.savefig(OUT/'comparison.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); ax.plot(np.arange(1,len(clean_hist)+1),clean_hist*100,'k--',label='Clean data')
    for name in selected: ax.plot(np.arange(1,len(example[name][2])+1),100*example[name][2],marker='.',label=name)
    ax.set(xlabel='CG iteration',ylabel='Relative L2 initial error (%)',yscale='log',title='Recovery error by iteration, seed 42'); ax.legend(ncol=2); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT/'iterations.png',dpi=180); plt.close(fig)
if __name__=='__main__': experiment()
