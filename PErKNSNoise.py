import numpy as np; import matplotlib.pyplot as plt; from scipy.signal import savgol_filter                         # Retro PE. K-N. Noise. SubGol
def u(x,t): return np.exp(-(x-psi)**2/(1.+4.*t))/np.sqrt(1.+4.*t)
N=200; J=200; M=100; T=1.; tau=T/J; l=5.; ga=.001; psi=.4*l; h=l/N; R=2.*h*h/tau; e=R+2.
x=np.zeros(N+1,'float'); y=np.zeros(N+1,'float'); w=np.zeros(N+1,'float'); v=np.zeros(N+1,'float')
r=np.zeros(N+1,'float'); p=np.zeros(N+1,'float'); z=np.zeros(N+1,'float'); f=np.zeros(N+1,'float')
W=np.zeros(N+1,'float'); al=np.zeros(N,'float');  be=np.zeros(N,'float')

for nr in range(3):
    al[0]=0.; t=0.
    for i in range(1,N): al[i]=1./(e-al[i-1])
    for i in range(0,N+1): x[i]=i*h; f[i]=u(x[i],0.); y[i]=f[i]; w[i]=u(x[i],T)                                             # u(x,0), u(x,T)
    for j in range(1,J+1):                                                                                                  # Direct problem
        t=t+tau; be[0]=u(0.,t)
        for i in range(1,N): be[i]=al[i]*(R*y[i]+be[i-1]+y[i+1]-2.*y[i]+y[i-1])
        y[N]=u(l,t)
        for ii in range(1,N+1): i=N-ii; y[i]=al[i]*y[i+1]+be[i]
    if nr==0: plt.grid(True); plt.plot(x,w-y); plt.xlabel('X'); plt.ylabel('w-y'); plt.show()
    for i in range(0,N+1): w[i]=y[i]; v[i]=f[N]+(f[0]-f[N])*(l-x[i])/l; y[i]=v[i]
    plt.grid(True); plt.plot(x,f,x,w,x,v); plt.legend(['f','w','v'],loc='upper left'); plt.xlabel('X'); plt.show(); t=0.

    for j in range(1,J+1):                                                                                                  # 1-st iteration
        t=t+tau; be[0]=u(0.,t)
        for i in range(1,N): be[i]=al[i]*(R*y[i]+be[i-1]+y[i+1]-2.*y[i]+y[i-1])
        y[N]=u(l,t)
        for ii in range(1,N+1): i=N-ii; y[i]=al[i]*y[i+1]+be[i]
    if nr==0: W[:]=w[:]
    if nr==1: W=w+ga*np.random.uniform(-.5,.5,size=N+1); W[0]=w[0]; W[N]=w[N]                       	                # Shum  uniform
    if nr==2: W=savgol_filter(W,31,3); W[0]=w[0]; W[N]=w[N]                                                                  # Smoothing SGol
    r[:]=W[:]-y[:]; p[:]=r[:]; a=np.dot(r,r); be[0]=0.
    plt.grid(True); plt.plot(x,W-w); plt.xlabel('X'); plt.ylabel('W-w'); plt.show()

    tol = 1.e-12
    if nr>0:
        # The reference w is known in this experiment, so W-w gives the data error.
        tol = max(tol, 1.5*np.linalg.norm(W-w))
    k = 0
    for iteration in range(1,M+1):
        if a<=tol**2: break
        z[:]=p[:]
        z[0]=z[N]=0.
        for j in range(1,J+1):
            for i in range(1,N): be[i]=al[i]*(R*z[i]+be[i-1]+z[i+1]-2.*z[i]+z[i-1])
            for ii in range(1,N+1): i=N-ii; z[i]=al[i]*z[i+1]+be[i]
        denominator = np.dot(z,p)
        if denominator<=0.: break
        alp=a/denominator; v[:]=v[:]+alp*p[:]; r[:]=r[:]-alp*z[:]; a1=a; a=np.dot(r,r)                                         # CGM
        k = iteration
        p[:]=r[:]+a*p[:]/a1
    print (N,J,M,k,l,ga); plt.grid(True); plt.plot(x,f,x,v)                                                                   # x,v,
    plt.legend(['f','v'],loc='upper left'); plt.xlabel('X'); plt.ylabel('Y'); plt.show()
    plt.grid(True); plt.plot(x,f-v); plt.legend(['f-v'],loc='upper left'); plt.xlabel('X'); plt.ylabel('f-v'); plt.show()
