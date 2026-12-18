"""Compare constrained and discrepancy reconstructions on identical observations."""
import csv
import numpy as np
from numpy.linalg import norm
from grid import SIZES, FIG, forward, quasi, sine, m
from figures import panels, finish, read


def plot(x, f, vr, vk):
    fig,(a,b) = panels()
    a.plot(x,f,color='.12',lw=1.8,label='Эталон')
    b.axhline(0,color='.25',lw=.8)
    for v,label,color,ls in [(vr,'Квазирешение','#245796','-.'),
                              (vk,'Остановка по невязке','#a14318','--')]:
        a.plot(x,v,label=label,c=color,ls=ls)
        b.plot(x,v-f,c=color,ls=ls)
    for ax,title in [(a,r'$v(x)$'),(b,r'$v(x)-f_*(x)$')]:
        ax.set(xlim=(0,5),xlabel=r'$x$',ylabel=title,xticks=range(6))
        ax.yaxis.set_major_formatter(lambda v,_: f'{v:.2f}'.replace('.',',').replace('-','−'))
    finish(fig,a,'paired')


def compare():
    saved = {(int(r['N']),int(r['J']),int(r['seed'])):float(r['error_pct'])
             for r in read('quasi.csv') if float(r['R'])==1.2}
    raw = {int(r['seed']):100*float(r['rel_initial']) for r in read('trials.csv')
           if r['method']=='No filter'}
    rows, lines = [], []
    for n in SIZES:
        x = np.linspace(0,m.L,n+1)
        f = m.u(x,0)
        v0 = np.linspace(f[0],f[-1],n+1)
        h = m.L/n
        mu = 4*np.sin(np.pi*np.arange(1,n)/(2*n))**2/h**2
        cells = [str(n)]
        for j in SIZES:
            w,base = (m.w,m.base) if n==j==m.N else (forward(f,j,.5),forward(v0,j,.5))
            d = m.T*mu/(2*j)
            rho = ((1-d)/(1+d))**j
            def op(p):
                return sine(rho*sine(p))
            runs = []
            for seed in m.SEEDS:
                y = w+m.omega*np.random.default_rng(seed).uniform(-.5,.5,n+1)
                y[[0,-1]] = w[[0,-1]]
                vr = v0+quasi((y-base)[1:-1],h,rho,mu,1.2)[0]
                vk,hist,eps,_,status = m.recover(y,operator=op,baseline=base,reference=w,
                                                 truth=f,initial=v0)
                residual = norm((y-base)[1:-1]-op((vk-v0)[1:-1]))
                if status=='discrepancy' and residual>eps+1e-12:
                    raise ArithmeticError('Residual mismatch')
                vals = [100*norm(z)/norm(f) for z in (vr-f,vk-f,vr-vk)]
                np.testing.assert_allclose(vals[0],saved[n,j,seed])
                if n==j==m.N:
                    np.testing.assert_allclose(vals[1],raw[seed])
                    if seed==m.EXAMPLE_SEED:
                        plot(x,f,vr,vk)
                        print('example',vals,vr[80],vk[80])
                runs.append(vals)
                rows.append([n,j,seed,*vals,len(hist),status])
            a = np.array(runs)
            print(n,j,a.mean(0).round(3),sum(a[:,0]<a[:,1]),sum(r[-1]!='discrepancy' for r in rows[-len(runs):]))
            cells.append(' / '.join(f'{v:.2f}'.replace('.',',') for v in a.mean(0)[:2]))
        lines.append(' & '.join(cells)+r' \\')
    (FIG/'paired.tex').write_text('\n'.join(lines)+'\n')
    with (m.OUT/'paired.csv').open('w',newline='') as fp:
        wr = csv.writer(fp)
        wr.writerow('N J seed quasi_pct discrepancy_pct distance_pct steps status'.split())
        wr.writerows(rows)


if __name__=='__main__':
    compare()
