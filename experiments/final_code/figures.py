"""Rebuild vector illustrations and the comparison table for article.tex."""
import csv
from pathlib import Path
import numpy as np
import main as m
from main import plt

out = Path(__file__).resolve().parents[2]/'paper'/'figures'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'mathtext.fontset':'cm',
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.7,'pdf.fonttype':42,'axes.labelsize':10,
                     'legend.frameon':False,'lines.linewidth':1.45})


def read(name):
    with (m.OUT/name).open() as fp:
        return list(csv.DictReader(fp))


trials = read('trials.csv')
checks = read('stability.csv')
names = {'No filter':'Без фильтра','SG cubic':'SG $(31,3)$','SG stable':'SG $(31,15)$',
         'Weighted SG':'Взвешенный SG','Kalman':'Фильтр Калмана','Kalman RTS':'Калман с RTS',
         'Modified sinc':'Модифицированный sinc','Whittaker':'Метод Уиттекера',
         'Spline':'Кубический сплайн','DST cutoff':'Отсечка DST'}
series = ['No filter','SG cubic','DST cutoff']
styles = [('Без фильтра','#a14318','--','o'),('SG (31, 3)','#245796','-.','s'),
          ('Отсечка DST','#00826d','-','^')]


def comparison():
    lines = []
    for row in sorted(read('results.csv'),key=lambda r:float(r['mean_rel_initial'])):
        key = row['method']
        if key=='SG original':
            continue
        samples = [100*float(t['rel_initial']) for t in trials if t['method']==key]
        assert len(samples)==30
        np.testing.assert_allclose([np.mean(samples),np.std(samples,ddof=1)],
                                   [100*float(row[f'{s}_rel_initial']) for s in ['mean','std']])
        vals = [100*float(row['mean_rel_data']),np.mean(samples),np.std(samples,ddof=1),
                max(samples),float(row['mean_iterations'])]
        fields = [f'{v:.{p}f}'.replace('.',',') for v,p in zip(vals,[4,2,2,2,2])]
        lines.append(' & '.join([names[key],*fields])+r' \\')
    (out/'comparison.tex').write_text('\n'.join(lines)+'\n')


def panels():
    fig,axes = plt.subplots(1,2,figsize=(6.48,2.53))
    fig.subplots_adjust(left=.09,right=.98,bottom=.29,top=.82,wspace=.44)
    for ax,letter in zip(axes,['а','б']):
        ax.text(.5,-.39,letter,transform=ax.transAxes,ha='center',va='top',fontstyle='italic')
        ax.grid(axis='y',color='.88',lw=.55)
        ax.tick_params(length=3)
    return fig,axes


def finish(fig,ax,file):
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=4,columnspacing=1.6,
               handlelength=2.8,handletextpad=.55)
    fig.savefig(out/(file+'.pdf'),metadata={'CreationDate':None})
    plt.close(fig)


def profiles():
    fig,(a,b) = panels()
    a.plot(m.x,m.f,color='.12',lw=1.9,label='Эталон')
    b.axhline(0,color='.25',lw=.8)
    y = m.w+m.omega*np.random.default_rng(m.EXAMPLE_SEED).uniform(-.5,.5,m.n)
    y[[0,-1]]=m.w[[0,-1]]
    for key,(label,color,line,_) in zip(series,styles):
        z = m.methods[key][0](y)
        z[[0,-1]]=y[[0,-1]]
        v = m.recover(z)[0]
        for ax,val in [(a,v),(b,v-m.f)]:
            ax.plot(m.x,val,label=label,c=color,ls=line)
    for ax,title in [(a,r'$v(x)$'),(b,r'$v(x)-f_*(x)$')]:
        ax.set(xlim=(0,5),xlabel=r'$x$',ylabel=title,xticks=range(6))
    for ax in (a,b):
        ax.yaxis.set_major_formatter(lambda v,_: f'{v:.2f}'.replace('.',',').replace('-','−'))
    finish(fig,a,'profiles')


def stability():
    fig,axes = panels()
    for ax,case,title in zip(axes,['uniform','normal'],['Равномерный шум','Нормальный шум']):
        for i,(key,(label,color,line,marker)) in enumerate(zip(['raw','SG','DST'],styles)):
            groups = [[float(r['error_pct']) for r in checks if r['case']==case and
                       r['filter']==key and float(r['gamma'])==g] for g in [1e-4,1e-3,1e-2]]
            assert all(len(group)==30 for group in groups)
            ax.semilogx([1e-4,1e-3,1e-2],np.mean(groups,axis=1),color=color,ls=line,marker=marker,
                    label=label,ms=5,markerfacecolor='white' if i<2 else color)
        ax.set(xticks=[1e-4,1e-3,1e-2],xticklabels=[r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$'],
               xlabel=r'$\gamma$',ylim=(0,34),ylabel=r'$\delta_2$, %',yticks=[0,10,20,30])
        ax.text(.03,.93,title,va='top',transform=ax.transAxes)
    finish(fig,axes[0],'noise')


def convergence():
    from matplotlib.ticker import NullLocator
    fig,axes = panels()
    rows = read('orders.csv')
    for ax,field,xlabel,ylabel in zip(axes,['dx','dt'],['$N$','$J$'],['$d_x$','$d_t$']):
        for theta,label,col,marker,ls in [
            (1.,'Неявная схема Эйлера','#b04b16','o','--'),
            (.5,'Кранк–Николсон','#205a95','s','-')]:
            data = [r for r in rows if float(r['theta'])==theta]
            sizes = [int(r['size']) for r in data]
            diff = [float(r[field]) for r in data]
            ax.loglog(sizes,diff,marker=marker,ls=ls,c=col,label=label,
                      mfc='none' if theta==1 else col,ms=7 if theta==1 else 3.4)
        ax.set(xlabel=xlabel,ylabel=ylabel,xlim=(42,475))
        ax.set_xticks(sizes,labels=sizes)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
    axes[0].set(ylim=(1e-6,3e-4),yticks=[1e-6,1e-5,1e-4])
    axes[1].set(ylim=(8e-8,3e-3),yticks=[1e-7,1e-6,1e-5,1e-4,1e-3])
    finish(fig,axes[0],'convergence')


def regularity():
    from grid import quasi
    fig,(a,b) = panels()
    data = read('quasi.csv')
    y = m.w+m.omega*np.random.default_rng(m.EXAMPLE_SEED).uniform(-.5,.5,m.n)
    b.grid(axis='x',color='.88',lw=.55)
    b.grid(False,axis='y')
    a.axhline(0,c='.35',lw=.7)
    ticks = []
    for j,(radius,col,ls) in enumerate([(1.15,'#00826d','-'),(1.20,'#245796','--'),
                                         (1.30,'#a14318','-.')]):
        sub = {int(r['seed']):float(r['error_pct']) for r in data
               if int(r['N'])==int(r['J'])==m.N and float(r['R'])==radius}
        assert len(sub)==len(m.SEEDS)
        p,_,_ = quasi((y-m.base)[1:-1],m.h,m.rho,m.mu,radius)
        error = m.v0+p-m.f
        np.testing.assert_allclose(100*np.linalg.norm(error)/np.linalg.norm(m.f),
                                   sub[m.EXAMPLE_SEED])
        value = f'{radius:.2f}'.replace('.',',')
        a.plot(m.x,error,color=col,ls=ls,label='$R$ = '+value)
        vals = sorted(sub.values())
        lo,mid,hi = np.percentile(vals,[25,50,75])
        b.hlines(j,vals[0],vals[-1],lw=.95,color=col)
        b.plot([vals[0],vals[-1]],[j,j],'|',color=col,ms=6)
        b.hlines(j,lo,hi,lw=6,color=col)
        b.plot(mid,j,'o',mfc='white',mec='.12',ms=4)
        ticks.append(value)
    a.set(xlabel='$x$',ylabel=r'$v_R(x)-f_*(x)$',xlim=(0,5),xticks=range(6))
    b.set(xlabel=r'$\delta_2$, %',ylabel='$R$',xlim=(0,26),ylim=(2.55,-.55),
          xticks=range(0,26,5))
    b.set_yticks(range(3),labels=ticks)
    a.yaxis.set_major_formatter(lambda v,_: f'{v:.1f}'.replace('.',',').replace('-','−'))
    finish(fig,a,'regularity')


def gap():
    fig,axes = panels()
    for ax,case,title in zip(axes,['uniform','gap'],['Исходный профиль','Без второй моды']):
        for i,(key,(label,color,line,marker)) in enumerate(zip(['raw','SG','DST'],styles)):
            vals = sorted(float(r['error_pct']) for r in checks if r['case']==case and
                          r['filter']==key and float(r['gamma'])==.001)
            ax.plot(range(1,31),vals,label=label,c=color,ls=line,marker=marker,markevery=5,ms=3)
        ax.set(xlim=(1,30),xticks=[1,10,20,30],ylim=(0,44),yticks=[0,10,20,30,40],
               xlabel='Номер в упорядоченном ряду',ylabel=r'$\delta_2$, %')
        ax.text(.03,.96,title,va='top',transform=ax.transAxes)
    finish(fig,axes[0],'gap')


if __name__=='__main__':
    comparison()
    convergence()
    regularity()
    profiles()
    stability()
    gap()
