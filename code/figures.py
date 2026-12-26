"""Run with python3.13 figures.py. Each panel uses the same square torus convention."""
import os
from pathlib import Path
import tempfile, resource, sys, time
start=time.monotonic()
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
cache=tempfile.TemporaryDirectory(prefix="spin-mpl-")
os.environ.setdefault("MPLCONFIGDIR", cache.name)
os.environ.setdefault("XDG_CACHE_HOME",cache.name)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parents[1]
data, figs = base/"data", base/"figures"
for folder in data, figs:
    folder.mkdir(exist_ok=True)
blue, red, green = "#205588", "#B74B27", "#008176"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#778994", "axes.labelcolor":"#182E42",
                     "axes.grid":True,"grid.color":"#DFE6EA","grid.linewidth":.55,
                     "axes.axisbelow":True,"legend.frameon":False, "pdf.fonttype":42,
                     "lines.markersize":4,"lines.linewidth":1.6, "mathtext.fontset":"dejavusans"})
pi = np.pi
X = np.array([[0,1],[1,0]])
spin = np.diag([1,1,-1,-1])
flip = np.kron(X,np.eye(2))
def axes(n=1):
    return plt.subplots(1,n,figsize=(6.12,2.22),layout='constrained')[1]
def save(name, header, *cols):
    assert np.isfinite(np.column_stack(cols)).all()
    np.savetxt(data/(name+".csv"),np.column_stack(cols),delimiter=",",header=header,comments="")
    plt.savefig(figs/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    plt.close()
def grid(L):
    k = 2*pi*np.arange(L)/L
    return np.meshgrid(k,k,indexing="ij")
def bands(x,y,m=-1):
    a,b,c = np.sin(x), np.sin(y), m+np.cos(x)+np.cos(y)
    r = np.sqrt(a*a+b*b+c*c)
    h = np.stack((c,a-1j*b,a+1j*b,-c),axis=-1).reshape(x.shape+(2,2))
    return r,(np.eye(2)-h/r[...,None,None])/2
def frame(L):
    """Cell order is up 1, up 2, down 1, down 2. The columns are lower then upper."""
    _,p=bands(*grid(L))
    q=np.eye(2)-p
    W=np.concatenate((np.concatenate((p,q),-1),np.concatenate((X@q,-X@p),-1)),-2)
    assert np.max(abs(W.conj().swapaxes(-1,-2)@W-np.eye(4)))<2e-14
    return W
def coordinates(L):
    return np.indices((L,L)).reshape(2,-1).T
def fourier_matrix(symbol):
    """Construct the torus kernel from Fourier coefficients at x-y."""
    L=len(symbol)
    sites=coordinates(L)
    dx,dy=(sites[:,None]-sites).transpose(2,0,1)
    mat=np.fft.ifft2(symbol,axes=(0,1))[dx,dy]
    return mat.transpose(0,2,1,3).reshape(L*L*symbol.shape[2],-1)
def diag_levels(rng,L):
    return (rng.random((L*L,4))+[-2,-2,1,1]).ravel()
def curvature(L,m):
    x,y=grid(L)
    r,p=bands(x,y,m)
    density=(np.cos(x)+np.cos(y)+m*np.cos(x)*np.cos(y))/(4*pi*r**3)
    # Verify the sign independently with a periodic central difference.
    u,v=[(np.roll(p,-1,j)-np.roll(p,1,j))*L/(4*pi) for j in (0,1)]
    diff=(2j*pi*(p@(u@v-v@u)).trace(axis1=-2,axis2=-1).mean()).real
    return density.mean()*(2*pi)**2,diff
def clean():
    k=np.linspace(0,pi,81)
    x=np.r_[k,0*k[1:]+pi,pi-k[1:]]
    y=np.r_[0*k,k[1:],pi-k[1:]]
    r,p=bands(x,y)
    t=np.r_[0,np.cumsum(np.hypot(np.diff(x),np.diff(y)))/pi]
    ax=axes()
    ax.axhspan(-1,1,color="#EBF4F4")
    for s,c in [(1,red),(-1,blue)]:
        ax.plot(t,s*r,color=c)
    ax.set(xticks=t[::80],xticklabels=[r"$\Gamma$","X","M",r"$\Gamma$"],ylabel="Band energy",xlim=(0,t[-1]))
    save("bands","kx,ky,distance_pi,lower,upper",x,y,t,-r,r)
    sizes=np.arange(4,41,2)
    vals=np.array([(*curvature(L,-1),*curvature(L,-3)) for L in sizes])
    assert abs(vals[-1,0]-1)<1e-9 and abs(vals[-1,2])<1e-9 and abs(curvature(40,1)[0]+1)<1e-9
    a,b=axes(2)
    for ax,idx,ref in [(a,0,1),(b,2,0)]:
        ax.plot(sizes,vals[:,idx],"o-",color=blue,label="Curvature")
        ax.plot(sizes,vals[:,idx+1],"s-",color=red,label="Differences")
        ax.axhline(ref,color="0.3",lw=.8,ls="--")
        ax.set(xlabel="Grid side L",title="Mass "+("−1" if idx==0 else "−3"))
    a.set_ylabel("Chern estimate")
    b.legend(fontsize=8)
    save("chern","L,integral_m1,difference_m1,integral_m3,difference_m3",sizes,*vals.T)
    L=128
    coeff=np.fft.ifft2(frame(L),axes=(0,1))
    d=np.abs(np.fft.fftfreq(L)*L)
    shell=np.maximum.outer(d,d)
    radii=np.arange(1,37)
    ax=axes()
    lines=[]
    for sl,c,mark,name in [(slice(0,1),blue,'o','Orbital 1'),(slice(1,2),red,'s','Orbital 2')]:
        norm=np.linalg.norm(coeff[:,:,sl,0],axis=-1)
        lines.append([norm[shell==r].max() for r in radii])
        ax.semilogy(radii,lines[-1],mark+'-',color=c,label=name,ms=3)
    ax.set(xlabel="Square shell radius",ylabel="Maximum amplitude")
    ax.legend()
    save("wannier","radius,up_orbital1,up_orbital2",radii,*lines)
def spacing():
    rng=np.random.default_rng(45)
    L=32
    v=np.sort([diag_levels(rng,L).reshape(-1,4)[:,:2].ravel() for _ in range(32)])
    dif=np.diff(v,axis=1)
    r=np.minimum(dif[:,1:],dif[:,:-1])/np.maximum(dif[:,1:],dif[:,:-1])
    a,b=axes(2)
    cols=[]
    for ax,z,end,fun,title in [(a,dif*2*L**2,5,lambda u:np.exp(-u),"Scaled spacing"),
                                (b,r,1,lambda u:2/(1+u)**2,"Adjacent gap ratio")]:
        edges=np.linspace(0,end,41)
        mid=(edges[1:]+edges[:-1])/2
        density=np.histogram(z,edges)[0]/(z.size*np.diff(edges))
        ax.bar(mid,density,width=end/40,color=blue,alpha=.75)
        ax.plot(mid,fun(mid),color=red)
        ax.set(xlabel=title,xlim=(0,end))
        cols.extend([mid,density,fun(mid)])
    a.set_ylabel("Density")
    save("spacing","spacing,density_s,exp,ratio,density_r,ratio_reference",*cols)
def decay():
    rng=np.random.default_rng(76)
    L=12
    W=fourier_matrix(frame(L))
    T=W.conj().T.dot(np.kron(np.eye(L*L),flip)).dot(W)
    dist=np.minimum(coordinates(L),L-coordinates(L)).sum(1).repeat(4)
    radii=np.arange(L+1)
    out=[]
    for delta in [.025,.15]:
        samples=[]
        for _ in range(16):
            h=np.diag(diag_levels(rng,L))+delta*T
            e,u=np.linalg.eigh(h)
            assert np.min(np.diff(e))>1e-12
            g=abs(u.dot(u[0].conj()/(e+1.5-.02j)))**.5
            corr=abs(u).dot(abs(u[0]))
            assert abs(corr[0]-1)<1e-10 and corr.max()<=1+1e-10
            samples.append([[z[dist==r].mean() for r in radii] for z in (g,corr)])
        out.append(np.mean(samples,axis=0))
    for j,(name,ylabel) in enumerate([("resolvent",r"Mean $|G_{i0}|^{1/2}$"),("correlator","Mean correlator")]):
        ax=axes()
        for arr,d,c,sym in zip(out,[.025,.15],[blue,red],['o','s']):
            ax.semilogy(radii,arr[j],sym+'-',color=c,label=rf"$\delta={d}$")
        ax.set(xlabel="Periodic Manhattan distance",ylabel=ylabel)
        ax.legend()
        save(name,"distance,delta025,delta150",radii,out[0][j],out[1][j])
def diagnose(L,h):
    """Return the sine-difference trace and distances to zero for H and occupied spin."""
    e,v=np.linalg.eigh(h)
    v=v[:,e<0]
    s,u=np.linalg.eigh(v.conj().T.dot(np.tile([1,1,-1,-1],L*L)[:,None]*v))
    plus=v.dot(u[:,s>0])
    Q=plus.dot(plus.conj().T)
    xy=coordinates(L).repeat(4,axis=0)
    d1,d2=[1j*L/(2*pi)*np.sin(2*pi*(x[:,None]-x[None,:])/L)*Q for x in xy.T]
    val=-4*pi*np.sum((Q.dot(d1))*d2.T).imag/L**2
    return val,min(abs(e)),min(abs(s))
def response():
    rng=np.random.default_rng(98)
    sizes=np.arange(4,15,2)
    lines=[]
    for L in sizes:
        W=fourier_matrix(frame(L))
        H=(W*diag_levels(rng,L)).dot(W.conj().T)
        V=np.kron(np.eye(L*L),flip)
        lines.append([diagnose(L,H+d*V)[0] for d in [0,.4,.8]])
        assert abs(lines[-1][0]-curvature(L,-1)[1])<1e-10
    ax=axes()
    for line,c,d,m in zip(np.array(lines).T,[blue,green,red],[0,.4,.8],["o","s","^"]):
        ax.plot(sizes,line,m+"-",label=rf"$\delta={d}$",color=c)
    ax.axhline(1,color="0.4",ls="--",lw=.8)
    ax.set(xlabel="Torus side L",ylabel="Spin-Chern estimate",xticks=sizes)
    ax.legend(ncol=3,loc='lower right',fontsize=8)
    save("size","L,unperturbed,delta400,delta800",sizes,*np.array(lines).T)
    L=8
    W=fourier_matrix(frame(L))
    H=(W*diag_levels(rng,L)).dot(W.conj().T)
    V=np.kron(np.eye(L*L),flip)
    ds=np.arange(41)/20
    vals=np.array([diagnose(L,H+d*V) for d in ds])
    a,b=axes(2)
    a.plot(ds,vals[:,0],"o-",color=blue,ms=2.5)
    b.plot(ds,vals[:,1],color=green,label="Energy")
    b.plot(ds,vals[:,2],color=red,label="Spin")
    for ax in a,b:
        ax.set(xlabel=r"Spin mixing $\delta$",xlim=(0,2))
    a.set_ylabel("Spin-Chern estimate")
    b.set_ylabel("Distance to zero")
    b.legend(fontsize=8)
    save("mixing","delta,estimate,energy_gap,spin_gap",ds,*vals.T)
def masks():
    """Keep one sample throughout the scan, then select column one everywhere."""
    rng=np.random.default_rng(129)
    L=16
    r,p=bands(*grid(L))
    S=fourier_matrix(2*p-np.eye(2))
    levels=rng.uniform(-2,-1,2*L*L)
    ax=axes()
    Elist=[]; slist=[]
    for E in np.linspace(-1.975,-1,40):
        m=levels<=E
        s=np.linalg.eigvalsh(S[np.ix_(m,m)])
        ax.scatter(np.full(len(s),E),s,s=1.2,color=blue,alpha=.4,edgecolors="none",rasterized=True)
        Elist.extend([E]*len(s)); slist.extend(s)
    ax.axhline(0,color=red,lw=.8)
    ax.set(xlabel="Fermi energy",ylabel="Spin eigenvalue",xlim=(-2.01,-.98),ylim=(-1.09,1.09))
    save("masks","E,spin",Elist,slist)
    a,b=axes(2)
    sizes=[8,16,32,64,128]
    ls=[]; vs=[]; gaps=[]
    for L in sizes:
        r,p=bands(*grid(L))
        vals=np.sort((2*p[:,:,0,0].real-1).ravel())
        if L==16:
            assert np.max(abs(vals-np.linalg.eigvalsh(S[::2,::2])))<2e-12
        if L in [8,32]:
            a.plot(vals,np.arange(1,len(vals)+1)/len(vals),color=red if L==8 else blue,
                   label=f"L = {L}",drawstyle="steps-post")
        ls.extend([L]*len(vals)); vs.extend(vals)
        gaps.append(np.diff(vals).max())
    b.loglog(sizes,gaps,"o-",color=green)
    b.set_xticks(sizes,labels=sizes)
    a.set(xlabel="Spin eigenvalue",ylabel="Cumulative fraction")
    a.legend(fontsize=8)
    b.set(xlabel="Torus side L",ylabel="Largest spacing")
    save("pattern","L,spin",ls,vs)
def pairs_test():
    L=4
    W=fourier_matrix(frame(L))
    J=np.kron(np.eye(L*L),np.kron([[0,1],[-1,0]],np.eye(2)))
    Z=np.zeros_like(J)
    J2=np.block([[J,Z],[Z,J]])
    U=np.vstack((W,1j*W))/np.sqrt(2)
    B=np.hstack((U,J2.dot(U.conj())))
    assert np.allclose(B.conj().T.dot(B),np.eye(len(B)))
    D=diag_levels(np.random.default_rng(71),L)
    h=(B*np.tile(D,2)).dot(B.conj().T)
    assert np.allclose(J2.dot(h.conj()),h.dot(J2))
    assert np.allclose(np.linalg.eigvalsh(h),np.repeat(np.sort(D),2))
if __name__=="__main__":
    for run in (pairs_test,clean,spacing,decay,response,masks):
        run()
        print(run.__name__,"OK",flush=True)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("Peak RSS (MiB):",rss/(2**20 if sys.platform=="darwin" else 1024))
    print("Seconds:",time.monotonic()-start)
