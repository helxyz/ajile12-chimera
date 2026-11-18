"""Figure: one window per simulated case -> true coherence map vs pipeline estimate (no CAR) vs with CAR."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulate import grid_xyz, simulate_phases, simulate_ecog
from pipeline import grid_neighbors, common_average, band_phase, local_plv, chimera_window, classify
fs=500; xyz=grid_xyz(); nb=grid_neighbors(xyz,1.2)
rng=np.random.default_rng(1); th0=rng.uniform(0,2*np.pi,64); th0[xyz[:,0]<4]=0
cases={"Chimera":dict(lam=3.0,K=4.0,alpha=1.45,noise=0.2,theta0=th0),
       "Synchrony":dict(lam=3.0,K=4.0,alpha=1.30,noise=0.2,theta0=th0),
       "Incoherent":dict(lam=3.0,K=0.3,alpha=1.45,noise=0.2,freq_sd=0.4)}
W=5  # which 4-s window to show
fig,axes=plt.subplots(3,3,figsize=(9,9),constrained_layout=True)
for r,(name,kw) in enumerate(cases.items()):
    ph_true=simulate_phases(xyz,duration_s=80,seed=0,**kw)[20*fs:]
    x=simulate_ecog(ph_true,snr=2.0)
    variants=[("True phases",ph_true),
              ("Pipeline, no CAR",band_phase(x,fs,(1,4))[0]),
              ("Pipeline, with CAR",band_phase(common_average(x),fs,(1,4))[0])]
    for col,(title,ph) in enumerate(variants):
        c,_=local_plv(ph,nb,fs,4.0); cm=c[W]
        lab=classify(chimera_window(cm,nb,n_perm=200))
        ax=axes[r,col]
        im=ax.imshow(cm.reshape(8,8),vmin=0,vmax=1,cmap="viridis")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{title}\n→ {lab}",fontsize=10)
        if col==0: ax.set_ylabel(name,fontsize=12)
fig.colorbar(im,ax=axes,shrink=0.6,label="Local phase-locking value")
fig.suptitle("Positive control: simulated Sakaguchi–Kuramoto grid (8×8), one 4-s window",fontsize=12)
plt.savefig("positive_control.png",dpi=150)
