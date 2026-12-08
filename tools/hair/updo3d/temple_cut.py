import numpy as np, sys
def pts(d):
    out=[]
    for k in ('cap','capfront','locks','free','under'):
        A=d[k]; A=A.reshape(-1,3); A=A[np.isfinite(A).all(1)&(np.abs(A).sum(1)>0)]; out.append(A)
    return np.concatenate(out)*1000
for b in sys.argv[1:]:
    d=np.load(b,allow_pickle=True); H=pts(d); S=d['head_v']*1000
    print(b)
    for z in (165,145,125):
        row=[]
        for side in (-1,1):
            cov=0; gaps=[]
            for x in np.arange(45,66,4):
                xs=side*x
                hs=S[(abs(S[:,2]-z)<2)&(abs(S[:,0]-xs)<2)]
                hh=H[(abs(H[:,2]-z)<2)&(abs(H[:,0]-xs)<2)]
                if len(hs)==0: continue
                sy=hs[:,1].min()
                hy=hh[:,1].min() if len(hh) else np.inf
                gaps.append(sy-hy)  # >0 means hair in front of skin
            g=np.array(gaps); row.append('side%+d covered %d/%d  min %.1f med %.1f'%(side,(g>0.5).sum(),len(g),g.min(),np.median(g)))
        print(' z%d  '%z+' | '.join(row))
