"""Fit render.COLOUR_SHADOW_K (the share of a shadow's darkening tinted by the hair) to the Cycles bake of a fibre mat.

    python3 tools/hair/thick_waves/fit_tint.py COLOUR.npz OUT.json [SWATCH_TABLE.npz]

COLOUR.npz is thick_waves/blonde.py's (per lock node: fill and sigma_a). The bake (curly-roots/blonde/swatch/swatch_table.npz)
is the response of an 8-layer mat of 2000 Chiang 2016 fibres traced in Cycles, per channel absorption, light and view
angles. For four zones (shadow root, melt, mid-length, ends) the mat's responses below its lit level give the colour of the
hair as it darkens; render.py's tinted shadow, fill * s ** (1 + k (gamma - 1)), is matched to them in chroma and hue at the
same L*, for k from 0 (grey shadow) to 1 (all of it tinted).
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, hair_blonde as HB, render as RD
d=np.load(sys.argv[3] if len(sys.argv) > 3 else '/mnt/project-files/hair-rebuild/curly-roots/blonde/swatch/swatch_table.npz'); T=d['T']; sg=d['sigma']
Yv=np.array([.2126,.7152,.0722])
def bake(s):
    out=np.empty((3,)+T.shape[1:])
    for c in range(3):
        i=int(np.clip(np.searchsorted(sg,s[c])-1,0,len(sg)-2)); f=(s[c]-sg[i])/(sg[i+1]-sg[i]); out[c]=T[i]*(1-f)+T[i+1]*f
    return out.reshape(3,-1).T
def lch(c): L=HB.lab(c); return np.stack([L[...,0],np.hypot(L[...,1],L[...,2]),np.degrees(np.arctan2(L[...,2],L[...,1]))],-1)
C=np.load(sys.argv[1])
rows=[]; res={}
for node,name in [(5,'shadow root (17 mm)'),(15,'melt (51 mm)'),(100,'mid-length'),(160,'ends')]:
    S=C['sigma'][:,node].mean(0).astype(float); Fl=C['fill'][:,node].mean(0).astype(float)
    R=bake(S); R=R[R@Yv>1e-6]
    # the mat's darkening from its median (diffuse-dominated) response down: relative to its own brightest-diffuse
    ref=np.median(R,0); Ld=lch(R/(ref@Yv)*(Fl@Yv)); m=(Ld[:,0]>8)&(Ld[:,0]<lch(Fl)[0]-3)
    F0=RD.F0; alb=np.clip(F0/2+(1-F0)**2*np.exp(-2*S),1e-4,.999); gam=np.log(alb)/np.log(alb@Yv)
    def model(k, Ls):
        out=[]
        for Lt in Ls:
            lo,hi=1e-4,1.0
            for _ in range(40):
                s=(lo*hi)**.5; e=1+k*(gam-1); c=lch(Fl*s**e)
                lo,hi=(s,hi) if c[0]<Lt else (lo,s)
            out.append(c)
        return np.array(out)
    best=None
    for k in np.linspace(0,1,21):
        M=model(k,Ld[m,0]); err=np.mean((M[:,1]-Ld[m,1])**2)+np.mean((((M[:,2]-Ld[m,2])+180)%360-180)**2)*0.1
        res.setdefault(name,{})['%.2f'%k]=round(float(err),2)
        if best is None or err<best[1]: best=(k,err)
    M1=model(1.0,Ld[m,0]); Mb=model(best[0],Ld[m,0])
    rows.append(dict(zone=name,sigma=S.round(3).tolist(),best_k=round(best[0],2),
        cycles_C_hue=[round(float(np.median(Ld[m,1])),1),round(float(np.median(Ld[m,2])),0)],
        full_tint_C_hue=[round(float(np.median(M1[:,1])),1),round(float(np.median(M1[:,2])),0)],
        fit_C_hue=[round(float(np.median(Mb[:,1])),1),round(float(np.median(Mb[:,2])),0)], n=int(m.sum())))
print(json.dumps(rows,indent=1)); json.dump(dict(rows=rows,err_by_k=res),open(sys.argv[2],'w'),indent=1)
