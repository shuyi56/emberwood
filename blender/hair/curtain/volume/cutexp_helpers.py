"""Coronal-cut envelope and crest (dip at the part, highs either side) for guide sets."""
import numpy as np, sys, json
def envelope(G, keep, y, xb):
    pts=np.concatenate([g[~np.isnan(g[:,0])] for g,k in zip(G,keep) if k])
    sl=pts[np.abs(pts[:,1]-y)<2.5]
    return np.array([sl[np.abs(sl[:,0]-x)<1.5,2].max() if (np.abs(sl[:,0]-x)<1.5).any() else np.nan for x in xb])
def crest(env,xb):
    k0=np.argmin(np.abs(xb)); L=env[:k0]; R=env[k0+1:]
    if np.isnan(L).all() or np.isnan(R).all() or np.isnan(env[k0]): return None
    pl=np.nanmax(L); pr=np.nanmax(R)
    # crest = peak height over the envelope 20 mm further out (a dome falls away smoothly; a crest stands above it)
    il=np.nanargmax(L); ir=np.nanargmax(R)+k0+1
    return dict(dip=round(float(min(pl,pr)-env[k0]),1), peak_x=[int(xb[il]),int(xb[ir])])
