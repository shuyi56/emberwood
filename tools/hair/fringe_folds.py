import sys, numpy as np
"""Folds: the turn over each 3 mm of hair (chords), past the root's first 8 mm; a hair folds where it turns over 45
degrees in 3 mm (a radius under 4 mm)."""
for nm in sys.argv[1:]:
    P=[np.asarray(p,float) for p in np.load(nm+'-raw.npy',allow_pickle=True)]
    mx=[]; where=[]
    for p in P:
        q=p[8::3]
        if len(q)<4: mx.append(0); continue
        e=np.diff(q,axis=0); l=np.linalg.norm(e,axis=1)
        t=np.degrees(np.arccos(np.clip((e[1:]*e[:-1]).sum(1)/np.maximum(l[1:]*l[:-1],1e-18),-1,1)))
        mx.append(t.max()); where.append((np.argmax(t)*3+11)/len(p))
    mx=np.array(mx); print(nm,'turn per 3 mm, worst per hair p50/p90/max %.0f/%.0f/%.0f; hairs folding (over 45) %d of %d'%(*np.percentile(mx,[50,90]),mx.max(),(mx>45).sum(),len(P)), ' worst at share of length p50 %.2f'%np.median(where))
