# Catmull-Clark subdivision with creases (DeRose, Kass and Truong 1998 sharp rules): crease edges and corner vertices.
import numpy as np
def subdivide(V, Q, sharp_edges, corners):
    """V (n,3); Q (m,4) quads; sharp_edges set of (a,b) a<b; corners set of vertex ids. Returns V2, Q2, sharp2, corners2."""
    n=len(V); m=len(Q)
    FP=V[Q].mean(1)
    E={}; EF={}
    for f,q in enumerate(Q):
        for k in range(4):
            a,b=int(q[k]),int(q[(k+1)%4]); e=(min(a,b),max(a,b))
            if e not in E: E[e]=len(E); EF[e]=[]
            EF[e].append(f)
    el=list(E.keys()); ne=len(el)
    EP=np.zeros((ne,3))
    for e,i in E.items():
        a,b=e; fs=EF[e]
        if e in sharp_edges or len(fs)<2: EP[i]=(V[a]+V[b])/2
        else: EP[i]=(V[a]+V[b]+FP[fs[0]]+FP[fs[1]])/4
    # vertex rules
    vf=[[] for _ in range(n)]; ve=[[] for _ in range(n)]
    for f,q in enumerate(Q):
        for v in q: vf[int(v)].append(f)
    for e in el: ve[e[0]].append(e); ve[e[1]].append(e)
    VP=V.copy()
    for v in range(n):
        if not ve[v]: continue
        sh=[e for e in ve[v] if e in sharp_edges or len(EF[e])<2]
        if v in corners or len(sh)>2: VP[v]=V[v]; continue
        if len(sh)==2:
            o=[e[0] if e[1]==v else e[1] for e in sh]; VP[v]=(V[o[0]]+6*V[v]+V[o[1]])/8; continue
        k=len(ve[v]); Fv=FP[vf[v]].mean(0); Rv=np.mean([(V[e[0]]+V[e[1]])/2 for e in ve[v]],0)
        VP[v]=(Fv+2*Rv+(k-3)*V[v])/k
    V2=np.r_[VP,EP,FP]; eo=n; fo=n+ne
    Q2=[]; S2=set(); 
    for f,q in enumerate(Q):
        for k in range(4):
            a=int(q[k]); b=int(q[(k+1)%4]); c=int(q[(k+3)%4])
            e1=eo+E[(min(a,b),max(a,b))]; e0=eo+E[(min(a,c),max(a,c))]
            Q2.append([a,e1,fo+f,e0])
    for e in sharp_edges:
        if e in E: i=eo+E[e]; S2.add((min(e[0],i),max(e[0],i))); S2.add((min(e[1],i),max(e[1],i)))
    return V2, np.array(Q2), S2, set(corners)
