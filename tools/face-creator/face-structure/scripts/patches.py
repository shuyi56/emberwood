# Stage 5 of the retopology: the nose and the eyes, where the sculpt's surface curls under itself (the nose's underside and
# wings, the lid margins into the openings), cut from the sculpt's own surface and joined to the head grid at a ring of its points.
# A grid moved along fixed directions cannot follow an undercut (measured: 2 to 5 mm steps between neighbours 1 mm apart).
#   patches(S, n, FS) -> cells (masked grid cells), points (sculpt mm), tris (>=0 patch point, <0 grid point -1-k)
import numpy as np
from scipy.ndimage import binary_fill_holes
from matplotlib.path import Path
def regions(S,n):
    x,z,y=S[...,0],S[...,1],S[...,2]; ax=np.abs(x); fr=n[...,2]>0.15
    nose=(z>-7)&(z<22)&(ax<np.interp(z,[-7,-2,6,14,22],[17,21,21,15,10]))&fr
    # (EYE_AXES "up,down": the eye piece's semi-axes above and below its centre, mm; default 10, 10. CANTHUS=2 with the lids
    # modelled sets 16, 13 so that the piece holds the upper lid to the crease and fold, and the lower lid to the cheek)
    import os
    bu,bd=[float(v) for v in os.environ.get('EYE_AXES','10,10').split(',')]; bz=np.where(z>46.5,bu,bd)
    eyes=[(((s*x-30.5)/18.5)**2+((z-46.5)/bz)**2<1)&fr&(s*x>0) for s in (1,-1)]
    # (EYE_CORNER "x,z,r": the eye pieces grown by a disc round the inner corner, so that the corner's hollow up to the nose's
    # wall is cut from the sculpt too; the piece ended 1.3 mm from the corner on the nose side. retopo.py sets it with CANTHUS=2)
    import os
    if os.environ.get('EYE_CORNER'):
        cx_,cz_,cr_=[float(v) for v in os.environ['EYE_CORNER'].split(',')]; eyes=[e|(((s*x-cx_)**2+(z-cz_)**2<cr_*cr_)&fr&(s*x>0)) for s,e in zip((1,-1),eyes)]
    return [('nose',nose)]+[('eye%+d'%s,e) for s,e in zip((1,-1),eyes)]
def cellmask(vm):
    c=vm[:-1]&vm[1:]; c=c&np.roll(c,-1,1)      # a cell whose four corners are in
    return binary_fill_holes(c)
def border(c,NS):
    """the masked cells' outline as one ordered loop of grid point indices (cells (j,i): corners j*NS+i ...)"""
    nxt={}
    J,I=np.where(c)
    for j,i in zip(J,I):
        i1=(i+1)%NS; a,b,cc,d=j*NS+i,j*NS+i1,(j+1)*NS+i1,(j+1)*NS+i
        if j==0 or not c[j-1,i]: nxt[a]=b
        if not c[j,i1]: nxt[b]=cc
        if j==c.shape[0]-1 or not c[j+1,i]: nxt[cc]=d
        if not c[j,(i-1)%NS]: nxt[d]=a
    loops=[]; seen=set()
    for s0 in list(nxt):
        if s0 in seen: continue
        L=[s0]; seen.add(s0); k=nxt[s0]
        while k!=s0 and k not in seen: L.append(k); seen.add(k); k=nxt.get(k,s0)
        loops.append(L)
    return max(loops,key=len)
def zipper(A,B,PA,PB):
    """triangles joining two closed loops (lists of ids with positions PA, PB), both running the same way round"""
    j0=int(np.argmin(np.linalg.norm(PB-PA[0],axis=1))); B=B[j0:]+B[:j0]; PB=np.roll(PB,-j0,0)
    na,nb=len(A),len(B); i=j=0; T=[]
    while i<na or j<nb:
        a0,a1=A[i%na],A[(i+1)%na]; b0,b1=B[j%nb],B[(j+1)%nb]
        if j>=nb or (i<na and np.linalg.norm(PA[(i+1)%na]-PB[j%nb])<np.linalg.norm(PB[(j+1)%nb]-PA[i%na])): T.append((a0,a1,b0)); i+=1
        else: T.append((a0,b1,b0)); j+=1
    return T
def boundary_loops(F):
    from collections import defaultdict
    cnt=defaultdict(int); nxt={}
    for f in F:
        for a,b in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])): cnt[(min(a,b),max(a,b))]+=1; nxt[a]=nxt.get(a,[])+[b]
    E=[(a,b) for f in F for a,b in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])) if cnt[(min(a,b),max(a,b))]==1]
    nx={a:b for a,b in E}; loops=[]; seen=set()
    for s0 in nx:
        if s0 in seen: continue
        L=[s0]; seen.add(s0); k=nx[s0]
        while k!=s0 and k in nx and k not in seen: L.append(k); seen.add(k); k=nx[k]
        loops.append(L)
    return loops
def build(S,n,V,F,grad,inset=0.45):
    ZS=set(); NR,NS,_=S.shape; flat=S.reshape(-1,3); cells=np.zeros((NR-1,NS),bool); P_all=[]; T_all=[]; info={}; CL=np.zeros((NR-1,NS),np.uint8); TL=[]; PIDS={'nose':1,'eye+1':2,'eye-1':3}
    C=V[F].mean(1)
    # the grid's own winding, against outward (grad): its triangles are (j,i),(j,i+1),(j+1,i)
    a,b,c=flat[100*NS+NS//2],flat[100*NS+NS//2+1],flat[101*NS+NS//2]; sg=np.sign(np.dot(np.cross(b-a,c-a),grad(((a+b+c)/3)[None])[0]))
    from scipy.spatial import cKDTree
    for name,vm in regions(S,n):
        cm=cellmask(vm); cm&=~cells
        L=border(cm,NS); PB=flat[L]
        poly=Path(PB[:,[0,1]])
        ins=poly.contains_points(C[:,[0,1]])
        # (the front-view outline folds over itself at the alar crease once the cheek stands forward, and the even-odd test
        # then punched 65 holes in the nose piece: a face also counts as in when its nearest grid point is a corner of a masked cell)
        pm=np.zeros((NR,NS),bool); pm[:-1]|=cm; pm[1:]|=cm; pm|=np.roll(pm,1,1)&np.roll(pm,-1,1)
        gi=np.zeros(NR*NS,bool); gi[np.where(pm.ravel())[0]]=True; ins|=gi[cKDTree(flat).query(C)[1]]

        # inset: faces within inset mm (front view) of the border are left out, for the zipper
        from scipy.spatial import cKDTree
        dB=cKDTree(np.vstack([np.linspace(PB[k],PB[(k+1)%len(PB)],8) for k in range(len(PB))])).query(C)[0]      # (in 3D: measured in the front view, the gap ran 2 to 3 mm wide down the nose's steep sides and the join creased)
        sel=ins&(dB>inset)&(C[:,2]>-60)
        Fi=F[sel]
        # the piece joined to the surface next to the border (not the mouth's sealed hollow or any inside wall)
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
        u,inv=np.unique(Fi,return_inverse=True); inv=inv.reshape(-1,3)
        A=coo_matrix((np.ones(len(Fi)*3),(inv[:,[0,1,2]].ravel(),inv[:,[1,2,0]].ravel())),shape=(len(u),len(u)))
        nc,lab=connected_components(A,directed=False)
        near=cKDTree(V[u]).query(PB)[1]; keep=np.bincount(lab[near]).argmax()
        Fi=Fi[lab[inv[:,0]]==keep]
        # the outer edge of the piece, and any inner one (capped)
        # bow-tie points on the cut's edge (two edge runs through one point, where the inset line pinches at the alar crease once the
        # cheek stands forward) broke the edge into 66 pieces: the zipper took one and the rest were fanned shut. Faces touching
        # such a point are dropped until the edge is one clean loop.
        for _ in range(20):
            from collections import Counter
            ec=Counter((min(a,b),max(a,b)) for f in Fi for a,b in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])))
            bo=Counter(a for f in Fi for a,b in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])) if ec[(min(a,b),max(a,b))]==1)
            bad=np.array([k for k,c in bo.items() if c>1])
            if not len(bad): break
            Fi=Fi[~np.isin(Fi,bad).any(1)]
            u,inv=np.unique(Fi,return_inverse=True); inv=inv.reshape(-1,3)
            A=coo_matrix((np.ones(len(Fi)*3),(inv[:,[0,1,2]].ravel(),inv[:,[1,2,0]].ravel())),shape=(len(u),len(u)))
            nc,lab=connected_components(A,directed=False); near=cKDTree(V[u]).query(PB)[1]; Fi=Fi[lab[inv[:,0]]==np.bincount(lab[near]).argmax()]
        loops=boundary_loops(Fi.tolist()); loops.sort(key=len,reverse=True); outer=loops[0]
        u=np.unique(Fi); remap={int(k):q+len(P_all) for q,k in enumerate(u)}; P_all.extend(V[u].tolist())
        T=[[remap[int(k)] for k in f] for f in Fi]
        # the zipper: both loops the same way round in the front view
        def ccw(Q): return np.sum(Q[:,0]*np.roll(Q[:,1],-1)-np.roll(Q[:,0],-1)*Q[:,1])>0
        Lo=[remap[int(k)] for k in outer]; PO=np.array([P_all[k] for k in Lo])
        if ccw(PO[:,[0,1]])!=ccw(PB[:,[0,1]]): Lo=Lo[::-1]; PO=PO[::-1]
        Z=zipper([-1-k for k in L],Lo,PB,PO); ZS.update(range(len(T_all)+len(T),len(T_all)+len(T)+len(Z))); T+= [list(t) for t in Z]
        for hole in loops[1:]:      # an inner cut: closed with a fan
            hl=[remap[int(k)] for k in hole]; cp=np.mean([P_all[k] for k in hl],0); P_all.append(cp.tolist()); ci=len(P_all)-1
            T+=[[hl[q],hl[(q+1)%len(hl)],ci] for q in range(len(hl))]
        TL.extend([PIDS.get(name,4)]*len(T)); CL[cm]=PIDS.get(name,4)
        T_all.extend(T); cells|=cm; info[name]=dict(cells=int(cm.sum()),border=len(L),faces=len(Fi),inner_holes=len(loops)-1)
    P_all=np.array(P_all); T=np.array(T_all,int)
    # winding: the sculpt's faces (consistent among themselves) all flipped or none, by the majority against outward; then every
    # joining triangle takes the direction of the edges it shares: opposite to the sculpt face's, or to the grid triangle's
    def pos(k): return np.where((k<0)[...,None],flat[np.maximum(-1-k,0)],P_all[np.maximum(k,0)])
    isz=np.array([t in ZS for t in range(len(T))])
    A_,B_,C_=pos(T[:,0]),pos(T[:,1]),pos(T[:,2]); nn=np.cross(B_-A_,C_-A_); g=grad((A_+B_+C_)/3)
    agree=np.einsum('ij,ij->i',nn,g)>0; sgn_ok=(agree==(sg>0))
    if sgn_ok[~isz].mean()<0.5: T[~isz]=T[~isz][:,[0,2,1]]
    de=set()
    for f in T[~isz]: de.update(((f[0],f[1]),(f[1],f[2]),(f[2],f[0])))
    for j in range(NR-1):
        for i in range(NS):
            if cells[j,i]: continue
            a_,b_,c_,d_=j*NS+i,j*NS+(i+1)%NS,(j+1)*NS+i,(j+1)*NS+(i+1)%NS
            gt=[(a_,b_,c_),(b_,d_,c_)] if sg>0 else [(a_,c_,b_),(b_,c_,d_)]
            for f in gt: de.update(((-1-f[0],-1-f[1]),(-1-f[1],-1-f[2]),(-1-f[2],-1-f[0])))
    nfix=0
    for t in np.where(isz)[0]:
        f=T[t]; e=((f[0],f[1]),(f[1],f[2]),(f[2],f[0]))
        if any(x in de for x in e): T[t]=f[[0,2,1]]; nfix+=1      # an edge running the same way as its neighbour's: turned round
    info['joins_turned']=nfix
    build.labels=(CL,np.array(TL,np.uint8))      # (the piece of each replaced cell and each triangle: 1 nose, 2 and 3 the eyes)
    return cells,P_all,T,info
