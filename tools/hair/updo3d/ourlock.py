import numpy as np,sys
d=np.load(sys.argv[1]); L=d['locks']*1000
rows=[]
for p in L:
    p=p[np.isfinite(p).all(1)&(np.abs(p).sum(1)>0)]
    q=p[p[:,2]<150]
    if len(q)<8: continue
    ch=q[-1]-q[0]; cn=np.linalg.norm(ch)
    if cn<20: continue
    dev=np.max(np.linalg.norm(np.cross(q-q[0],ch/cn),axis=1))
    rows.append((np.sign(q[-1,0]),dev/cn,np.degrees(np.arctan2(ch[0],-ch[2])),cn,q[-1,0],q[-1,2],q[-1,1]))
r=np.array(rows)
for sd in (-1,1):
    a=r[r[:,0]==sd]
    print('side %+d hairs %d  bow/len med %.3f  chord angle sd %.1f deg  length med %.0f mm  tip spread x %.1f z %.1f y %.1f mm'%(sd,len(a),np.median(a[:,1]),a[:,2].std(),np.median(a[:,3]),a[:,4].std(),a[:,5].std(),a[:,6].std()))
# section at z 120: cluster count
for z in (160,140,120,100):
  for sd in (-1,1):
    pts=[]
    for p in L:
        p=p[np.isfinite(p).all(1)&(np.abs(p).sum(1)>0)]
        if len(p)<2 or np.sign(p[-1,0])!=sd: continue
        k=np.where(np.diff(np.sign(p[:,2]-z)))[0]
        if len(k): pts.append(p[k[0],[0,1]])
    pts=np.array(pts)
    if len(pts)<5: print(z,sd,'n',len(pts)); continue
    c=pts.mean(0); u=pts-c; w,V=np.linalg.eigh(np.cov(u.T)); a=u@V[:,1]
    h,_=np.histogram(a,bins=np.arange(a.min(),a.max()+0.5,0.5)); 
    gaps=(h==0).sum()
    print('z%d side%+d n %d  width %.1f mm thick %.1f mm  empty 0.5mm bins across %d'%(z,sd,len(pts),np.ptp(a),2*np.sqrt(w[0])*2,gaps))
