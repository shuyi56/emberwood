import json, numpy as np, math
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=json.load(open('d.json')); MM=0.0392694
V=np.array(D['V']); P=V[:,:3]/MM; N=V[:,3:]
e=np.array([c for c in D['e'] if c[0]<0][0])/MM
S=[np.array(s)/MM for s in D['S']]
roots=np.array([s[0] for s in S]); tips=np.array([s[-1] for s in S])
# eye width from the lid's wet line (the eye at x<0)
L=[l for l in D['L'] if l[0][2][0]<0][-1]; W=np.array([r[2] for r in L])/MM
EW=W[:,0].max()-W[:,0].min(); med=W[np.argmax(W[:,0])]; lat=W[np.argmin(W[:,0])]
print('eye width mm %.1f'%EW)
def polar(Q):
    d=Q-e; return np.degrees(np.arctan2(d[:,1],-d[:,0])), np.hypot(d[:,0],d[:,1])   # ph: 0 lateral, 90 up, 180 medial
ph,rho=polar(P); rph,rrho=polar(roots)
rhat=lambda a: np.array([-math.cos(math.radians(a)),math.sin(math.radians(a)),0])
rows=[]; crest=[]
for a in range(20,171,10):
    m=(np.abs(ph-a)<2.5)&(rho>6)&(rho<40)&(P[:,2]>e[2]-12)
    r=rho[m]; z=P[m,2]; n=N[m]; rh=rhat(a)
    ang=np.degrees(np.arctan2(n@rh, n[:,2]))          # the surface's tilt in this section: <0 faces in toward the eye, >0 faces out
    bins=np.arange(6,40,1.0); med_a=np.array([np.median(ang[(r>=b-1)&(r<b+2)]) if ((r>=b-1)&(r<b+2)).sum()>1 else np.nan for b in bins])
    zc=np.array([np.median(z[(r>=b-1)&(r<b+2)]) if ((r>=b-1)&(r<b+2)).sum()>1 else np.nan for b in bins])
    # the rim's crest: where the surface turns fastest from facing in (orbit) to facing out (forehead / temple)
    sm_a=med_a; rc=np.nan
    for i in range(len(bins)-1):      # the last place, going out, where the skin stops facing in toward the eye
        if 8<=bins[i]<=34 and sm_a[i]<0<=sm_a[i+1]: rc=bins[i]+0.5+sm_a[i]/(sm_a[i]-sm_a[i+1])
    mb=np.abs(rph-a)<5
    if mb.sum()<5: rows.append((a,rc,None)); crest.append((a,rc)); continue
    lo,c,hi=np.percentile(rrho[mb],[10,50,90])
    # the skin's normal under the band, and the hairs' lie
    i=[int(np.argmin(((P-q)**2).sum(1))) for q in roots[mb]]; nb=N[i].mean(0); nb/=np.linalg.norm(nb)
    az=math.degrees(math.atan2(-nb[0],nb[2])); el=math.degrees(math.asin(nb[1]))
    hd=tips[mb]-roots[mb]; hd/=np.linalg.norm(hd,axis=1)[:,None]; lift=np.degrees(np.arcsin(np.clip((hd*N[i]).sum(1),-1,1))).mean()
    rows.append((a,rc,(lo,c,hi,az,el,lift,mb.sum()))); crest.append((a,rc))
    if a in (130,90,40): 
        np.save(f'sec{a}.npy',np.c_[bins,zc,med_a]); np.save(f'band{a}.npy',np.array([lo,c,hi,rc]))
print('angle(0 lateral,90 up,180 medial) | rim crest rho mm | brow band rho 10/50/90 mm | centre - crest: mm, eye widths | skin normal under band: az (toward temple) el (up) deg | hair lift off skin deg | n')
out=[]
for a,rc,b in rows:
    if b is None: print(f'{a:4d}  crest {rc:5.1f}   no brow'); continue
    lo,c,hi,az,el,lift,n=b
    print(f'{a:4d}  crest {rc:5.1f}   band {lo:5.1f} {c:5.1f} {hi:5.1f}   off {c-rc:+5.1f} mm {(c-rc)/EW:+.2f} EW   normal az {az:+5.0f} el {el:+4.0f}   lift {lift:4.1f}  n={n}')
    out.append(dict(angle=a,crest_mm=rc,band=[lo,c,hi],offset_mm=c-rc,offset_EW=(c-rc)/EW,normal_az=az,normal_el=el,lift=lift))
json.dump(dict(eye_width_mm=EW,rows=out),open('brow_diag.json','w'),indent=1)
# planarity of the band's centre line in 3D
cl=np.array([roots[np.abs(rph-a)<5].mean(0) for a in range(30,165,5) if (np.abs(rph-a)<5).sum()>4])
c0=cl.mean(0); u,s,vt=np.linalg.svd(cl-c0); print('centre line: plane fit rms %.2f mm, max %.2f mm; plane normal %s'%(s[2]/math.sqrt(len(cl)),np.abs((cl-c0)@vt[2]).max(),np.round(vt[2],2)))
# figure
fig=plt.figure(figsize=(15,9))
ax=fig.add_subplot(2,2,1); m=(P[:,2]>e[2]-5)
ax.scatter(P[m,0]-e[0],P[m,1]-e[1],s=1,c=np.degrees(np.arctan2(-N[m,0],N[m,2])),cmap='coolwarm',vmin=-60,vmax=60)
ax.scatter(roots[:,0]-e[0],roots[:,1]-e[1],s=3,c='k',label='our brow roots')
cr=np.array([[-rc*math.cos(math.radians(a)),rc*math.sin(math.radians(a))] for a,rc in crest]); ax.plot(cr[:,0],cr[:,1],'-o',c='lime',lw=2,ms=4,label='orbital rim crest (measured)')
ax.plot(W[:,0]-e[0],W[:,1]-e[1],'.',c='m',ms=3,label='lid opening')
ax.set_aspect('equal'); ax.set_xlim(-42,22); ax.set_ylim(-12,36); ax.legend(fontsize=7,loc='lower left'); ax.set_title('Front view, our model (right eye). Colour: which way the skin faces (blue nose-ward, red temple-ward)',fontsize=9)
ax=fig.add_subplot(2,2,2)
aa=[r['angle'] for r in out]; ax.plot(aa,[r['offset_mm'] for r in out],'k-o',label='ours: brow centre minus rim crest'); ax.fill_between(aa,[r['band'][0]-r['crest_mm'] for r in out],[r['band'][2]-r['crest_mm'] for r in out],color='saddlebrown',alpha=0.25,label='ours: brow band')
# the photo (John's line as the rim), eye widths, tail -> head; stations mapped by position along the brow
ax.plot(np.linspace(min(aa),max(aa),5),[-1.7,-0.7,2.7,3.9,5.3],'r-o',label="photo: brow centre minus John's line (iris 11.7 mm as the ruler)")
ax.axhline(0,c='g'); ax.set_xlabel('angle round the eye (tail  ->  head)'); ax.set_ylabel('mm above the rim'); ax.legend(fontsize=8); ax.grid(True); ax.set_title('Does the brow cross the rim line?',fontsize=9)
for k,a in enumerate((40,90,130)):
    ax=fig.add_subplot(2,3,4+k); s=np.load(f'sec{a}.npy'); b=np.load(f'band{a}.npy')
    ax.plot(s[:,0],s[:,1]-e[2],'k.-'); ax.axvspan(b[0],b[2],color='saddlebrown',alpha=0.35,label='our brow band'); ax.axvline(b[3],c='lime',lw=2,label='rim crest')
    ax.set_aspect('equal'); ax.grid(True); ax.set_xlabel('mm out from the eye centre'); ax.set_ylabel('forward mm'); ax.legend(fontsize=7)
    ax.set_title(['Section through the tail','Section through the middle','Section through the head'][k],fontsize=9)
plt.tight_layout(); plt.savefig('brow_diag.png',dpi=80)
