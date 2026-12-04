import numpy as np, json
from PIL import Image, ImageDraw
from collections import deque
IMG='/mnt/project-files/eye-shape/ref-smooth/ref.jpg'
im=np.asarray(Image.open(IMG).convert('RGB')).astype(float); r,g,b=im[...,0],im[...,1],im[...,2]; v=im.mean(2)
H,W=v.shape; yy,xx=np.mgrid[0:H,0:W]
icx,icy,ir=246,232,35.5
iris=(np.hypot(xx-icx,yy-icy)<ir)&(b-r>8)&(v>45)
scl=(b-r>-28)&(v>135)
m=(iris|scl)
m[:200]=False; m[285:]=False; m[:,:110]=False; m[:,350:]=False
# largest component, seeded at the sclera left of the iris
seen=np.zeros_like(m); q=deque([(240,190)]); assert m[240,190]
seen[240,190]=1
while q:
    y,x=q.popleft()
    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
        Y,X=y+dy,x+dx
        if m[Y,X] and not seen[Y,X]: seen[Y,X]=1; q.append((Y,X))
cols=np.where(seen.any(0))[0]; print('opening x',cols.min(),cols.max())
top=np.array([np.where(seen[:,x])[0].min() for x in cols]); bot=np.array([np.where(seen[:,x])[0].max() for x in cols])
json.dump({'x':cols.tolist(),'top':top.tolist(),'bot':bot.tolist(),'iris':[icx,icy,ir]},open('trace/raw.json','w'))
Image.fromarray((seen*255).astype(np.uint8)).save('trace/mask.png')
for x,t,bb in list(zip(cols,top,bot))[::6]: print(x,t,bb)
