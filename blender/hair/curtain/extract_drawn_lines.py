import json, numpy as np
from PIL import Image
from scipy import ndimage as nd
from skimage.morphology import skeletonize
from skimage.graph import route_through_array
I = np.asarray(Image.open('/mnt/user-data/uploads/c3d8bb01-image.png').convert('RGB'), int)
blk = I.max(2) < 60
blk[:1130] = 0; blk[1708:] = 0; blk[:, 586:] = 0
lab, n = nd.label(blk); sz = nd.sum(blk, lab, range(1, n + 1))
comp = lab == (np.argmax(sz) + 1)
comp = nd.binary_closing(comp, iterations=2)
sk = skeletonize(comp)
ys, xs = np.nonzero(sk)
iL = np.argmin(xs); iR = np.argmax(xs)
cost = np.where(sk, 1.0, 1e6)
path, _ = route_through_array(cost, (ys[iL], xs[iL]), (ys[iR], xs[iR]), fully_connected=True)
path = np.array(path)[:, ::-1].astype(float)  # (x, y) screenshot
top = np.argmin(path[:, 1])
# screenshot -> sheet panel -> photo
sx, sy = 586 / 800, 587 / 800
def to_photo(p):
    px = p[:, 0] / sx; py = (p[:, 1] - 1125) / sy
    return np.c_[108 + px * 504 / 800, 153 + py * 504 / 800]
Lp = to_photo(path[:top + 1][::-1]); Rp = to_photo(path[top:])  # both from the apex outward
json.dump({'left': Lp.tolist(), 'right': Rp.tolist(), 'apex': Lp[0].tolist(),
           'note': "John's black lines on g03 bangs-shape-front, mapped to curtain.jpg pixels (crop x108-612, y153-657)"},
          open('john_lines.json', 'w'))
print(len(Lp), len(Rp), Lp[0], Lp[-1], Rp[-1])
P = Image.open('/mnt/project-files/hair-rebuild/curtain-bangs/ref/curtain.jpg').convert('RGB')
from PIL import ImageDraw
d = ImageDraw.Draw(P)
d.line([tuple(p) for p in Lp], fill=(0, 200, 255), width=3); d.line([tuple(p) for p in Rp], fill=(255, 0, 255), width=3)
P.save('john_lines_on_photo.png')
