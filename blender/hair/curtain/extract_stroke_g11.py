import json, numpy as np
from PIL import Image
from scipy import ndimage as nd
from skimage.morphology import skeletonize
from skimage.graph import route_through_array
I = np.asarray(Image.open('/mnt/user-data/uploads/b3f59ab6-image.png').convert('RGB'), int)
blk = I.max(2) < 50
blk[:1200] = 0; blk[1560:] = 0
lab, n = nd.label(blk); sz = nd.sum(blk, lab, range(1, n + 1)); comp = lab == (np.argmax(sz) + 1)
print('bbox', nd.find_objects(comp.astype(int))[0])
sk = skeletonize(nd.binary_closing(comp, iterations=2)); ys, xs = np.nonzero(sk)
a = np.argmin(xs); b = np.argmax(xs)
p, _ = route_through_array(np.where(sk, 1, 1e6), (ys[a], xs[a]), (ys[b], xs[b]))
p = np.array(p)[:, ::-1].astype(float)
S = 0.2895 / 0.219 / 1179
xz = np.c_[(p[:, 0] - 589.5) * S, (0.14475 / 0.219) + (1179 / 2 - (p[:, 1] - 835)) * S]
json.dump({'stroke_hh': xz.tolist(), 'note': "John's stroke on g11 part-ease-front (innermost right guide), front view HH"}, open('john_stroke_g11.json', 'w'))
print(xz[0].round(3), xz[-1].round(3), len(xz))
