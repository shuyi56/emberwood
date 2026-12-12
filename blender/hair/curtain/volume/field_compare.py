import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def field(path, box, maskf, step=24, sig=7):
    im = np.asarray(Image.open(path).convert('L').crop(box), float)
    gx = sobel(im, 1); gy = sobel(im, 0)
    J11 = gaussian_filter(gx*gx, sig); J22 = gaussian_filter(gy*gy, sig); J12 = gaussian_filter(gx*gy, sig)
    th = 0.5*np.arctan2(2*J12, J11-J22) + np.pi/2
    coh = np.sqrt((J11-J22)**2 + 4*J12**2) / (J11+J22+1e-9)
    m = maskf(im) & (coh > 0.3)
    ys, xs = np.mgrid[step//2:im.shape[0]:step, step//2:im.shape[1]:step]
    k = m[ys, xs]
    return im, xs[k], ys[k], np.cos(th[ys, xs][k]), np.sin(th[ys, xs][k])
fig, ax = plt.subplots(1, 2, figsize=(14, 10))
for a, (p, box, mf, st, t) in zip(ax, [('/mnt/project-files/hair-rebuild/curtain-bangs/ref/curtain.jpg', (0, 150, 736, 1200), lambda im: im < 200, 26, 'photo: strand direction (structure tensor)'),
                                      ('/tmp/w/r_v10/hair-sheet.png', (0, 28, 465, 700), lambda im: (im > 95) & (np.abs(im-128) > 8), 16, 'v10 front: strand direction')]):
    im, x, y, u, v = field(p, box, mf, st)
    a.imshow(im, cmap='gray'); a.quiver(x, y, u, v, color='r', angles='xy', scale_units='xy', scale=1/(st*0.4), headwidth=0, headlength=0, headaxislength=0, pivot='mid', width=0.004)
    a.set_title(t); a.axis('off')
plt.tight_layout(); plt.savefig('/mnt/project-files/hair-rebuild/curtain-bangs/foundations-v/field-photo-vs-v10.png', dpi=70)
