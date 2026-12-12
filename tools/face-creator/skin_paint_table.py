#!/usr/bin/env python3
"""The creator's bare skin paint at each skin vertex, for the Blender head (blender/face/data/guide_head_paint.npz).
The Blender head is the creator's own mesh vertex for vertex, so the paint is read at each vertex's own uv: no transfer
between meshes (the old transfer from another head left specks by the nostril and a smear on the cheek).
    node tools/face-creator/export-skin-paint.cjs face-creator.html DIR Warden
    python3 tools/face-creator/skin_paint_table.py DIR blender/face/data/guide_head_paint.npz
"""
import json, os, sys
import numpy as np
from PIL import Image


def main(d, out):
    im = np.asarray(Image.open(os.path.join(d, 'skin_map.png')).convert('RGB'), float) / 255.0; H, W, _ = im.shape
    u = json.load(open(os.path.join(d, 'skin_uv.json'))); uv = np.array(u['uv'], float).reshape(-1, 2)
    x = np.clip(uv[:, 0] * W - 0.5, 0, W - 1.001); y = np.clip(((1 - uv[:, 1]) if u['flipY'] else uv[:, 1]) * H - 0.5, 0, H - 1.001)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
    c = (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy) + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)
    np.savez_compressed(out, col=np.round(c * 255).astype(np.uint8), note=np.array('sRGB, the creator bare skin map at each skin vertex uv'))
    print('paint for', len(c), 'vertices ->', out, os.path.getsize(out) // 1024, 'KB')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
