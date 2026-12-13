"""Skin draft of loft_skin.py's one-skin mesh: front, 3/4, side, back with its one skin material; writes skin.glb.
    cd REPO; python3 tools/mannequin/skin_views.py   (reads /tmp/loft/skin.npz)"""
import sys, numpy as np, math
sys.path.insert(0,'tools/mannequin'); import clay_views as CV, loft_skin as LS
import bpy
from PIL import Image, ImageDraw
d=np.load('/tmp/loft/skin.npz'); V,F=d['V'],d['F']
LS.export_glb(V,F,'/tmp/loft/skin.glb')
tiles=[]
for vn,az in CV.VIEWS:
    p='/tmp/loft/s_%d.png'%az
    CV.render_view(bpy,[(V,[list(f) for f in F])],(np.zeros((0,3)),[]),az,600,24,p) if False else None
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.samples=24; sc.cycles.use_denoising=False
    sc.render.resolution_x=600; sc.render.resolution_y=690; sc.view_settings.view_transform='AgX'
    me=bpy.data.meshes.new('s'); me.from_pydata(V.tolist(),[],F.tolist())
    for q in me.polygons: q.use_smooth=True
    me.materials.append(LS.skin_material(bpy)); o=bpy.data.objects.new('s',me); sc.collection.objects.link(o)
    w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(0.42,0.42,0.44,1); w.node_tree.nodes['Background'].inputs[1].default_value=0.6
    a=math.radians(az); ld=bpy.data.lights.new('k','SUN'); ld.energy=3.0; lo=bpy.data.objects.new('k',ld); sc.collection.objects.link(lo); lo.rotation_euler=(math.radians(55),0,math.radians(-35)+a)
    cd=bpy.data.cameras.new('c'); cd.type='ORTHO'; cd.ortho_scale=2.35; co=bpy.data.objects.new('c',cd); sc.collection.objects.link(co); sc.camera=co
    co.location=(6*math.sin(a),-6*math.cos(a),0.15); co.rotation_euler=(math.radians(90),0,a)
    sc.render.filepath=p; bpy.ops.render.render(write_still=True)
    im=Image.open(p).convert('RGB'); ImageDraw.Draw(im).text((8,6),'one skin  '+vn,fill=(255,255,255)); tiles.append(im)
s=Image.new('RGB',(2400,690))
for j,im in enumerate(tiles): s.paste(im,(j*600,0))
s.save('/tmp/loft/skin-views.png')
