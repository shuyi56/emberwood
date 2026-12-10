# The face's bony and muscular complex (orbital rims, cheekbone and arch, maxilla and teeth, mandible, masseter, buccal
# fat), built the way a portrait or forensic sculptor builds it (skull first, then the masses, then tissue to depth),
# as signed-distance "round cones" along skeleton curves, and the skin as their tissue-offset smooth union.
# Numbers: female skull (Siriraj Med J 2017, Thai women n 35: orbit 38.1 x 32.9, bizygomatic 127.5, bicondylar 114.4,
# bigonial 90.8, ramus 56.9 high x 27.7 wide, gonial angle 122); soft tissue, young women (ultrasound, MDPI Anatomia 2024,
# Slovak: zygomatic 8.7, malare 10.6, canine fossa 17.3, mid-mandible 5.6, gonion 4.6, pogonion 6.9) and CT
# (Azerbaijan 2024: supraorbital 6.7, infraorbital 5.9, supraM2 28.3, infraM2 21.9). Skin breadths kept to the face's
# own outline where the tables disagree (zy-zy skin 130.0 and go-go 91.1, Farkas NAWW women).
import numpy as np, json, sys

def seg_rc(P, a, b, ra, rb):
    """signed distance to a round cone from a (radius ra) to b (radius rb); P (...,3)"""
    ba=b-a; L=np.linalg.norm(ba); u=ba/L; pa=P-a
    t=np.clip((pa@u)/L,0,1); r=ra+(rb-ra)*t; q=pa-np.multiply.outer(t*L,u)
    return np.linalg.norm(q,axis=-1)-r
def _crspline(pts, rad, step=1.5):
    """Catmull-Rom (centripetal enough at these spacings) through the skeleton points, resampled every ~step mm, with
    the radii eased along it: a polyline of round cones kinks at every node and printed lumps on the skin (the jaw's
    side, John 2026-12-10 "fix the roughness")"""
    p=np.array(pts,float); r=np.array(rad,float); P_=np.r_[2*p[:1]-p[1:2],p,2*p[-1:]-p[-2:-1]]; R_=np.r_[r[:1],r,r[-1:]]
    out=[]; rr=[]
    for i in range(1,len(P_)-2):
        a,b,c,d=P_[i-1],P_[i],P_[i+1],P_[i+2]; n=max(2,int(np.ceil(np.linalg.norm(c-b)/step)))
        for t in np.linspace(0,1,n,endpoint=False):
            out.append(0.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t**3)); tt=t*t*(3-2*t); rr.append(R_[i]*(1-tt)+R_[i+1]*tt)
    out.append(p[-1]); rr.append(r[-1]); return np.array(out),np.array(rr)
def chain(P, pts, rad, smooth=True):
    if smooth and len(pts)>2: pts,rad=_crspline(pts,rad)
    d=np.full(P.shape[:-1],1e9)
    for i in range(len(pts)-1): d=np.minimum(d,seg_rc(P,np.array(pts[i],float),np.array(pts[i+1],float),rad[i],rad[i+1]))
    return d
def smin(a,b,k):
    h=np.clip(0.5+0.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def ellip(P,c,ax):
    q=(P-np.array(c))/np.array(ax); return (np.linalg.norm(q,axis=-1)-1)*min(ax)

PUP=np.array([29.7,115.0]); CORNEA=79.3
def orbit_rim(n=48):
    # rim of the orbital opening, 38 wide x 33 high, centre 1.5 mm out and 1.5 mm up from the pupil; depth by angle:
    # supraorbital bone 3.3 ahead of the cornea (brow skin 10 ahead, tissue 6.7), lateral rim 16 behind it (Hertel
    # exophthalmometry, women about 15 to 16), infraorbital 8.9 behind (skin 3 behind the cornea, tissue 5.9), medial 6 behind
    th=np.linspace(0,2*np.pi,n,endpoint=False); a,b=18.0,16.0; nn=2.6      # (scaled to this face's narrower eye spacing, 59.4 mm against about 62)
    x=PUP[0]+1.5+a*np.sign(np.cos(th))*np.abs(np.cos(th))**(2/nn); y=PUP[1]+1.5+b*np.sign(np.sin(th))*np.abs(np.sin(th))**(2/nn)
    angk=np.radians([0,45,90,135,180,225,270,315,360]); zk=CORNEA+np.array([-16,-6,3.3,0,-6,-7.5,-8.9,-11,-16]); rk=[7,8,9,8,6,5,4.5,5.5,7]      # (a solid rim mass, not a thin tube: a 3 to 5 mm tube printed a ring round each eye, John 2026-12-10 'the changes to the skull messed up the eyes'); (the inferior rim thin: under the lower lid the old skin's lid-cheek junction stays, a full rim there made a puffy band)
    z=np.interp(th,angk,zk); r=np.interp(th,angk,rk); return np.c_[x,y,z],r

def build(P, T):
    """P (...,3) points; T tissue table. returns (bone sdf, skin sdf, parts dict of skin sdfs); both sides (mirrored in x)"""
    P=P.copy(); P[...,0]=np.abs(P[...,0])
    parts={}; bone={}
    rim,rr=orbit_rim(); rim=np.r_[rim,rim[:1]]; rr=np.r_[rr,rr[:1]]
    bone['orbit']=chain(P,rim,rr,smooth=False)
    # cheekbone: lateral rim's foot, the malar body (skin 63 at y 94 z 55), the arch (skin 67 at the zygion, between
    # Farkas's 65 and the face's own 70.4) back to its root before the ear
    # (John 2026-12-10 "why does it feel it protrudes too much": the body's front put the skin 3.3 mm out past the
    # creator's at the malar point (56.5, 95, 63) while the temple sank 3.3 mm above it: the relief read as a jutting male
    # cheekbone. The body node moved 1.2 mm in along the skin normal there and its radius 7 -> 5, so the skin lands on the
    # creator's; the arch, whose width matched the creator's to 0.3 mm, is unchanged. EXPERIMENTAL fit to the creator.)
    bone["zygoma"]=chain(P,[(45,104,CORNEA-17),(46.6,94,54.0),(52,96,44),(54.8,99,32),(54.8,100,18),(53,101,6)],[5,4,4.5,3.5,3.5,3])      # (the frontal process joins the lateral rim: with a gap there the skin dented beside the outer corner)
    # maxilla: the pillar under the inner rim down to the canine, and the upper tooth arch (incisor to the second molar)
    bone['maxilla']=chain(P,[(20,100,CORNEA-7),(22,85,CORNEA-8),(17,66,CORNEA-3)],[5,6,6])
    # the upper tooth arch stays bone but does not push the skin (John 2026-12-10, a vertical shadow beside the mouth): the
    # real arch lies 17.3 mm under the skin at the canine fossa (Slovak ultrasound, young women) and 22.9 mm at the occlusal
    # line (Azerbaijan CT, women); with 9 mm over it the tube bulged the cheek's front 1 mm out to x 46 and its end left an
    # edge. Lips and cheek over it are the creator's.
    bone['arch']=chain(P,[(3,60,84),(16,60,78),(24,60,67),(28,61,56),(30,62,46),(30,64,38)],[7,7,7.5,8,8,7])
    # mandible: lower border from the symphysis back to the angle UNDER THE EAR (gonion skin 47 at y 34, z 0: the corner
    # moved back from z 37, where the old wedge put it), ramus up to the condyle before the ear, alveolar crest, coronoid
    # (John 2026-12-10 "Face looks too masculine": the border had pushed the skin up to 10 mm out past the creator's own
    # tapered chin and jaw and 7 mm down at the body, a broad square male jaw. Each node moved in by the skin's overshoot
    # so the skin lands on the creator's contour, which is the ground truth for faces; the angle kept at skin 45.5 = half
    # of the female bigonial 91.1 (Farkas), not the creator's 41.9. Node heights raised 3 mm at the body. EXPERIMENTAL fit.)
    mb=chain(P,[(3,10,85),(7.8,12,75),(14.9,19,55),(22.4,25,35),(28.7,31,10),(31.9,34,0),(39.4,55,-2),(42,75,0),(45,95,5)],[5,5,5,5,5,5,5,5,4])
    ma=chain(P,[(3,36,85),(16,37,79),(24,40,60),(29,44,40),(33,50,24)],[6,6,6,6,5])
    co=chain(P,[(36,52,22),(40,75,22),(43,90,24)],[4,4,3])
    bone['mandible']=smin(smin(mb,ma,9),co,4)
    # masseter: arch's lower edge (front two thirds) to the angle and the ramus's lower half (skin about 59 at mid-ramus)
    fib=[((52,92,40),(41,40,28)),((53,93,32),(40,34,18)),((53,94,24),(39,32,8)),((52,95,16),(38,33,1))]
    m=np.full(P.shape[:-1],1e9)
    for a_,b_ in fib: m=smin(m,seg_rc(P,np.array(a_,float),np.array(b_,float),5.0,5.5),4)
    bone['masseter']=m
    # the cheek's fat (John 2026-12-10 "two hollows instead of one small shadow", "read how it's actually carved"): in a
    # young face the cheek's fat pads are confluent and fill the submalar region, so the side of the cheek is one surface
    # from the malar mass down to the jaw; separate pads with hollows between them are a sign of ageing (plasticsurgerykey,
    # "Cheek Shaping with Implants and Fillers": submalar hollowing and loss of confluence between the fat pads come with
    # age; women carry more medial cheek volume, a rounder cheek). The region's bounds from the same chapter: above, the
    # line from the nasal ala to the top of the tragus; below, the oral commissure to the lobule; behind, the masseter's
    # front border; in front, the nasolabial fold. One flattened ellipsoid spans that region (it replaces the round buccal
    # mound, which sat in the middle of the hollow and split it into two grooves). Size and depth EXPERIMENTAL, fitted so
    # the skin lands on the creator's.
    bone['cheekfat']=ellip(P,(42,66,45),(10,21,12))
    # skin: each part offset by its tissue depth, joined smoothly (the fat that bridges the hollows)
    s=np.full(P.shape[:-1],1e9)
    for k,v in bone.items():
        parts[k]=v-T[k]
        # the orbit's rim is drawn and checked but does not push the skin: the creator's socket already sits on it (the
        # cornea 3.2 mm ahead of the rim tangent, Stephan 2002 about 3.7; lateral rim 16 mm behind the corneal apex, Wilkinson
        # and Mautner 2003), and sculptors set the socket, the eyeball and the lids together as one form (Sculpture Atelier,
        # Re:Form): a rim pushed on its own printed a ring round each eye
        if k not in ('orbit','arch'): s=smin(s,parts[k],T['k'])
    b=np.full(P.shape[:-1],1e9)
    for k,v in bone.items():
        if k not in ('masseter','cheekfat'): b=np.minimum(b,v)
    return b,s,parts,bone

TISSUE=dict(orbit=1.5, arch=17.3, zygoma=8.7, maxilla=9.0, mandible=5.6, masseter=4.0, cheekfat=0.5, k=6.0)      # (masseter 5.0 -> 6.5, John 2026-12-10 "too masculine": the side of the cheek sat 1.5 mm inside the creator's; the CT occlusal-line depth for women is 22.9 mm bone to skin (Azerbaijan), and the model gave about 20)

def gauss(P,c,ax):
    q=(P-np.array(c,float))/np.array(ax,float); return np.exp(-0.5*(q**2).sum(-1))
def carve(P):
    """how far the skin sinks where nothing holds it out (mm): the hollow under the cheekbone in front of the masseter,
    the temple behind the orbit's outer rim above the arch, and the canine fossa under the inner cheek"""
    P=P.copy(); P[...,0]=np.abs(P[...,0])
    # one soft shadow under the malar mass, centred in the submalar region (the bounds above), wide so it reads as one shade
    return (CARVE['submalar']*gauss(P,(47,70,44),(9,11,10)) + CARVE['temple']*gauss(P,(58,122,50),(6,9,8))
            + CARVE['canine']*gauss(P,(26,86,74),(5,5,5))
            + CARVE['slim']*gauss(P,(52,62,28),(14,30,26)))      # (the lateral cheek's general fullness: the old skin may tighten onto the complex by this much)
CARVE=dict(submalar=1.0, temple=1.0, canine=1.0, slim=0.0)      # EXPERIMENTAL depths (mm), not from a table. (Halved under the cheekbone, temple 2 -> 1 (the temple sank 3.3 mm under the cheekbone's jut), slim cut to 1, John 2026-12-10: the hollow cheeks read male; young women keep more cheek soft tissue)
