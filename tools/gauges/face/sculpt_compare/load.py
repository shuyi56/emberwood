import json,struct,numpy as np
def load(path):
    f=open(path,'rb').read()
    L=struct.unpack('<I',f[12:16])[0]; j=json.loads(f[20:20+L])
    off=20+L; bl=struct.unpack('<I',f[off:off+4])[0]; bin_=f[off+8:off+8+bl]
    def acc(i):
        a=j['accessors'][i]; bv=j['bufferViews'][a['bufferView']]
        ct={5126:np.float32,5125:np.uint32,5123:np.uint16}[a['componentType']]
        nc={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']]
        o=bv.get('byteOffset',0)+a.get('byteOffset',0)
        st=bv.get('byteStride',0); 
        arr=np.frombuffer(bin_,ct,a['count']*nc,o).reshape(-1,nc) if not st or st==nc*np.dtype(ct).itemsize else None
        return arr
    out={}
    for mi,m in enumerate(j['meshes']):
        for p in m['primitives']:
            v=acc(p['attributes']['POSITION']).astype(float); fi=acc(p['indices']).reshape(-1,3)
            out.setdefault(mi,[]).append((v,fi))
    return j,out
