import json,numpy as np
def load_ours(path):
    d=json.load(open(path))
    def m(o):
        V=np.array(o['verts'],float).reshape(-1,3); V=np.stack([V[:,0],V[:,2],-V[:,1]],1)
        return V,np.array(o['index'],int).reshape(-1,3)
    return m(d['head']),[m(e) for e in d['eyes']],[m(e) for e in d['ears']],d['P']
