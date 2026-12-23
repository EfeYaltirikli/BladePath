"""STEP -> etiket renkli üçgen ağ (npz: V,F,yuz)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tanima'))
from oznitelik import *
def ag(s, sapma=.02, aci=.15):
    F, _ = yuzler(s); BRepMesh_IncrementalMesh(s, sapma, False, aci, True); V, T, Y, n = [], [], [], 0
    for i, f in enumerate(F):
        l = TopLoc_Location(); tr = BRep_Tool.Triangulation_s(f, l)
        if tr is None: continue
        q = l.Transformation(); p = np.array([v3(tr.Node(j).Transformed(q)) for j in range(1, tr.NbNodes()+1)])
        k = np.array([tr.Triangle(j).Get() for j in range(1, tr.NbTriangles()+1)])-1
        if f.Orientation() == TopAbs_REVERSED: k = k[:, ::-1]
        V.append(p); T.append(k+n); Y.append(np.full(len(k), i)); n += len(p)
    return np.vstack(V), np.vstack(T), np.concatenate(Y)
if __name__ == '__main__':
    for y in sys.argv[2:]:
        V, F, Y = ag(oku(y)); np.savez_compressed(os.path.join(sys.argv[1], os.path.basename(y)[:-5]+'_ag.npz'), V=V, F=F, Y=Y)
