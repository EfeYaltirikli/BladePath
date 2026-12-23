"""STEP -> her yüz için ölçekten bağımsız öznitelikler + yüz komşuluk grafiği. Etiketleri kullanmaz.
Kullanım: oznitelik.py <parça klasörü> [kalan bölen]  -> her parça için <ad>.npz"""
import glob, json, os, sys
import numpy as np
from OCP.STEPControl import STEPControl_Reader
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRep import BRep_Tool
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.gp import gp_Pnt2d
from OCP.GeomAbs import GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus
from OCP.TopLoc import TopLoc_Location
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_REVERSED
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.TopoDS import TopoDS

TIP = {GeomAbs_Plane: 0, GeomAbs_Cylinder: 1, GeomAbs_Cone: 2, GeomAbs_Torus: 3}
AD = ['duzlem', 'silindir', 'koni', 'torus', 'serbest', 'log_alan_medyan', 'alan_disk', 'kopya_oran', 'log_kopya', 'r_ort', 'r_min', 'r_max', 'r_yayilim',
      'z_yayilim', 'z_dis', 'nz', 'nr', 'nt', 'nz_std', 'nr_std', 'nt_std', 'nr_isaret', 'k_ice', 'k_disa', 'k_ort', 'uzunluk', 'kenar', 'ice_kenar', 'disa_kenar', 'yumusak_kenar', 'donel']


def v3(p): return np.array([p.X(), p.Y(), p.Z()])


def oku(yol):
    r = STEPControl_Reader()
    if r.ReadFile(yol) != 1: raise RuntimeError('STEP okunamadi')
    r.TransferRoots(); return r.OneShape()


def yuzler(s):
    m = TopTools_IndexedMapOfShape(); TopExp.MapShapes_s(s, TopAbs_FACE, m)
    return [TopoDS.Face_s(m.FindKey(i)) for i in range(1, m.Extent()+1)], m


def yuz_olc(f):
    g = GProp_GProps(); BRepGProp.SurfaceProperties_s(f, g)
    loc = TopLoc_Location(); tr = BRep_Tool.Triangulation_s(f, loc); a = BRepAdaptor_Surface(f); ters = f.Orientation() == TopAbs_REVERSED
    d = dict(alan=g.Mass(), merkez=v3(g.CentreOfMass()), tip=TIP.get(a.GetType(), 4), eksen=None)
    if d['tip'] in (1, 2, 3):
        ax = {1: lambda: a.Cylinder(), 2: lambda: a.Cone(), 3: lambda: a.Torus()}[d['tip']]().Axis(); d['eksen'] = (v3(ax.Location()), v3(ax.Direction()))
    if tr is None: d.update(p=d['merkez'][None], n=np.array([[0, 0, 1.]]), w=np.ones(1), k=np.zeros((1, 2))); return d
    T = loc.Transformation(); V = np.array([v3(tr.Node(i).Transformed(T)) for i in range(1, tr.NbNodes()+1)])
    F = np.array([tr.Triangle(i).Get() for i in range(1, tr.NbTriangles()+1)])-1
    A = V[F]; n = np.cross(A[:, 1]-A[:, 0], A[:, 2]-A[:, 0]); w = np.linalg.norm(n, axis=1); iyi = w > 1e-12
    d.update(p=A.mean(1)[iyi], n=(n[iyi]/w[iyi, None])*(-1 if ters else 1), w=w[iyi]/w[iyi].sum())
    k = []
    for i in np.unique(np.linspace(1, tr.NbNodes(), 12).astype(int)):
        q = tr.UVNode(int(i)); L = BRepLProp_SLProps(a, q.X(), q.Y(), 2, 1e-7)
        if L.IsCurvatureDefined(): k.append((L.MinCurvature(), L.MaxCurvature()))
    k = np.array(k) if k else np.zeros((1, 2)); d['k'] = np.sort(k*(-1 if ters else 1), axis=1)   # + içbükey (malzemeye göre)
    return d


def eksen_bul(olc):
    """En çok alanı taşıyan ortak dönel eksen."""
    aday = []
    for d in olc:
        if d['eksen'] is None: continue
        p, u = d['eksen']; u = u*np.sign(u[np.argmax(abs(u))]); q = p-(p @ u)*u
        for c in aday:
            if abs(c[1] @ u) > .99999 and np.linalg.norm(c[0]-q) < 1e-3: c[2] += d['alan']; break
        else: aday.append([q, u, d['alan']])
    if not aday: return eksen_nokta(olc)
    q, u, _ = max(aday, key=lambda c: c[2]); return q, u


def tam_normal(f, en=300):
    l = TopLoc_Location(); tr = BRep_Tool.Triangulation_s(f, l); a = BRepAdaptor_Surface(f); P, N = [], []
    if tr is None: return np.zeros((0, 3)), np.zeros((0, 3))
    for i in np.unique(np.linspace(1, tr.NbNodes(), en).astype(int)):
        q = tr.UVNode(int(i)); L = BRepLProp_SLProps(a, q.X(), q.Y(), 1, 1e-7)
        if L.IsNormalDefined(): P.append(v3(L.Value())); N.append(v3(L.Normal()))
    return np.array(P).reshape(-1, 3), np.array(N).reshape(-1, 3)


def eksen_nokta(olc):
    """silindir/koni yoksa (her yüz serbest yüzey yazılmış): dönel yüzeyin bütün normalleri eksenden geçer; yüz yüz çöz, en çok alanı toplayan eksen"""
    aday = []
    for d in olc:
        p, n = tam_normal(d['yuz'])                                                 # üçgen normali değil, yüzeyin kendi normali
        if len(p) < 12: continue
        c = p.mean(0); b = np.abs(p-c).max()+1e-12; x = (p-c)/b; w = len(p)**-.5; _, s, v = np.linalg.svd(np.c_[np.cross(x, n), n]*w, full_matrices=False)   # u.(p x n)+(q x u).n = 0
        if s[-1] > 1e-3 or s[-2] < 8*s[-1]+.01: continue
        u, m = v[-1, :3], v[-1, 3:]; L = np.linalg.norm(u)
        if L < .05: continue
        u, m = u/L, m/L; q = c+b*np.cross(u, m); u = u*np.sign(u[np.argmax(abs(u))]); q = q-(q @ u)*u; aday.append([q, u, d['alan']])
    if not aday: raise RuntimeError('donel eksen yok')
    say = [sum(e[2] for e in aday if abs(e[1] @ a[1]) > .99995 and np.linalg.norm(np.cross(e[0]-a[0], a[1])) < .05) for a in aday]; a = aday[int(np.argmax(say))]; k = [e for e in aday if abs(e[1] @ a[1]) > .99995 and np.linalg.norm(np.cross(e[0]-a[0], a[1])) < .05]
    w = np.array([e[2] for e in k]); u = (np.array([e[1]*np.sign(e[1] @ a[1]) for e in k])*w[:, None]).sum(0); u /= np.linalg.norm(u); q = (np.array([e[0] for e in k])*w[:, None]).sum(0)/w.sum(); return q-(q @ u)*u, u


def kenarlar(s, m, olc):
    """[(yüz i, yüz j, uzunluk, dihedral işaret: +1 içbükey, -1 dışbükey, 0 teğet)]"""
    es = {}
    for i, f in enumerate(olc):
        x = TopExp_Explorer(f['yuz'], TopAbs_EDGE)
        while x.More():
            e = TopoDS.Edge_s(x.Current()); es.setdefault(e.HashCode(2**31-1) if hasattr(e, 'HashCode') else hash(e), []).append((i, e)); x.Next()
    l = []
    for grup in es.values():
        while grup:
            i, e = grup.pop(0); es2 = [g for g in grup if g[1].IsSame(e)]
            if not es2 or BRep_Tool.Degenerated_s(e): continue
            grup[:] = [g for g in grup if not g[1].IsSame(e)]
            j, e2 = es2[0]
            if i == j: continue
            c = BRepAdaptor_Curve(e); g = GProp_GProps(); BRepGProp.LinearProperties_s(e, g); t0 = (c.FirstParameter()+c.LastParameter())/2
            from OCP.gp import gp_Pnt, gp_Vec
            P, D = gp_Pnt(), gp_Vec(); c.D1(t0, P, D); t = v3(D); t /= np.linalg.norm(t)+1e-15
            if e.Orientation() == TopAbs_REVERSED: t = -t
            ns = []
            for q, ee in ((i, e), (j, e2)):
                f = olc[q]['yuz']; cc = BRep_Tool.CurveOnSurface_s(ee, f, 0., 0.); uv = cc.Value(t0)
                L = BRepLProp_SLProps(BRepAdaptor_Surface(f), uv.X(), uv.Y(), 1, 1e-7)
                n = v3(L.Normal()) if L.IsNormalDefined() else np.zeros(3); ns.append(-n if f.Orientation() == TopAbs_REVERSED else n)
            b = np.cross(ns[0], t); x = ns[1] @ b
            l.append((i, j, g.Mass(), 0 if abs(x) < .12 else (1 if x > 0 else -1)))
    return l


def cikar(s, sapma=.05):
    F, m = yuzler(s); BRepMesh_IncrementalMesh(s, sapma, False, .3, True)
    olc = [dict(yuz_olc(f), yuz=f) for f in F]; q, u = eksen_bul(olc)
    for d in olc:
        x = d['p']-q; z = x @ u; r = x-z[:, None]*u; R = np.linalg.norm(r, axis=1); er = r/(R[:, None]+1e-12); et = np.cross(u, er)
        d.update(z=z, R=R, nz=d['n'] @ u, nr=(d['n']*er).sum(1), nt=(d['n']*et).sum(1))
    Rm = max(d['R'].max() for d in olc); zmin, zmax = min(d['z'].min() for d in olc), max(d['z'].max() for d in olc); H = zmax-zmin
    al = np.array([d['alan'] for d in olc]); med = np.median(al); rz = np.array([[(d['R'] @ d['w'])/Rm, (d['z'] @ d['w'])/H] for d in olc])
    kop = np.array([np.sum((abs(al/a-1) < .01) & (np.abs(rz-c).max(1) < .01)) for a, c in zip(al, rz)])
    K = kenarlar(s, m, olc); X = np.zeros((len(olc), len(AD)), np.float32)
    top = np.zeros((len(olc), 3)); say = np.zeros(len(olc))
    for i, j, L, sg in K:
        for a in (i, j): top[a, {1: 0, -1: 1, 0: 2}[sg]] += L; say[a] += 1
    for i, d in enumerate(olc):
        w = d['w']; o = lambda v: float(v @ w); sd = lambda v: float(np.sqrt(max(0, ((v-v @ w)**2) @ w))); c = top[i].sum()+1e-9
        X[i, d['tip']] = 1
        eks = d['eksen']; don = 0.
        if d['tip'] == 0: don = float(abs(d['nz']).min() > .9999)
        elif eks is not None: p = eks[0]-q; don = float(abs(eks[1] @ u) > .9999 and np.linalg.norm(p-(p @ u)*u) < 1e-3)
        X[i, 5:] = [np.log(d['alan']/med), d['alan']/(np.pi*Rm**2), kop[i]/kop.max(), np.log(kop[i]), rz[i, 0], d['R'].min()/Rm, d['R'].max()/Rm, np.ptp(d['R'])/Rm,
                    np.ptp(d['z'])/H, abs(2*(rz[i, 1]-zmin/H)-1), o(abs(d['nz'])), o(abs(d['nr'])), o(abs(d['nt'])), sd(d['nz']), sd(d['nr']), sd(d['nt']), o(d['nr']),
                    np.tanh(d['k'][:, 1].max()*Rm/20), np.tanh(-d['k'][:, 0].min()*Rm/20), np.tanh(np.median(d['k'].mean(1))*Rm/20), np.log(c**2/d['alan']), say[i], *(top[i]/c), don]
    return X, K, dict(q=q, u=u, Rm=Rm, H=H, zmin=zmin), olc


def komsu(X, K):
    """Her yüze komşularının ortalamasını ekler (içbükey / dışbükey / teğet ayrı), iki adım."""
    n = len(X); cik = [X]
    for tur in range(2):
        B = cik[-1] if tur else X; S = np.zeros((n, 3, X.shape[1])); W = np.zeros((n, 3))
        for i, j, L, sg in K:
            t = {1: 0, -1: 1, 0: 2}[sg]; S[i, t] += L*B[j, :X.shape[1]]; S[j, t] += L*B[i, :X.shape[1]]; W[i, t] += L; W[j, t] += L
        if tur == 0: cik.append((S/(W[..., None]+1e-9)).reshape(n, -1)); X1 = S.sum(1)/(W.sum(1)[:, None]+1e-9)
        else: cik.append(X1)
    return np.hstack([cik[0], cik[1], X1]).astype(np.float32)


if __name__ == '__main__':
    k = sys.argv[1]; kal, bol = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    for y in sorted(glob.glob(os.path.join(k, '*.json')))[kal::bol]:
        c = y[:-5]+'.npz'
        if os.path.exists(c): continue
        try:
            B = json.load(open(y)); X, K, g, olc = cikar(oku(y[:-5]+'.step'))
            M = np.array([v['merkez'] for v in B['yuzler']]); A = np.array([v['alan'] for v in B['yuzler']])
            idx = [int(np.argmin(np.linalg.norm(M-d['merkez'], axis=1)+abs(A/d['alan']-1))) for d in olc]
            if len(set(idx)) != len(olc) or len(olc) != len(M): raise RuntimeError('etiket eslesmedi')
            np.savez_compressed(c, X=X, K=np.array(K), y=np.array([B['yuzler'][i]['etiket'] for i in idx]))
        except Exception as h: print(os.path.basename(y), 'HATA', str(h)[:120], flush=True)
