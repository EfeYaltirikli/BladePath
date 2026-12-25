"""CAD faces -> fine triangles. The whole part at once, so neighbouring faces fit together exactly. Runs where the STEP library is."""
import numpy as np


def fineness(D):
    """largest distance (mm) between triangles and the CAD surface: 0.003, slightly coarser above 150 mm diameter"""
    return min(.003, max(.0015, D*4.5e-5)) if D <= 150 else min(.006, .003*D/150)


def _bad(f, tol, a, b):
    """points a, b are (uv, xyz) pairs of the edge ends: is the surface further than tol from the middle of the edge?"""
    m = (a[:, :2]+b[:, :2])/2; q = np.array([(o.X(), o.Y(), o.Z()) for o in (f.Value(float(u), float(v)) for u, v in m)]).reshape(-1, 3); return np.linalg.norm(q-(a[:, 2:]+b[:, 2:])/2, axis=1), np.hstack([m, q])


def refine(f, P, T, tol, rounds=12):
    """Large faces with few triangles: OCC leaves chords up to 0.1 mm away from the surface there. Cuts only the inner edges that are too far; the rim stays as it is, so neighbouring faces still fit.
    f: surface, P: (n, 5) u v x y z, T: triangles. Returns new P, T, largest distance found before."""
    n = len(P); E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1).astype(np.int64); L = np.linalg.norm(P[E[:, 0], 2:]-P[E[:, 1], 2:], axis=1); far = np.argsort(-L)[:1500]; d, _ = _bad(f, tol, P[E[far, 0]], P[E[far, 1]]); c = T[np.argsort(-L.reshape(3, -1).max(0))[:500]]
    g = np.linalg.norm(np.array([(o.X(), o.Y(), o.Z()) for o in (f.Value(float(u), float(v)) for u, v in P[c][:, :, :2].mean(1))])-P[c][:, :, 2:].mean(1), axis=1); worst = max(d.max(), g.max())
    if worst <= tol: return P, T, worst
    seen = np.zeros(0, np.int64); active = np.ones(len(T), bool)
    for _ in range(rounds):
        E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1).astype(np.int64); key = E[:, 0]*(1 << 32)+E[:, 1]; U, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); inv = inv.ravel(); todo = np.flatnonzero((cnt == 2) & ~np.isin(U, seen)); mark = np.full(len(U), -1)
        if len(todo):
            a, b = P[U[todo] >> 32], P[U[todo] & ((1 << 32)-1)]; d, q = _bad(f, tol, a, b); w = d > tol; seen = np.r_[seen, U[todo[~w]]]; mark[todo[w]] = len(P)+np.arange(w.sum()); P = np.vstack([P, q[w]])
        m = mark[inv].reshape(3, -1).T; k = (m >= 0).sum(1)
        if not k.any():                                                             # edges fine, middle of the triangle too far: one point inside
            c = np.flatnonzero(active); q = P[T[c]].mean(1); o = np.array([(o.X(), o.Y(), o.Z()) for o in (f.Value(float(u), float(v)) for u, v in q[:, :2])]).reshape(-1, 3); w = np.linalg.norm(o-q[:, 2:], axis=1) > tol; active[c[~w]] = False; c = c[w]
            if not len(c): break
            z = len(P)+np.arange(len(c)); P = np.vstack([P, np.hstack([q[w, :2], o[w]])]); t = T[c]; keep = np.ones(len(T), bool); keep[c] = False; T = np.vstack([T[keep], np.c_[t[:, 0], t[:, 1], z], np.c_[t[:, 1], t[:, 2], z], np.c_[t[:, 2], t[:, 0], z]]); active = np.r_[active[keep], np.ones(3*len(c), bool)]; continue
        N = [T[k == 0]]; A = [active[k == 0]]
        for r in range(3):                                                          # turn each triangle so that the pattern of cut edges is always the same
            t = np.roll(T, -r, axis=1); e = np.roll(m, -r, axis=1); w = (k == 1) & (e[:, 0] >= 0); N += [np.c_[t[w, 0], e[w, 0], t[w, 2]], np.c_[e[w, 0], t[w, 1], t[w, 2]]]
            w = (k == 2) & (e[:, 0] >= 0) & (e[:, 1] >= 0); N += [np.c_[e[w, 0], t[w, 1], e[w, 1]], np.c_[t[w, 0], e[w, 0], e[w, 1]], np.c_[t[w, 0], e[w, 1], t[w, 2]]]
        w = k == 3; t, e = T[w], m[w]; N += [np.c_[t[:, 0], e[:, 0], e[:, 2]], np.c_[e[:, 0], t[:, 1], e[:, 1]], np.c_[e[:, 2], e[:, 1], t[:, 2]], e]; q = np.vstack(N[1:]); T = np.vstack(N); active = np.r_[A[0], np.ones(len(q), bool)]
    return P, T, worst


def triangles(s, dev, angle=.08, smallest=.04, say=lambda t: None):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from oznitelik import yuzler
    try: from OCP.IMeshTools import IMeshTools_Parameters
    except ImportError: IMeshTools_Parameters = None                                  # older library: no smallest edge length

    def mesh(q):
        if IMeshTools_Parameters is None: BRepMesh_IncrementalMesh(q, dev, False, angle, True); return
        p = IMeshTools_Parameters(); p.Deflection = dev; p.Angle = angle; p.InParallel = True; p.Relative = False; p.MinSize = smallest; BRepMesh_IncrementalMesh(q, p)
    BRepTools.Clean_s(s); F, _ = yuzler(s); say('Turning %d faces into triangles (the slowest step for complex blades)' % len(F)); mesh(s); say('Collecting the triangles')
    V, T, Y, k, fixed = [], [], [], 0, 0
    for i, f in enumerate(F):
        l = TopLoc_Location(); tr = BRep_Tool.Triangulation_s(f, l)
        if tr is None: continue
        R = l.Transformation(); M = np.array([[R.Value(r, c) for c in range(1, 5)] for r in range(1, 4)]); p = np.array([(q.X(), q.Y(), q.Z()) for q in map(tr.Node, range(1, tr.NbNodes()+1))]) @ M[:, :3].T+M[:, 3]; t = np.array([tr.Triangle(j).Get() for j in range(1, tr.NbTriangles()+1)])-1
        if tr.HasUVNodes():
            uv = np.array([(q.X(), q.Y()) for q in map(tr.UVNode, range(1, tr.NbNodes()+1))]); q, t, w = refine(BRepAdaptor_Surface(f), np.hstack([uv, p]), t, max(dev, .003)*1.7); fixed += len(q) > len(p); p = q[:, 2:]
        V.append(p); T.append((t[:, ::-1] if f.Orientation() == TopAbs_REVERSED else t)+k); Y.append(np.full(len(t), i)); k += len(p)
    if fixed: say('%d large faces were cut finer' % fixed)
    return np.vstack(V), np.vstack(T), np.concatenate(Y)
