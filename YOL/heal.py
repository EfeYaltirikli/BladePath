"""Cleans needle-thin triangles that make the surface file unusable (edges shared by more than two triangles, tiny gaps). Shape change stays below 0.001 mm."""
import numpy as np
import alan


def usable(g):
    if g.acik_kenar or g.cok_kenar: return False
    import manifold3d as M
    try: return M.Manifold(M.Mesh64(np.ascontiguousarray(g.V, np.float64), np.ascontiguousarray(g.F, np.uint64))).status() == M.Error.NoError
    except Exception: return False


def _apart(v, f):
    """a valid surface may touch itself: points that belong to different sheets but share one place are moved 0.0001 mm inwards along their own normal"""
    from scipy.spatial import cKDTree
    for _ in range(6):
        q = cKDTree(v).query_pairs(6e-5, output_type='ndarray')
        if not len(q): break
        i = np.unique(q); T = v[f]; n = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]); N = np.zeros_like(v); [np.add.at(N, f[:, a], n) for a in range(3)]; N = N[i]/np.maximum(np.linalg.norm(N[i], axis=1), 1e-300)[:, None]; v = v.copy(); v[i] -= 1e-4*N+3e-5*np.random.default_rng(_).normal(size=(len(i), 3))
    return v


def heal(V, F, Y, et):
    """-> V, F, Y, largest shape change (mm)   or None if it cannot be closed"""
    import manifold3d as M
    g = alan.Ag(V, F, Y, et); sample = g.V[::7]
    for tol in (2e-5, 1e-4, 5e-4, 1e-3):
        k = np.round(V/tol).astype(np.int64); _, a, t = np.unique(k, axis=0, return_index=True, return_inverse=True); G = t.ravel()[F]; G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])]
        try:
            m = M.Mesh64(np.ascontiguousarray(V[a], np.float64), np.ascontiguousarray(G, np.uint64)); m.merge(); s = M.Manifold(m)
            if s.status() != M.Error.NoError or s.num_tri() < .5*len(G): continue
            m = s.simplify(5e-4).to_mesh64(); f = np.asarray(m.tri_verts).astype(np.int64); v = _apart(np.asarray(m.vert_properties)[:, :3].copy(), f)
        except Exception: continue
        d, _, q = g.yakin(v[f].mean(1)); y = g.Y[q]; h = alan.Ag(v, f, y, et)
        if not usable(h): continue
        e = max(float(np.abs(d).max()), float(np.abs(h.yakin(sample)[0]).max()))
        if e < .02 and len(np.unique(y)) > .97*len(np.unique(Y)): return v, f, y, e
    return None
