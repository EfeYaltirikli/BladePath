"""Names every face of a bladed wheel from geometry alone (no trained model): hub, blade, blade edge, tip, root fillet, bore, body.
Idea: look just above and just below a face around a full turn. Solid all round below + partly solid above = hub.
Partly solid below + air above = blade tip or blade edge. Partly solid on both sides = blade side or fillet."""
import numpy as np
from scipy.spatial import cKDTree
import alan


def _samples(V, F, Y, n, k, rng):
    """k random points per face with outward normals"""
    A = V[F]; N = np.cross(A[:, 1]-A[:, 0], A[:, 2]-A[:, 0]); w = np.linalg.norm(N, axis=1); N = N/np.maximum(w, 1e-300)[:, None]; P, Q = np.zeros((n, k, 3)), np.zeros((n, k, 3)); area = np.bincount(Y, w, n)/2; o = np.argsort(Y, kind='stable'); b = np.searchsorted(Y[o], np.arange(n+1))
    for i in range(n):
        t = o[b[i]:b[i+1]]
        if not len(t) or w[t].sum() <= 0: continue
        j = rng.choice(t, k, p=w[t]/w[t].sum()); u, v = rng.random((2, k)); q = u+v > 1; u[q], v[q] = 1-u[q], 1-v[q]; P[i] = A[j, 0]+u[:, None]*(A[j, 1]-A[j, 0])+v[:, None]*(A[j, 2]-A[j, 0]); Q[i] = N[j]
    return P, Q, area


def label(V, F, Y, n, K, concave, k=24, ang=180):
    """V,F,Y: mesh with face number per triangle (axis on Z); K: face neighbours (i, j, length, +1 concave/-1 convex/0 smooth); concave: concave curvature per face (1/mm)"""
    ag = alan.Ag(V, F, Y, np.full(n, '')); rng = np.random.default_rng(0); P, N, area = _samples(V, F, Y, n, k, rng); R = np.hypot(V[:, 0], V[:, 1]).max(); d = .012*R
    r = np.hypot(P[..., 0], P[..., 1]); er = np.stack([P[..., 0], P[..., 1], 0*r], -1)/np.maximum(r, 1e-9)[..., None]; nr = (N*er).sum(-1); nt = N[..., 1]*er[..., 0]-N[..., 0]*er[..., 1]; nz = N[..., 2]
    rev = np.percentile(abs(nt), 90, axis=1) < .06                                    # surface of revolution (or a piece of one)
    T = (np.arange(ang)+.5)*2*np.pi/ang; c, s = np.cos(T), np.sin(T)

    def turn(q):                                                                     # share of solid on the full circle through q; circles closer than 0.0025 R are the same one
        e = .0025*R; g = np.round(np.stack([np.hypot(q[..., 0], q[..., 1]), q[..., 2]], -1).reshape(-1, 2)/e).astype(np.int64); u, t = np.unique(g, axis=0, return_inverse=True); o = np.empty(len(u))
        for a in range(0, len(u), 4000): m = u[a:a+4000]*e; X = np.stack([m[:, :1]*c, m[:, :1]*s, np.repeat(m[:, 1:], ang, 1)], -1); o[a:a+4000] = (ag.yakin(X.reshape(-1, 3))[0].reshape(-1, ang) < 0).mean(1)
        return o[t.ravel()].reshape(q.shape[:-1])
    up, dn = turn(P+N*d), turn(P-N*d); part = lambda q: (q > .004) & (q < .985)
    hub = rev & ((dn > .985).mean(1) > .5) & (part(up).mean(1) > .04); env = (part(dn) & (up <= .004)).mean(1) > .5; body = ((dn > .985) & ~part(up)).mean(1) > .5
    # blades: connected groups of the faces that are not turned surfaces; small groups (holes, slots, lettering) belong to the body
    g = np.arange(n)

    def root(i):
        while g[i] != i: g[i] = g[g[i]]; i = g[i]
        return i
    cand = ~hub & ~(rev & ~env) & ~(body & rev)
    for i, j, *_ in K:
        i, j = int(i), int(j)
        if cand[i] and cand[j]: g[root(i)] = root(j)
    G = np.array([root(i) for i in range(n)]); ga = np.bincount(G[cand], area[cand], n); touch = np.zeros(n, bool)
    for i, j, *_ in K:
        i, j = int(i), int(j)
        for a, b in ((i, j), (j, i)):
            if hub[a] and cand[b]: touch[G[b]] = True
    ok = touch & (ga > .12*ga[touch].max(initial=0)); blade = cand & ok[G]; e = np.full(n, 'govde', dtype='<U12')
    if not blade.any(): return e
    # a face is only hub if a real blade stands on it
    nb = np.zeros(n, bool)
    for i, j, *_ in K:
        i, j = int(i), int(j); nb[i] |= blade[j]; nb[j] |= blade[i]
    hub &= nb | (part(up).mean(1) > .3); e[hub] = 'gobek'
    H = P[hub].reshape(-1, 3); t = np.isin(Y, np.flatnonzero(hub)); A = V[F[t]]; w = np.linalg.norm(np.cross(A[:, 1]-A[:, 0], A[:, 2]-A[:, 0]), axis=1); j = rng.choice(len(A), 40000, p=w/w.sum()); u, v = rng.random((2, 40000)); q = u+v > 1; u[q], v[q] = 1-u[q], 1-v[q]; H = A[j, 0]+u[:, None]*(A[j, 1]-A[j, 0])+v[:, None]*(A[j, 2]-A[j, 0]); hr = cKDTree(np.c_[np.hypot(H[:, 0], H[:, 1]), H[:, 2]])
    m = np.stack([r, P[..., 2]], -1); h, jj = hr.query(m.reshape(-1, 2)); h = h.reshape(r.shape); span = (m-hr.data[jj].reshape(m.shape))/np.maximum(h, 1e-9)[..., None]; hb = np.percentile(h[blade], 99); al = nr*span[..., 0]+nz*span[..., 1]
    # through-thickness: from a blade side the opposite side is close, from an edge or tip it is far
    z = np.linspace(.002, .16, 60)*R; I = np.flatnonzero(blade); out = np.concatenate([ag.yakin((P[q][:, :, None]-N[q][:, :, None]*z[None, None, :, None]).reshape(-1, 3))[0].reshape(-1, k, len(z)) > 0 for q in np.array_split(I, len(I)//200+1)]); th = np.full(P.shape[:2], .16*R); th[I] = np.where(out.any(-1), z[out.argmax(-1)], .16*R); big = area > .25*area[blade].max(); t0 = np.median(th[blade & big])
    rad = 1/np.maximum(concave, 1e-9)
    for i in I:
        hi = np.percentile(h[i], 97)
        if concave[i] > 0 and rad[i] < .45*hb and (hi < 2.3*rad[i]+.01*hb and hi < .5*hb or np.median(h[i]) < 1.5*rad[i] and hi < .2*hb): e[i] = 'kok_dolgu'
        elif env[i] and np.median(al[i]) > .6: e[i] = 'kanat_ucu'
        elif np.median(al[i]) > .6 and np.median(h[i]) > .25*hb and (up[i] <= .004).mean() > .2: e[i] = 'kanat_ucu'
        elif env[i] or area[i] < .25*area[I].max() and (np.median(th[i]) > 1.8*t0 or np.median(h[i]) < hb and area[i] < .12*area[I].max()): e[i] = 'kanat_kenari'
        else: e[i] = 'kanat'
    b = rev & (e == 'govde') & (np.median(nr, 1) < -.99); rb = np.median(r, 1)
    if b.any(): e[b & (rb < rb[b].min()*1.02+.01)] = 'delik'
    return e


def relabel(ag_file, tani_file):
    """replaces the names stored by the import; returns the share of the bladed area whose copies agreed"""
    a, d = dict(np.load(ag_file)), dict(np.load(tani_file)); n = len(d['alan']); x = (a['V'], a['F'], a['Y'], n, d['K'], d['icbukey']); e0 = label(*x); e = e0.copy()
    for c in np.unique(d['kopya']):
        q = np.flatnonzero(d['kopya'] == c); w, m = np.unique(e0[q], return_counts=True); e[q] = w[m.argmax()]
    b = ~np.isin(e, ['govde', 'delik']); w = d['alan']; g = float((w*(e == e0))[b].sum()/w[b].sum()) if b.any() else 0.
    a['etiket'] = d['etiket'] = e; a['guven'] = d['guven'] = (e == e0).astype(float); np.savez_compressed(ag_file, **a); np.savez_compressed(tani_file, **d); return g
