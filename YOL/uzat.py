"""Finished mesh -> "as milled" mesh: blade tips (and the outer diameter) raised by the turning stock, side walls continued along their own tangent.
The original triangles are not touched; only a wall ring and a raised cap are added, so the finished surfaces stay exact."""
import numpy as np
import alan


def uzat(ag, h, cap=True):
    r = np.hypot(ag.T[:, :, 0], ag.T[:, :, 1]); et = ag.etiket[ag.Y]; S = et == 'kanat_ucu'; dis = r.min(1) > np.hypot(*ag.V[:, :2].T).max()-.02
    if cap: S = S | (dis & (et == 'govde') & (abs(ag.yn[:, 2]) < .5))
    V, F, n = ag.V, ag.F, ag.yn; T = V[F]; vi = np.unique(F[S]); no = np.full(len(V), -1); no[vi] = np.arange(len(vi)); A = np.zeros((len(vi), 3, 3)); b = np.zeros((len(vi), 3))
    for a in range(3):                                                                # köşe başına: kalkan yüzlerde d.n = h, komşu yüzlerde d.n = 0 (en küçük kareler, açı ağırlıklı)
        p, q = T[:, (a+1) % 3]-T[:, a], T[:, (a+2) % 3]-T[:, a]; w = np.arccos(np.clip((p*q).sum(1)/np.maximum(np.linalg.norm(p, axis=1)*np.linalg.norm(q, axis=1), 1e-300), -1, 1)); k = no[F[:, a]] >= 0; i = no[F[k, a]]; N = n[k]; W = w[k]; np.add.at(A, i, W[:, None, None]*N[:, :, None]*N[:, None, :]); np.add.at(b, i, (W*h*S[k])[:, None]*N)
    d = np.linalg.solve(A+1e-2*np.eye(3), b[..., None])[..., 0]
    from scipy.spatial import cKDTree                                                  # yuvarlak kenardaki minik üçgenlerin gürültüsü: 0,4 mm komşulukta ortanca yön
    ns = np.zeros((len(vi), 3)); M = np.zeros((len(vi), 3, 3)); k = np.repeat(S, 3); i = no[F[S]].ravel(); N = np.repeat(n[S], 3, 0); np.add.at(ns, i, N); np.add.at(M, i, N[:, :, None]*N[:, None, :]); say = np.bincount(i, minlength=len(vi)); kose = np.linalg.eigvalsh(M/say[:, None, None])[:, 1] > .05; ns /= np.linalg.norm(ns, axis=1)[:, None]
    B = np.zeros(len(vi), bool); q = no[F[~S]]; B[q[q >= 0]] = True; X = V[vi]; tp = np.zeros((len(vi), 3)); tq = et[S] == 'kanat_ucu'; np.add.at(tp, no[F[S][tq]].ravel(), np.repeat(n[S][tq], 3, 0)); uc = np.linalg.norm(tp, axis=1) > 1e-9
    def yumusat(g, r):                                                                 # komşular birlikte ötelenir -> duvar ve kapak kıvrılamaz
        e = d[g].copy(); m = np.median(np.linalg.norm(e, axis=1)); iyi = np.linalg.norm(e, axis=1) < 1.6*m
        for a, l in enumerate(cKDTree(X[g]).query_ball_point(X[g], 3*r)): l = np.array(l); w = np.exp(-((X[g[l]]-X[g[a]])**2).sum(1)/(2*r*r))*(iyi[l]+1e-6); e[a] = (np.median(d[g[l]], 0)*.5+.5*(w[:, None]*d[g[l]]).sum(0)/w.sum())
        e *= (h/np.maximum((e*ns[g]).sum(1), .3*h))[:, None]; d[g] = e
    for g, q in ((np.flatnonzero(B & ~kose & uc), .45), (np.flatnonzero(B & ~kose & ~uc), .3)):
        if len(g): yumusat(g, q)
    g = np.flatnonzero(~B & ~kose); t = np.flatnonzero(B & ~kose)
    for k in (uc, ~uc):                                                                # kapak içi: en yakın sınırların ötelemesi
        i, j = g[k[g]], t[k[t]]
        if len(i) and len(j): q, l = cKDTree(X[j]).query(X[i], k=min(24, len(j))); w = 1/np.maximum(q, 1e-3)**1.5; d[i] = (w[..., None]*d[j][l]).sum(1)/w.sum(1)[:, None]; d[i] *= (h/np.maximum((d[i]*ns[i]).sum(1), .3*h))[:, None]
    g = np.flatnonzero(kose); j = t[uc[t]]
    if len(g) and len(j):                                                              # uç ile dış çapın kesiştiği köşe: ucun ötelemesi + yarıçap yönünde tamamlama
        n1 = tp[g]/np.maximum(np.linalg.norm(tp[g], axis=1), 1e-9)[:, None]; n2 = X[g]*[1, 1, 0]; n2 /= np.linalg.norm(n2, axis=1)[:, None]; yk = lambda q: d[q][cKDTree(X[q]).query(X[g], k=6)[1]].mean(1); o = t[~uc[t]]; o = o if len(o) else j; e = yk(j)+yk(o); c = (n1*n2).sum(1); r1, r2 = h-(e*n1).sum(1), h-(e*n2).sum(1); D_ = np.maximum(1-c*c, .05); d[g] = e+((r1-c*r2)/D_)[:, None]*n1+((r2-c*r1)/D_)[:, None]*n2
    Fc = no[F[S]]+len(V); E = np.stack([F[S][:, [0, 1]], F[S][:, [1, 2]], F[S][:, [2, 0]]], 1).reshape(-1, 2); k = np.sort(E, 1); _, t, c = np.unique(k[:, 0]*len(V)+k[:, 1], return_inverse=True, return_counts=True); e = E[c[t.ravel()] == 1]
    X = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2); ko = {}                     # sınır kenarının öteki yüzü: duvarın etiketi
    for q in np.flatnonzero(~np.repeat(S, 3)): ko[(X[q, 0], X[q, 1])] = ag.Y[q//3]
    y = np.array([ko[(j, i)] for i, j in e]); a, c = e[:, 0], e[:, 1]; a2, c2 = no[a]+len(V), no[c]+len(V); D = np.concatenate([np.stack([a, c, c2], 1), np.stack([a, c2, a2], 1)])
    u = alan.Ag(np.vstack([V, V[vi]+d]), np.vstack([F[~S], Fc, D]), np.concatenate([ag.Y[~S], ag.Y[S], y, y]), ag.etiket); return temizle(ag, u, V, F[S], V[vi]+d, no, e)


def temizle(ag, u, V, Fs, W, no, e, tol=2e-5):
    """Köşelerde kıvrılan duvarları gider: uzatma ayrı kapalı katı olarak kurulur, bitmiş katıyla birleştirilir (manifold3d)."""
    import manifold3d as M
    kat = lambda v, f: M.Manifold(M.Mesh64(np.ascontiguousarray(v, np.float64), np.ascontiguousarray(f, np.uint64)))
    vi = np.flatnonzero(no >= 0); n = len(vi); alt = V[vi]-.02*(W-V[vi]); X = np.vstack([alt, W]); f = no[Fs]; a, c = no[e[:, 0]], no[e[:, 1]]; F = np.vstack([f[:, ::-1], f+n, np.stack([a, c, c+n], 1), np.stack([a, c+n, a+n], 1)])      # taban 0,02 pay kadar gömülü
    A, B = kat(ag.V, ag.F), kat(X, F)
    if A.status() != M.Error.NoError or B.status() != M.Error.NoError: raise RuntimeError('uzatma katısı kurulamadı: %s %s' % (A.status(), B.status()))
    m = (A+B).simplify(6e-4).to_mesh64()                            # 0,6 µm altı kıymıkları at (kesişim çizgisindeki iğne üçgenler)
    v, f = np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts).astype(np.int64); T = v[f]; q = u.yakin(T.mean(1))[2]; return alan.Ag(v, f, u.Y[q], ag.etiket)
