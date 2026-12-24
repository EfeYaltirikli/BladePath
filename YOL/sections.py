"""Blade shape check: one blade is cut into N sections from root to tip. Each section is compared with a smooth blade through all of them.
A bump or a step in the CAD model shows as a large value; a clean blade stays within a few microns."""
import os, sys
import numpy as np
import paths
limit = lambda od: max(.05, 3.5e-4*od)               # mm: above this the model itself is uneven (our choice; the triangles of a large wheel alone can give 0.08)


def check(name, S, n=20):
    """-> [(points (k,3), closed-loop pieces as line pairs, deviation mm per point)], worst mm, worst section number"""
    import pyvista as pv
    import alan, kanal
    ag = alan.yukle(os.path.join(paths.DATA, name+'.ag.npz')); k = kanal.Kanal(ag, S); e = ag.etiket[ag.Y]; q = np.isin(e, ['kanat', 'kanat_kenari']); F = ag.F[q]; vi, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 3); V = ag.V[vi]; m, f, t = k.ters(V)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, w = np.unique(np.round(V, 5), axis=0, return_inverse=True); w = w.ravel(); G = w[F]; c = connected_components(coo_matrix((np.ones(2*len(G)), (np.r_[G[:, 0], G[:, 1]], np.r_[G[:, 1], G[:, 2]])), (w.max()+1,)*2), False)[1][w]      # whole blades, not triangles
    best = min(np.unique(c), key=lambda a: abs(np.median(f[c == a]))+(9 if (c == a).sum() < 50 else 0)); y = c == best; keep = y[F].all(1)
    M = pv.PolyData(V, np.c_[np.full(keep.sum(), 3), F[keep]]); M.point_data['t'] = t; M.point_data['m'] = m; M.point_data['f'] = f; T = np.linspace(max(np.percentile(t[y], 1), .1), .9, n); C = [M.contour([x], scalars='t') for x in T]
    lo, hi = np.percentile(m[y], [1, 99]); u = np.linspace(lo, hi, 90); out = []; D = np.zeros((n, len(u)))
    a_ = np.arctan2(V[:, 1], V[:, 0]); nv = np.zeros_like(V); np.add.at(nv, F.ravel(), np.repeat(ag.yn[np.flatnonzero(q)], 3, 0)); M.point_data['yon'] = nv; M.point_data['side'] = nv[:, 1]*np.cos(a_)-nv[:, 0]*np.sin(a_)      # which side of the blade: does the surface face the turning direction
    C = [M.contour([x], scalars='t') for x in T]; X = [k.ters(np.asarray(q.points, float)) for q in C]      # exact position of the section points; large flat triangles bend the (m, f, t) field
    th = lambda x, P: (lambda g: g+2*np.pi*np.round((x[1]+k.tc(x[0], x[2])-g)/(2*np.pi)))(np.arctan2(P[:, 1], P[:, 0]))      # true angle: the channel frame itself is only piecewise smooth in height
    for sd in (1, -1):
        Y, Z, H = np.full((n, len(u)), np.nan), np.zeros((n, len(u))), np.zeros((n, len(u)))
        for a, q in enumerate(C):
            Pq = np.asarray(q.points, float); s = (np.asarray(q['side'])*sd > 0) & (np.linalg.norm(k.rz(X[a][0], X[a][2])-np.c_[np.hypot(Pq[:, 0], Pq[:, 1]), Pq[:, 2]], axis=1) < .01) & (np.abs(X[a][2]-T[a]) < .02) & (np.abs(X[a][0]-np.asarray(q['m'])) < .02); mm = X[a][0][s]
            if s.sum() < 6: continue
            o = np.argsort(mm); mm = mm[o]; yy = (th(X[a], np.asarray(q.points))[s]*np.hypot(*np.asarray(q.points)[s][:, :2].T))[o]; g = np.flatnonzero(np.diff(mm) > .06); z = (u > mm[0]+.04) & (u < mm[-1]-.04) & ~np.any([(u > mm[x]-.01) & (u < mm[x+1]+.01) for x in g] or [u < -9], 0);      # no bridge where the tip is lower than this section
            Y[a, z] = np.interp(u[z], mm, yy); H[a] = np.interp(u, mm, np.abs(np.asarray(q['side'])/np.maximum(np.linalg.norm(np.asarray(q['yon']), axis=1), 1e-9))[s][o]); Z[a] = np.interp(u, mm, T[a]-X[a][2][s][o])
        Y = Y+np.nan_to_num(np.gradient(np.where(np.isfinite(Y), Y, np.nan), T, axis=0))*Z
        Y[H < .25] = np.nan                                                          # edges: not a blade side any more
        for a in range(n):                                                           # each section against the smooth curve through its two neighbours on both sides
            c = min(max(a, 3), n-4); i = [z for z in (c-3, c-2, c+2, c+3)]; w = [np.prod([(a-z)/(x-z) for z in i if z != x]) for x in i]; D[a] = np.fmax(D[a], H[a]*2.67/(1+np.abs(w).sum())*np.abs(Y[a]-sum(g*Y[x] for g, x in zip(w, i))))
    D = np.nan_to_num(D); worst = (0., 0)
    for a, q in enumerate(C): d = np.interp(np.asarray(q['m']), u, D[a]); q.point_data['dev'] = d; out.append(q); worst = max(worst, (float(d.max()), a+1))
    return out, worst[0], worst[1]


if __name__ == '__main__':
    import json
    p = json.load(open(os.path.join(paths.PLAN, sys.argv[1]+'.plan.json'))); n = int(sys.argv[2]) if len(sys.argv) > 2 else 20; L, w, a = check(sys.argv[1], p['olcu']['kanat_sayisi'], n)
    for i, q in enumerate(L): print(np.round(np.asarray(q['m'])[np.argmax(q['dev'])], 2) if '-v' in sys.argv else '', 'section %2d  %.4f mm  (%.5f in)' % (i+1, q['dev'].max(), q['dev'].max()/25.4))
    print('Blade shape is %s: worst %.4f mm (%.5f in) at section %d of %d' % ('smooth' if w < limit(p['olcu']['dis_cap']) else 'UNEVEN', w, w/25.4, a, n))
