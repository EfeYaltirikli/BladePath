"""Tanınmış yüzlerden planlamaya gereken ölçüler. (ana .venv ile)  Kullanım: olcum.py <tani.npz>"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree


def ornekle(V, F, n, r):
    A = V[F]; a = np.linalg.norm(np.cross(A[:, 1]-A[:, 0], A[:, 2]-A[:, 0]), axis=1); i = r.choice(len(F), n, p=a/a.sum()); u, v = r.random((2, n)); k = u+v > 1; u[k], v[k] = 1-u[k], 1-v[k]
    N = np.cross(A[i, 1]-A[i, 0], A[i, 2]-A[i, 0]); return A[i, 0]+u[:, None]*(A[i, 1]-A[i, 0])+v[:, None]*(A[i, 2]-A[i, 0]), N/np.linalg.norm(N, axis=1)[:, None], i


def olc(d):
    r = np.random.default_rng(0); V, F, Y, et = d['V']-d['q'], d['F'], d['Y'], d['etiket']; u = d['u']; n = len(et); ucus = np.isin(et, ['kanat', 'kanat_kenari', 'kanat_ucu'])
    ana = np.arange(n)
    def kok(i):
        while ana[i] != i: i = ana[i]
        return i
    for i, j, *_ in d['K']:
        i, j = int(i), int(j)
        if ucus[i] and ucus[j]: ana[kok(i)] = kok(j)
    B = {}
    for i in np.where(ucus)[0]: B.setdefault(kok(i), []).append(i)
    B = [b for b in B.values() if any(et[i] == 'kanat' for i in b)]
    if len(B) < 3: raise RuntimeError('kanat bulunamadi')
    al = np.array([d['alan'][b].sum() for b in B]); buyuk = al > .85*al.max(); P, N, yk = [], [], []
    for b in B:
        f = F[np.isin(Y, b)]; p, m, i = ornekle(V, f, 4000, r); P.append(p); N.append(m); yk.append(np.array(et)[Y[np.isin(Y, b)][i]])
    z = V @ u; Rm = np.linalg.norm(V-np.outer(z, u), axis=1).max()
    gb = np.isin(et, ['gobek', 'kok_dolgu'])[Y]; gp, _, _ = ornekle(V, F[gb], 40000, r); gt = cKDTree(gp)
    ac = [np.arctan2(*(p.mean(0) @ np.array(e) for e in taban(u)[::-1])) for p in P]; sira = np.argsort(ac); b0 = [k for k in sira if buyuk[k]][0]; k0 = list(sira).index(b0); M = len(sira)
    # kanal: ana kanadın iki yanındaki komşuya en kısa mesafe (yalnız komşuya bakan yüzler)
    ka = []
    for kk in (sira[(k0+1) % M], sira[(k0-1) % M]):
        L, j = cKDTree(P[kk]).query(P[b0]); yon = (P[kk][j]-P[b0])/(L[:, None]+1e-9); iyi = ((yon*N[b0]).sum(1) > .5) & (yk[b0] == 'kanat'); ka.append((L[iyi], P[b0][iyi]))
    L, Q = np.concatenate([a for a, _ in ka]), np.vstack([b for _, b in ka]); h = gt.query(Q)[0]
    uc = yk[b0] == 'kanat_ucu'; hu = gt.query(P[b0][uc])[0] if uc.any() else np.array([gt.query(P[b0])[0].max()])
    # kalınlık: aynı kanadın karşı yüzüne mesafe
    y = yk[b0] == 'kanat'; p, m = P[b0][y], N[b0][y]; t = cKDTree(p); kal = []
    for i in range(0, len(p), 4):
        a = np.array(t.query_ball_point(p[i], .12*Rm)); v = p[a]-p[i]; der = -(v @ m[i]); yan = np.linalg.norm(v+np.outer(der, m[i]), axis=1); q = (m[a] @ m[i] < -.6) & (yan < .02*Rm) & (der > 0)
        if q.any(): kal.append(der[q].min())
    kd = et == 'kok_dolgu'; ka2 = d['icbukey'][kd]; rk = float(1/np.median(ka2[ka2 > 1e-3])) if (ka2 > 1e-3).any() else None
    br = np.linalg.norm(P[b0]-np.outer(P[b0] @ u, u), axis=1); ort = lambda q: float(np.percentile(L[q], 2)) if q.sum() > 20 else None; hm = float(np.percentile(hu, 98))
    dl = et == 'delik'; Rd = None
    if dl.any(): x = V[np.unique(F[dl[Y]])]; Rd = float(np.linalg.norm(x-np.outer(x @ u, u), axis=1).min()*2)
    T = np.c_[P[b0] @ taban(u)[0], P[b0] @ taban(u)[1]]; w0 = np.arctan2(T[:, 1], T[:, 0]); w = np.angle(np.exp(1j*(w0-np.angle(np.exp(1j*w0).mean()))))
    s = dict(dis_cap=2*float(Rm), boy=float(np.ptp(z)), delik_cap=Rd, kanat_sayisi=int(buyuk.sum()), ara_kanat_sayisi=int((~buyuk).sum()), kanat_yuksekligi_max=hm, kanat_yuksekligi_min=float(np.percentile(hu, 2)),
             kanal_min=float(np.percentile(L, 1)), kanal_min_dip=ort(h < .3*hm), kanal_min_uc=ort(h > .6*hm), kanat_kalinligi_min=float(np.percentile(kal, 5)) if kal else None, kanat_kalinligi_ort=float(np.median(kal)) if kal else None,
             kok_radyusu=rk, kanat_r_min=float(br.min()), sarim_derece=float(np.degrees(np.ptp(w))), aile='eksenel' if br.min() > .55*Rm else 'radyal')
    al = lambda *a: float(d['alan'][np.isin(et, a)].sum()); s.update(alan_kanat=al('kanat'), alan_gobek=al('gobek'), alan_dolgu=al('kok_dolgu'), alan_kenar=al('kanat_kenari'))
    # kanal hacmi: kanadın (r,z) izdüşümü döndürülür, kanatların kendi hacmi çıkarılır
    pr, _, _ = ornekle(V, F[np.isin(Y, B[b0])], 60000, r); a = .01*Rm; zz = pr @ u; rr = np.linalg.norm(pr-np.outer(zz, u), axis=1); g = np.unique(np.c_[(rr/a).astype(int), np.floor(zz/a).astype(int)], axis=0)
    s['kanal_hacmi'] = float((2*np.pi*(g[:, 0]+.5)*a*a*a).sum()-s['alan_kanat']/2*(s['kanat_kalinligi_ort'] or 0))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}


def taban(u):
    a = np.cross(u, [1, 0, 0] if abs(u[0]) < .9 else [0, 1, 0]); a = a/np.linalg.norm(a); return a, np.cross(u, a)


if __name__ == '__main__': print(json.dumps(olc(dict(np.load(sys.argv[1]))), ensure_ascii=False, indent=1))
