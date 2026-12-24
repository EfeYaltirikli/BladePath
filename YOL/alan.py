"""Parçaya işaretli uzaklık: (1) üçgen ağa KESİN uzaklık (BVH), (2) bir dilimlik ızgara (hızlı arama için).
Dış taraf +, malzeme içi -. Izgara yalnız arama içindir; son konum ve son denetim kesin uzaklıkla yapılır."""
import numpy as np
from numba import njit, prange

YAP = 8


def _morton(c):
    lo, hi = c.min(0), c.max(0); q = ((c-lo)/(hi-lo).max()*1023).astype(np.int64); k = np.zeros(len(c), np.int64)
    for b in range(10):
        for e in range(3): k |= ((q[:, e] >> b) & 1) << (3*b+e)
    return np.argsort(k, kind='stable')


@njit(cache=True)
def _agac(lo, hi, n):
    for i in range(n-1, 0, -1):
        for e in range(3): lo[i, e] = min(lo[2*i, e], lo[2*i+1, e]); hi[i, e] = max(hi[2*i, e], hi[2*i+1, e])


@njit(cache=True, fastmath=False)
def _ucgen(px, py, pz, a, b, c):
    """En yakın nokta + bölge: 0 yüz, 1-3 köşe a,b,c, 4 ab, 5 bc, 6 ca."""
    abx, aby, abz = b[0]-a[0], b[1]-a[1], b[2]-a[2]; acx, acy, acz = c[0]-a[0], c[1]-a[1], c[2]-a[2]
    apx, apy, apz = px-a[0], py-a[1], pz-a[2]
    d1 = abx*apx+aby*apy+abz*apz; d2 = acx*apx+acy*apy+acz*apz
    if d1 <= 0 and d2 <= 0: return a[0], a[1], a[2], 1
    bpx, bpy, bpz = px-b[0], py-b[1], pz-b[2]; d3 = abx*bpx+aby*bpy+abz*bpz; d4 = acx*bpx+acy*bpy+acz*bpz
    if d3 >= 0 and d4 <= d3: return b[0], b[1], b[2], 2
    vc = d1*d4-d3*d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1/(d1-d3) if d1 != d3 else 0.; return a[0]+v*abx, a[1]+v*aby, a[2]+v*abz, 4
    cpx, cpy, cpz = px-c[0], py-c[1], pz-c[2]; d5 = abx*cpx+aby*cpy+abz*cpz; d6 = acx*cpx+acy*cpy+acz*cpz
    if d6 >= 0 and d5 <= d6: return c[0], c[1], c[2], 3
    vb = d5*d2-d1*d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2/(d2-d6) if d2 != d6 else 0.; return a[0]+w*acx, a[1]+w*acy, a[2]+w*acz, 6
    va = d3*d6-d5*d4
    if va <= 0 and (d4-d3) >= 0 and (d5-d6) >= 0:
        w = (d4-d3)/((d4-d3)+(d5-d6)); return b[0]+w*(c[0]-b[0]), b[1]+w*(c[1]-b[1]), b[2]+w*(c[2]-b[2]), 5
    t = va+vb+vc
    if t <= 0: return a[0], a[1], a[2], 1
    v, w = vb/t, vc/t; return a[0]+v*abx+w*acx, a[1]+v*aby+w*acy, a[2]+v*abz+w*acz, 0


@njit(cache=True)
def _kutu(p, lo, hi, i):
    s = 0.
    for e in range(3):
        if p[e] < lo[i, e]: s += (lo[i, e]-p[e])**2
        elif p[e] > hi[i, e]: s += (p[e]-hi[i, e])**2
    return s


@njit(cache=True)
def _yakin(p, T, lo, hi, n, yn, kn, vn, ust, yigin, dy):
    """ust: bilinen üst sınır (uzaklık karesi). Döner: işaretli uzaklık, en yakın nokta, üçgen."""
    en = ust; it = -1; bl = 0; qx = qy = qz = 0.; m = T.shape[0]; k = 0; yigin[0] = 1; dy[0] = _kutu(p, lo, hi, 1); k = 1
    while k:
        k -= 1; i = yigin[k]
        if dy[k] >= en: continue
        if i >= n:
            for t in range((i-n)*YAP, min(m, (i-n+1)*YAP)):
                x, y, z, b = _ucgen(p[0], p[1], p[2], T[t, 0], T[t, 1], T[t, 2]); d = (p[0]-x)**2+(p[1]-y)**2+(p[2]-z)**2
                if d < en: en = d; it = t; bl = b; qx = x; qy = y; qz = z
        else:
            a, b = _kutu(p, lo, hi, 2*i), _kutu(p, lo, hi, 2*i+1); l, r = 2*i, 2*i+1
            if a > b: a, b = b, a; l, r = r, l
            if b < en: yigin[k] = r; dy[k] = b; k += 1
            if a < en: yigin[k] = l; dy[k] = a; k += 1
    if it < 0: return np.sqrt(ust), 0., 0., 0., -1
    if bl == 0: nx, ny, nz = yn[it, 0], yn[it, 1], yn[it, 2]
    elif bl < 4: nx, ny, nz = vn[it, bl-1, 0], vn[it, bl-1, 1], vn[it, bl-1, 2]
    else: nx, ny, nz = kn[it, bl-4, 0], kn[it, bl-4, 1], kn[it, bl-4, 2]
    s = (p[0]-qx)*nx+(p[1]-qy)*ny+(p[2]-qz)*nz; d = np.sqrt(en)
    return (d if s >= 0 else -d), qx, qy, qz, it


@njit(parallel=True, cache=True)
def _coklu(P, ust, T, lo, hi, n, yn, kn, vn):
    N = len(P); D = np.empty(N); Q = np.empty((N, 3)); I = np.empty(N, np.int64)
    for b in prange((N+255)//256):
        yg = np.empty(128, np.int64); dy = np.empty(128)
        for i in range(b*256, min(N, b*256+256)):
            D[i], Q[i, 0], Q[i, 1], Q[i, 2], I[i] = _yakin(P[i], T, lo, hi, n, yn, kn, vn, ust[i], yg, dy)
    return D, Q, I


@njit(parallel=True, cache=True)
def _izgara(o, h, nx, ny, nz, T, lo, hi, n, yn, kn, vn):
    G = np.empty((nx, ny, nz), np.float32)
    for i in prange(nx):
        yg = np.empty(128, np.int64); dy = np.empty(128); p = np.empty(3)
        for j in range(ny):
            p[0] = o[0]+i*h; p[1] = o[1]+j*h; e = 1e15
            for k in range(nz):
                p[2] = o[2]+k*h; d = _yakin(p, T, lo, hi, n, yn, kn, vn, (e+1.001*h)**2, yg, dy)[0]; G[i, j, k] = d; e = abs(d)
    return G


def kaynat(V, F):
    """komşu yüzlerin ortak köşelerini birleştirir. STEP kenar toleransı büyükse 0,02 µm yetmez; açık kenar bitene kadar en çok 2 µm'ye çıkar"""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    en = None
    for tol in (0, 1e-4, 5e-4, 2e-3):
        if tol == 0: k = np.round(V/2e-5).astype(np.int64); _, ilk, t = np.unique(k, axis=0, return_index=True, return_inverse=True); t = t.ravel()
        else: q = cKDTree(V).query_pairs(tol, output_type='ndarray'); t = connected_components(coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), shape=(len(V),)*2), directed=False)[1]; _, ilk = np.unique(t, return_index=True)
        G = t[F]; g = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])]; E = np.sort(np.stack([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]], 1).reshape(-1, 2), axis=1); a = int((np.unique(E[:, 0]*len(V)+E[:, 1], return_counts=True)[1] != 2).sum())
        if en is None or a < en[0]: en = (a, V[ilk], G)
        if a == 0: break
    return en[1], en[2]


class Ag:
    def __init__(s, V, F, Y, etiket):
        V, F = kaynat(V, F)
        iyi = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); F, Y = F[iyi], Y[iyi]
        w = np.sort(F, 1); _, t, c = np.unique(w, axis=0, return_inverse=True, return_counts=True); k = c[t.ravel()] % 2 == 1; F, Y = F[k], Y[k]      # sırt sırta aynı üç köşeli kıymık çiftleri birbirini götürür
        s0 = _morton(V[F].mean(1)); F, Y = F[s0], Y[s0]; T = V[F]; n = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]); u = np.linalg.norm(n, axis=1); n = n/np.maximum(u, 1e-300)[:, None]
        vn = np.zeros_like(V)                                                  # açı ağırlıklı köşe normali
        for a in range(3):
            p, q = T[:, (a+1) % 3]-T[:, a], T[:, (a+2) % 3]-T[:, a]; c = (p*q).sum(1)/np.maximum(np.linalg.norm(p, axis=1)*np.linalg.norm(q, axis=1), 1e-300); np.add.at(vn, F[:, a], n*np.arccos(np.clip(c, -1, 1))[:, None])
        E = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2), axis=1); _, t, say = np.unique(E[:, 0]*len(V)+E[:, 1], return_inverse=True, return_counts=True); t = t.ravel()
        en = np.zeros((len(say), 3)); np.add.at(en, t, np.repeat(n, 3, 0)); s.acik_kenar = int((say == 1).sum()); s.cok_kenar = int((say > 2).sum())
        s.V, s.F, s.Y, s.etiket, s.T, s.yn = V, F, Y, np.asarray(etiket), np.ascontiguousarray(T), n; s.kn = en[t].reshape(-1, 3, 3); s.vn = np.ascontiguousarray(vn[F])
        y = (len(F)+YAP-1)//YAP; N = 1
        while N < y: N *= 2
        lo, hi = np.full((2*N, 3), 1e30), np.full((2*N, 3), -1e30); g = np.arange(len(F))//YAP
        np.minimum.at(lo, N+g, T.min(1)); np.maximum.at(hi, N+g, T.max(1)); _agac(lo, hi, N); s.lo, s.hi, s.n = lo, hi, N
        s.p = (s.T, lo, hi, N, s.yn, s.kn, s.vn)

    def yakin(s, P, ust=None):
        """kesin işaretli uzaklık, en yakın nokta, üçgen no. ust: |uzaklık| için bilinen üst sınır (hız); aşılırsa üçgen -1 döner ve sorgu yinelenir"""
        P = np.ascontiguousarray(np.atleast_2d(P), dtype=float); r = _coklu(P, np.full(len(P), 1e30) if ust is None else np.ascontiguousarray(ust, dtype=float)**2, *s.p)
        if ust is not None and (r[2] < 0).any(): i = np.flatnonzero(r[2] < 0); q = _coklu(P[i], np.full(len(i), 1e30), *s.p); r[0][i], r[1][i], r[2][i] = q
        return s._dis(P, r[0]), r[1], r[2]

    def zarf_(s):
        if not hasattr(s, '_zf'): s._zf = np.array([(np.hypot(s.V[:, 0], s.V[:, 1]).max()+1e-6)**2, s.V[:, 2].min()-1e-6, s.V[:, 2].max()+1e-6])
        return s._zf

    def _dis(s, P, d):
        """dönel zarfın dışındaki nokta malzeme içinde olamaz (ağdaki yerel kıvrımın işaret hatasına karşı)"""
        if not hasattr(s, 'zarf'): s.zarf = np.hypot(s.V[:, 0], s.V[:, 1]).max(), s.V[:, 2].min(), s.V[:, 2].max()
        R, a, b = s.zarf; return np.where((d < 0) & ((np.hypot(P[:, 0], P[:, 1]) > R+1e-6) | (P[:, 2] < a-1e-6) | (P[:, 2] > b+1e-6)), -d, d)

    def et(s, I): return s.etiket[s.Y[I]]


@njit(cache=True)
def oku1(x, y, z, G, o, h, dil, Rd, z0, z1):
    """Izgaradan tek nokta; dilime katlar. Kutu dışında güvenli alt sınır döner."""
    if dil > 1:
        a = 2*np.pi/dil; t = np.arctan2(y, x); k = np.floor(t/a+.5)
        if k != 0: c, s = np.cos(k*a), np.sin(k*a); x, y = c*x+s*y, -s*x+c*y
    fx, fy, fz = (x-o[0])/h, (y-o[1])/h, (z-o[2])/h; i, j, k = int(np.floor(fx)), int(np.floor(fy)), int(np.floor(fz))
    if i < 0 or j < 0 or k < 0 or i >= G.shape[0]-1 or j >= G.shape[1]-1 or k >= G.shape[2]-1:
        r = np.sqrt(x*x+y*y)-Rd; dz = max(z0-z, z-z1); e = np.sqrt(r*r+dz*dz) if r > 0 and dz > 0 else max(r, dz); p, q, n = min(max(fx, 0.), G.shape[0]-1.001), min(max(fy, 0.), G.shape[1]-1.001), min(max(fz, 0.), G.shape[2]-1.001)      # en yakın ızgara değeri eksi oraya olan yol da alt sınırdır
        t = np.sqrt((fx-p)**2+(fy-q)**2+(fz-n)**2)*h; fx, fy, fz = p, q, n; i, j, k = int(p), int(q), int(n); u, v, w = p-i, q-j, n-k; return max(e, ((G[i, j, k]*(1-w)+G[i, j, k+1]*w)*(1-v)+(G[i, j+1, k]*(1-w)+G[i, j+1, k+1]*w)*v)*(1-u)+((G[i+1, j, k]*(1-w)+G[i+1, j, k+1]*w)*(1-v)+(G[i+1, j+1, k]*(1-w)+G[i+1, j+1, k+1]*w)*v)*u-t)
    u, v, w = fx-i, fy-j, fz-k
    return ((G[i, j, k]*(1-w)+G[i, j, k+1]*w)*(1-v)+(G[i, j+1, k]*(1-w)+G[i, j+1, k+1]*w)*v)*(1-u)+((G[i+1, j, k]*(1-w)+G[i+1, j, k+1]*w)*(1-v)+(G[i+1, j+1, k]*(1-w)+G[i+1, j+1, k+1]*w)*v)*u


@njit(parallel=True, cache=True)
def okun(P, G, o, h, dil, Rd, z0, z1):
    D = np.empty(len(P))
    for i in prange(len(P)): D[i] = oku1(P[i, 0], P[i, 1], P[i, 2], G, o, h, dil, Rd, z0, z1)
    return D


HUCRE = 1.5e8                                          # most grid cells (4 bytes each)


class Alan:
    """Bir dilimin (360/S) ızgarası. pay: kutunun parçanın dışına taşması (altta da: orada kesilince kanat kenarı en alttaysa olmayan bir duvar görülüyordu, 24.12)."""
    def __init__(s, ag, S, h=.15, pay=10.):
        V = ag.V; R = np.hypot(V[:, 0], V[:, 1]).max(); s.Rd, s.z0, s.z1 = R, V[:, 2].min(), V[:, 2].max(); Rk = R+pay; a = np.pi/S
        x0 = -h*2 if S >= 2 else -Rk; y = Rk*np.sin(min(a, np.pi/2)) if S >= 2 else Rk
        kutu = (Rk-x0)*2*y*(s.z1-s.z0+2*pay); h = max(h, round((kutu/HUCRE)**(1/3), 3)); x0 = -h*2 if S >= 2 else -Rk      # large wheel: coarser grid instead of running out of memory
        s.o = np.array([x0, -y-2*h, s.z0-pay]); u = np.array([Rk+2*h, y+2*h, s.z1+pay]); n = np.ceil((u-s.o)/h).astype(int)+1
        s.h, s.S = h, S; s.G = _izgara(s.o, h, *[int(q) for q in n], *ag.p); X, Y, Z = np.meshgrid(*[s.o[i]+np.arange(s.G.shape[i])*h for i in range(3)], indexing='ij', sparse=True); dis = (s.G < 0) & ((X*X+Y*Y > (R+1e-6)**2) | (Z < s.z0-1e-6) | (Z > s.z1+1e-6)); s.G[dis] *= -1; s.p = (s.G, s.o, h, S, s.Rd, s.z0, s.z1)

    def __call__(s, P): return okun(np.ascontiguousarray(P, dtype=float).reshape(-1, 3), *s.p).reshape(np.shape(P)[:-1])


def yukle(yol): d = np.load(yol); return Ag(d['V'], d['F'], d['Y'], d['etiket'])
