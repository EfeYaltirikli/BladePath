"""Kanal koordinatları (m, f, s): m akış yönü 0 giriş..1 çıkış, f ana kanat orta çizgisinden açı (rad), s göbek 0..uç 1.
Göbek ve uç eğrileri tanınmış yüzlerden çıkar; ara katlar ikisinin arasında dönel yüzeydir."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator, UnivariateSpline
from scipy.ndimage import gaussian_filter1d


def _zincir(q, h=.15):
    """dağınık (r,z) noktalarından sıralı eğri; en yüksek z ucundan başlar"""
    k = np.round(q/h).astype(int); _, t = np.unique(k, axis=0, return_inverse=True); t = t.ravel(); n = np.bincount(t); c = np.c_[np.bincount(t, q[:, 0])/n, np.bincount(t, q[:, 1])/n]
    kal = np.ones(len(c), bool); i = int(np.argmax(c[:, 1]-1e-3*c[:, 0])); l = [i]; kal[i] = False
    while kal.any():
        d = np.linalg.norm(c-c[i], axis=1); d[~kal] = 1e9; j = int(d.argmin())
        if d[j] > 12*h: break
        l.append(j); kal[j] = False; i = j
    c = c[l]; u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; g = np.linspace(0, u[-1], 200); s = min(.02, u[-1]/50)
    p = np.c_[np.polynomial.Polynomial.fit(u, c[:, 0], 7)(g), np.polynomial.Polynomial.fit(u, c[:, 1], 7)(g)]
    return p


def _duz(p, n=400):
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; g = np.linspace(0, u[-1], n); return np.c_[np.interp(g, u, p[:, 0]), np.interp(g, u, p[:, 1])]


class Kanal:
    def __init__(s, ag, S, uzat=.6, al=None):
        s.al = al
        s.ag, s.S, s.p = ag, S, 2*np.pi/S; kk = np.isin(ag.etiket[ag.Y], ['kanat', 'ara_kanat', 'kanat_kenari', 'kanat_ucu', 'kok_dolgu']); s.agk = type(ag)(ag.V, ag.F[kk], ag.Y[kk], ag.etiket); V, F = ag.V, ag.F; et = ag.etiket[ag.Y]; rz = np.c_[np.hypot(V[:, 0], V[:, 1]), V[:, 2]]
        nok = lambda a: rz[np.unique(F[et == a])]
        H = _zincir(_sik(ag, 'gobek')); U = _zincir(_sik(ag, 'kanat_ucu'))
        for uc in (0, -1):                                                         # uç eğrisini göbek ucunun hizasına uzat
            t = U[uc]-U[uc+(20 if uc == 0 else -20)]; t /= np.linalg.norm(t); L = (H[uc]-U[uc]) @ t
            if L > .02: q = U[uc]+t*np.linspace(L, L/20, 20)[:, None]; U = np.vstack([q, U]) if uc == 0 else np.vstack([U, q[::-1]])
        s.H, s.U = _duz(H), _duz(U); s.LH, s.LU = (np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in (s.H, s.U)); s.uzat = uzat
        M = np.linspace(-uzat, 1+uzat, 400); s._M = M; s._h, s._u = (np.array([_uzakta(c, m) for m in M]) for c in (s.H, s.U))
        s.yuk = np.linalg.norm(s._u-s._h, axis=1)                                 # kanal yüksekliği (m'ye göre)
        s._orta()

    def rz(s, m, t):
        a = np.stack([np.interp(m, s._M, s._h[:, i]) for i in (0, 1)], -1); b = np.stack([np.interp(m, s._M, s._u[:, i]) for i in (0, 1)], -1); return a+(b-a)*np.asarray(t)[..., None]

    def boy(s, m): return np.interp(m, s._M, s.yuk)

    def taban(s, R0):
        """göbeğe DİK uzaklığı R0 olan katın s değeri (m tablosu)"""
        from scipy.spatial import cKDTree
        if not hasattr(s, '_tb'): s._tb = {}; g = np.linspace(-s.uzat, 1+s.uzat, 20000); s._hk = cKDTree(np.stack([np.interp(g, s._M, s._h[:, i]) for i in (0, 1)], -1))
        a = round(R0, 5)
        if a not in s._tb:
            lo, hi = np.zeros(len(s._M)), np.full(len(s._M), 1.5)                          # iki aşama: 40 adımla aralığı bul, sonra 40 adımla içini incele (eskisi 600 adımdı)
            for _ in range(3):
                T = lo[:, None]+(hi-lo)[:, None]*np.linspace(0, 1, 41); A = np.repeat(s._M[:, None], 41, 1); d = s._hk.query(s.rz(A, T).reshape(-1, 2))[0].reshape(A.shape); j = np.maximum(1, np.argmax(d >= R0, 1)); i = np.arange(len(j)); lo, hi, d0, d1 = T[i, j-1], T[i, j], d[i, j-1], d[i, j]
            y = lo+(hi-lo)*np.clip((R0-d0)/np.maximum(d1-d0, 1e-12), 0, 1)
            s._tb[a] = y
        return s._tb[a]

    def tc(s, m, t): return s._tc(np.stack([np.clip(m, -s.uzat, 1+s.uzat), np.broadcast_to(np.clip(t, s._s[0], s._s[-1]), np.shape(m))], -1))

    def X(s, m, f, t):
        """kanal -> parça koordinatı"""
        m, f, t = np.broadcast_arrays(np.asarray(m, float), f, t); q = s.rz(m, t); a = s.tc(m, t)+f; return np.stack([q[..., 0]*np.cos(a), q[..., 0]*np.sin(a), q[..., 1]], -1)

    def ters(s, P, tur=40):
        """parça -> kanal (m, f, s); Newton, göbek/uç arası düzgün eşleme"""
        P = np.asarray(P, float); q = np.stack([np.hypot(P[..., 0], P[..., 1]), P[..., 2]], -1); sh = q.shape[:-1]; q = q.reshape(-1, 2)
        if not hasattr(s, '_kd'):
            from scipy.spatial import cKDTree
            a, b = np.meshgrid(np.linspace(-s.uzat, 1+s.uzat, 160), np.linspace(-.3, 4.5, 150), indexing='ij'); s._ab = np.c_[a.ravel(), b.ravel()]; s._kd = cKDTree(s.rz(a.ravel(), b.ravel()))
        x = s._ab[s._kd.query(q)[1]].copy()
        for _ in range(12):
            e = 1e-4; f0 = s.rz(x[:, 0], x[:, 1]); J1 = (s.rz(x[:, 0]+e, x[:, 1])-f0)/e; J2 = (s.rz(x[:, 0], x[:, 1]+e)-f0)/e; g = q-f0; D = J1[:, 0]*J2[:, 1]-J1[:, 1]*J2[:, 0]; D = np.where(abs(D) < 1e-9, 1e-9, D)
            x[:, 0] += np.clip((g[:, 0]*J2[:, 1]-g[:, 1]*J2[:, 0])/D, -.05, .05); x[:, 1] += np.clip((J1[:, 0]*g[:, 1]-J1[:, 1]*g[:, 0])/D, -.2, .2)
        x = x.reshape(sh+(2,)); f = np.arctan2(P[..., 1], P[..., 0])-s.tc(x[..., 0], x[..., 1]); return x[..., 0], (f+np.pi) % (2*np.pi)-np.pi, x[..., 1]

    def _orta(s):
        """ana kanadın orta çizgisi teta(m,s): halka üzerinde kanat içi aralığın ortası"""
        s._s = np.array([.06, .25, .45, .65, .85, .97]); M = np.linspace(0, 1, 241); n = 1440; T = np.arange(n)*s.p/n; Z = np.full((len(M), len(s._s)), np.nan)
        for j, t in enumerate(s._s):
            q = s.rz(M, np.full(len(M), t)); P = np.stack([q[:, None, 0]*np.cos(T), q[:, None, 0]*np.sin(T), np.repeat(q[:, None, 1], n, 1)], -1); d, _, I = s.ag.yakin(P.reshape(-1, 3)); ic = (d < 0).reshape(len(M), n)
            iz = None                                                              # ana kanadı girişten çıkışa izle (ara kanada atlama)
            for i in range(len(M)):
                k = ic[i]
                if not k.any() or k.all(): continue
                b = np.flatnonzero(~k)[0]; kk = np.roll(k, -b); d1 = np.diff(np.r_[0, kk.astype(int), 0]); a, c = np.flatnonzero(d1 == 1), np.flatnonzero(d1 == -1); o = ((a+c-1)/2+b)*s.p/n
                if iz is None:
                    if len(o) > 1: o = o[[np.argmax(c-a)]]
                    iz = [i, o[0], 0.]
                g = iz[1]+iz[2]*(i-iz[0]); u = (o-g+s.p/2) % s.p-s.p/2; e = np.argmin(abs(u))
                if abs(u[e]) > .2*s.p: continue
                Z[i, j] = g+u[e]
                if i > iz[0]: iz = [i, Z[i, j], .7*iz[2]+.3*(Z[i, j]-iz[1])/(i-iz[0])]
        s.aralik = []; TC = np.empty((400, len(s._s))); once = None
        for j in range(len(s._s)):
            k = np.flatnonzero(np.isfinite(Z[:, j])); z = Z[k, j]; m = M[k]; s.aralik.append((m[0], m[-1])); pay = max(2, int(.02*len(k))); m, z = m[pay:-pay], z[pay:-pay]
            sp = UnivariateSpline(m, z, k=4, s=len(m)*(2e-3)**2); e = np.linspace(m[0], m[-1], 300); y = sp(e); g = sp.derivative()
            x = s._M; v = np.interp(x, e, y); a = x < m[0]; v[a] = y[0]+(x[a]-m[0])*g(m[0]); a = x > m[-1]; v[a] = y[-1]+(x[a]-m[-1])*g(m[-1])
            o = v[200] if once is None else once; v += s.p*np.round((o-v[200])/s.p); once = v[200]; TC[:, j] = gaussian_filter1d(v, 4)
        s._tc = RegularGridInterpolator((s._M, s._s), TC, bounds_error=False, fill_value=None)


def _sik(ag, ad):
    """yüzün üçgenlerinden sık (r,z) örneği"""
    T = ag.T[ag.etiket[ag.Y] == ad]; r = np.random.default_rng(0); w = np.linalg.norm(np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]), axis=1); j = r.choice(len(T), 60000, p=w/w.sum()); u, v = r.random((2, 60000)); k = u+v > 1; u[k], v[k] = 1-u[k], 1-v[k]      # alana göre: büyük üçgen seyrek kalmasın
    P = np.vstack([T.reshape(-1, 3), T[j, 0]+u[:, None]*(T[j, 1]-T[j, 0])+v[:, None]*(T[j, 2]-T[j, 0])]); return np.c_[np.hypot(P[:, 0], P[:, 1]), P[:, 2]]


def _uzakta(c, m):
    n = len(c)-1
    if m < 0: return c[0]+(c[0]-c[20])*(-m*n/20)
    if m > 1: return c[-1]+(c[-1]-c[-21])*((m-1)*n/20)
    x = m*n; i = min(int(x), n-1); return c[i]+(c[i+1]-c[i])*(x-i)
