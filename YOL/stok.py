"""İşleme sırasındaki malzeme: bir dilimlik nokta ızgarası. Boşta giden kesme hareketlerini bulmak ve bağlantıyı sınamak içindir
(güvenlik kararı bağımsız doğrulayıcınındır)."""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _gez(P, A, pr, G, o, h, S, sil, ince):
    """her poz için takımın (ince kadar daraltılmış) içindeki dolu nokta sayısı; sil=1 ise boşaltır"""
    N = len(P); say = np.zeros(N, np.int64); L = pr[-1, 0]; rm = pr[:, 1].max()+max(0., -ince); nx, ny, nz = G.shape; q = np.empty(3); a = np.empty(3)
    for i in range(N):
        for k in range(S):
            c, s = np.cos(2*np.pi*k/S), np.sin(2*np.pi*k/S); q[0] = c*P[i, 0]-s*P[i, 1]; q[1] = s*P[i, 0]+c*P[i, 1]; q[2] = P[i, 2]; a[0] = c*A[i, 0]-s*A[i, 1]; a[1] = s*A[i, 0]+c*A[i, 1]; a[2] = A[i, 2]
            lo0 = int(np.ceil((min(q[0], q[0]+L*a[0])-rm-o[0])/h)); hi0 = int((max(q[0], q[0]+L*a[0])+rm-o[0])/h); lo1 = int(np.ceil((min(q[1], q[1]+L*a[1])-rm-o[1])/h)); hi1 = int((max(q[1], q[1]+L*a[1])+rm-o[1])/h)
            if hi0 < 0 or hi1 < 0 or lo0 >= nx or lo1 >= ny: continue
            for x in range(max(lo0, 0), min(hi0, nx-1)+1):
                X = o[0]+x*h-q[0]
                for y in range(max(lo1, 0), min(hi1, ny-1)+1):
                    Y = o[1]+y*h-q[1]; u = X*a[0]+Y*a[1]                                 # sütunda eksene yakın z aralığı
                    if abs(a[2]) > .05: z1 = q[2]+(0-u)/a[2]; z2 = q[2]+(L-u)/a[2]; zl, zh = min(z1, z2), max(z1, z2)
                    else: zl, zh = q[2]-1e3, q[2]+1e3
                    zl = max(zl, min(q[2], q[2]+L*a[2])-rm); zh = min(zh, max(q[2], q[2]+L*a[2])+rm)
                    for z in range(max(0, int(np.ceil((zl-o[2])/h))), min(nz-1, int((zh-o[2])/h))+1):
                        if not G[x, y, z]: continue
                        Z = o[2]+z*h-q[2]; t = u+Z*a[2]
                        if t < 0 or t > L: continue
                        d = X*X+Y*Y+Z*Z-t*t; j = 1
                        while pr[j, 0] < t: j += 1
                        r = pr[j-1, 1]+(pr[j, 1]-pr[j-1, 1])*(t-pr[j-1, 0])/max(pr[j, 0]-pr[j-1, 0], 1e-12)-ince
                        if r > 0 and d < r*r:
                            say[i] += 1
                            if sil: G[x, y, z] = 0
    return say


@njit(cache=True)
def _sutun(q0, q1, q2, a0, a1, a2, pr, L, rm, ince, G, o, h, sil):
    """tek poz: takımın içindeki dolu nokta sayısı; her sütunda yalnız eksene rm'den yakın aralık gezilir (_gez ile aynı sonuç)"""
    nx, ny, nz = G.shape; say = 0; s2 = 1-a2*a2; zb = min(q2, q2+L*a2)-rm; zt = max(q2, q2+L*a2)+rm
    lo0 = int(np.ceil((min(q0, q0+L*a0)-rm-o[0])/h)); hi0 = int((max(q0, q0+L*a0)+rm-o[0])/h); lo1 = int(np.ceil((min(q1, q1+L*a1)-rm-o[1])/h)); hi1 = int((max(q1, q1+L*a1)+rm-o[1])/h)
    if hi0 < 0 or hi1 < 0 or lo0 >= nx or lo1 >= ny: return 0
    for x in range(max(lo0, 0), min(hi0, nx-1)+1):
        X = o[0]+x*h-q0
        for y in range(max(lo1, 0), min(hi1, ny-1)+1):
            Y = o[1]+y*h-q1; u = X*a0+Y*a1; zl, zh = zb, zt
            if s2 > 1e-6:
                w = X*X+Y*Y-u*u-rm*rm; k = u*a2; D = k*k-s2*w
                if D < 0: continue
                D = np.sqrt(D); zl = max(zl, q2+(k-D)/s2-1e-6); zh = min(zh, q2+(k+D)/s2+1e-6)
            elif X*X+Y*Y > rm*rm*1.01+1.: continue
            for z in range(max(0, int(np.ceil((zl-o[2])/h))), min(nz-1, int(np.floor((zh-o[2])/h)))+1):
                if not G[x, y, z]: continue
                Z = o[2]+z*h-q2; t = u+Z*a2
                if t < 0 or t > L: continue
                d = X*X+Y*Y+Z*Z-t*t; j = 1
                while pr[j, 0] < t: j += 1
                r = pr[j-1, 1]+(pr[j, 1]-pr[j-1, 1])*(t-pr[j-1, 0])/max(pr[j, 0]-pr[j-1, 0], 1e-12)-ince
                if r > 0 and d < r*r:
                    say += 1
                    if sil: G[x, y, z] = 0
    return say


@njit(parallel=True, cache=True)
def _sayp(P, A, pr, G, o, h, ince):
    """_gez(sil=0), bütün çekirdeklerle"""
    N = len(P); say = np.zeros(N, np.int64); L = pr[-1, 0]; rm = pr[:, 1].max()+max(0., -ince)
    for i in prange(N): say[i] = _sutun(P[i, 0], P[i, 1], P[i, 2], A[i, 0], A[i, 1], A[i, 2], pr, L, rm, ince, G, o, h, 0)
    return say


@njit(parallel=True, cache=True)
def _silp(P, A, pr, G, o, h, S):
    """1..S-1. kopyaları boşaltır. Çekirdekler yalnız 0 yazar, sıra sonucu değiştirmez"""
    N = len(P); L = pr[-1, 0]; rm = pr[:, 1].max(); M = (N+31)//32
    for b in prange(M*(S-1)):
        k = b//M+1; m = b % M; c, s = np.cos(2*np.pi*k/S), np.sin(2*np.pi*k/S)
        for i in range(m*32, min(N, m*32+32)): _sutun(c*P[i, 0]-s*P[i, 1], s*P[i, 0]+c*P[i, 1], P[i, 2], c*A[i, 0]-s*A[i, 1], s*A[i, 0]+c*A[i, 1], A[i, 2], pr, L, rm, 0., G, o, h, 1)


HUCRE = 4e8                                            # most stock cells (1 byte each); a large wheel gets coarser cells


class Stok:
    """Bütün parça. İşlem sürerken yalnız ilk kopyanın kestiği boşaltılır (komşu kanallar dolu kalır); işlem bitince öteki kopyalar da işlenir."""
    def __init__(s, al, profil, S, h=.25):
        R = max(p[0] for p in profil); z0, z1 = min(p[1] for p in profil), max(p[1] for p in profil); h = max(h, round((4*R*R*(z1-z0)/HUCRE)**(1/3), 3)); s.S, s.h = S, h; s.o = np.array([-R, -R, z0]); n = [int(2*R/h)+2]*2+[int((z1-z0)/h)+2]
        X, Y = np.meshgrid(*[s.o[i]+np.arange(n[i])*h for i in (0, 1)], indexing='ij'); X, Y = X.ravel(), Y.ravel(); r = np.hypot(X, Y); p = np.array(profil, float); q = np.roll(p, -1, 0); s.G = np.zeros(n, np.uint8); s.is_ = []       # yalnız kalkacak malzeme; kat kat, bellek taşmasın
        for k in range(n[2]):
            z = z0+k*h; c = (p[:, 1] > z) != (q[:, 1] > z); kes = np.sort(p[c, 0]+(q[c, 0]-p[c, 0])*(z-p[c, 1])/(q[c, 1]-p[c, 1])); g = (len(kes)-np.searchsorted(kes, r, side='right')) % 2 == 1; i = np.flatnonzero(g)
            if len(i): g[i[al(np.c_[X[i], Y[i], 0*i+z]) <= 0]] = False; s.G[:, :, k] = g.reshape(n[:2])

    def islem_bitti(s):
        for U, A, pr in s.is_:
            if s.S > 1: _silp(np.ascontiguousarray(U), np.ascontiguousarray(A), pr, s.G, s.o, s.h, s.S)
        s.is_ = []

    def pr(s, tk, boy=None): p = tk.prof; L = min(boy or tk.L, tk.cikma); k = p[:, 0] < L; return np.ascontiguousarray(np.vstack([p[k], [L, np.interp(L, *p.T)]]))

    def kes(s, U, A, tk): s.is_.append((U, A, s.pr(tk))); return _gez(np.ascontiguousarray(U), np.ascontiguousarray(A), s.pr(tk), s.G, s.o, s.h, 1, 1, 0.)

    def dokunur(s, U, A, tk, ince=.05):
        if ince < 0:                                                                   # şişirilmiş sınama uç ALTINI da kapsar
            g = -ince; p = s.pr(tk, tk.cikma-.01); p = np.vstack([[0, p[0, 1]], np.c_[p[:, 0]+g, p[:, 1]]]); return _sayp(np.ascontiguousarray(U-g*np.asarray(A)), np.ascontiguousarray(A), np.ascontiguousarray(p), s.G, s.o, s.h, ince)
        return _sayp(np.ascontiguousarray(U), np.ascontiguousarray(A), s.pr(tk, tk.cikma-.01), s.G, s.o, s.h, ince)

    def govde(s, U, A, tk):
        """boyun+sap+tutucu (kesmeyen kısım) malzemeye değiyor mu"""
        p = tk.prof; q = np.vstack([[0, -1.], [tk.L, -1.], [tk.L+1e-6, np.interp(tk.L, *p.T)], p[p[:, 0] > tk.L+1e-6]]); U, A = np.ascontiguousarray(U, dtype=float), np.ascontiguousarray(A, dtype=float); c = float(tk.cikma); k = np.flatnonzero(np.abs(q[:, 0]-c) < 1e-9)[-1]; a, b = np.ascontiguousarray(q[:k]), np.ascontiguousarray(q[k:]-[c, 0.])      # ince sap ve kalın tutucu ayrı taranır: sap için geniş kutu gezilmez
        return _sayp(U, A, a, s.G, s.o, s.h, -.3)+_sayp(np.ascontiguousarray(U+A*c), A, b, s.G, s.o, s.h, -.3)

    def hacim(s): return float(s.G.sum()*s.h**3)
