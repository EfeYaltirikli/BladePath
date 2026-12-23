"""Takım ekseni alanı: kanal koordinatlarında (m, f, t) düzgün değişen yön. Her düğümde ~900 yön denenir, bütün takım (ağız+sap+tutucu)
parçaya ve bağlamaya karşı ölçülür; sonra komşularla uyumlu yön seçilir (ICM) ve yumuşatılır. Yönler yerel (er, et, ez) bileşenlidir."""
import numpy as np
from numba import njit, prange
import zones
from alan import oku1, _yakin


def yonler(n=900, bmax=110.):
    i = np.arange(n)+.5; z = 1-(1-np.cos(np.radians(bmax)))*i/n; a = np.pi*(1+5**.5)*i; r = np.sqrt(1-z*z); return np.c_[r*np.cos(a), r*np.sin(a), z]


def kanat_normali(k, P, R0):
    """en yakın KANAT yüzeyinin normali, etkisi (kanada değiyorsa 1, 1,5 mm uzakta 0) ve o noktada istenen açı aralığı (zones.py; Efe: yanakla kes, uçla değil)"""
    d, Q, I = k.agk.yakin(P); n = (P-Q)/np.maximum(np.linalg.norm(P-Q, axis=1), 1e-9)[:, None]; lo, hi = zones.limits(getattr(k, 'bolge', None), k, Q, k.agk.et(I) == 'kanat_kenari', getattr(k, 'yarim', False), n); return n, np.clip(1-(np.abs(d)-R0)/1.5, 0, 1), lo, hi


def yatma_maliyeti(sb, w, lo, hi, g=5.):
    b = np.degrees(np.arcsin(np.clip(sb, -1, 1))); return g*w*(np.clip((b-hi)/30, 0, 2.5)**2+np.clip((lo-b)/np.maximum(lo, 3.), 0, 2)**2)


class Baglama:
    """dönel yasak hacimler: (r,z) çokgenlerine işaretli uzaklık ızgarası"""
    def __init__(s, cok, h=.25, Rm=130., z0=-130., z1=190.):
        from matplotlib.path import Path
        q = np.vstack([np.asarray(c, float) for c in cok]); Rm = max(Rm, q[:, 0].max()+60.); z0 = min(z0, q[:, 1].min()-30.); z1 = max(z1, q[:, 1].max()+60.)      # ızgara dışındaki nokta kenardaki değeri okur: engelin çevresinde pay kalmalı (büyük çark)
        r = np.arange(0, Rm+h, h); z = np.arange(z0, z1+h, h); A, B = np.meshgrid(r, z, indexing='ij'); P = np.c_[A.ravel(), B.ravel()]; D = np.full(len(P), 1e3)
        for c in cok:
            c = np.asarray(c, float); d = np.full(len(P), 1e3)
            for a, b in zip(c, np.roll(c, -1, 0)):
                v = b-a; t = np.clip(((P-a) @ v)/max(v @ v, 1e-12), 0, 1); d = np.minimum(d, np.linalg.norm(P-a-t[:, None]*v, axis=1))
            d[Path(c).contains_points(P)] *= -1; D = np.minimum(D, d)
        s.p = (D.reshape(A.shape).astype(np.float32), 0., z0, h)


@njit(cache=True)
def bag1(x, y, z, B, r0, z0, h):
    r = np.sqrt(x*x+y*y); fr, fz = min(max((r-r0)/h, 0.), B.shape[0]-1.001), min(max((z-z0)/h, 0.), B.shape[1]-1.001); i, j = int(fr), int(fz); u, v = fr-i, fz-j
    return (B[i, j]*(1-v)+B[i, j+1]*v)*(1-u)+(B[i+1, j]*(1-v)+B[i+1, j+1]*v)*u


@njit(cache=True)
def bosluk1(cx, cy, cz, dx, dy, dz, gov, uc, R, pay, G, o, h, dil, Rd, z0, z1, B, br, bz, bh, dur, ks=1.):
    """ks: kesen ağzın + boşluğu bu kadar büyük sayılır (yön ararken: ağız kanada yakın olabilir, uzaklaşmak ödüllendirilmez). (cx,cy,cz): uçtan R yukarıdaki eksen noktası. Döner: gövde boşluğu (istenen paylar düşülmüş), kesici uç boşluğu."""
    e = 1e9
    for i in range(len(gov)):
        t = gov[i, 0]-R; x, y, z = cx+t*dx, cy+t*dy, cz+t*dz; r = gov[i, 1]; k = int(gov[i, 2])
        v = oku1(x, y, z, G, o, h, dil, Rd, z0, z1)-r-pay[k]
        if k == 0 and v > 0: v *= ks
        e = min(e, v, bag1(x, y, z, B, br, bz, bh)-r-1.05)
        if e < dur: return e, -9.
    u = 1e9
    for i in range(len(uc)):
        if uc[i, 1] == 0: u = min(u, oku1(cx, cy, cz, G, o, h, dil, Rd, z0, z1)-uc[i, 2], bag1(cx, cy, cz, B, br, bz, bh)-uc[i, 2]-1.05)
        else:
            if abs(dz) < .9: ax, ay, az = -dy, dx, 0.
            else: ax, ay, az = 0., -dz, dy
            n = np.sqrt(ax*ax+ay*ay+az*az); ax /= n; ay /= n; az /= n; bx, by, bz_ = dy*az-dz*ay, dz*ax-dx*az, dx*ay-dy*ax; N = max(8, int(2*np.pi*uc[i, 1]/.35))
            for q in range(N):
                c, s = uc[i, 1]*np.cos(2*np.pi*q/N), uc[i, 1]*np.sin(2*np.pi*q/N); x, y, z = cx+c*ax+s*bx, cy+c*ay+s*by, cz+c*az+s*bz_
                u = min(u, oku1(x, y, z, G, o, h, dil, Rd, z0, z1)-uc[i, 2], bag1(x, y, z, B, br, bz, bh)-uc[i, 2]-1.05)
    return e, u


@njit(parallel=True, cache=True)
def bosluk(C, D, gov, uc, R, pay, A, B):
    G, o, h, dil, Rd, z0, z1 = A; b, br, bz, bh = B; N = len(C); E = np.empty((N, 2))
    for i in prange(N): E[i, 0], E[i, 1] = bosluk1(C[i, 0], C[i, 1], C[i, 2], D[i, 0], D[i, 1], D[i, 2], gov, uc, R, pay, G, o, h, dil, Rd, z0, z1, b, br, bz, bh, -1e9)
    return E


@njit(parallel=True, cache=True)
def _tara(C, TT, Y, gov, uc, R, pay, A, B, ucpay, dur=-1.):
    """her düğüm x her yön: boşluk"""
    G, o, h, dil, Rd, z0, z1 = A; b, br, bz, bh = B; N, M = len(C), len(Y); E = np.empty((N, M), np.float32)
    for i in prange(N):
        c, s = np.cos(TT[i]), np.sin(TT[i])
        for j in range(M):
            e, u = bosluk1(C[i, 0], C[i, 1], C[i, 2], c*Y[j, 0]-s*Y[j, 1], s*Y[j, 0]+c*Y[j, 1], Y[j, 2], gov, uc, R, pay, G, o, h, dil, Rd, z0, z1, b, br, bz, bh, dur, 15.)
            E[i, j] = min(e, u-ucpay if len(uc) > 1 else 1e9)
    return E


@njit(parallel=True, cache=True)
def ilk_gecerli(C, D, Y, gov, uc, R, pay, A, B, ucpay, hedef):
    """şimdiki yöne en yakın, boşluğu >= hedef olan yön; yoksa en boş olanı"""
    G, o, h, dil, Rd, z0, z1 = A; b, br, bz, bh = B; N = len(C); S = np.empty((N, 3)); up = ucpay if len(uc) > 1 else -1e9
    for i in prange(N):
        n = np.argsort(-(Y[:, 0]*D[i, 0]+Y[:, 1]*D[i, 1]+Y[:, 2]*D[i, 2])); en = -1e30; k = n[0]
        for j in n:
            e, u = bosluk1(C[i, 0], C[i, 1], C[i, 2], Y[j, 0], Y[j, 1], Y[j, 2], gov, uc, R, pay, G, o, h, dil, Rd, z0, z1, b, br, bz, bh, min(hedef, max(en, -1.)))
            if u == -9.: continue
            e = min(e, u-up)
            if e > en: en = e; k = j
            if e >= hedef: break
        S[i] = Y[k]
    return S


@njit(parallel=True, cache=True)
def _tara2(C, Y, gov, uc, R, pay, A, B, ucpay, dur):
    """_tara gibi, ama her noktanın kendi yön listesi var: Y (n,M,3)"""
    G, o, h, dil, Rd, z0, z1 = A; b, br, bz, bh = B; n, M = Y.shape[:2]; E = np.empty((n, M))
    for i in prange(n):
        for j in range(M): e, u = bosluk1(C[i, 0], C[i, 1], C[i, 2], Y[i, j, 0], Y[i, j, 1], Y[i, j, 2], gov, uc, R, pay, G, o, h, dil, Rd, z0, z1, b, br, bz, bh, dur, 15.); E[i, j] = min(e, u-ucpay if len(uc) > 1 else 1e9)
    return E


def koni(D, acilar):
    """her yönün çevresinde ince yön demeti: (n, K, 3)"""
    k = np.where(abs(D[:, 2:3]) < .9, np.array([[0, 0, 1.]]), np.array([[1., 0, 0]])); a = np.cross(D, k); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(D, a); L = [D[:, None]]
    for w in acilar:
        q = max(6, int(np.ceil(2*np.pi*w/max(acilar[0], np.radians(1.5))))); t = 2*np.pi*np.arange(q)/q; L.append(np.cos(w)*D[:, None]+np.sin(w)*(np.cos(t)[None, :, None]*a[:, None]+np.sin(t)[None, :, None]*b[:, None]))
    return np.concatenate(L, 1)


@njit(cache=True)
def dp_yon(E, Y, ds, d0, d1, ref, hedef, al, yat, rg=.3):
    """kısa pencerede en az dönen, çarpışmasız yön dizisi (Viterbi). Y (n,M,3). Her adımda yalnız geçerli yönler (yoksa en az çarpan 25 yön) aday olur"""
    n, M = E.shape; ge = np.zeros((n, M), np.int32); once = np.empty(0, np.int64); co = np.empty(0)
    for i in range(n):
        w = np.flatnonzero(E[i] >= 0)
        if len(w) == 0: w = np.argsort(-E[i])[:25]
        c = np.empty(len(w))
        for a in range(len(w)):
            j = w[a]; e = E[i, j]; y0, y1, y2 = Y[i, j, 0], Y[i, j, 1], Y[i, j, 2]
            if i == 0: v = al*(2-2*(y0*d0[0]+y1*d0[1]+y2*d0[2]))/ds[0]
            else:
                v = 1e30; k = 0
                for b in range(len(once)):
                    q = once[b]; g = co[b]+al*(2-2*(Y[i-1, q, 0]*y0+Y[i-1, q, 1]*y1+Y[i-1, q, 2]*y2))/ds[i]
                    if g < v: v = g; k = q
                ge[i, j] = k
            c[a] = v+((1e4*(1+min(-e, 1.)) if e < 0 else 2*max(0., 1-e/hedef)**2)+rg*(1-(y0*ref[i, 0]+y1*ref[i, 1]+y2*ref[i, 2]))+yat[i, j])*ds[i]
        once = w; co = c
    for b in range(len(once)): q = once[b]; co[b] += al*(2-2*(Y[n-1, q, 0]*d1[0]+Y[n-1, q, 1]*d1[1]+Y[n-1, q, 2]*d1[2]))/ds[n-1]
    s = np.empty(n, np.int64); s[n-1] = once[np.argmin(co)]
    for i in range(n-1, 0, -1): s[i-1] = ge[i, s[i]]
    return s


@njit(parallel=True, cache=True)
def _icm(E, Y, sec, sh, lam, tek):
    nm, nf, nt = sh; yeni = sec.copy()
    for a in prange(nm*nf*nt):
        k = a % nt; j = (a//nt) % nf; i = a//(nt*nf)
        if (i+j+k) % 2 != tek: continue
        gx = gy = gz = w = 0.
        for di, dj, dk, l in ((1, 0, 0, lam[0]), (-1, 0, 0, lam[0]), (0, 1, 0, lam[1]), (0, -1, 0, lam[1]), (0, 0, 1, lam[2]), (0, 0, -1, lam[2])):
            u, v, t = i+di, (j+dj) % nf, k+dk
            if u < 0 or u >= nm or t < 0 or t >= nt: continue
            q = sec[(u*nf+v)*nt+t]; gx += l*Y[q, 0]; gy += l*Y[q, 1]; gz += l*Y[q, 2]; w += l
        en = 1e30; b = 0
        for q in range(len(Y)):
            c = E[a, q]+2*(w-(gx*Y[q, 0]+gy*Y[q, 1]+gz*Y[q, 2]))
            if c < en: en = c; b = q
        yeni[a] = b
    return yeni


@njit(parallel=True, cache=True)
def kesin(C, D, gov, uc, R, pay, ag, B, ust, zarf, A):
    """KESİN uzaklıkla: [gövde boşluğu, kesici uç boşluğu, bağlama boşluğu (1,05 düşülmüş)]. Izgara yalnız 'ust' sınırından kesinlikle uzak küreleri atlar (hız); sonuç aynıdır"""
    G, o, h, dil, Rd, gz0, gz1 = A; guv = 1.75*h+.05; T, lo, hi, n, yn, kn, vn = ag; b, br, bz, bh = B; N = len(C); E = np.empty((N, 3))
    for q in prange((N+63)//64):
        yg = np.empty(128, np.int64); dy = np.empty(128); p = np.empty(3); vb = np.empty(len(gov))
        for i in range(q*64, min(N, q*64+64)):
            e = 1e9; f = 1e9; u = 1e9; dx, dy_, dz = D[i, 0], D[i, 1], D[i, 2]
            k0 = -1; v0 = 1e30
            for j in range(len(gov)):
                t = gov[j, 0]-R; x, y, z = C[i, 0]+t*dx, C[i, 1]+t*dy_, C[i, 2]+t*dz; f = min(f, bag1(x, y, z, b, br, bz, bh)-gov[j, 1]-1.05); vb[j] = oku1(x, y, z, G, o, h, dil, Rd, gz0, gz1)-gov[j, 1]-pay[int(gov[j, 2])]
                if vb[j] < v0: v0 = vb[j]; k0 = j
            for m_ in range(-1, len(gov)):                                              # önce ızgaraya göre en yakın küre; ondan yakın OLAMAYACAK küreler atlanır (en küçük değer değişmez)
                j = k0 if m_ < 0 else m_
                if j < 0 or (m_ >= 0 and j == k0): continue
                e = min(e, ust)
                if vb[j]-guv >= e: continue
                t = gov[j, 0]-R; p[0] = C[i, 0]+t*dx; p[1] = C[i, 1]+t*dy_; p[2] = C[i, 2]+t*dz; r = gov[j, 1]+pay[int(gov[j, 2])]; sn = r+(e+1e-9 if e > 0 and vb[j]+r > guv else ust)
                u_ = _yakin(p, T, lo, hi, n, yn, kn, vn, sn**2, yg, dy)[0]
                if u_ < 0 and (p[0]*p[0]+p[1]*p[1] > zarf[0] or p[2] < zarf[1] or p[2] > zarf[2]): u_ = -u_      # dönel zarfın dışındaki nokta malzeme içinde olamaz
                e = min(e, u_-r)
            for j in range(len(uc)):
                if abs(dz) < .9: ax, ay, az = -dy_, dx, 0.
                else: ax, ay, az = 0., -dz, dy_
                m = np.sqrt(ax*ax+ay*ay+az*az); ax /= m; ay /= m; az /= m; bx, by, bz_ = dy_*az-dz*ay, dz*ax-dx*az, dx*ay-dy_*ax; M = 1 if uc[j, 1] == 0 else max(12, int(2*np.pi*uc[j, 1]/.2))
                for k in range(M):
                    c, s = uc[j, 1]*np.cos(2*np.pi*k/M), uc[j, 1]*np.sin(2*np.pi*k/M); p[0] = C[i, 0]+c*ax+s*bx; p[1] = C[i, 1]+c*ay+s*by; p[2] = C[i, 2]+c*az+s*bz_
                    u_ = _yakin(p, T, lo, hi, n, yn, kn, vn, (uc[j, 2]+ust)**2, yg, dy)[0]
                    if u_ < 0 and (p[0]*p[0]+p[1]*p[1] > zarf[0] or p[2] < zarf[1] or p[2] > zarf[2]): u_ = -u_
                    u = min(u, u_-uc[j, 2]); f = min(f, bag1(p[0], p[1], p[2], b, br, bz, bh)-uc[j, 2]-1.05)
            E[i, 0] = e; E[i, 1] = u; E[i, 2] = f
    return E


class Eksen:
    def __init__(s, k, al, tk, pay, bag, tmax=1.15, n=(45, 24, 10), hedef=1.2, mr=(-.45, 1.45), onc=8., lam=(3., 3., 3.), bmax=110.):
        s.k, s.al, s.tk, s.pay_, s.bag, s.mr, s.tmax = k, al, tk, pay, bag, mr, tmax; nm, nf, nt = s.n = n; s.R0 = tk.R+pay; s.pg, s.pk = tk.paylar(pay)
        s.bmax = bmax; s._g = (hedef, onc, lam); s.M = np.linspace(*mr, nm)

    def __getattr__(s, ad):
        """yön alanı pahalıdır (10-30 sn) ve yalnız onu gerçekten kullanan işlem için hesaplanır; merkeze bakan eksen kuralında gerekmez"""
        if ad in ('D', 'E', 'C', 'Y', 'F', 'T', 'hicyok', 'olmaz', 'maliyet', 'sec') and '_g' in s.__dict__: s._hesapla(); return s.__dict__[ad]
        raise AttributeError(ad)

    def _hesapla(s):
        k, al, tk, pay, bag, mr, tmax, bmax = s.k, s.al, s.tk, s.pay_, s.bag, s.mr, s.tmax, s.bmax; nm, nf, nt = n = s.n; hedef, onc, lam = s._g
        s.M = np.linspace(*mr, nm); s.F = np.arange(nf)*k.p/nf; s.T = np.linspace(0, 1, nt)**1.5*tmax; A, F, T = np.meshgrid(s.M, s.F, s.T, indexing='ij')
        P = k.X(A, F, s.kat(A, T)).reshape(-1, 3); P = it(k.ag, P, s.R0); s.C = P; s.bmax = bmax; s.Y = yonler(900, bmax); tt = np.arctan2(P[:, 1], P[:, 0])
        s.E = _tara(P, tt, s.Y, tk.govk, tk.uc, tk.R, s.pg, al.p, bag.p, pay); e = s.E
        hy = e.max(1, keepdims=True) < 0; c = np.where(hy, np.minimum(-e, 1), np.where(e < 0, 60+400*np.minimum(-e, 1), 6*np.clip(1-e/hedef, 0, 1)**2)).astype(np.float64)
        b = np.degrees(np.arccos(np.clip(s.Y[:, 2], -1, 1))); c += 3*np.clip(1-b/onc, 0, 1)**2+2*np.clip((b-85)/25, 0, 1)**2             # tekillik konisi ve aşırı yatma
        q = P[:, None]*0; hn = s.gobek_normali(A.ravel()); lead = hn @ np.c_[s.Y[:, 0], s.Y[:, 2]].T; c += (1.5*np.clip((lead-np.cos(np.radians(12)))/(1-np.cos(np.radians(12))), 0, 1))*(T.ravel() < .15)[:, None]    # tabanda küre ucuyla (hız 0) kesme
        if tk.kure: nk, w, lo, hi = kanat_normali(k, P, s.R0); nk = s.dunya(nk, -tt); c += yatma_maliyeti(nk @ s.Y.T, w[:, None], lo[:, None], hi[:, None])
        s.maliyet = c; sec = c.argmin(1)
        for la in (.02, .06, .2, .5, 1., 1., 1.):
            for _ in range(12):
                for t in (0, 1): sec = _icm(c, s.Y, sec, n, tuple(la*q for q in lam), t)
        D = s.dunya(s.Y[sec], tt); y = koni(D, np.radians([2, 4, 6.5])); g = _tara2(np.ascontiguousarray(P), y, tk.govk, tk.uc, tk.R, s.pg, al.p, bag.p, pay, -1.); g[y[..., 2] < np.cos(np.radians(bmax))] = -5.; q = (np.minimum(g, .25)-.02*np.degrees(np.arccos(np.clip((y*D[:, None]).sum(-1), -1, 1)))/4).argmax(1); D = y[np.arange(len(q)), q]; D = s.dunya(D, -tt)      # ızgara yönleri kaba (6°): çevresinde ince ara
        s.sec = sec; D = D.reshape(nm, nf, nt, 3); s.olmaz = (e[np.arange(len(e)), sec] < 0).reshape(n); s.hicyok = (e.max(1) < 0).reshape(n)
        for _ in range(3):                                                            # yumuşat, boşluğu bozan düğümü geri al
            g = D.copy(); g[1:-1] += .5*(D[2:]+D[:-2]); g += .5*(np.roll(D, 1, 1)+np.roll(D, -1, 1)); g[:, :, 1:-1] += .5*(D[:, :, 2:]+D[:, :, :-2]); g /= np.linalg.norm(g, axis=-1, keepdims=True)
            y = s.olc(P, s.dunya(g.reshape(-1, 3), tt))[:, 0].reshape(n); o = s.olc(P, s.dunya(D.reshape(-1, 3), tt))[:, 0].reshape(n); kotu = (y < .1) & (y < o); g[kotu] = D[kotu]; D = g
        s.D = np.concatenate([D, D[:, :1]], 1)

    def kat(s, m, t):
        """t: 0 = göbekten R0 uzaktaki kat, 1 = kanat ucu -> s"""
        a = s.dip(m); return a+(1-a)*t

    def dip(s, m): return np.minimum(np.interp(m, s.k._M, s.k.taban(s.R0)), .95)

    def gobek_normali(s, m):
        a, b = s.k.rz(m+1e-3, 0*m), s.k.rz(m-1e-3, 0*m); d = a-b; d /= np.linalg.norm(d, axis=-1, keepdims=True); n = np.stack([-d[..., 1], d[..., 0]], -1); u = s.k.rz(m, 0*m+1)-s.k.rz(m, 0*m); return n*np.sign((n*u).sum(-1, keepdims=True))

    @staticmethod
    def dunya(d, tt): c, q = np.cos(tt), np.sin(tt); return np.stack([c*d[..., 0]-q*d[..., 1], q*d[..., 0]+c*d[..., 1], d[..., 2]], -1)

    def olc(s, C, D): return bosluk(np.ascontiguousarray(C, dtype=float).reshape(-1, 3), np.ascontiguousarray(D, dtype=float).reshape(-1, 3), s.tk.govk, s.tk.uc, s.tk.R, s.pg, s.al.p, s.bag.p)

    def kes(s, C, D, ust=1.): return kesin(np.ascontiguousarray(C, dtype=float), np.ascontiguousarray(D, dtype=float), s.tk.gov, s.tk.uc, s.tk.R, s.pk, s.k.ag.p, s.bag.p, ust, s.k.ag.zarf_(), s.al.p)

    def __call__(s, m, f, t, P):
        """yol noktasında yön (dünya)"""
        a = np.clip((m-s.M[0])/(s.M[1]-s.M[0]), 0, s.n[0]-1.001); b = (f % s.k.p)/(s.k.p/s.n[1]); b = np.minimum(b, s.n[1]-1e-6); c = np.interp(np.clip(t, 0, s.tmax), s.T, np.arange(s.n[2])).clip(0, s.n[2]-1.001)
        i, j, l = a.astype(int), b.astype(int), c.astype(int); u, v, w = (a-i)[..., None], (b-j)[..., None], (c-l)[..., None]; g = 0
        for di, U in ((0, 1-u), (1, u)):
            for dj, V in ((0, 1-v), (1, v)):
                for dl, W in ((0, 1-w), (1, w)): g = g+U*V*W*s.D[i+di, j+dj, l+dl]
        return s.dunya(g/np.linalg.norm(g, axis=-1, keepdims=True), np.arctan2(P[..., 1], P[..., 0]))


def it(ag, P, d0, tur=12, iki=False):
    """noktayı parçaya uzaklığı d0 olacak yere taşı (iki=False: yalnız fazla yakınsa dışarı it)"""
    P = P.copy(); ust = None
    for _ in range(tur):
        d, Q, _i = ag.yakin(P, ust); g = P-Q; u = np.linalg.norm(g, axis=1); g = np.where(u[:, None] > 1e-7, g/np.maximum(u, 1e-9)[:, None]*np.sign(d)[:, None], ag.yn[_i]); e = d0-d
        if not iki: e = np.maximum(e, 0)
        if abs(e).max() < 2e-5: break
        P += g*e[:, None]; ust = abs(d)+abs(e)+1e-6
    return P
