"""Doğrulayıcının hesap çekirdeği (numba). Izgara SDF yok.

Üç bağımsız araç:
 1) en_yakin_yol : üçgen ağ ile HAREKET EDEN takım arasındaki en küçük işaretli uzaklık; dal-sınır, alt sınırı ispatlı.
 2) stok_isle    : ham malzeme içindeki sabit noktalar; her noktanın ilk kesilme anı ve ondan önceki yasak temas.
 3) dikme_isle   : parça yüzeyindeki noktadan normal boyunca kalan malzeme (mikron), dalma ve ince tabakaya temas.

Takım = dönel dışbükey parçaların birleşimi. Bir noktanın takıma uzaklığı (h, r) düzleminde tam hesaplanır.
Dışbükey cismin işaretli uzaklığı dışbükey fonksiyondur: D(q) >= D(q0) + g.(q-q0). Bütün alt sınırlar buradan gelir.

Parça dizisi S satırı: [h0, r0, th, tr, boy, nh, nr]; parca (np,3): [ilk, son, bölge]; bölge 0 kesici, 1 boyun/sap, 2 tutucu.
"""
import math
import numpy as np
from numba import njit, prange

J = dict(cache=True, error_model='numpy')
JP = dict(cache=True, error_model='numpy', parallel=True)
SONSUZ = 1e30


# ---------------------------------------------------------------- takım
@njit(**J)
def uz2(S, i0, i1, h, r):
    """(h,r) noktasının dışbükey dönel parçaya işaretli uzaklığı ve (alt)türevi."""
    en = 1e300; ex = 0.0; ey = 0.0; pm = -1e300; pn = 0.0; pr = 0.0
    for i in range(i0, i1):
        dx = h - S[i, 0]; dy = r - S[i, 1]
        pl = dx*S[i, 5] + dy*S[i, 6]
        if pl > pm: pm = pl; pn = S[i, 5]; pr = S[i, 6]
        t = dx*S[i, 2] + dy*S[i, 3]
        if t < 0: t = 0.0
        elif t > S[i, 4]: t = S[i, 4]
        qx = dx - t*S[i, 2]; qy = dy - t*S[i, 3]; q = qx*qx + qy*qy
        if q < en: en = q; ex = qx; ey = qy
    if pm <= 0: return pm, pn, pr
    d = math.sqrt(en)
    if d < 1e-12: return 0.0, pn, pr
    return d, ex/d, ey/d


@njit(**J)
def dik(ax, ay, az):
    if abs(ax) < .7: ex, ey, ez = 0.0, az, -ay
    else: ex, ey, ez = -az, 0.0, ax
    n = math.sqrt(ex*ex + ey*ey + ez*ez)
    return ex/n, ey/n, ez/n


@njit(**J)
def uz3(S, i0, i1, tx, ty, tz, ax, ay, az, px, py, pz):
    """Noktanın duran takım parçasına işaretli uzaklığı ve uzaydaki türevi."""
    x = px-tx; y = py-ty; z = pz-tz
    h = x*ax + y*ay + z*az
    x -= h*ax; y -= h*ay; z -= h*az
    r = math.sqrt(x*x + y*y + z*z)
    d, nh, nr = uz2(S, i0, i1, h, r)
    if r > 1e-9: k = nr/r; return d, nh*ax + k*x, nh*ay + k*y, nh*az + k*z
    ex, ey, ez = dik(ax, ay, az)
    return d, nh*ax + nr*ex, nh*ay + nr*ey, nh*az + nr*ez


# ---------------------------------------------------------------- üçgen ağacı
@njit(**J)
def agac_kur(T, yaprak):
    """T (m,9). Döner: sıra, düğüm merkez, yarı boy, sol çocuk (yaprakta -1), ilk, son."""
    m = len(T); sira = np.arange(m); mer = np.empty((m, 3))
    for i in range(m):
        for e in range(3): mer[i, e] = (T[i, e] + T[i, e+3] + T[i, e+6])/3
    kap = max(1, 2*m); C = np.zeros((kap, 3)); H = np.zeros((kap, 3)); sol = np.full(kap, -1, np.int64); a = np.zeros(kap, np.int64); b = np.zeros(kap, np.int64)
    b[0] = m; n = 1; y = 0
    while y < n:
        lo = np.full(3, 1e300); hi = np.full(3, -1e300); ml = np.full(3, 1e300); mh = np.full(3, -1e300)
        for q in range(a[y], b[y]):
            t = sira[q]
            for e in range(3):
                for k in range(3):
                    v = T[t, 3*k+e]
                    if v < lo[e]: lo[e] = v
                    if v > hi[e]: hi[e] = v
                ml[e] = min(ml[e], mer[t, e]); mh[e] = max(mh[e], mer[t, e])
        for e in range(3): C[y, e] = (lo[e]+hi[e])/2; H[y, e] = (hi[e]-lo[e])/2 + 1e-12
        if b[y]-a[y] > yaprak:
            e = int(np.argmax(mh-ml)); s = sira[a[y]:b[y]].copy(); o = np.argsort(mer[s, e]); sira[a[y]:b[y]] = s[o]
            o2 = (a[y]+b[y])//2; sol[y] = n
            a[n] = a[y]; b[n] = o2; a[n+1] = o2; b[n+1] = b[y]; n += 2
        y += 1
    return sira, C[:n].copy(), H[:n].copy(), sol[:n].copy(), a[:n].copy(), b[:n].copy()


# ---------------------------------------------------------------- 1) hareketli takım - ağ, ispatlı en küçük uzaklık
# hareket satırı M: [uç0(3), uç farkı(3), eksen0(3), b(3), açı]; eksen(u)=eksen0 cos(açı u)+b sin(açı u)
@njit(**J)
def _bak(S, i0, i1, M, u, du, px, py, pz):
    """Noktadaki uzaklık, türev ve zaman terimi için gerekenler."""
    th = M[12]
    if th > 0:
        c = math.cos(th*u); s = math.sin(th*u)
        ax = M[6]*c + M[9]*s; ay = M[7]*c + M[10]*s; az = M[8]*c + M[11]*s
        wx = th*(M[7]*M[11]-M[8]*M[10]); wy = th*(M[8]*M[9]-M[6]*M[11]); wz = th*(M[6]*M[10]-M[7]*M[9])
    else: ax = M[6]; ay = M[7]; az = M[8]; wx = wy = wz = 0.0
    tx = M[0]+u*M[3]; ty = M[1]+u*M[4]; tz = M[2]+u*M[5]
    d, gx, gy, gz = uz3(S, i0, i1, tx, ty, tz, ax, ay, az, px, py, pz)
    yx = px-tx; yy = py-ty; yz = pz-tz
    vx = M[3] + wy*yz-wz*yy; vy = M[4] + wz*yx-wx*yz; vz = M[5] + wx*yy-wy*yx
    return d, gx, gy, gz, abs(gx*vx+gy*vy+gz*vz), math.sqrt(yx*yx+yy*yy+yz*yz)


@njit(**J)
def _zaman(M, vh, gv, L, ro, du):
    """du zaman aralığında, yarıçapı ro olan bölgede uzaklığın orta ana göre en çok azalması."""
    return du/2*(gv + M[12]*ro) + du*du/8*(M[12]*M[12]*(L+ro+vh*du/2) + 2*M[12]*vh)


@njit(**J)
def tek_hareket(S, p0, p1, parca, M, T, C, H, sol, ia, ib, sinir, enk, eps, cik, yb, yu, ub, uu):
    """Bir hareketin en küçük uzaklığı. cik: [uzaklık, x, y, z, u, üçgen, parça, taşma]. enk: işlemin şimdiye kadarki en küçüğü."""
    m = SONSUZ; kes = max(sinir, enk-eps); vh = math.sqrt(M[3]**2+M[4]**2+M[5]**2); cik[0] = SONSUZ; cik[7] = 0
    YB = len(yb); YU = len(ub)
    for p in range(p0, p1):
        i0 = parca[p, 0]; i1 = parca[p, 1]
        n = 1; yb[0] = 0; yu[0, 0] = 0.0; yu[0, 1] = 1.0
        while n:
            n -= 1; k = yb[n]; u0 = yu[n, 0]; u1 = yu[n, 1]; u = (u0+u1)/2; du = u1-u0
            d, gx, gy, gz, gv, L = _bak(S, i0, i1, M, u, du, C[k, 0], C[k, 1], C[k, 2])
            ro = math.sqrt(H[k, 0]**2+H[k, 1]**2+H[k, 2]**2)
            ss = abs(gx)*H[k, 0]+abs(gy)*H[k, 1]+abs(gz)*H[k, 2]; tt = _zaman(M, vh, gv, L, ro, du)
            if d-ss-tt >= min(kes, m-eps): continue
            if n+3 > YB: cik[7] = 1; return
            if tt > ss and tt > eps:
                yb[n] = k; yu[n, 0] = u; yu[n, 1] = u1; yb[n+1] = k; yu[n+1, 0] = u0; yu[n+1, 1] = u; n += 2; continue
            if sol[k] >= 0:
                yb[n] = sol[k]+1; yu[n, 0] = u0; yu[n, 1] = u1; yb[n+1] = sol[k]; yu[n+1, 0] = u0; yu[n+1, 1] = u1; n += 2; continue
            for t in range(ia[k], ib[k]):                       # yaprak: üçgenler
                q = 1; ub[0, :] = T[t]; uu[0, 0] = u0; uu[0, 1] = u1; adim = 0
                while q:
                    q -= 1; adim += 1; v = ub[q]; w0 = uu[q, 0]; w1 = uu[q, 1]; w = (w0+w1)/2; dw = w1-w0
                    x = (v[0]+v[3]+v[6])/3; y = (v[1]+v[4]+v[7])/3; z = (v[2]+v[5]+v[8])/3
                    d, gx, gy, gz, gv, L = _bak(S, i0, i1, M, w, dw, x, y, z)
                    ss = 0.0; ro = 0.0
                    for e in range(3):
                        ax = v[3*e]-x; ay = v[3*e+1]-y; az = v[3*e+2]-z
                        ss = max(ss, -(gx*ax+gy*ay+gz*az)); ro = max(ro, ax*ax+ay*ay+az*az)
                    ro = math.sqrt(ro); tt = _zaman(M, vh, gv, L, ro, dw)
                    if d < m:
                        m = d; cik[0] = d; cik[1] = x; cik[2] = y; cik[3] = z; cik[4] = w; cik[5] = t; cik[6] = p
                    if d-ss-tt >= min(kes, m-eps) or ss+tt <= eps: continue
                    if q+2 > YU or adim > 4000000: cik[7] = 1; return
                    if tt > ss:
                        ub[q+1, :] = v; uu[q+1, 0] = w0; uu[q+1, 1] = w; uu[q, 0] = w; uu[q, 1] = w1; q += 2; continue
                    en = -1.0; ke = 0
                    for e in range(3):
                        f = (e+1) % 3; b = (v[3*e]-v[3*f])**2+(v[3*e+1]-v[3*f+1])**2+(v[3*e+2]-v[3*f+2])**2
                        if b > en: en = b; ke = e
                    kf = (ke+1) % 3; ub[q+1, :] = v
                    for e in range(3):
                        o = (v[3*ke+e]+v[3*kf+e])/2; ub[q+1, 3*ke+e] = o; ub[q, 3*kf+e] = o
                    uu[q+1, 0] = w0; uu[q+1, 1] = w1; q += 2


@njit(**JP)
def en_yakin_tur(S, p0, p1, parca, MM, sec, T, C, H, sol, ia, ib, sinir, enk, eps, cik):
    n = len(sec); KOL = 64
    for g in prange((n+KOL-1)//KOL):
        yb = np.empty(400, np.int64); yu = np.empty((400, 2)); ub = np.empty((200, 9)); uu = np.empty((200, 2))
        for q in range(g*KOL, min(n, (g+1)*KOL)):
            tek_hareket(S, p0, p1, parca, MM[sec[q]], T, C, H, sol, ia, ib, sinir[sec[q]], enk, eps, cik[sec[q]], yb, yu, ub, uu)


# ---------------------------------------------------------------- ışın ve en yakın nokta
@njit(**J)
def isin(T, C, H, sol, ia, ib, ox, oy, oz, dx, dy, dz, tmax, say):
    """say=True: kesişme sayısı; False: ilk kesişme uzaklığı (yoksa tmax)."""
    yig = np.empty(128, np.int64); yig[0] = 0; n = 1; adet = 0; en = tmax
    ix = 1/dx if dx != 0 else 1e300; iy = 1/dy if dy != 0 else 1e300; iz = 1/dz if dz != 0 else 1e300
    while n:
        n -= 1; k = yig[n]
        a = (C[k, 0]-H[k, 0]-ox)*ix; b = (C[k, 0]+H[k, 0]-ox)*ix; lo = min(a, b); hi = max(a, b)
        a = (C[k, 1]-H[k, 1]-oy)*iy; b = (C[k, 1]+H[k, 1]-oy)*iy; lo = max(lo, min(a, b)); hi = min(hi, max(a, b))
        a = (C[k, 2]-H[k, 2]-oz)*iz; b = (C[k, 2]+H[k, 2]-oz)*iz; lo = max(lo, min(a, b)); hi = min(hi, max(a, b))
        if hi < max(lo, 0.0) or lo > en: continue
        if sol[k] >= 0: yig[n] = sol[k]; yig[n+1] = sol[k]+1; n += 2; continue
        for t in range(ia[k], ib[k]):
            v = T[t]; e1x = v[3]-v[0]; e1y = v[4]-v[1]; e1z = v[5]-v[2]; e2x = v[6]-v[0]; e2y = v[7]-v[1]; e2z = v[8]-v[2]
            qx = dy*e2z-dz*e2y; qy = dz*e2x-dx*e2z; qz = dx*e2y-dy*e2x; det = e1x*qx+e1y*qy+e1z*qz
            if det == 0: continue
            f = 1/det; sx = ox-v[0]; sy = oy-v[1]; sz = oz-v[2]; uu = f*(sx*qx+sy*qy+sz*qz)
            if uu < 0 or uu > 1: continue
            rx = sy*e1z-sz*e1y; ry = sz*e1x-sx*e1z; rz = sx*e1y-sy*e1x; vv = f*(dx*rx+dy*ry+dz*rz)
            if vv < 0 or uu+vv > 1: continue
            tt = f*(e2x*rx+e2y*ry+e2z*rz)
            if tt > 0 and tt < tmax:
                adet += 1
                if not say and tt < en: en = tt
    return float(adet) if say else en


@njit(**JP)
def icinde(P, T, C, H, sol, ia, ib):
    """Kapalı ağın içinde mi: iki ışın, anlaşamazlarsa üçüncü."""
    c = np.zeros(len(P), np.bool_)
    for i in prange(len(P)):
        a = isin(T, C, H, sol, ia, ib, P[i, 0], P[i, 1], P[i, 2], .3711753, .2113427, .9041971, 1e9, True) % 2
        b = isin(T, C, H, sol, ia, ib, P[i, 0], P[i, 1], P[i, 2], -.6147283, .5519871, -.5633719, 1e9, True) % 2
        if a != b: a = isin(T, C, H, sol, ia, ib, P[i, 0], P[i, 1], P[i, 2], .1928317, -.9377013, .2890431, 1e9, True) % 2
        c[i] = a > .5
    return c


@njit(**JP)
def isin_boy(P, N, tmax, T, C, H, sol, ia, ib):
    c = np.empty(len(P))
    for i in prange(len(P)):
        c[i] = isin(T, C, H, sol, ia, ib, P[i, 0]+1e-4*N[i, 0], P[i, 1]+1e-4*N[i, 1], P[i, 2]+1e-4*N[i, 2], N[i, 0], N[i, 1], N[i, 2], tmax, False)
    return c


@njit(**J)
def nokta_ucgen2(v, px, py, pz):
    """Nokta-üçgen uzaklığının karesi."""
    bx = v[3]-v[0]; by = v[4]-v[1]; bz = v[5]-v[2]; cx = v[6]-v[0]; cy = v[7]-v[1]; cz = v[8]-v[2]; x = px-v[0]; y = py-v[1]; z = pz-v[2]
    nx = by*cz-bz*cy; ny = bz*cx-bx*cz; nz = bx*cy-by*cx; nn = nx*nx+ny*ny+nz*nz
    if nn > 0:
        # düzlemdeki izdüşüm üçgenin içindeyse
        g = ((by*z-bz*y)*nx+(bz*x-bx*z)*ny+(bx*y-by*x)*nz)/nn; b = ((y*cz-z*cy)*nx+(z*cx-x*cz)*ny+(x*cy-y*cx)*nz)/nn
        if g >= 0 and b >= 0 and g+b <= 1: q = x*nx+y*ny+z*nz; return q*q/nn
    en = 1e300
    for e in range(3):
        f = (e+1) % 3; ax = v[3*e]; ay = v[3*e+1]; az = v[3*e+2]; dx = v[3*f]-ax; dy = v[3*f+1]-ay; dz = v[3*f+2]-az; l = dx*dx+dy*dy+dz*dz
        t = ((px-ax)*dx+(py-ay)*dy+(pz-az)*dz)/l if l > 0 else 0.0
        t = min(1.0, max(0.0, t)); en = min(en, (px-ax-t*dx)**2+(py-ay-t*dy)**2+(pz-az-t*dz)**2)
    return en


@njit(**JP)
def ag_uzaklik(P, T, C, H, sol, ia, ib, tmax):
    c = np.empty(len(P))
    for i in prange(len(P)):
        yig = np.empty(128, np.int64); yig[0] = 0; n = 1; en = tmax*tmax; px, py, pz = P[i, 0], P[i, 1], P[i, 2]
        while n:
            n -= 1; k = yig[n]
            if max(abs(px-C[k, 0])-H[k, 0], 0.)**2+max(abs(py-C[k, 1])-H[k, 1], 0.)**2+max(abs(pz-C[k, 2])-H[k, 2], 0.)**2 >= en: continue
            if sol[k] >= 0: yig[n] = sol[k]; yig[n+1] = sol[k]+1; n += 2; continue
            for t in range(ia[k], ib[k]): en = min(en, nokta_ucgen2(T[t], px, py, pz))
        c[i] = math.sqrt(en)
    return c


@njit(**JP)
def cokgen_uz(Q, r, z):
    """Kapalı (r,z) çokgenine işaretli uzaklık (içeride eksi). r>=0 olduğundan döndürülmüş cisim için de tam."""
    n = len(Q); c = np.empty(len(r))
    for i in prange(len(r)):
        en = 1e300; ic = False
        for a in range(n):
            b = (a+1) % n; dx = Q[b, 0]-Q[a, 0]; dy = Q[b, 1]-Q[a, 1]; l = dx*dx+dy*dy; x = r[i]-Q[a, 0]; y = z[i]-Q[a, 1]
            if not (Q[a, 0] < 1e-9 and Q[b, 0] < 1e-9):          # eksen üstündeki kenar gerçek sınır değil
                t = min(1., max(0., (x*dx+y*dy)/l)) if l > 0 else 0.; en = min(en, (x-t*dx)**2+(y-t*dy)**2)
            if (Q[a, 1] > z[i]) != (Q[b, 1] > z[i]) and r[i] < dx*(z[i]-Q[a, 1])/dy+Q[a, 0]: ic = not ic
        c[i] = -math.sqrt(en) if ic else math.sqrt(en)
    return c


# ---------------------------------------------------------------- duruş dizisi ve zaman ağacı
@njit(**J)
def durus_say(MM, tur, tutL, topL, s_kes, s_top, s_hizli):
    n = np.empty(len(MM), np.int64)
    for i in range(len(MM)):
        v = math.sqrt(MM[i, 3]**2+MM[i, 4]**2+MM[i, 5]**2); th = MM[i, 12]; a = s_hizli if tur[i] == 0 else s_kes; b = max(a, s_top)
        n[i] = max(1, math.ceil(max((v+th*tutL)/a, (v+th*topL)/b)-1e-9))
    return n


@njit(**J)
def durus_yaz(MM, say, uc, ek, sat):
    k = 0
    for i in range(len(MM)):
        for q in range(1, say[i]+1):
            u = q/say[i]; c = math.cos(MM[i, 12]*u); s = math.sin(MM[i, 12]*u)
            for e in range(3): uc[k, e] = MM[i, e]+u*MM[i, 3+e]; ek[k, e] = MM[i, 6+e]*c+MM[i, 9+e]*s
            sat[k] = i; k += 1


YAP = 16


@njit(**JP)
def zaman_agaci(uc, ek):
    """Düzey düzey bloklar (16, 32, 64 ... duruş): orta duruş, uç ve eksenin ortaya göre en çok sapması."""
    K = len(uc); bas = [0]; n = (K+YAP-1)//YAP; adet = [n]
    while n > 1: n = (n+1)//2; bas.append(bas[-1]+adet[-1]); adet.append(n)
    top = bas[-1]+adet[-1]; orta = np.empty(top, np.int64); dT = np.empty(top); dA = np.empty(top); bs = np.array(bas); ad = np.array(adet)
    for l in range(len(bs)):
        g = YAP*2**l
        for q in prange(ad[l]):
            a = q*g; b = min(K, a+g); m = (a+b)//2; t = 0.0; w = 0.0
            for k in range(a, b):
                t = max(t, (uc[k, 0]-uc[m, 0])**2+(uc[k, 1]-uc[m, 1])**2+(uc[k, 2]-uc[m, 2])**2); w = max(w, (ek[k, 0]-ek[m, 0])**2+(ek[k, 1]-ek[m, 1])**2+(ek[k, 2]-ek[m, 2])**2)
            i = bs[l]+q; orta[i] = m; dT[i] = math.sqrt(t); dA[i] = math.sqrt(w)
    cT = np.zeros(K); cA = np.zeros(K)
    for k in range(1, K):
        cT[k] = cT[k-1]+math.sqrt((uc[k, 0]-uc[k-1, 0])**2+(uc[k, 1]-uc[k-1, 1])**2+(uc[k, 2]-uc[k-1, 2])**2)
        cA[k] = cA[k-1]+math.sqrt((ek[k, 0]-ek[k-1, 0])**2+(ek[k, 1]-ek[k-1, 1])**2+(ek[k, 2]-ek[k-1, 2])**2)
    return bs, ad, orta, dT, dA, cT, cA


@njit(**J)
def bolge_uz(S, parca, hk, h, r):
    """(kesici, boyun/sap, tutucu) uzaklıkları. Kesiciden uzak olan bölgelerde ucuz alt sınır döner."""
    dc = SONSUZ; db = SONSUZ; dt = SONSUZ
    for p in range(len(parca)):
        b = parca[p, 2]
        if b == 0:
            d, _, _ = uz2(S, parca[p, 0], parca[p, 1], h, r); dc = min(dc, d)
        else:
            alt = S[parca[p, 0], 0]-h                            # parça bu yükseklikte başlıyor
            en = min(dc, db, dt)
            d = alt if alt > max(en, 0.3) else uz2(S, parca[p, 0], parca[p, 1], h, r)[0]
            if b == 1: db = min(db, d)
            else: dt = min(dt, d)
    return dc, db, dt


# ---------------------------------------------------------------- 2) malzeme noktaları
# temas çıktısı (küme, tür, 6): [en derin (uzaklık), duruş, x, y, z, adet]; tür 0 hızlı, 1 boyun/sap, 2 tutucu
@njit(**JP)
def stok_isle(P, kume, canli, kc, ks, S, parca, hk, uc, ek, hizli, bs, ad, orta, dT, dA, cT, cA, pay_hizli, tol, kes_an, temas):
    K = len(uc); kat = len(kc); nk = len(kume)-1; L0 = len(bs)-1
    adim = 1
    for a in (7919, 104729, 15485863):
        if nk % a: adim = a
    for g in prange(nk):
        c = (g*adim) % nk; a = kume[c]; b = kume[c+1]; var = 0; cx = cy = cz = 0.0
        for i in range(a, b):
            if canli[i]: cx += P[i, 0]; cy += P[i, 1]; cz += P[i, 2]; var += 1
        if not var: continue
        cx /= var; cy /= var; cz /= var; ro = 0.0
        for i in range(a, b):
            if canli[i]: ro = max(ro, (P[i, 0]-cx)**2+(P[i, 1]-cy)**2+(P[i, 2]-cz)**2)
        ro = math.sqrt(ro); yl = np.empty(80, np.int64); yi = np.empty(80, np.int64); en = temas[c]
        for j in range(kat):
            qx = kc[j]*cx-ks[j]*cy; qy = ks[j]*cx+kc[j]*cy; n = 1; yl[0] = L0; yi[0] = 0; kalan = var; isar = np.zeros((b-a, 3), np.bool_)
            while n and kalan:
                n -= 1; l = yl[n]; q = yi[n]; i = bs[l]+q; m = orta[i]
                x = qx-uc[m, 0]; y = qy-uc[m, 1]; z = cz-uc[m, 2]; hh = x*ek[m, 0]+y*ek[m, 1]+z*ek[m, 2]; rr = x*x+y*y+z*z
                dc, db, dt = bolge_uz(S, parca, hk, hh, math.sqrt(max(rr-hh*hh, 0.)))
                if min(dc, db, dt) - ro - dT[i] - dA[i]*(math.sqrt(rr)+ro) > pay_hizli: continue
                if l > 0:
                    if 2*q+1 < ad[l-1]: yl[n] = l-1; yi[n] = 2*q+1; n += 1
                    yl[n] = l-1; yi[n] = 2*q; n += 1; continue
                k0 = q*YAP; k1 = min(K, k0+YAP)
                for w in range(a, b):
                    if not canli[w] or kes_an[w, j] >= 0: continue
                    px = kc[j]*P[w, 0]-ks[j]*P[w, 1]; py = ks[j]*P[w, 0]+kc[j]*P[w, 1]; pz = P[w, 2]; k = k0
                    while k < k1:
                        x = px-uc[k, 0]; y = py-uc[k, 1]; z = pz-uc[k, 2]; hh = x*ek[k, 0]+y*ek[k, 1]+z*ek[k, 2]; rr = x*x+y*y+z*z
                        dc, db, dt = bolge_uz(S, parca, hk, hh, math.sqrt(max(rr-hh*hh, 0.))); d = min(dc, db, dt)
                        if hizli[k]:
                            if d < pay_hizli-tol:
                                if not isar[w-a, 0]: isar[w-a, 0] = True; en[0, 5] += 1
                                if d < en[0, 0]: en[0, 0] = d; en[0, 1] = k; en[0, 2] = px; en[0, 3] = py; en[0, 4] = pz
                        else:
                            if db < -tol:
                                if not isar[w-a, 1]: isar[w-a, 1] = True; en[1, 5] += 1
                                if db < en[1, 0]: en[1, 0] = db; en[1, 1] = k; en[1, 2] = px; en[1, 3] = py; en[1, 4] = pz
                            if dt < -tol:
                                if not isar[w-a, 2]: isar[w-a, 2] = True; en[2, 5] += 1
                                if dt < en[2, 0]: en[2, 0] = dt; en[2, 1] = k; en[2, 2] = px; en[2, 3] = py; en[2, 4] = pz
                            if dc < 0: kes_an[w, j] = k; kalan -= 1; break
                        gu = d-pay_hizli; rr = math.sqrt(rr); k2 = k+1
                        while k2 < k1 and cT[k2]-cT[k]+(cA[k2]-cA[k])*rr < gu: k2 += 1      # bu kadar yol gidilmeden değemez
                        k = k2


# ---------------------------------------------------------------- 3) yüzey dikmeleri
@njit(**J)
def giris(S, i0, i1, uc, ek, px, py, pz, nx, ny, nz, ust, d, gn):
    """p+t n ışınının dışbükey takım parçasına giriş noktası t (yoksa SONSUZ). d, gn: t=0'daki uzaklık ve n yönündeki türevi. Newton soldan yaklaşır, aşmaz."""
    t = 0.0
    if d < 0:
        if gn > -.05: return d
        t = -d/gn
        d, a, b, c = uz3(S, i0, i1, uc[0], uc[1], uc[2], ek[0], ek[1], ek[2], px+t*nx, py+t*ny, pz+t*nz); gn = a*nx+b*ny+c*nz
    for _ in range(40):
        if d <= 1e-7: return t
        if gn > -1e-9: return SONSUZ
        t -= d/gn
        if t > ust: return SONSUZ
        d, a, b, c = uz3(S, i0, i1, uc[0], uc[1], uc[2], ek[0], ek[1], ek[2], px+t*nx, py+t*ny, pz+t*nz); gn = a*nx+b*ny+c*nz
    return t


@njit(**JP)
def dikme_isle(P, N, kume, kal, kc, ks, S, parca, hk, uc, ek, hizli, bs, ad, orta, dT, dA, cT, cA, pay_hizli, tol, yeni, yer, temas):
    """kal: işlem başındaki kalınlık (simetrik). yeni: sonraki kalınlık; yer: onu yapan duruş."""
    K = len(uc); kat = len(kc); nk = len(kume)-1; L0 = len(bs)-1; adim = 1
    for a in (7919, 104729, 15485863):
        if nk % a: adim = a
    for g in prange(nk):
        c = (g*adim) % nk; a = kume[c]; b = kume[c+1]; cx = P[a:b, 0].mean(); cy = P[a:b, 1].mean(); cz = P[a:b, 2].mean(); ro = 0.0
        for i in range(a, b): ro = max(ro, (P[i, 0]-cx)**2+(P[i, 1]-cy)**2+(P[i, 2]-cz)**2)
        ro = math.sqrt(ro); yl = np.empty(80, np.int64); yi = np.empty(80, np.int64); en = temas[c]; cur = np.empty(b-a)
        for i in range(a, b): yeni[i] = kal[i]; yer[i] = -1
        for j in range(kat):
            qx = kc[j]*cx-ks[j]*cy; qy = ks[j]*cx+kc[j]*cy; n = 1; yl[0] = L0; yi[0] = 0; ustk = 0.0
            for i in range(a, b): cur[i-a] = kal[i]; ustk = max(ustk, kal[i])
            isar = np.zeros((b-a, 3), np.bool_)
            while n:
                n -= 1; l = yl[n]; q = yi[n]; i = bs[l]+q; m = orta[i]
                x = qx-uc[m, 0]; y = qy-uc[m, 1]; z = cz-uc[m, 2]; hh = x*ek[m, 0]+y*ek[m, 1]+z*ek[m, 2]; rr = x*x+y*y+z*z
                dc, db, dt = bolge_uz(S, parca, hk, hh, math.sqrt(max(rr-hh*hh, 0.))); rr = math.sqrt(rr)
                if min(dc, db, dt) - ro - ustk - dT[i] - dA[i]*(rr+ro+ustk) > pay_hizli: continue
                if l > 0:
                    if 2*q+1 < ad[l-1]: yl[n] = l-1; yi[n] = 2*q+1; n += 1
                    yl[n] = l-1; yi[n] = 2*q; n += 1; continue
                k0 = q*YAP; k1 = min(K, k0+YAP); hv = False
                for k in range(k0, k1): hv = hv or hizli[k]
                ph = pay_hizli if hv else 0.0
                for w in range(a, b):
                    px = kc[j]*P[w, 0]-ks[j]*P[w, 1]; py = ks[j]*P[w, 0]+kc[j]*P[w, 1]; pz = P[w, 2]
                    nx = kc[j]*N[w, 0]-ks[j]*N[w, 1]; ny = ks[j]*N[w, 0]+kc[j]*N[w, 1]; nz = N[w, 2]; k = k0; cr = cur[w-a]
                    while k < k1:
                        x = px-uc[k, 0]; y = py-uc[k, 1]; z = pz-uc[k, 2]; hh = x*ek[k, 0]+y*ek[k, 1]+z*ek[k, 2]; rr = x*x+y*y+z*z
                        dc, db, dt = bolge_uz(S, parca, hk, hh, math.sqrt(max(rr-hh*hh, 0.))); d = min(dc, db, dt)
                        if hizli[k]:
                            if d < pay_hizli+cr and cr > tol:
                                for p in range(len(parca)):      # malzemenin tepesi ve dibi arasında en yakın yer (dışbükey: üçlü arama)
                                    s0 = 0.0; s1 = cr; e = SONSUZ
                                    for _ in range(12):
                                        u1 = s0+(s1-s0)/3; u2 = s1-(s1-s0)/3
                                        d1 = uz3(S, parca[p, 0], parca[p, 1], uc[k, 0], uc[k, 1], uc[k, 2], ek[k, 0], ek[k, 1], ek[k, 2], px+u1*nx, py+u1*ny, pz+u1*nz)[0]
                                        d2 = uz3(S, parca[p, 0], parca[p, 1], uc[k, 0], uc[k, 1], uc[k, 2], ek[k, 0], ek[k, 1], ek[k, 2], px+u2*nx, py+u2*ny, pz+u2*nz)[0]
                                        e = min(e, d1, d2)
                                        if d1 < d2: s1 = u2
                                        else: s0 = u1
                                    if e < pay_hizli-tol:
                                        if not isar[w-a, 0]: isar[w-a, 0] = True; en[0, 5] += 1
                                        if e < en[0, 0]: en[0, 0] = e; en[0, 1] = k; en[0, 2] = px; en[0, 3] = py; en[0, 4] = pz
                        else:
                            for bo in range(1, 3):
                                if (db if bo == 1 else dt) >= cr-tol: continue
                                for p in range(len(parca)):
                                    if parca[p, 2] != bo: continue
                                    d0, ga, gb, gc = uz3(S, parca[p, 0], parca[p, 1], uc[k, 0], uc[k, 1], uc[k, 2], ek[k, 0], ek[k, 1], ek[k, 2], px, py, pz)
                                    e = giris(S, parca[p, 0], parca[p, 1], uc[k], ek[k], px, py, pz, nx, ny, nz, cr, d0, ga*nx+gb*ny+gc*nz)-cr
                                    if e < -tol:
                                        if not isar[w-a, bo]: isar[w-a, bo] = True; en[bo, 5] += 1
                                        if e < en[bo, 0]: en[bo, 0] = e; en[bo, 1] = k; en[bo, 2] = px; en[bo, 3] = py; en[bo, 4] = pz
                            if dc < cr:
                                for p in range(len(parca)):
                                    if parca[p, 2] != 0: continue
                                    d0, ga, gb, gc = uz3(S, parca[p, 0], parca[p, 1], uc[k, 0], uc[k, 1], uc[k, 2], ek[k, 0], ek[k, 1], ek[k, 2], px, py, pz)
                                    if d0 >= cr: continue
                                    e = giris(S, parca[p, 0], parca[p, 1], uc[k], ek[k], px, py, pz, nx, ny, nz, cr, d0, ga*nx+gb*ny+gc*nz)
                                    if e < cr:
                                        cr = e
                                        if e < yeni[w]: yeni[w] = e; yer[w] = k
                        gu = d-ph-max(cr, 0.0); rr = math.sqrt(rr)+max(cr, 0.0); k2 = k+1
                        while k2 < k1 and cT[k2]-cT[k]+(cA[k2]-cA[k])*rr < gu: k2 += 1
                        k = k2
                    cur[w-a] = cr
                ustk = max(0.0, cur.max())


# ---------------------------------------------------------------- yük (kesit)
@njit(**J)
def yuk_topla(P, kc, ks, kes_an, agirlik, sat, uc, ek, MM, kut, nkut, hac, ap0, ap1, yan0, yan1):
    """Kesilen her noktayı, kesildiği satırın yol kutusuna yazar: hacim, takım boyunca ve ilerlemeye dik yayılım."""
    for i in range(len(P)):
        for j in range(len(kc)):
            k = kes_an[i, j]
            if k < 0: continue
            s = sat[k]; b = kut[k]
            hac[b] += agirlik[i]
            x = kc[j]*P[i, 0]-ks[j]*P[i, 1]-uc[k, 0]; y = ks[j]*P[i, 0]+kc[j]*P[i, 1]-uc[k, 1]; z = P[i, 2]-uc[k, 2]
            h = x*ek[k, 0]+y*ek[k, 1]+z*ek[k, 2]; ap0[b] = min(ap0[b], h); ap1[b] = max(ap1[b], h)
            fx = MM[s, 3]; fy = MM[s, 4]; fz = MM[s, 5]
            nx = ek[k, 1]*fz-ek[k, 2]*fy; ny = ek[k, 2]*fx-ek[k, 0]*fz; nz = ek[k, 0]*fy-ek[k, 1]*fx; n = math.sqrt(nx*nx+ny*ny+nz*nz)
            if n > 1e-9: w = (x*nx+y*ny+z*nz)/n; yan0[b] = min(yan0[b], w); yan1[b] = max(yan1[b], w)
