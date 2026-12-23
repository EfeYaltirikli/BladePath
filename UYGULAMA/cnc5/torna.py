"""2 eksen torna planlayici (ilk surum).

Parca (STL ucgenleri) -> donme ekseni -> yarim profil (z, r) -> islemler:
alin tornalama, dis kaba (G71 tipi), dis finis (profil), kanal, ic delme + ic tornalama, kesme.
Kesici uc secimi ISO 1832 sekil + ISO 5608 tutucu yaklasma acisina gore erisim kuralindan:
    delta - kr <= psi <= kr' - delta,   kr' = 180 - kr - eps_r,   delta = 3 derece
psi: ilerleme (-z) yonunde profil acisi; + yaricap azalirken (dalma), - artarken (omuz).
Teorik puruzluluk Ra ~ f^2 / (32 r_eps) (mm)  ->  f = sqrt(32 r_eps Ra).
Kesme degerleri VARSAYIM: veri/torna.json icindeki kaynak notuna bakin; tezgahta kullanmadan once dogrulanmali.
"""
import json, math, os
import numpy as np

KOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'veri')
DELTA = 3.0          # derece, kesici kenar bosluk payi
DZ = 0.02            # profil ornek araligi (mm)
PAY_R, PAY_Z = 0.3, 0.1   # finis payi (yaricap / eksen)
AZAMI_DEVIR = 4000
HIZLI = 8000.0       # mm/dk


class Uc:
    """Kesici uc + tutucu."""
    def __init__(self, k):
        self.__dict__.update(k)
        self.kr, self.eps, self.rE = k.get('kr', 90.0), k.get('eps', 90.0), k.get('rE', 0.0)
        self.gen = k.get('gen', 0.0)
        self.kr_ = 180.0 - self.kr - self.eps          # arka (iz) kenar acisi

    def psi_aralik(self):
        return DELTA - self.kr, self.kr_ - DELTA

    def __repr__(self):
        return self.ad


def kutuphane():
    v = json.load(open(os.path.join(KOK, 'torna.json'), encoding='utf-8'))
    return [Uc(k) for k in v['uclar']], v['kesme']


# ---------- geometri ----------
def eksen_bul(ucgen):
    """Alan agirlikli atalet: donel parcada iki ozdeger esittir; farkli olanin vektoru eksendir."""
    a, b, c = ucgen[:, 0], ucgen[:, 1], ucgen[:, 2]
    A = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    m = (a + b + c) / 3
    o = (A[:, None] * m).sum(0) / A.sum()
    d = m - o
    C = (A[:, None, None] * (d[:, :, None] * d[:, None, :])).sum(0) / A.sum()
    w, V = np.linalg.eigh(C)
    fark = [abs(w[1] - w[2]), abs(w[0] - w[2]), abs(w[0] - w[1])]   # i disarida kalinca digerleri esit mi
    i = int(np.argmin(fark))
    e = V[:, i]
    if e[np.argmax(abs(e))] < 0:
        e = -e
    return o, e, fark[i] / max(w.max(), 1e-9)


def donel_mi(ucgen, o, e, nz=40, ns=12):
    """Donusel simetri hatasi: her z diliminde aci dilimlerinin en buyuk yaricaplari ne kadar farkli
    (0 = tam donel). Kanat/impeller gibi parcalarda buyuk cikar."""
    R = _cerceve(e)
    a, b, c = ucgen[:, 0], ucgen[:, 1], ucgen[:, 2]
    p = (np.concatenate([a, b, c, (a + b + c) / 3, (a + b) / 2, (b + c) / 2, (c + a) / 2]) - o) @ R.T
    z, r, t = p[:, 2], np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0])
    iz = np.clip(((z - z.min()) / (np.ptp(z) + 1e-9) * nz).astype(int), 0, nz - 1)
    it = np.clip(((t + math.pi) / (2 * math.pi) * ns).astype(int), 0, ns - 1)
    M = np.zeros((nz, ns)); np.maximum.at(M, (iz, it), r)
    dolu = (M > 0).all(1)
    if not dolu.any():
        return 1.0
    M = M[dolu]
    return float(np.percentile((M.max(1) - M.min(1)) / M.max(), 90))


def _cerceve(e):
    t = np.array([1.0, 0, 0]) if abs(e[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(e, t); u /= np.linalg.norm(u); v = np.cross(e, u)
    return np.array([u, v, e])


def profil(ucgen, o, e, dz=DZ, aci=8):
    """Yarim profil: her z icin malzeme araliklari [(r0, r1), ...]. Birkac eksenel kesitin birlesimi.
    Kesit duzlemi eksenden gecer; ucgen-duzlem kesisim parcalari z cizgisiyle kesilip parite ile doldurulur."""
    R = _cerceve(e)
    T = (ucgen - o) @ R.T
    z0, z1 = T[..., 2].min(), T[..., 2].max()
    zs = np.arange(z0 + dz / 2, z1, dz)
    sonuc = [[] for _ in zs]
    for k in range(aci):
        t = math.pi * k / aci
        nrm = np.array([-math.sin(t), math.cos(t), 0.0]); ux = np.array([math.cos(t), math.sin(t), 0.0])
        d = T @ nrm                                      # (n,3) isaretli uzaklik
        seg = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            di, dj = d[:, i], d[:, j]
            s = (di * dj < 0)
            w = di[s] / (di[s] - dj[s])
            P = T[s, i] + w[:, None] * (T[s, j] - T[s, i])
            seg.append((np.flatnonzero(s), P))
        idx = np.concatenate([s[0] for s in seg]); P = np.concatenate([s[1] for s in seg])
        o_ = np.argsort(idx, kind='stable'); idx, P = idx[o_], P[o_]
        tek = np.flatnonzero(np.diff(idx) == 0)
        A, B = P[tek], P[tek + 1]                         # kesit dogru parcalari
        xa, xb = A @ ux, B @ ux; za, zb = A[:, 2], B[:, 2]
        for zi, zc in enumerate(zs):
            s = (np.minimum(za, zb) <= zc) & (np.maximum(za, zb) > zc)
            if not s.any():
                continue
            w = (zc - za[s]) / (zb[s] - za[s])
            x = np.sort(xa[s] + w * (xb[s] - xa[s]))
            if len(x) % 2:
                continue
            for a_, b_ in x.reshape(-1, 2):               # tam cap araligi -> iki yarim
                for lo, hi in ((max(a_, 0), b_), (max(-b_, 0), -a_)):
                    if hi > lo:
                        sonuc[zi].append((lo, hi))
    return zs, [_birlestir(s) for s in sonuc]


def _birlestir(ar):
    if not ar:
        return []
    ar = sorted(ar); out = [list(ar[0])]
    for a, b in ar[1:]:
        if a <= out[-1][1] + 1e-3:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


# ---------- planlama ----------
class Islem:
    def __init__(self, **k):
        self.__dict__.update(k)


class TornaPlan:
    """yol: (z, r) noktalari, k: 0 hizli / 1 kesme / 2 dalma."""
    def __init__(self, ucgen, malzeme='Titanyum (Ti bazlı)', haber=None, pay_cap=3.0, pay_alin=1.0):
        self.ucgen = ucgen; self.malzeme = malzeme
        self.haber = haber or (lambda *a: None)
        self.uclar, self.kesme = kutuphane()
        self.o, self.e, _ = eksen_bul(ucgen)
        self.zs, ar = profil(ucgen, self.o, self.e)
        self.Ro = np.array([a[-1][1] if a else 0.0 for a in ar])           # dis zarf
        self.Ri = np.array([a[0][0] if a else 0.0 for a in ar])            # ic (delik) zarf
        dolu = self.Ro > 0
        self.zs, self.Ro, self.Ri = self.zs[dolu], self.Ro[dolu], self.Ri[dolu]
        self.delik = bool((self.Ri > 0.5).mean() > 0.98)                   # boydan boya delik
        self.Rs = self.Ro.max() + pay_cap / 2                              # ham cubuk yaricapi
        self.zon, self.zarka = self.zs.max() + DZ / 2, self.zs.min() - DZ / 2
        self.zham = self.zon + pay_alin
        self.islemler = []
        # stok: her z icin dis yaricap ve ic yaricap (ham: dolu cubuk)
        self.zg = np.arange(self.zarka - 4, self.zham + DZ, DZ)
        self.stok_o = np.full(len(self.zg), self.Rs); self.stok_o[self.zg > self.zham] = 0
        self.stok_i = np.zeros(len(self.zg))

    def __getstate__(self):
        d = dict(self.__dict__); d.pop('haber', None); d.pop('ucgen', None); return d

    # --- yardimcilar
    def _prof(self, z, ic=False):
        """z dizisi icin hedef yaricap (dis zarf; parca disinda 0)."""
        R = self.Ri if ic else self.Ro
        v = np.interp(z, self.zs, R, left=0, right=0)
        return v

    def _veri(self, uc, tur):
        k = self.kesme[self.malzeme]
        d = k['kaba'] if tur in ('kaba', 'alin', 'ic kaba') else k['finis'] if tur in ('finis', 'ic finis') else k[tur]
        return d['vc'], d['f'], d.get('ap', 0)

    def _sec(self, tip, psi_min, psi_max):
        """Istenen psi araligini karsilayan EN SAGLAM uc (buyuk uc acisi, buyuk burun)."""
        aday = [u for u in self.uclar if u.tip == tip and u.psi_aralik()[0] <= psi_min and u.psi_aralik()[1] >= psi_max]
        return max(aday, key=lambda u: (u.eps, u.rE)) if aday else None

    def _ekle(self, tur, uc, P, K, ap, aciklama=''):
        P = np.asarray(P, float); K = np.asarray(K, int)
        vc, f, _ = self._veri(uc, tur.split()[0] if tur.split()[0] in ('kanal', 'kesme', 'delme') else tur)
        L = np.hypot(*np.diff(P, axis=0).T); kt = K[1:]
        r_ort = np.maximum(np.abs(0.5 * (P[1:, 1] + P[:-1, 1])), 2.0)
        n = np.minimum(1000 * vc / (2 * math.pi * r_ort), AZAMI_DEVIR)  # G96 sabit kesme hizi
        sure = float((L[kt > 0] / (f * n[kt > 0])).sum() + L[kt == 0].sum() / HIZLI)
        I = Islem(tur=tur, uc=uc, yol=P, k=K, sure=sure, vc=vc, f=f, ap=ap, devir=int(n[kt > 0].max()) if (kt > 0).any() else 0,
                  aciklama=aciklama, Ra=1000 * f * f / (32 * uc.rE) if uc.rE else 0)
        self._sok(I)
        I.stok_o, I.stok_i = self.stok_o.copy(), self.stok_i.copy()
        self.islemler.append(I)
        self.haber(None, '%d. %s · %s · %.1f dk' % (len(self.islemler), tur, uc.ad, sure))
        return I

    def _sok(self, I):
        """Stok guncelle. Yol noktalari ucun parcaya degen noktasidir; kesme hareketi o z'de
        disarida (dis) / iceride (ic) kalan malzemeyi alir. Kanal/kesme ucu genisligi boyunca alir."""
        P, K = I.yol, I.k
        ic = I.tur.startswith('ic') or I.tur.startswith('delme')
        yari = max(I.uc.gen / 2, DZ / 2)
        for (za, ra), (zb, rb), k in zip(P[:-1], P[1:], K[1:]):
            if k == 0:
                continue
            n = int(max(abs(zb - za), abs(rb - ra)) / DZ) + 2
            for zc, rc in zip(np.linspace(za, zb, n), np.linspace(ra, rb, n)):
                s = np.abs(self.zg - zc) <= yari
                if ic:
                    self.stok_i[s] = np.maximum(self.stok_i[s], rc)
                else:
                    self.stok_o[s] = np.minimum(self.stok_o[s], max(rc, 0))
        if I.tur == 'alin':
            self.stok_o[self.zg > P[K > 0][:, 0].min()] = 0
        if ic:
            self.stok_i = np.minimum(self.stok_i, self.stok_o)

    # --- islemler
    def alin(self):
        uc = self._sec('dis', -90, -80)
        _, _, ap = self._veri(uc, 'kaba')
        P, K = [], []
        z = self.zham
        r_ic = 0.0
        while z > self.zon + 1e-6:
            z = max(z - ap, self.zon)
            P += [(z + 2, self.Rs + 2), (z, self.Rs + 2), (z, r_ic - uc.rE), (z + 1, r_ic - uc.rE + 0.5)]
            K += [0, 0, 1, 1]
        return self._ekle('alin', uc, P, K, ap, 'ön yüz')

    def dis_kaba(self):
        """G71 tipi: yaricap katmanlari, her katta -z yonunde, erisilebilir zarf + pay'a kadar."""
        zz = self.zs
        psi = self._psi(self.Ro)
        uc = self._sec('dis', -90, 0)                       # kaba: omuz alabilen en guclu uc (C 80)
        _, _, ap = self._veri(uc, 'kaba')
        E = self._erisim(self.Ro, uc) + PAY_R
        P, K = [], []
        r = self.Rs
        while True:
            r -= ap
            if r <= E.min() + 1e-6:
                break
            ust = E < r                                     # bu katta kesilecek z bolgeleri
            for a, b in _araliklar(ust):
                z_bas, z_son = zz[b - 1] + DZ / 2, zz[a] - DZ / 2
                if b == len(zz):
                    z_bas = self.zon + 1.0
                z_son = z_son + PAY_Z if a > 0 else self.zarka - 1.0
                P += [(z_bas + 1, r + 1), (z_bas, r), (z_son, r), (z_son + 0.5, r + 0.5), (z_bas + 1, r + 1)]
                K += [0, 0, 1, 1, 0]
        return self._ekle('kaba', uc, P, K, ap, 'dış kaba, katman %.1f mm' % ap) if P else None

    def dis_finis(self):
        psi = self._psi(self.Ro)
        ps = psi[psi <= 60]                                 # 60 dereceden dik dalmalar kanal ucuna kalir
        gerek = float(ps.max()) if len(ps) else 0.0
        ok = self._sec('dis', -90, gerek)
        uc = ok or max([u for u in self.uclar if u.tip == 'dis'], key=lambda u: u.psi_aralik()[1])
        E = self._erisim(self.Ro, uc)
        kanal = E - self.Ro > 0.05                         # bu ucun ulasamadigi yer -> kanal islemi
        z = self.zs[::-1]; r = E[::-1]
        P = [(self.zon + 2, r[0] + 2), (self.zon + 0.5, r[0])] + list(zip(z, r)) + [(z[-1] - 1, r[-1] + 0.5), (z[-1] - 1, self.Rs + 2)]
        K = [0, 1] + [1] * len(z) + [1, 0]
        P = _sadelestir(np.array(P), np.array(K))
        I = self._ekle('finis', uc, P[0], P[1], PAY_R, 'dış profil')
        return I, kanal

    def kanal(self, maske):
        out = []
        for a, b in _araliklar(maske):
            dip0 = float(self.Ro[a:b].min())                # kanal tabanini arkaya dogru uzat
            while a > 0 and self.Ro[a - 1] <= dip0 + 0.05:
                a -= 1
            z0, z1 = self.zs[a] - DZ / 2, self.zs[b - 1] + DZ / 2
            w = z1 - z0
            uygun = [u for u in self.uclar if u.tip == 'kanal' and u.gen <= w + 1e-6]
            if not uygun:
                continue
            uc = max(uygun, key=lambda u: u.gen)
            dip = self.Ro[a:b]
            P, K = [], []
            zc = z0 + uc.gen / 2
            while True:
                zc = min(zc, z1 - uc.gen / 2)
                s = (self.zs >= zc - uc.gen / 2) & (self.zs <= zc + uc.gen / 2)
                rd = float(self.Ro[s].max())
                P += [(zc, self.Rs + 1), (zc, rd), (zc, self.Rs + 1)]; K += [0, 2, 0]
                if zc >= z1 - uc.gen / 2 - 1e-6:
                    break
                zc += 0.8 * uc.gen
            out.append(self._ekle('kanal', uc, P, K, float(self.Rs - dip.min()), 'kanal %.1f mm' % w))
        return out

    def ic(self):
        if not self.delik:
            return []
        out = []
        rmin = float(self.Ri.min())
        dr = [u for u in self.uclar if u.tip == 'matkap' and u.cap / 2 <= rmin - 0.5]
        if dr:
            m = max(dr, key=lambda u: u.cap)
            P = [(self.zham + 2, 0), (self.zarka - 2, 0), (self.zham + 2, 0)]; K = [0, 2, 0]
            m.rE = m.cap / 2
            out.append(self._ekle('delme', m, P, K, m.cap / 2, 'Ø%.0f matkap' % m.cap))
            self.stok_i[:] = np.maximum(self.stok_i, m.cap / 2)
        bar = [u for u in self.uclar if u.tip == 'ic' and u.min_delik / 2 <= rmin]
        if bar:
            u = max(bar, key=lambda u: u.min_delik)
            _, _, ap = self._veri(u, 'kaba')
            r = float(self.stok_i.max()); hedef = self.Ri - PAY_R
            P, K = [], []
            while r < hedef.max() - 1e-6:
                r = min(r + ap, hedef.max())
                s = hedef >= r
                for a, b in _araliklar(s):
                    z_bas = self.zon + 1 if b == len(self.zs) else self.zs[b - 1]
                    P += [(z_bas + 1, r - 0.5), (z_bas, r), (self.zs[a], r), (self.zs[a] + 0.5, r - 0.5), (z_bas + 1, r - 0.5)]
                    K += [0, 0, 1, 1, 0]
            if P:
                out.append(self._ekle('ic kaba', u, P, K, ap, 'iç kaba'))
            z = self.zs[::-1]; rr = self.Ri[::-1]
            P = [(self.zon + 2, rr[0] - 1), (self.zon + 0.5, rr[0])] + list(zip(z, rr)) + [(z[-1] - 1, rr[-1] - 0.5), (self.zon + 2, rr[-1] - 0.5)]
            K = [0, 1] + [1] * len(z) + [1, 0]
            P = _sadelestir(np.array(P), np.array(K))
            out.append(self._ekle('ic finis', u, P[0], P[1], PAY_R, 'iç profil'))
        return out

    def kesme_isl(self):
        uc = max([u for u in self.uclar if u.tip == 'kesme'], key=lambda u: u.gen)
        zc = self.zarka - uc.gen / 2
        r_son = float(self.Ri[0]) if self.delik else 0.0
        P = [(zc, self.Rs + 2), (zc, r_son - 0.5), (zc, self.Rs + 2)]; K = [0, 2, 0]
        return self._ekle('kesme', uc, P, K, uc.gen, 'parçayı ayır')

    def _psi(self, R):
        """-z yonunde ilerlerken profil acisi (derece): + yaricap azalir (dalma), - artar (omuz)."""
        w = 10                                              # 0,2 mm pencere: faset gurultusunu bastir
        Rr = R[::-1]
        dr = Rr[w:] - Rr[:-w]                               # z buyukten kucuge
        psi = np.degrees(np.arctan2(-dr, w * DZ))
        return psi

    def _erisim(self, R, uc):
        """Ucun -z yonunde inebilecegi en derin zarf: inis egimi en cok psi_max."""
        t = math.tan(math.radians(max(uc.psi_aralik()[1], 0.1)))
        E = R.copy()
        for i in range(len(E) - 2, -1, -1):                 # z buyukten kucuge (indeks azalan)
            E[i] = max(E[i], E[i + 1] - DZ * t)
        return E

    def calis(self):
        self.alin()
        self.dis_kaba()
        _, kanal = self.dis_finis()
        self.kanal(kanal)
        self.ic()
        self.kesme_isl()
        return self

    def ozet(self):
        uc = [I.uc.ad for I in self.islemler]
        return dict(islem=len(self.islemler), sure=sum(I.sure for I in self.islemler),
                    takim=len(set(uc)), degisim=sum(1 for a, b in zip(uc, uc[1:]) if a != b),
                    cap=2 * float(self.Ro.max()), boy=float(self.zon - self.zarka), delik=self.delik,
                    **self.sapma())

    def sapma(self):
        m = (self.zg > self.zarka + DZ) & (self.zg < self.zon - DZ)
        z = self.zg[m]
        R = [np.interp(z + k * DZ, self.zs, self.Ro) for k in (-1, 0, 1)]
        d = self.stok_o[m] - R[1]
        dal = np.minimum(self.stok_o[m] - np.minimum.reduce(R), 0)    # dik duvarda bir hucrelik ornekleme payi
        return dict(kalan=float(max(d.max(), 0)), dalma=float(-dal.min()), bitti=float((np.abs(d) <= 0.01).mean() * 100))


def _araliklar(m):
    m = np.concatenate([[False], np.asarray(m, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _sadelestir(P, K, tol=0.002):
    """Ayni dogru uzerindeki ara noktalari at (Douglas-Peucker benzeri, yalniz es dogrusal)."""
    keep = [0]
    for i in range(1, len(P) - 1):
        a, b, c = P[keep[-1]], P[i], P[i + 1]
        ab, ac = b - a, c - a
        cr = abs(ab[0] * ac[1] - ab[1] * ac[0]) / max(np.linalg.norm(ac), 1e-9)
        if cr > tol or K[i] != K[i + 1]:
            keep.append(i)
    keep.append(len(P) - 1)
    return P[keep], K[keep]
