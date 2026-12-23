"""3+2 eksen planlayici: yon secimi, takim secimi, kaba/finis yollari, kalan malzeme.

Yontem: her takim yonunde parca bir yukseklik haritasidir. Takimin inebilecegi en alt
konum haritanin takim profiliyle genisletilmesidir (dilation); tutucu ve sap da ayni
yolla, o andaki KALAN MALZEMEYE karsi kontrol edilir. Kaynaklar: KAYNAKLAR/KAYNAKLAR.md
"""
import itertools, math
import numpy as np
from scipy.ndimage import maximum_filter1d, maximum_filter, distance_transform_edt as edt
from scipy.spatial import cKDTree
from contourpy import contour_generator
from .ag import BOS, yukseklik, doluluk, yuzey_ornekle, normaller
from .takim import kutuphane, kesme

PAY = 0.5          # kabada birakilan finis payi (mm)
TOL = 0.01         # "bitti" sayilan kalan (mm)
KABUK = 0.008      # kure takimda birakilan iz yuksekligi (mm)
TUT_BOS = 1.0      # tutucu/sap guvenlik boslugu (mm)
TAKIM_DK, YON_DK = 0.5, 0.1   # dakika; doner masada yon degisimi ucuz, takim degisimi pahali
RAMPA = math.radians(3)        # kanala/cebe giris acisi
EGIM_SINIR = 120               # doner masa: tabla normaline gore en buyuk takim egimi (derece)
TUTMA = 8.0                    # mengene tutma payi (mm)
CENE = 6.0                     # cenenin tuttugu yukseklik (mm)
HIZLI = 10000.0    # bosta ilerleme mm/dk
YAKLAS = 1500.0    # kesmeden, duvar yaninda inis mm/dk
KENAR = 14.0


# ---------- genisletme (dilation) ----------
def _kaydir(out, F, s):
    n = len(F)
    if s >= 0:
        np.maximum(out[:n - s], F[s:], out=out[:n - s])
    else:
        np.maximum(out[-s:], F[:n + s], out=out[-s:])


def disk_enb(H, r):
    """Yaricapi r hucre olan disk icindeki en buyuk deger."""
    out = np.full_like(H, BOS * 2)
    for d in range(int(r) + 1):
        w = int(math.sqrt(r * r - d * d))
        F = maximum_filter1d(H, 2 * w + 1, axis=1, mode='nearest')
        _kaydir(out, F, d)
        if d:
            _kaydir(out, F, -d)
    return out


def kure_enb(H, r, h):
    """Kure uclu takimin uc yuksekligi (disk yerine kure profili)."""
    out = np.full_like(H, BOS * 2)
    m = int(r / h)
    T = H.T.copy()
    for i in range(-m, m + 1):
        for j in range(-m, m + 1):
            d2 = (i * i + j * j) * h * h
            if d2 <= r * r:
                p = r - math.sqrt(r * r - d2)
                a = H[max(0, i):H.shape[0] + min(0, i), max(0, j):H.shape[1] + min(0, j)]
                b = out[max(0, -i):H.shape[0] + min(0, -i), max(0, -j):H.shape[1] + min(0, -j)]
                np.maximum(b, a - p, out=b)
    return out


def kaba_enb(H, r, h):
    """Buyuk disk icin hizli ve GUVENLI (hep yukari yuvarlayan) genisletme."""
    k = max(1, int(round(1.0 / h)))
    nu, nv = H.shape
    pu, pv = -nu % k, -nv % k
    K = np.pad(H, ((0, pu), (0, pv)), mode='edge').reshape((nu + pu) // k, k, (nv + pv) // k, k).max((1, 3))
    return np.repeat(np.repeat(disk_enb(K, r / (h * k) + 1.5), k, 0), k, 1)[:nu, :nv]


# ---------- takim yonu ----------
class Yon:
    def __init__(self, a, kutu, h):
        a = np.asarray(a, float); self.a = a = a / np.linalg.norm(a)
        y = np.array([0, 1., 0]) if abs(a[1]) < 0.9 else np.array([1., 0, 0])
        u = np.cross(y, a); u /= np.linalg.norm(u)
        self.R = np.stack([u, np.cross(a, u), a])
        kose = np.array(list(itertools.product(*kutu))) @ self.R.T
        self.h = h
        self.u0, self.v0 = kose[:, 0].min() - KENAR, kose[:, 1].min() - KENAR
        self.nu = int((np.ptp(kose[:, 0]) + 2 * KENAR) / h) + 1
        self.nv = int((np.ptp(kose[:, 1]) + 2 * KENAR) / h) + 1

    def ad(self, yukari=(0, 0, 1)):
        """Baglamanin tabla yonune gore egim ve donus (2. baglamada parca ters durur)."""
        a = self.a * ([1, -1, -1] if yukari[2] < 0 else 1)
        t = math.degrees(math.acos(np.clip(a[2], -1, 1)))
        if t < 0.5:
            return 'Üst (Z)'
        return 'Eğim %.0f°, dönüş %.0f°' % (t, round(math.degrees(math.atan2(a[1], a[0]))) % 360)

    def harita(self, t):
        return yukseklik(t @ self.R.T, self.u0, self.v0, self.h, self.nu, self.nv)

    def hucre(self, p):
        i = np.rint((p[:, 0] - self.u0) / self.h).astype(int)
        j = np.rint((p[:, 1] - self.v0) / self.h).astype(int)
        return np.clip(i, 0, self.nu - 1), np.clip(j, 0, self.nv - 1)


class Islem:
    """Bir operasyon: yol parca koordinatinda, tur 0 bosta / 1 kesme / 2 dalma / 3 yaklasma / 4 rampa."""
    def __init__(self, **k):
        self.__dict__.update(k)


class Baglama:
    """Bir baglama: tabla yukari yonu, fikstur (engel) ve dokunulmayacak bolge (parca koordinatinda)."""
    def __init__(self, ad, yukari, engel, koru=None):
        self.ad, self.yukari, self.engel, self.koru = ad, np.asarray(yukari, float), engel, koru


BAGLAMALAR = {'alttan': 'Alttan vakum / hidrolik plaka', 'mengene': 'Mengene + tutma payı, ters çevirerek 2 bağlama',
              'kendi': 'Kendi fikstürüm (STL)'}


class Planlayici:
    def __init__(self, ucgen, malzeme=None, haber=None, pay_yan=2.0, pay_ust=2.0, baglama='alttan', fikstur=None):
        self.kes = kesme(); self.takimlar = kutuphane()
        self.malzeme = malzeme or next(iter(self.kes['malzemeler']))
        self.haber = haber or (lambda o, m: None)
        self.t = ucgen
        lo, hi = ucgen.reshape(-1, 3).min(0), ucgen.reshape(-1, 3).max(0)
        self.lo, self.hi = lo, hi
        self.bag_tur = baglama
        alt_pay = TUTMA if baglama == 'mengene' else 0.0
        kl, kh = lo - [pay_yan, pay_yan, alt_pay], hi + [pay_yan, pay_yan, pay_ust]
        self.kutu = list(zip(kl, kh))
        boy = float(np.max(kh - kl))
        self.h = max(0.25, boy / 500)          # yol haritasi adimi
        self.hs = max(0.5, boy / 220)          # secim haritasi adimi
        self.hv = max(0.3, boy / 350)          # voksel (yalniz kalan stok icin; yuzey olcumu bundan bagimsiz)
        n = np.ceil((kh - kl) / self.hv).astype(int)
        self.vx0 = (kl + self.hv / 2).astype(np.float32)
        self.boyut = tuple(int(k) for k in n)
        self.stok = np.ones(int(np.prod(n)), bool)
        self.ic = doluluk(ucgen, self.vx0, self.hv, self.boyut).ravel()
        self.baglamalar = self.baglama_kur(baglama, fikstur, np.array(kl), np.array(kh))
        self.D, self.DN, _ = yuzey_ornekle(ucgen, 0.25)
        self.Q, self.N, self.A = yuzey_ornekle(ucgen, max(0.8, boy / 250))
        # her baglamada fiksture degen yuzey hedef degildir (or. plakaya oturan alt yuz)
        deg = np.ones(len(self.Q), bool)
        for B in self.baglamalar:
            e = yuzey_ornekle(B.engel, 0.5)[0]
            deg &= cKDTree(e).query(self.Q)[0] < 0.6 if len(e) else False
        self.Q, self.N, self.A = self.Q[~deg], self.N[~deg], self.A[~deg]
        self.kalan = np.full(len(self.Q), np.inf)
        self.dalma = np.zeros(len(self.Q))
        self.b = 0
        self.islemler = []
        self._hc = {}

    def baglama_kur(self, tur, fikstur, kl, kh):
        lo, hi = self.lo, self.hi
        if tur == 'kendi':
            if fikstur is None or not len(fikstur):
                raise ValueError('Fikstür STL dosyası seçilmedi')
            return [Baglama('Kendi fikstürü', (0, 0, 1), fikstur)]
        if tur == 'mengene':
            def mengene(z0, z1, govde_alt):
                x0, x1, y0, y1 = kl[0] - 10, kh[0] + 10, kl[1], kh[1]
                g = _kutu_ag([x0, y0 - 20, govde_alt[0]], [x1, y1 + 20, govde_alt[1]])
                return np.concatenate([g, _kutu_ag([x0, y0 - 20, z0], [x1, y0, z1]), _kutu_ag([x0, y1, z0], [x1, y1 + 20, z1])])
            b1 = Baglama('1. bağlama: tutma payından', (0, 0, 1), mengene(kl[2], kl[2] + CENE, (kl[2] - 80, kl[2])),
                         koru=_kutu_ag(kl, [kh[0], kh[1], lo[2]]))
            # 2. baglama: parca ters cevrilir, cene bitmis parcanin ust kenarindan (yumusak cene) tutar
            y0, y1 = lo[1], hi[1]
            g2 = np.concatenate([_kutu_ag([kl[0] - 10, y0 - 20, hi[2]], [kh[0] + 10, y1 + 20, hi[2] + 80]),
                                 _kutu_ag([kl[0] - 10, y0 - 20, hi[2] - CENE], [kh[0] + 10, y0, hi[2]]),
                                 _kutu_ag([kl[0] - 10, y1, hi[2] - CENE], [kh[0] + 10, y1 + 20, hi[2]])])
            return [b1, Baglama('2. bağlama: ters çevrilmiş', (0, 0, -1), g2)]
        return [Baglama('Plaka', (0, 0, 1), _kutu_ag(lo + [1, 1, -60], np.array([hi[0] - 1, hi[1] - 1, lo[2]])))]

    def xyz(self, maske):
        """Secili voksellerin merkezleri."""
        i = np.flatnonzero(maske)
        return (self.vx0 + np.stack(np.unravel_index(i, self.boyut), 1).astype(np.float32) * np.float32(self.hv))

    def __getstate__(self):
        """Pencereye gonderilirken agir ara veriler tasinmaz."""
        return {k: v for k, v in self.__dict__.items() if k not in ('haber', '_hc', 'D', 'DN', 'takimlar')}

    # ---- haritalar ----
    def haritalar(self, yon):
        """(hedef: parca + korunan bolge, engel: hedef + fikstur) yukseklik haritalari."""
        k = (tuple(np.round(yon.a, 5)), yon.h, self.b)
        if k not in self._hc:
            B = self.baglamalar[self.b]
            P = yon.harita(self.t)
            if B.koru is not None:
                P = np.maximum(P, yon.harita(B.koru))
            self._hc[k] = (P, np.maximum(P, yon.harita(B.engel)))
        return self._hc[k]

    def stok_harita(self, yon, parca=True):
        """Kalan stogun ust yuzu (parcanin kendisi tam haritasiyla eklenir)."""
        W = np.full((yon.nu, yon.nv), BOS, np.float32)
        p = self.xyz(self.stok & ~self.ic) @ yon.R.T.astype(np.float32)
        if len(p):
            i, j = yon.hucre(p)
            np.maximum.at(W, (i, j), p[:, 2] + self.hv / 2 * float(np.abs(yon.a).sum()))
            W = maximum_filter(W, 2 * int(math.ceil(self.hv / yon.h / 2)) + 1)
        return np.maximum(W, yon.harita(self.t)) if parca else W

    def govde_alt_sinir(self, tk, Z, h):
        """Sap ve tutucunun Z yuksekliklerine carpmamasi icin en dusuk uc konumu."""
        s = kaba_enb(Z, tk.tut_r + TUT_BOS, h) - tk.cikma + TUT_BOS
        if tk.sap_r > tk.r:
            s = np.maximum(s, kaba_enb(Z, tk.sap_r + 0.3, h) - tk.rahat + TUT_BOS)
        return s

    # ---- aday yonler ----
    def adaylar(self):
        Y = [np.array(v, float) for v in [(0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]]
        n, al = normaller(self.t)
        k, inv = np.unique(np.round(n, 2), axis=0, return_inverse=True)
        top = np.bincount(inv.ravel(), al)
        for i in np.argsort(-top):
            if top[i] < 0.004 * al.sum() or len(Y) >= 14:
                break
            v = n[inv.ravel() == i][0]
            if all(v @ y < math.cos(math.radians(2)) for y in Y):
                Y.append(v)
        Y.append(np.array([0, 0, -1.]))
        up = self.baglamalar[self.b].yukari
        return [Yon(v, self.kutu, self.hs) for v in Y if v @ up >= math.cos(math.radians(EGIM_SINIR)) - 1e-6]

    # ---- kaba ----
    def kaba_sinir(self, tk, yon, P, O):
        e = max(1.0, (tk.r + PAY) / yon.h + 1)
        return disk_enb(np.where(P > BOS / 2, np.maximum(O, P + PAY), O), e)

    def kaba_secim(self, adaylar):
        duz = [t for t in self.takimlar if not t.kure and t.d >= 6]
        fazla = self.xyz(self.stok & ~self.ic)
        kal = np.ones(len(fazla), bool)
        eris = []
        for y in adaylar:
            P, O = self.haritalar(y)
            p = fazla @ y.R.T; i, j = y.hucre(p)
            a = np.zeros(len(fazla), bool)
            taban = self._taban(y)
            for t in duz[:3]:
                C = np.maximum(np.maximum(self.kaba_sinir(t, y, P, O), self.govde_alt_sinir(t, O, y.h)), taban)
                a |= p[:, 2] > -disk_enb(-C, t.r / y.h)[i, j]
            eris.append(a)
        sira = []
        while True:
            k = [int((a & kal).sum()) for a in eris]
            b = int(np.argmax(k))
            if k[b] * self.hv ** 3 < max(60.0, 0.002 * self.stok.size * self.hv ** 3):
                return sira
            sira.append(adaylar[b]); kal &= ~eris[b]

    def _taban(self, y):
        """Bu yonde inilebilecek en alt seviye: parcanin, korunan bolge varsa onun da ustu."""
        z = float((self.t @ y.R.T)[..., 2].min())
        B = self.baglamalar[self.b]
        return max(z, float((B.koru @ y.R.T)[..., 2].max())) if B.koru is not None and y.a[2] > 0.99 else z

    def takim_sirasi(self, y):
        """Toplam sureyi en aza indiren buyukten kucuge takim dizisi."""
        P, O = self.haritalar(y); W = self.stok_harita(y)
        duz = sorted([t for t in self.takimlar if not t.kure and t.d >= 6], key=lambda t: -t.d)
        taban = self._taban(y)
        alt = np.maximum(np.where(P > BOS / 2, P + PAY, taban), taban)
        S, hiz = [], []
        for t in duz:
            C = np.maximum(np.maximum(self.kaba_sinir(t, y, P, O), self.govde_alt_sinir(t, O, y.h)), taban)
            S.append(np.maximum(-disk_enb(-C, t.r / y.h), alt))
            hiz.append(t.d * 0.45 * t.d * t.parametre(self.malzeme, self.kes)[1])
        hac = lambda Z: float(np.maximum(0, W - Z).sum()) * y.h ** 2
        enaz = hac(np.minimum.reduce(S))
        iyi = None
        for m in (1, 2, 3):
            for d in itertools.combinations(range(len(duz)), m):
                Z, v0, sure = W, 0.0, 0.0
                for i in d:
                    Z = np.minimum(Z, S[i]); v = hac(Z)
                    sure += (v - v0) / hiz[i] * 1.5 + 2 * TAKIM_DK; v0 = v
                ceza = (hac(np.minimum.reduce(S)) - v0) / min(hiz) * 4
                if iyi is None or sure + ceza < iyi[0]:
                    iyi = (sure + ceza, [duz[i] for i in d])
        return iyi[1] if enaz > 20 else []

    def kaba(self, yk, tk):
        y = Yon(yk.a, self.kutu, self.h)
        P, O = self.haritalar(y); W = self.stok_harita(y)
        r3 = self.t @ y.R.T
        taban = self._taban(y)
        C = self.kaba_sinir(tk, y, P, O)
        nrm, al = normaller(self.t)
        duz = nrm @ y.a > 0.9999
        yuz = [z + PAY for z in _kume(r3[duz][..., 2].mean(1), al[duz], 3.0)] + [taban]
        ap = min(tk.d, tk.agiz)
        ust = float(W.max())
        sev = []
        z = ust
        for alt in sorted([q for q in yuz if q < ust - 0.3], reverse=True):
            n = max(1, math.ceil((z - alt) / ap - 1e-6))
            sev += list(z - (z - alt) / n * np.arange(1, n + 1)); z = alt
        parca, esik = [], 0.7 * self.hv + 0.4   # payin ustundeki ince kabuk icin ayri kaba yapilmaz
        for z in sev:
            M = (C <= z + 1e-4) & (self.govde_alt_sinir(tk, np.maximum(O, W), y.h) <= z + 1e-4)
            uzak = edt(P <= z) * y.h if (P > z).any() else np.full(P.shape, 99.0)
            ger = (W > z + esik) & (P < z) & (uzak > PAY + 2 * y.h + self.hv)
            if not M.any() or not ger.any():
                continue
            yakin = edt(~ger) * y.h <= tk.r
            s = self.halkalar(y, M, z, 0.45 * tk.d, lambda p: yakin[y.hucre(p)])
            if s:
                parca.append((s, M, z))
                W = np.minimum(W, self.supur(y, tk, np.concatenate(s)))
        return self.bitir(y, tk, 'Kaba', parca, ap, 0.45 * tk.d)

    # ---- yol parcalari ----
    def halkalar(self, y, M, z, adim, gerek, yalniz_kenar=False):
        if M.all():                       # hicbir engel yok (yuzey alma): isin oldugu alani halkala
            if yalniz_kenar:
                return []
            i, j = np.indices(M.shape)
            g = gerek(np.column_stack([y.u0 + i.ravel() * y.h, y.v0 + j.ravel() * y.h, np.full(M.size, z)])).reshape(M.shape)
            E = np.maximum(edt(np.pad(g, 1))[1:-1, 1:-1] - 0.4 * adim / 0.9 / y.h, 0)
        else:
            E = edt(np.pad(M, 1))[1:-1, 1:-1]
        g = contour_generator(z=E, name='serial')
        sonuc, k = [], 0
        ust = float(E.max())
        while True:
            l = 0.999 + k * adim / y.h
            if l > ust:
                break
            for c in g.lines(l):
                p = np.column_stack([y.u0 + c[:, 1] * y.h, y.v0 + c[:, 0] * y.h, np.full(len(c), z)])
                sonuc += _parcala(p, gerek(p), 1.0)
            if yalniz_kenar:
                break
            k += 1
        return sonuc

    def supur(self, y, tk, p):
        """Takimin gectigi yerde biraktigi yuzey."""
        i, j = y.hucre(p)
        Z = np.full((y.nu, y.nv), -BOS, np.float32)
        np.minimum.at(Z, (i, j), p[:, 2])
        return -(kure_enb(-Z, tk.r, y.h) if tk.kure else disk_enb(-Z, tk.r / y.h))

    def bitir(self, y, tk, tur, parca, ap, ae, kayma=False, hedef_alan=0.0):
        """Parcalari sirala, bagla, stoktan dus, olc, listeye ekle."""
        if not parca:
            return None
        W = np.maximum(self.stok_harita(y), self.haritalar(y)[1])
        guv = float(W.max()) + 5
        # takimin TUM genisligi altindaki en yuksek malzeme: (guvenlik payli, paysiz)
        genis = lambda Z: (disk_enb(Z, tk.r / y.h + 2), disk_enb(Z, max(1, tk.r / y.h - 2.5)))
        Wg = genis(W)
        # yerel geri cekilme: takim, sap ve tutucu yolun ustundeki malzemeyi asacak kadar kalk
        cekil = lambda W: np.maximum.reduce([disk_enb(W, tk.r / y.h + 2), disk_enb(W, tk.sap_r / y.h + 1) - tk.rahat,
                                             disk_enb(W, tk.tut_r / y.h + 1) - tk.cikma])
        Wr = cekil(W)
        Ws = disk_enb(self.stok_harita(y, False), max(1, tk.r / y.h - 2.5)) if tur == 'Kaba' else None   # parca haric stok
        if kayma:                                          # kayma baglantisi icin parca (+fikstur) haritasi, takim profiliyle
            O = self.haritalar(y)[1]
            Ck = kure_enb(O, tk.r, y.h) if tk.kure else disk_enb(O, tk.r / y.h)
        P, K, son = [], [], None
        for seg, M, z in parca:
            seg0 = seg; seg = list(seg)
            while seg:
                if son is None:
                    i, ters = 0, False
                else:
                    d0 = [np.hypot(*(s[0, :2] - son[:2])) for s in seg]
                    d1 = [np.hypot(*(s[-1, :2] - son[:2])) for s in seg]
                    i = int(np.argmin(np.minimum(d0, d1))); ters = d1[i] < d0[i]
                s = seg.pop(i)
                if ters:
                    s = s[::-1]
                if len(s) > 3 and np.allclose(s[0], s[-1]) and son is not None:
                    q = int(np.argmin(np.hypot(*(s[:, :2] - son[:2]).T)))
                    s = np.concatenate([s[q:-1], s[:q + 1]])
                bag = None
                if son is not None and M is not None and abs(son[2] - s[0, 2]) < 1e-6:
                    L = np.hypot(*(s[0, :2] - son[:2]))
                    if L < 3 * tk.d:
                        q = np.linspace(son, s[0], int(L / y.h) + 2)
                        if M[y.hucre(q)].all():
                            bag = q
                elif son is not None and kayma and np.linalg.norm(s[0] - son) < 3 * y.h + ae:
                    q = np.linspace(son, s[0], int(np.linalg.norm(s[0] - son) / (0.25 * y.h)) + 2)
                    if (q[:, 2] >= Ck[y.hucre(q)] - TOL).all():     # kayarak gecis parcayi kesmiyorsa
                        bag = s[:1]
                if bag is None:
                    cik_i = len(P)
                    wz, wd = [float(Z[y.hucre(s[:1])][0]) + 1 for Z in Wg]
                    if Ws is not None:                    # bosluktan girilebiliyorsa oradan gir, rampa gerekmez
                        hs = Ws[y.hucre(s)]
                        if hs.min() <= s[0, 2] + 0.05 and hs[0] > s[0, 2] + 0.05:
                            if np.allclose(s[0], s[-1]):
                                q = int(np.argmin(hs)); s = np.concatenate([s[q:-1], s[:q + 1]])
                            elif hs[-1] < hs[0]:
                                s = s[::-1]
                    ust = float(Ws[y.hucre(s[:1])].max()) if Ws is not None else BOS
                    if Ws is not None and ust > s[0, 2] + 0.05:
                        ust = float(Ws[y.hucre(s)].max())
                    ramp = _rampa(s, ust - s[0, 2], tk.d) if ust - s[0, 2] > 0.05 else None
                    b0 = s[0] if ramp is None else ramp[0]
                    if ramp is not None:
                        wz, wd = [float(Z[y.hucre(b0[None])][0]) + 1 for Z in Wg]
                    zr = guv
                    if son is not None:
                        L = np.hypot(*(b0[:2] - son[:2]))
                        q = np.linspace(son, b0, int(L / y.h) + 2)
                        zr = min(guv, max(float(Wr[y.hucre(q)].max()), son[2], b0[2]) + 2.0)
                        P.insert(cik_i, [[son[0], son[1], zr]]); K.insert(cik_i, [0])
                    n = max(2, int((zr - b0[2]) / 1.0))
                    in_ = np.column_stack([np.full(n, b0[0]), np.full(n, b0[1]), np.linspace(zr, b0[2], n)])
                    P.append(in_); K.append(np.where(in_[:, 2] > wz, 0, np.where(in_[:, 2] > wd, 3, 2)))
                    if ramp is not None:
                        P.append(ramp); K.append(np.full(len(ramp), 4))
                else:
                    P.append(bag); K.append(np.ones(len(bag), int))
                P.append(s); K.append(np.ones(len(s), int)); son = s[-1]
            if M is not None:                             # kat bitti: acilan yere hizli inilebilir
                S0 = self.supur(y, tk, np.concatenate(seg0))
                W = np.minimum(W, S0); Wg = genis(W); Wr = cekil(W)
                if Ws is not None:
                    Ws = np.minimum(Ws, disk_enb(S0, max(1, tk.r / y.h - 2.5)))
        P.append([[son[0], son[1], guv]]); K.append([0])
        p = np.concatenate(P); k = np.concatenate(K).astype(int)
        kes = p[k > 0]
        ek, ed = self.kalan, self.dalma
        self.olc(y, tk, kes if tk.kure else p[k == 1])   # rampa yukaridan iner; bitmis yuzeyi belirlemez
        if hedef_alan and self.A[(ek > TOL) & (self.kalan <= TOL)].sum() < max(3.0, 0.08 * hedef_alan):
            self.kalan, self.dalma = ek, ed               # ise yaramayan islem eklenmez
            return None
        S = self.supur(y, tk, kes)
        canli = np.flatnonzero(self.stok & ~self.ic)
        v = self.xyz(self.stok & ~self.ic) @ y.R.T.astype(np.float32)
        sil = v[:, 2] > S[y.hucre(v)]
        hacim = float(sil.sum()) * self.hv ** 3
        self.stok[canli[sil]] = False
        n, vf, vc, fz = tk.parametre(self.malzeme, self.kes)
        L = np.linalg.norm(np.diff(p, axis=0), axis=1); kt = k[1:]
        sure = L[kt == 1].sum() / vf + L[kt == 2].sum() / (0.5 * vf) + L[kt == 0].sum() / HIZLI + L[kt == 3].sum() / YAKLAS + L[kt == 4].sum() / vf
        I = Islem(tur=tur, takim=tk, eksen=y.a, yon=y.ad(self.baglamalar[self.b].yukari), yol=p @ y.R, k=k, sure=float(sure), devir=n, ilerleme=vf,
                  vc=vc, fz=fz, ap=ap, ae=ae, hacim=hacim, kesme_boyu=float(L[(kt == 1) | (kt == 2) | (kt == 4)].sum()),
                  stok=np.packbits(self.stok), kalan=self.kalan.copy(), baglama=self.b, dalma_enb=float(-self.dalma.min()))
        self.islemler.append(I)
        self.haber(None, '%d. %s · %s · %s · %.1f dk' % (len(self.islemler), tur, tk.ad, I.yon, sure))
        return I

    def olc(self, y, tk, p):
        """Her yuzey noktasinda kalan (+) ve dalma (-): haritadan bagimsiz, takim geometrisiyle."""
        q = self.Q @ y.R.T
        if tk.kure:
            g = cKDTree(p + [0, 0, tk.r]).query(q)[0] - tk.r
        else:
            g = np.full(len(q), np.inf)
            z = np.round(p[:, 2], 3)
            for s in np.unique(z):
                d = cKDTree(p[z == s][:, :2]).query(q[:, :2])[0] - tk.r   # yatay bosluk
                b = s - q[:, 2]                                            # dikey bosluk
                g = np.minimum(g, np.where((d <= 0) & (b <= 0), np.maximum(d, b), np.hypot(np.maximum(d, 0), np.maximum(b, 0))))
        self.kalan = np.minimum(self.kalan, np.maximum(g, 0))
        self.dalma = np.minimum(self.dalma, g)

    # ---- finis ----
    def finis_adaylari(self, adaylar):
        out = []
        for y in adaylar:
            P, O = self.haritalar(y)
            q, n = self.Q @ y.R.T, self.N @ y.R.T
            for t in self.takimlar:
                G = self.govde_alt_sinir(t, O, y.h)
                C = np.maximum(kure_enb(O, t.r, y.h) if t.kure else disk_enb(O, t.r / y.h), G)
                _, vf, _, _ = t.parametre(self.malzeme, self.kes)
                if t.kure:
                    c = q + n * (t.r + y.h * 0.5)
                    st = 2 * math.sqrt(2 * t.r * KABUK - KABUK ** 2)
                    out.append((y, t, 'kure', (n[:, 2] > -0.02) & (C[y.hucre(c)] <= c[:, 2] - t.r + 0.4), st * vf))
                else:
                    S = -disk_enb(-C, t.r / y.h + 1)
                    out.append((y, t, 'taban', (n[:, 2] > 0.9998) & (S[y.hucre(q)] <= q[:, 2] + 0.1), 0.45 * t.d * vf))
                    c = q + n * (t.r + y.h)
                    out.append((y, t, 'duvar', (np.abs(n[:, 2]) < 0.02) & (C[y.hucre(c)] <= q[:, 2] + 0.1),
                                0.6 * min(t.d, 0.8 * t.agiz) * vf))
        return out

    def finis(self, adaylar):
        ad = self.finis_adaylari(adaylar)
        top = self.A.sum(); denendi = set(); acik = []
        for _ in range(150):
            eksik = self.kalan > TOL
            self.haber(40 + 58 * (1 - self.A[eksik].sum() / top), None)
            iyi = None
            for i, (y, t, tip, m, hiz) in enumerate(ad):
                if i in denendi:
                    continue
                a = self.A[m & eksik].sum()
                if a < max(4.0, 0.0008 * top):
                    continue
                son = self.islemler[-1] if self.islemler else None
                sure = a / hiz * 1.3 + (0 if son and son.takim.ad == t.ad else TAKIM_DK) \
                    + (0 if any(np.allclose(y.a, x) for x in acik) else YON_DK)
                if iyi is None or a / sure > iyi[0]:
                    iyi = (a / sure, i)
            if iyi is None:
                return
            i = iyi[1]; denendi.add(i)
            y, t, tip, m, _ = ad[i]
            if self.finis_yol(y.a, t, tip, m & eksik):
                acik.append(y.a)

    def finis_yol(self, a, tk, tip, hedef):
        y = Yon(a, self.kutu, self.h); h = y.h
        P, O = self.haritalar(y)
        q, n = self.Q[hedef] @ y.R.T, self.N[hedef] @ y.R.T
        W = np.maximum(O, self.stok_harita(y))
        G = self.govde_alt_sinir(tk, W, h)
        d = self.D @ y.R.T
        parca = []
        if tip == 'taban':
            C = np.maximum(disk_enb(O, tk.r / h + 1), G)
            ae = 0.45 * tk.d
            for z in _kume(q[:, 2], np.ones(len(q)), 3):
                M = C <= z + 2e-3
                ag = cKDTree(q[np.abs(q[:, 2] - z) < 0.02][:, :2])
                s = self.halkalar(y, M, z, ae, lambda p: ag.query(p[:, :2])[0] < tk.r)
                if s:
                    parca.append((s, M, z))
                us = d[d[:, 2] > z + 0.02]                # dip kenari: duvara tam teget son tur
                if len(us):
                    en = cKDTree(us[:, :2])
                    s = self.halkalar(y, M, z, 1, lambda p: (en.query(p[:, :2])[0] < tk.r + 4 * h) & (ag.query(p[:, :2])[0] < tk.r + 2 * h), True)
                    s = [w for c in s for w in _duzelt_yatay(c, en, tk.r, h)]
                    if s:
                        parca.append((s, None, z))
            return self.bitir(y, tk, 'Finiş taban', parca, PAY, ae, hedef_alan=float(self.A[hedef].sum()))
        if tip == 'duvar':
            C = np.maximum(disk_enb(O, tk.r / h + 1), G)
            r3 = self.t @ y.R.T; nr, al = normaller(self.t)
            duz = np.abs(nr @ y.a) > 0.9999
            yuz = _kume(r3[duz][..., 2].mean(1), al[duz], 3.0) if duz.any() else []
            ust, alt = q[:, 2].max(), max(q[:, 2].min(), float(r3[..., 2].min()))
            ap = min(tk.d, 0.8 * tk.agiz); z = ust; sev = []
            for b in sorted({round(v, 4) for v in yuz if alt - 0.01 <= v < ust - 0.05} | {round(alt, 4)}, reverse=True):
                k = max(1, math.ceil((z - b) / ap - 1e-6))
                sev += list(z - (z - b) / k * np.arange(1, k + 1)); z = b
            for z in sev:
                yk = q[(q[:, 2] > z - 0.01) & (q[:, 2] < z + ap + 0.5)]
                if not len(yk):
                    continue
                ag = cKDTree(yk[:, :2]); en = cKDTree(d[d[:, 2] > z + 0.02][:, :2]) if (d[:, 2] > z + 0.02).any() else None
                M = C <= z + 2e-3
                s = self.halkalar(y, M, z, 1, lambda p: ag.query(p[:, :2])[0] < tk.r + 4 * h, True)
                s = [w for c in s for w in _duzelt_yatay(c, en, tk.r, h)]
                if s:
                    parca.append((s, None, z))
            return self.bitir(y, tk, 'Finiş duvar', parca, ap, PAY, hedef_alan=float(self.A[hedef].sum()))
        # kure: yatik yerler satir satir, dik yerler seviye seviye
        C = kure_enb(O, tk.r, h)
        Cg = np.maximum(C, G)
        st = 2 * math.sqrt(2 * tk.r * KABUK - KABUK ** 2)
        en = cKDTree(d)
        for dik in (False, True):
            m = (n[:, 2] < 0.6) if dik else (n[:, 2] >= 0.6)
            if not m.any():
                continue
            ag = cKDTree(q[m])
            def gerek(p):
                return ag.query(p + [0, 0, tk.r], distance_upper_bound=tk.r + 0.6)[0] < tk.r + 0.6
            S = []
            if dik:
                for z in np.arange(q[m][:, 2].max() - tk.r * 0.2, q[m][:, 2].min() - tk.r, -st):
                    S += self.halkalar(y, Cg <= z, z, 1, gerek, True)
            else:
                i0, i1 = [int(f(y.hucre(q[m])[0])) for f in (np.min, np.max)]
                for sira, v in enumerate(np.arange(q[m][:, 1].min() - tk.r, q[m][:, 1].max() + tk.r, st * 0.85)):
                    i = np.arange(max(0, i0 - int(tk.r / h)), min(y.nu, i1 + int(tk.r / h)))
                    f = np.clip((v - y.v0) / h, 0, y.nv - 1.001); j = int(f); f -= j
                    zc = Cg[i, j] * (1 - f) + Cg[i, j + 1] * f
                    p = np.column_stack([y.u0 + i * h, np.full(len(i), v), zc])
                    if sira % 2:
                        p = p[::-1]
                    S += _parcala(p, (zc > BOS / 2) & gerek(p), 0.5)
            S = [w for c in S for w in _duzelt_kure(c, en, tk.r, h, tk.rahat - tk.r)]
            parca += [([s], None, 0) for s in S] if not dik else ([(S, None, 0)] if S else [])
        return self.bitir(y, tk, 'Finiş küre', parca, PAY, st, kayma=True, hedef_alan=float(self.A[hedef].sum()))

    # ---- tamami ----
    def calis(self):
        for self.b, B in enumerate(self.baglamalar):
            on = '%s · ' % B.ad if len(self.baglamalar) > 1 else ''
            self.haber(2 + 90 * self.b / len(self.baglamalar), on + 'Takım yönleri deneniyor')
            ad = self.adaylar()
            yon = self.kaba_secim(ad)
            liste = [(y, self.takim_sirasi(y)) for y in yon]
            # buyukten kucuge: once her yonde buyuk takim, sonra kucugu (takim degisimi az)
            for d in sorted({t.d for _, ts in liste for t in ts}, reverse=True):
                for y, ts in liste:
                    for t in ts:
                        if t.d == d:
                            self.haber(None, on + 'Kaba · %s · %s' % (t.ad, y.ad()))
                            self.kaba(y, t)
            self.haber(None, on + 'Finiş planlanıyor')
            self.finis(ad)
        self.haber(100, 'Bitti')
        return self

    def ozet(self):
        a = self.A / self.A.sum()
        deg = sum(1 for a, b in zip(self.islemler, self.islemler[1:]) if a.takim.ad != b.takim.ad)
        return dict(degisim=deg, baglama=len(self.baglamalar), islem=len(self.islemler), sure=sum(i.sure for i in self.islemler),
                    bitti=float(a[self.kalan <= TOL].sum() * 100), bitti01=float(a[self.kalan <= 0.1].sum() * 100), dalma=float(-self.dalma.min()),
                    dalma_alan=float(a[self.dalma < -0.02].sum() * 100),
                    kalan_hacim=float((self.stok & ~self.ic).sum() * self.hv ** 3), kalan_enb=float(np.max(np.minimum(self.kalan, 99))),
                    takim=len({i.takim.ad for i in self.islemler}), yon=len({i.yon for i in self.islemler}))


# ---------- yardimcilar ----------
def _kutu_ag(a, b):
    k = np.array(list(itertools.product(*zip(a, b))))
    yuz = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([[k[f[0]], k[f[i]], k[f[i + 1]]] for f in yuz for i in (1, 2)])


def _rampa(s, derin, d):
    """Malzemeye dik dalmak yerine yolun kendisi uzerinde egimle iner; sonunda s[0]'a, seviyeye varir."""
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1))])
    if L[-1] < 0.5 * d:
        return None
    toplam = derin / math.tan(RAMPA)
    kapali = np.allclose(s[0], s[-1])
    bacak = L[-1] if kapali else min(L[-1], 3 * d)
    n = int(math.ceil(toplam / bacak))
    if not kapali and n % 2:
        n += 1                                    # acik yolda git-gel; cift bacakla basa doner
    u = np.linspace(0, n * bacak, max(3, int(n * bacak / 0.5)))
    t = u % bacak if kapali else np.where((u // bacak) % 2 == 0, u % bacak, bacak - u % bacak)
    if not kapali:
        t[-1] = 0.0
    else:
        t = (L[-1] - (n * bacak - u)) % L[-1]
    xy = np.column_stack([np.interp(t, L, s[:, 0]), np.interp(t, L, s[:, 1])])
    z = s[0, 2] + derin * (1 - u / u[-1])
    return np.column_stack([xy, z])[:-1]


def _kume(z, agirlik, enaz, tol=0.02):
    """Birbirine yakin yukseklikleri tek degere toplar."""
    if not len(z):
        return []
    s = np.argsort(z); z, w = z[s], agirlik[s]
    b = np.split(np.arange(len(z)), np.where(np.diff(z) > tol)[0] + 1)
    return [float(z[i].mean()) for i in b if w[i].sum() >= enaz]


def _parcala(p, m, enaz):
    """m dogru olan ardisik noktalari ayri parcalara boler (kapali halkada basi sona baglar)."""
    if not m.any():
        return []
    if m.all():
        return [p] if len(p) > 1 else []
    if len(p) > 3 and np.allclose(p[0], p[-1]):
        k = int(np.argmin(m)); p = np.concatenate([p[k:-1], p[:k + 1]]); m = np.concatenate([m[k:-1], m[:k + 1]])
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return [p[a:b] for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])
            if b - a > 1 and np.linalg.norm(p[b - 1] - p[a]) + (b - a) * 0.05 >= enaz * 0.5]


def _duzelt_yatay(p, en, r, h):
    """Duvar pasosunu duvara tam teget yapar; dalan nokta kalirsa atar."""
    if en is None:
        return [p]
    p = p.copy()
    for k in range(10):
        d, i = en.query(p[:, :2]); e = r - d
        m = (e > 1e-4) | ((np.abs(e) < 3 * h) & (k < 6))
        p[m, :2] += ((p[m, :2] - en.data[i[m]]) / np.maximum(d[m], 1e-6)[:, None]) * e[m][:, None]
    return _parcala(p, en.query(p[:, :2])[0] > r - 0.005, 1.0)


def _duzelt_kure(p, en, r, h, boy=0.0):
    c = p + [0, 0, r]
    for k in range(8):
        d, i = en.query(c); e = r - d
        m = (e > 1e-4) | ((np.abs(e) < 3 * h) & (k < 5))
        c[m] += (c[m] - en.data[i[m]]) / np.maximum(d[m], 1e-6)[:, None] * e[m][:, None]
    ok = en.query(c)[0] > r - 0.005
    # duzeltme merkezi yana (cikinti altina) itebilir: kure ustundeki silindirik govde de serbest olmali.
    # r/8 aralikli kure zinciri; aradaki en buyuk kacirma r(1 - sqrt(1 - 1/256)) ~ 0.002 r
    for t in np.arange(r / 8, boy + r / 8, r / 8):
        if not ok.any():
            break
        ok[ok] = en.query(c[ok] + [0, 0, t])[0] > r - 0.005
    return _parcala(c - [0, 0, r], ok, 0.5)
