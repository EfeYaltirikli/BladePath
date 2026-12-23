"""Takım yolu doğrulayıcı. Kullanım: UYGULAMA/.venv/bin/python YOL/dogrula/dogrula.py <ad>.yol.json [--hizli] [--cikti rapor.json] [--harita kalan.npz]
Motordan bağımsızdır: YOL/ içindeki hiçbir kodu kullanmaz, SDF ızgarası kurmaz. Yöntem ve hata payları: cekirdek.py başlığı ve rapordaki "hata_payi".
Çıkış kodu: 0 geçti, 1 kaldı, 2 dosya okunamadı."""
import os, sys, json, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cekirdek as ck

KOK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOL = .005                                                       # stok temasında sayısal pay (mm)
UST = 1.0                                                        # yüzey dikmesinin en çok boyu (mm)
SIN = dict(finis=.010, kaba=.020, boyun=.10, tutucu=1.0, baglama=1.0, hizli=.2)
BOLGE = ('kesici', 'boyun/sap', 'tutucu')


class Dur(Exception): pass


# ---------------------------------------------------------------- takım
def _yari(H, R, h, ust):
    """Profil yarıçapı; aynı h'de sıçrama varsa ust=True üst taraftaki, False alt taraftaki değer."""
    if ust: i = np.searchsorted(H, h, 'right')-1
    else: i = np.searchsorted(H, h, 'left')
    if H[i] == h: return R[i]
    if not ust: i -= 1
    return R[i]+(R[i+1]-R[i])*(h-H[i])/(H[i+1]-H[i])


def _zarf(p):
    """(h,r) noktalarının üst dışbükey zarfı."""
    z = []
    for q in p:
        while len(z) > 1 and (z[-1][0]-z[-2][0])*(q[1]-z[-2][1])-(z[-1][1]-z[-2][1])*(q[0]-z[-2][0]) >= 0: z.pop()
        z.append(q)
    return z


def takim_kur(t):
    """Profili dışbükey dönel parçalara ayırır. Gerçek takımdan en çok 0,0005 mm büyüktür, küçük olamaz."""
    P = np.array(t['profil'], float); H, R = P[:, 0], P[:, 1]; hk, ht = float(t['h_kesici']), float(t['h_tutucu']); 
    for i in range(1, len(H)):                                   # 1e-9'dan yakın h değerleri aynı sayılır (sıçrama)
        if H[i]-H[i-1] < 1e-9: H[i] = H[i-1]
    for x in (hk, ht): H[abs(H-x) < 1e-9] = x
    son = H[-1]; S, parca = [], []
    for b, (a, c) in enumerate(((H[0], min(hk, son)), (hk, min(ht, son)), (ht, son))):
        if c-a < 1e-9: continue
        ara = (H > a+1e-9) & (H < c-1e-9)
        p = [(a, _yari(H, R, a, True))]+[(h, r) for h, r in zip(H[ara], R[ara])]+[(c, _yari(H, R, c, False))]
        i = 0
        while i < len(p)-1:
            j = i+1
            while j+1 < len(p) and p[j+1][0]-p[j][0] > 1e-9:
                z = _zarf(p[i:j+2]); zh, zr = np.array(z).T; q = np.array(p[i:j+2])
                if (np.interp(q[:, 0], zh, zr)-q[:, 1]).max() > 5e-4: break
                j += 1
            z = _zarf(p[i:j+1]); ilk = len(S)
            if z[0][1] > 0: S.append((z[0][0], 0., 0., 1., z[0][1], -1., 0.))
            for (h0, r0), (h1, r1) in zip(z[:-1], z[1:]):
                l = math.hypot(h1-h0, r1-r0); S.append((h0, r0, (h1-h0)/l, (r1-r0)/l, l, -(r1-r0)/l, (h1-h0)/l))
            if z[-1][1] > 0: S.append((z[-1][0], z[-1][1], 0., -1., z[-1][1], 1., 0.))
            parca.append((ilk, len(S), b)); i = j
            if i+1 < len(p) and p[i+1][0]-p[i][0] <= 1e-9: i += 1      # sıçrama: sonraki parça üst taraftan başlar
    return dict(S=np.array(S), parca=np.array(parca, np.int64), hk=hk, ht=ht, son=son, P=P, Rk=max(r for h, r in P if h <= hk+1e-9))


def takim_denetle(ad, t, hata, uyari):
    try: P = np.array(t['profil'], float); hk, ht = float(t['h_kesici']), float(t['h_tutucu'])
    except Exception as e: hata.append(f'{ad}: profil/h_kesici/h_tutucu okunamadı ({e})'); return False
    if P.ndim != 2 or P.shape[1] != 2 or len(P) < 2 or not np.isfinite(P).all(): hata.append(f'{ad}: profil biçimi bozuk'); return False
    if (np.diff(P[:, 0]) < 0).any() or (P[:, 1] < 0).any() or P[-1, 0] <= P[0, 0]: hata.append(f'{ad}: profilde h artan değil ya da r eksi'); return False
    if abs(P[0, 0]) > 1e-9: hata.append(f'{ad}: profil h=0 (uç) ile başlamıyor')
    if not 0 < hk <= ht: hata.append(f'{ad}: 0 < h_kesici <= h_tutucu değil'); return False
    if P[-1, 0] <= ht+1e-6: hata.append(f'{ad}: profil h_tutucu üstüne çıkmıyor, tutucu tanımsız (tutucu denetlenemez)')
    if P[-1, 0] < hk: hata.append(f'{ad}: profil h_kesici altında bitiyor'); return False
    # anma ölçüsüyle karşılaştır: profil gerçek takımın içinde kalmamalı
    tip = t.get('tip', ''); T = takim_kur(t)
    if tip in ('kure', 'konik_kure', 'bull', 'duz') and 'R' in t and 'D' in t:
        r = float(t['R']); a = math.radians(float(t.get('koniklik', 0) or 0)); m = max(0., float(t['D'])/2-r) if tip in ('bull', 'duz') else 0.
        f = np.linspace(0, math.pi/2-a, 200); hh = r-r*np.cos(f); rr = m+r*np.sin(f); g = np.linspace(hh[-1], hk, 50)
        hh = np.r_[hh, g]; rr = np.r_[rr, rr[-1]+(g-hh[199])*math.tan(a)]; k = hh < hk-1e-6
        d = np.array([min(ck.uz2(T['S'], i0, i1, x, y)[0] for i0, i1, b in T['parca'] if b == 0) for x, y in zip(hh[k], rr[k])])
        if d.max() > 1e-3: hata.append(f'{ad}: profil anma takımından {d.max():.4f} mm küçük (D/R/koniklik ile uyuşmuyor)')
        elif d.max() > 2e-4: uyari.append(f'{ad}: profil yer yer anma takımından {d.max():.4f} mm küçük; biçim belgesi dıştan yaklaşmasını istiyor')
        elif -d.min() > .02: uyari.append(f'{ad}: profil anma takımından {-d.min():.3f} mm büyük')
    else: uyari.append(f'{ad}: "{tip}" için profil anma ölçüsüyle karşılaştırılmadı')
    return True


# ---------------------------------------------------------------- ağlar
def bol(T, boy, *ek):
    """Uzun kenarlı üçgenleri ikiye böler (şekil değişmez)."""
    T = T.copy(); bitti = [[] for _ in range(1+len(ek))]; ek = list(ek)
    while len(T):
        q = T.reshape(-1, 3, 3); L = np.linalg.norm(np.roll(q, -1, 1)-q, axis=2); e = L.argmax(1); u = L.max(1) > boy
        for l, a in zip(bitti, [T]+ek): l.append(a[~u])
        q = q[u]; e = e[u]; ek = [np.r_[a[u], a[u]] for a in ek]
        if not len(q): break
        s = np.arange(len(q)); f = (e+1) % 3; o = (q[s, e]+q[s, f])/2; A = q.copy(); B = q.copy(); A[s, f] = o; B[s, e] = o; T = np.r_[A, B].reshape(-1, 9)
    return [np.concatenate(l) for l in bitti]


class Ag:
    def __init__(s, T, etk=None):
        sira, s.C, s.H, s.sol, s.ia, s.ib = ck.agac_kur(T, 4); s.T = T[sira]; s.etk = None if etk is None else etk[sira]
        s.a = (s.T, s.C, s.H, s.sol, s.ia, s.ib)


def donel_ag(Q, boy=4., sag=.004):
    """(r,z) çokgeninin döndürülmüş yüzeyi; gerçek cismi içine alacak biçimde (en çok `sag` büyük)."""
    Q = np.array(Q, float); r0, z0 = Q.T; r1, z1 = np.roll(Q, -1, 0).T; yon = np.sign((r0*z1-r1*z0).sum()) or 1.
    n = max(24, math.ceil(math.pi/math.sqrt(2*sag/max(Q[:, 0].max(), 1.)))); f = np.arange(n+1)*2*math.pi/n; c, s = np.cos(f), np.sin(f); T = []
    for a, b, d, e in zip(r0, z0, r1, z1):
        l = math.hypot(d-a, e-b)
        if l < 1e-9 or (a < 1e-9 and d < 1e-9): continue
        k = 1/math.cos(math.pi/n) if yon*(e-b) >= 0 else 1.      # dışa bakan yüzey büyütülür, delik yüzeyi zaten içe kaçar
        m = math.ceil(l/boy); u = np.linspace(0, 1, m+1); R = (a+u*(d-a))*k; Z = b+u*(e-b)
        p = np.stack([R[:, None]*c, R[:, None]*s, np.broadcast_to(Z[:, None], (m+1, n+1))], 2)
        A, B, C, D = p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]
        T += [np.stack([A, B, C], 2).reshape(-1, 9), np.stack([A, C, D], 2).reshape(-1, 9)]
    T = np.concatenate(T); q = T.reshape(-1, 3, 3); al = np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1)
    return Ag(T[al > 1e-12])


# ---------------------------------------------------------------- dosya ve biçim
def oku(yol):
    d = json.load(open(yol, encoding='utf8')); k = yol[:-5] if yol.endswith('.json') else yol
    z = np.load(k+'.npz', allow_pickle=False); z = {a: z[a] for a in z.files}
    for y in (d.get('ag', ''), os.path.join(os.path.dirname(os.path.abspath(yol)), d.get('ag', '')), os.path.join(KOK, d.get('ag', '')), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(yol))), 'veri', str(d.get('parca'))+'.ag.npz')):      # son sıra: başka bilgisayardan kopyalanan sonuç
        if d.get('ag') and os.path.isfile(y): g = np.load(y, allow_pickle=False); return d, z, {a: g[a] for a in ('V', 'F', 'Y', 'etiket')}
    raise Dur(f"parça ağı bulunamadı: {d.get('ag')}")


def bicim(d, z, hata, uyari):
    """Biçim denetimi. Döner: sürdürülebilir mi."""
    for a, s in (('uc', 2), ('eks', 2), ('vf', 1), ('tur', 1), ('op', 1)):
        if a not in z: hata.append(f'npz içinde {a} yok'); return False
        if z[a].ndim != s or (s == 2 and z[a].shape[1] != 3) or len(z[a]) != len(z['uc']): hata.append(f'{a} boyutu yanlış: {z[a].shape}'); return False
    N = len(z['uc'])
    if N < 2: hata.append('satır yok'); return False
    if d.get('surum') != 1: hata.append(f"surum {d.get('surum')} (beklenen 1)")
    for a in ('uc', 'eks', 'vf'):
        k = ~np.isfinite(z[a].reshape(N, -1)).all(1)
        if k.any(): hata.append(f'{a}: {k.sum()} satırda NaN/sonsuz, ilk satır {np.argmax(k)}'); return False
    for a in ('simetri', 'emniyet', 'stok', 'baglama', 'takimlar', 'islemler'):
        if a not in d: hata.append(f'json içinde {a} yok'); return False
    S = d['simetri']
    if not isinstance(S, int) or S < 1: hata.append(f'simetri geçersiz: {S}'); return False
    try: ok = d['emniyet']['r'] > 0 and np.isfinite([d['emniyet']['r'], d['emniyet']['z']]).all()
    except Exception: ok = False
    if not ok: hata.append('emniyet geçersiz'); return False
    for ad, Q in [('stok', d['stok'])]+[(f'baglama[{i}]', q) for i, q in enumerate(d['baglama'])]:
        try: Q = np.array(Q, float); ok = Q.ndim == 2 and Q.shape[1] == 2 and len(Q) >= 3 and np.isfinite(Q).all() and Q[:, 0].min() > -1e-9
        except Exception: ok = False
        if not ok: hata.append(f'{ad}: (r,z) çokgeni geçersiz'); return False
    if not d['baglama']: uyari.append('baglama boş: bağlamaya çarpma denetlenemedi')
    n = np.linalg.norm(z['eks'], axis=1); k = abs(n-1) > 1e-6
    if k.any():
        hata.append(f'eks birim değil: {k.sum()} satır, ilk satır {np.argmax(k)}, boy {n[np.argmax(k)]:.6f}')
        if n.min() < 1e-6: return False
    if not np.isin(z['tur'], (0, 1, 2)).all(): hata.append('tur 0/1/2 dışında değer içeriyor'); return False
    k = (z['tur'] > 0) & (z['vf'] <= 0)
    if k.any(): hata.append(f'ilerlemesi sıfır/eksi kesme ya da bağlantı: {k.sum()} satır, ilk satır {np.argmax(k)}')
    k = (z['tur'] == 0) & (z['vf'] != 0)
    if k.any(): hata.append(f'hızlı harekette vf sıfır değil: {k.sum()} satır, ilk satır {np.argmax(k)}')
    op = z['op'].astype(np.int64); bas = np.r_[0, np.flatnonzero(np.diff(op))+1]; dos = [int(x) for x in op[bas]]; js = [i.get('no') for i in d['islemler']]
    if len(set(dos)) != len(dos): hata.append(f'işlem satırları bitişik değil: {dos}'); return False
    if (np.diff(dos) <= 0).any(): hata.append(f'işlem numaraları artan değil: {dos}')
    if dos != js: hata.append(f'npz işlemleri {dos}, json işlemleri {js}')
    for i in dos:
        if i not in js: hata.append(f'işlem {i} json içinde yok'); return False
    for b in bas:
        if z['tur'][b] != 0: hata.append(f'işlem {op[b]} ilk satırı hızlı değil (satır {b}): işlem sınırında ilerlemeyle sıçrama')
    son = np.r_[bas[1:], N]
    for a, b in zip(bas, son):
        if b-a < 2: hata.append(f'işlem {op[a]} tek satır')
    ayri = {i['no']: i for i in d['islemler']}
    for i in dos:
        t = ayri[i].get('takim')
        if t not in d['takimlar']: hata.append(f'işlem {i}: takım {t} tanımsız'); return False
        if ayri[i].get('sinif') not in ('kaba', 'yari_finis', 'finis'): hata.append(f"işlem {i}: sinif {ayri[i].get('sinif')!r} (finis sınırıyla denetlendi)")
        p = ayri[i].get('pay')
        if not isinstance(p, (int, float)) or not np.isfinite(p) or p < 0: hata.append(f'işlem {i}: pay geçersiz ({p})'); return False
    ok = True
    for ad in sorted({ayri[i]['takim'] for i in dos}): ok &= takim_denetle(ad, d['takimlar'][ad], hata, uyari)
    return ok


def hareketler(uc, ek, ilk):
    """Satır i'ye gelen hareket: [uç0, fark, eksen0, b, açı]. İşlemin ilk satırı duran takımdır."""
    N = len(uc); o = np.maximum(np.arange(N)-1, 0); o[ilk] = ilk; M = np.zeros((N, 13)); a0, a1 = ek[o], ek
    M[:, 0:3] = uc[o]; M[:, 3:6] = uc-uc[o]; M[:, 6:9] = a0; w = np.cross(a0, a1); s = np.linalg.norm(w, axis=1); th = np.arctan2(s, (a0*a1).sum(1)); k = s > 1e-13
    M[k, 9:12] = np.cross(w[k]/s[k, None], a0[k]); M[k, 12] = th[k]
    return M, th


def ornekle(T, etk, ad, aralik, enaz, S):
    """Parça yüzeyinde eşit yoğunlukta nokta; yalnız ilk dilim [0, 360/S)."""
    q = T.reshape(-1, 3, 3); n = np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]); A = np.linalg.norm(n, axis=1)/2; P, N, E = [], [], []
    for e in range(len(ad)):
        s = np.flatnonzero((etk == e) & (A > 1e-12))
        if not len(s): continue
        c = q[s].mean(1); k = np.argsort(np.round(np.arctan2(c[:, 1], c[:, 0])*20)*1e6+np.round(c[:, 2]*2)*1e3+np.hypot(c[:, 0], c[:, 1]), kind='stable'); s = s[k]
        m = int(max(A[s].sum()/aralik**2, enaz*S)); cu = np.cumsum(A[s]); t = s[np.minimum(np.searchsorted(cu, (np.arange(m)+.5)*cu[-1]/m), len(s)-1)]
        a = np.modf(.5+np.arange(m)*.7548776662466927)[0]; b = np.modf(.5+np.arange(m)*.5698402909980532)[0]; u = a+b > 1; a[u], b[u] = 1-a[u], 1-b[u]
        p = q[t, 0]+a[:, None]*(q[t, 1]-q[t, 0])+b[:, None]*(q[t, 2]-q[t, 0]); f = np.mod(np.arctan2(p[:, 1], p[:, 0]), 2*math.pi) < 2*math.pi/S
        P.append(p[f]); N.append((n[t]/(2*A[t])[:, None])[f]); E.append(np.full(f.sum(), e))
    return np.concatenate(P), np.concatenate(N), np.concatenate(E)


def kumele(P, n, boy):
    """Morton sırası ve n'lik kümeler."""
    q = ((P-P.min(0))/boy).astype(np.int64).clip(0, 1023); m = np.zeros(len(P), np.int64)
    for b in range(10):
        for e in range(3): m |= ((q[:, e] >> b) & 1) << (3*b+e)
    return np.argsort(m, kind='stable'), np.r_[np.arange(0, len(P), n), len(P)]


# ---------------------------------------------------------------- ana denetim
class Dogrula:
    def __init__(s, d, z, g, hizli=False, yaz=print):
        s.d, s.z, s.g, s.hizli, s.yaz, s.K, s.uyari = d, z, g, hizli, yaz, [], []; s.t0 = time.time(); s.sureler = {}

    def ekle(s, ad, durum, deger=None, sinir=None, yer=None, not_='', adet=0, ayrinti=None):
        s.K.append(dict(ad=ad, durum=durum, deger=deger, sinir=sinir, yer=yer, aciklama=not_, ihlal_satir=int(adet), **(dict(ayrinti=ayrinti) if ayrinti else {})))

    def sure(s, ad, t): s.sureler[ad] = round(s.sureler.get(ad, 0)+time.time()-t, 2)

    def yer(s, i, x=None):
        a = int(np.searchsorted(s.bas, i, 'right')-1); return dict(op=int(s.op[i]), satir=int(i), op_satiri=int(i-s.bas[a]), xyz=[round(float(v), 4) for v in (s.uc[i] if x is None else x)])

    def calis(s):
        hata = []; ok = bicim(s.d, s.z, hata, s.uyari)
        s.ekle('Dosya biçimi', 'KALDI' if hata else 'GECTI', not_='; '.join(hata[:8]), adet=len(hata))
        if not ok: s.ekle('Diğer bütün denetimler', 'KALDI', not_='dosya bozuk olduğu için yapılamadı'); return s.rapor()
        d = s.d; s.S = d['simetri']; s.uc = s.z['uc'].astype(float); s.ek = s.z['eks'].astype(float); s.ek = s.ek/np.linalg.norm(s.ek, axis=1)[:, None]
        s.tur = s.z['tur'].astype(np.int64); s.op = s.z['op'].astype(np.int64); s.bas = np.r_[0, np.flatnonzero(np.diff(s.op))+1]; s.son = np.r_[s.bas[1:], len(s.op)]
        s.MM, th = hareketler(s.uc, s.ek, s.bas); k = th > math.radians(170)
        if k.any(): s.ekle('Eksen dönüşü belirsiz', 'KALDI', deger=math.degrees(th.max()), sinir=170, yer=s.yer(int(np.argmax(th))), adet=k.sum(), not_='iki satır arasında eksen 170°den çok dönüyor')
        s.isl = {i['no']: i for i in d['islemler']}; s.tk = {a: takim_kur(d['takimlar'][a]) for a in {s.isl[int(o)]['takim'] for o in s.op[s.bas]}}
        t = time.time(); s.aglar(); s.sure('ag', t)
        t = time.time(); s.carpisma(); s.sure('carpisma', t)
        t = time.time(); s.zarf(); s.sure('zarf', t)
        t = time.time(); s.stok(); s.sure('stok', t)
        return s.rapor()

    # ------------------------------------------------ hazırlık
    def aglar(s):
        V, F, Y = s.g['V'].astype(float), s.g['F'].astype(np.int64), s.g['Y'].astype(np.int64); etk = [str(e) for e in s.g['etiket']]
        s.etad = sorted(set(etk)); nt = np.array([s.etad.index(e) for e in etk])[Y]; T = V[F].reshape(-1, 9); q = T.reshape(-1, 3, 3)
        A = np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1)/2; k = A > 1e-12; h = np.einsum('ij,ij->', q[:, 0], np.cross(q[:, 1], q[:, 2]))/6
        if h < 0: T = T.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 9); s.uyari.append('ağ içe dönük, çevrildi')
        # kapalı mı: her kenar iki yönde birer kez
        _, v = np.unique(np.round(V, 5), axis=0, return_inverse=True); v = v.ravel(); f = v[F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        kn = np.sort(np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]], 1); _, ad = np.unique(kn, axis=0, return_counts=True); acik = int((ad % 2 == 1).sum())
        if acik: s.uyari.append(f'parça ağı kapalı değil ({acik} açık kenar): içerisi/dışarısı ayrımı güvenilmez')
        s.agac_acik = acik; s.T = T[k]; s.te = nt[k]; T2, e2 = bol(s.T, 1.5, s.te); s.parca = Ag(T2, e2); s.agkirisi(V, F, Y, nt)
        st = np.array(s.d['stok'], float); s.stk = st; r = np.hypot(V[:, 0], V[:, 1]); u = ck.cokgen_uz(st, r, V[:, 2]); i = int(u.argmax())
        s.ekle('Ham parça parçayı içine alıyor', 'KALDI' if u[i] > .005 else 'GECTI', deger=round(float(u[i]), 4), sinir=.005, not_='' if u[i] <= .005 else f'parça ham parçadan taşıyor, nokta {np.round(V[i], 3).tolist()}')
        em = s.d['emniyet']; ok = em['r'] >= st[:, 0].max() and em['z'] >= st[:, 1].max()
        s.ekle('Emniyet zarfı ham parçayı içine alıyor', 'GECTI' if ok else 'KALDI', not_=f"zarf r{em['r']:.2f} z{em['z']:.2f}, ham parça r{st[:, 0].max():.2f} z{st[:, 1].max():.2f}")
        if s.S > 1:
            f = 2*math.pi/s.S; P = V[::max(1, len(V)//40000)]; P = np.c_[P[:, 0]*math.cos(f)-P[:, 1]*math.sin(f), P[:, 0]*math.sin(f)+P[:, 1]*math.cos(f), P[:, 2]]
            u = ck.ag_uzaklik(P, *s.parca.a, 5.); i = int(u.argmax())
            s.ekle(f'Parça {s.S} kat simetrik', 'KALDI' if u[i] > .03 else 'GECTI', deger=round(float(u[i]), 4), sinir=.03, not_='değer ağın üçgenleme farkını da içerir' if u[i] <= .03 else f'nokta {np.round(P[i], 3).tolist()}')
        s.stokag = donel_ag(st); s.bag = [donel_ag(q, 6.) for q in s.d['baglama']]

    def agkirisi(s, V, F, Y, nt):
        """Ağın gerçek (eğri) yüzeyden sapma tahmini: aynı yüzdeki komşu üçgenlerin açısı x genişlik / 8."""
        n = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]]); A2 = np.linalg.norm(n, axis=1); n = n/np.maximum(A2, 1e-300)[:, None]
        e = np.r_[F[:, :2], F[:, 1:], F[:, [2, 0]]]; t = np.tile(np.arange(len(F)), 3); a = np.sort(e, 1); k = np.lexsort((a[:, 1], a[:, 0])); a, t = a[k], t[k]
        i = np.flatnonzero((a[1:] == a[:-1]).all(1)); t0, t1 = t[i], t[i+1]; L = np.linalg.norm(V[a[i, 0]]-V[a[i, 1]], axis=1); u = (Y[t0] == Y[t1]) & (A2[t0] > 1e-9) & (A2[t1] > 1e-9) & (L > 1e-9)
        t0, t1, L = t0[u], t1[u], L[u]; c = np.clip((n[t0]*n[t1]).sum(1), -1, 1); v = np.arccos(c)*np.maximum(A2[t0], A2[t1])/L/8; v[c < .7] = 0
        s.agsag = {e: dict(yuzde99=round(float(np.percentile(v[nt[t0] == j], 99)), 4), en_cok=round(float(v[nt[t0] == j].max()), 4)) for j, e in enumerate(s.etad) if (nt[t0] == j).any()}
        m = max([q['yuzde99'] for q in s.agsag.values()] or [0])
        if m > .003: s.uyari.append(f'ağ, gerçek yüzeyden {m:.3f} mm kadar sapıyor olabilir (kiriş hatası tahmini, %99); bütün parça uzaklıkları ağa göredir, STEP yüzeyine göre değil')

    # ------------------------------------------------ 1: ispatlı uzaklıklar
    def tara(s, tk, bolge, sec, sinir, ag, tavan, eps):
        """Seçili hareketlerde takım bölgesi - ağ en küçük uzaklığı. Döner: (değer, satır, nokta, üçgen, ihlal satırları)."""
        T = s.tk[tk]; p = [i for i, q in enumerate(T['parca']) if q[2] in bolge]
        if not len(sec) or not p: return None
        si = np.full(len(s.MMx), float(sinir)); cik = np.full((len(s.MMx), 8), ck.SONSUZ); enk = sinir+tavan; sec = np.asarray(sec, np.int64)
        ilk = np.unique(np.linspace(0, len(sec)-1, min(len(sec), 1024)).astype(np.int64)); kal = np.setdiff1d(np.arange(len(sec)), ilk); tur = [sec[ilk]]+[sec[kal[i:i+8192]] for i in range(0, len(kal), 8192)]
        for q in tur:
            ck.en_yakin_tur(T['S'], p[0], p[-1]+1, T['parca'], s.MMx, q, *ag.a, si, enk, eps, cik); enk = min(enk, cik[q, 0].min())
        c = cik[sec]; tas = c[:, 7] > .5; k = int(c[:, 0].argmin()); v = np.flatnonzero((c[:, 0] < sinir-1e-9) | tas)
        if tas.any(): s.uyari.append(f'{tas.sum()} harekette hesap sınırı aşıldı, ihlal sayıldı')
        return dict(deger=float(min(c[k, 0], sinir+tavan)), acik=c[k, 0] < sinir+tavan, satir=int(sec[k]), xyz=c[k, 1:4], u=float(c[k, 4]), ucgen=int(c[k, 5]) if c[k, 0] < 1e29 else -1,
                    bolge=BOLGE[T['parca'][int(c[k, 6]), 2]] if c[k, 0] < 1e29 else '', ihlal=sec[v], degerler=c[v, 0], yerler=c[v, 1:4], tasma=bool(tas.any()))

    def topla(s, ad, liste, aciklama=''):
        """İşlem işlem sonuçları tek kontrol satırına indirir. liste: (op, sınır, sonuç)"""
        liste = [(o, l, r) for o, l, r in liste if r]
        if not liste: s.ekle(ad, 'GECTI', not_='uygulanacak hareket yok'); return
        kal = [(o, l, r) for o, l, r in liste if len(r['ihlal'])]; o, l, r = min(kal or liste, key=lambda q: q[2]['deger']-q[1]); et = s.parca.etk
        a = [dict(op=int(q), sinir=round(m, 4), en_kucuk=round(w['deger'], 4), olculdu=bool(w['acik']), satir=w['satir'], ihlal=len(w['ihlal'])) for q, m, w in liste]
        en = []
        for q, m, w in kal:
            k = np.argsort(w['degerler'])[:3]; en += [dict(uzaklik=round(float(w['degerler'][j]), 4), **s.yer(w['ihlal'][j], w['yerler'][j])) for j in k]
        s.ekle(ad, 'KALDI' if kal else 'GECTI', deger=round(r['deger'], 4), sinir=round(l, 4), yer=s.yer(r['satir'], r['xyz']) if r['acik'] else None, adet=sum(len(w['ihlal']) for _, _, w in liste),
               not_=(aciklama+(f" · {r['bolge']}" if r['acik'] else ' · daha yakın yer yok')).strip(' ·'), ayrinti=dict(islemler=a, en_kotuler=sorted(en, key=lambda q: q['uzaklik'])[:20]))

    def carpisma(s):
        s.MMx = s.MM; R = {k: [] for k in 'kbtshgf'}
        for o, a, b in zip(s.op[s.bas], s.bas, s.son):
            i = s.isl[int(o)]; tk = i['takim']; fin = i.get('sinif') not in ('kaba', 'yari_finis'); pay = float(i['pay'])
            l = pay-SIN['finis'] if fin else max(pay-SIN['kaba'], -SIN['finis']); sat = np.arange(a, b); hz = sat[s.tur[a:b] == 0]; ke = sat[s.tur[a:b] > 0]; o = int(o)
            R['k'].append((o, l, s.tara(tk, (0,), ke, l, s.parca, .5, .0005)))
            R['b'].append((o, SIN['boyun'], s.tara(tk, (1,), ke, SIN['boyun'], s.parca, 1., .001)))
            R['h'].append((o, SIN['hizli'], s.tara(tk, (0, 1, 2), hz, SIN['hizli'], s.parca, 1., .001)))
            R['t'].append((o, SIN['tutucu'], s.tara(tk, (2,), sat, SIN['tutucu'], s.parca, 2., .005)))
            R['s'].append((o, SIN['tutucu'], s.tara(tk, (2,), sat, SIN['tutucu'], s.stokag, 2., .005)))
            for g in s.bag: R['f'].append((o, SIN['baglama'], s.tara(tk, (0, 1, 2), sat, SIN['baglama'], g, 2., .005)))
        s.topla('Kesici – parça (dalma)', R['k'], 'kesme ve bağlantı hareketleri'); s.topla('Boyun/sap – parça', R['b']); s.topla('Hızlı hareket – parça', R['h'], 'takımın tamamı')
        s.topla('Tutucu – parça', R['t']); s.topla('Tutucu – ham parça (işlenmemiş)', R['s'])
        if s.bag:
            s.topla('Takımın tamamı – bağlama', R['f']); u = min(((float(v), int(i)) for q in s.d['baglama'] for v, i in zip(ck.cokgen_uz(np.array(q, float), np.hypot(*s.uc[s.bas, :2].T), s.uc[s.bas, 2]), s.bas)))
            if u[0] < 0: s.ekle('İşlem bağlamanın içinde başlıyor', 'KALDI', deger=round(u[0], 3), sinir=1., yer=s.yer(u[1]), adet=1)
        else: s.ekle('Takımın tamamı – bağlama', 'UYARI', not_='dosyada bağlama yok, denetlenmedi')
        s.R = R

    def zarf(s):
        """İlk/son satır emniyet zarfının dışında mı; kopya geçişi (+Z kaldır, sonra döndür) temiz mi."""
        em = s.d['emniyet']; ilk = s.bas; son = s.son-1; n = len(ilk); uc = np.r_[s.uc[ilk], s.uc[son]]; ek = np.r_[s.ek[ilk], s.ek[son]]; sat = np.r_[ilk, son]
        M = np.zeros((2*n, 13)); M[:, :3] = uc; M[:, 6:9] = ek; eski = s.MMx; zalt = min(s.stk[:, 1].min(), uc[:, 2].min())-300
        g = donel_ag([[0, zalt], [em['r'], zalt], [em['r'], em['z']], [0, em['z']]], 8.); L1, L2, L3 = [], [], []; dis = np.zeros(2*n, bool)
        for j in range(2*n):
            o = int(s.op[sat[j]]); T = s.tk[s.isl[o]['takim']]; s.MMx = M
            r = s.tara(s.isl[o]['takim'], (0, 1, 2), [j], 1e-6, g, 5., .01); ic = np.hypot(*uc[j, :2]) <= em['r'] and uc[j, 2] <= em['z']; dis[j] = len(r['ihlal']) == 0 and not ic
            if not dis[j]: L1.append((o, sat[j], 'ilk' if j < n else 'son'))
            z0 = min(uc[j, 2]+h*ek[j, 2]-rr*math.sqrt(max(0, 1-ek[j, 2]**2)) for h, rr in T['P']); K = M.copy(); K[j, 5] = max(0., em['z']-z0)+1; s.MMx = K
            for l, ag, li in [(L2, s.stokag, .2)]+[(L3, q, 1.) for q in s.bag]:
                r = s.tara(s.isl[o]['takim'], (0, 1, 2), [j], li, ag, 5., .01)
                if len(r['ihlal']): l.append((o, sat[j], round(r['deger'], 3)))
        s.MMx = eski
        s.ekle('İşlem ilk/son satırı emniyet zarfının dışında', 'KALDI' if L1 else 'GECTI', yer=s.yer(L1[0][1]) if L1 else None, adet=len(L1), not_='; '.join(f'işlem {o} {q} satırı' for o, _, q in L1[:6]))
        L = L2+L3; s.ekle('Kopya ve işlem geçişi', 'KALDI' if L or L1 else 'GECTI', yer=s.yer(L[0][1]) if L else None, adet=len(L), not_='denetlenen geçiş: önce düz +Z ile zarfın üstüne, sonra döndürme; postprocessor bu sırayı kullanmalı'+('' if not L else f'; işlem {L[0][0]} uzaklık {L[0][2]}'))

    # ------------------------------------------------ 2-3: stok
    def stok(s):
        S = s.S; f = np.arange(S)*2*math.pi/S; kc, ks = np.cos(f), np.sin(f); st = s.stk; rng = 2*math.pi/S; rm, z0, z1 = st[:, 0].max(), st[:, 1].min(), st[:, 1].max()
        t0 = time.time()                                         # malzeme noktaları: ilk dilimde düzgün dağılmış (R3 dizisi), ham parçanın içinde ve parçanın dışında
        kose = [(0., 0.)]+[(rm*math.cos(a), rm*math.sin(a)) for a in np.linspace(0, rng, 721)]; x0, y0 = np.min(kose, 0); x1, y1 = np.max(kose, 0); kutu = (x1-x0)*(y1-y0)*(z1-z0)
        hedef = 300_000 if s.hizli else 2_200_000; g = np.array([.8191725133961645, .6710436067037893, .5497004779019703])

        def uret(i0, i1):
            P = np.modf(.5+np.arange(i0, i1)[:, None]*g)[0]*[x1-x0, y1-y0, z1-z0]+[x0, y0, z0]; r = np.hypot(P[:, 0], P[:, 1]); a = np.mod(np.arctan2(P[:, 1], P[:, 0]), 2*math.pi); k = (a < rng) & (r < rm); P, r = P[k], r[k]
            P = P[ck.cokgen_uz(st, r, P[:, 2]) < 0]; return P[~ck.icinde(P, *s.parca.a)]
        hac = max(len(uret(1, 200_001)), 1)/200_000*kutu; ara = max((hac/hedef)**(1/3), .2 if s.hizli else .1, (kutu/6e7)**(1/3)); n = int(kutu/ara**3)
        P = np.concatenate([uret(i, min(n, i+2_000_000)+1) for i in range(1, n+1, 2_000_000)]); A = np.full(len(P), kutu/n)
        # ham parçanın dış yüzeyinde ek noktalar (hacimsiz): ham yüzeye yaklaşmayı keskin görür
        q = bol(s.stokag.T, 1.)[0]; yz, yn, _ = ornekle(q, np.zeros(len(q), int), ['ham'], .5 if s.hizli else .25, 10, S); L = []
        for e in (-.008, .008): p = yz+e*yn; L.append(p[ck.cokgen_uz(st, np.hypot(p[:, 0], p[:, 1]), p[:, 2]) < 0])
        yz = np.concatenate(L); yz = yz[~ck.icinde(yz, *s.parca.a)]; P = np.r_[P, yz]; A = np.r_[A, np.zeros(len(yz))]
        if not len(P): raise Dur('ham parça ile parça arasında kesilecek malzeme yok')
        if ara > .2 and not s.hizli: s.uyari.append(f'malzeme noktası aralığı {ara:.2f} mm: stok temasında bundan küçük çarpmalar kaçabilir')
        k, kume = kumele(P, 48, max(ara*2, np.ptp(P, 0).max()/1000)); P, A = P[k], A[k]; canli = np.ones(len(P), np.bool_); nk = len(kume)-1
        # yüzey dikmeleri
        ar = .3 if s.hizli else .12; Q, N, E = ornekle(s.T, s.te, s.etad, ar, 500 if s.hizli else 4000, S); k, kuq = kumele(Q, 32, max(ar, np.ptp(Q, 0).max()/1000)); Q, N, E = Q[k], N[k], E[k]
        kal = s.ham_kalinlik(Q, N); torna = kal < .03; kal[torna] = 0; yerop = np.full(len(Q), -1); yersat = np.full(len(Q), -1)
        s.noktalar = dict(malzeme_noktasi=len(P), malzeme_araligi=round(ara, 3), yuzey_noktasi=len(Q), yuzey_araligi=ar); TM = [[], [], []]; s.islem = []; s.sure('nokta_uretimi', t0)
        for o, a, b in zip(s.op[s.bas], s.bas, s.son):
            o = int(o); i = s.isl[o]; T = s.tk[i['takim']]; e = .002 if i.get('sinif') == 'kaba' else .0005
            rk = float(s.d['takimlar'][i['takim']].get('R') or 0) or T['Rk']; sk = min(max(math.sqrt(8*rk*e), .04), .12)*(1.5 if s.hizli else 1)
            dur = []
            for q in (sk, max(sk, .12)):                         # dikmeler sık, malzeme noktaları seyrek duruşla
                say = ck.durus_say(s.MM[a:b], s.tur[a:b], T['hk'], T['son'], q, .25, .15); K = int(say.sum()); uc = np.empty((K, 3)); ek = np.empty((K, 3)); sat = np.empty(K, np.int64)
                ck.durus_yaz(s.MM[a:b], say, uc, ek, sat); dur.append((uc, ek, sat, s.tur[a:b][sat] == 0, ck.zaman_agaci(uc, ek)))
            uc, ek, sat, hv, ag = dur[0]; t = time.time(); yeni = np.empty(len(Q)); yer = np.empty(len(Q), np.int64); tq = np.full((len(kuq)-1, 3, 6), ck.SONSUZ); tq[:, :, 5] = 0
            ck.dikme_isle(Q, N, kuq, kal, kc, ks, T['S'], T['parca'], T['hk'], uc, ek, hv, *ag, SIN['hizli'], TOL, yeni, yer, tq); s.sure('yuzey_dikmeleri', t)
            k = yer >= 0; yerop[k] = o; yersat[k] = a+sat[yer[k]]; kal = yeni; s1 = sat; uc, ek, sat, hv, ag = dur[1]
            t = time.time(); an = np.full((len(P), S), -1, np.int32); tm = np.full((nk, 3, 6), ck.SONSUZ); tm[:, :, 5] = 0
            ck.stok_isle(P, kume, canli, kc, ks, T['S'], T['parca'], T['hk'], uc, ek, hv, *ag, SIN['hizli'], TOL, an, tm); s.sure('malzeme_noktalari', t)
            for b2 in range(3):
                for kay, w, br, sr in (('nokta', tm, float(A.max()), sat), ('dikme', tq, ar*ar, s1)):
                    n = int(w[:, b2, 5].sum())
                    if n: j = int(w[:, b2, 0].argmin()); v = w[j, b2]; TM[b2].append(dict(op=o, uzaklik=round(float(v[0]), 4), adet=n, buyukluk=round(n*br, 4), kaynak=kay, satir=int(a+sr[int(v[1])]), xyz=v[2:5]))
            s.islem.append(s.yuk(o, a, b, P, A, kc, ks, an, sat, uc, ek, hv, canli, T, ara**3, kal, torna, E)); canli &= (an < 0).all(1)
        for ad, li, L in (('Hızlı hareket – o anki stok', SIN['hizli'], TM[0]), ('Boyun/sap – o anki stok', 0., TM[1]), ('Tutucu – o anki stok', 0., TM[2])):
            L = sorted(L, key=lambda q: q['uzaklik']); w = L[0] if L else None
            s.ekle(ad, 'KALDI' if L else 'GECTI', deger=w and w['uzaklik'], sinir=li, yer=w and s.yer(w['satir'], w['xyz']), adet=len({q['op'] for q in L}) if L else 0,
                   not_='' if not L else '; '.join(f"işlem {q['op']}: {q['uzaklik']} mm, "+(f"{q['buyukluk']} mm³" if q['kaynak'] == 'nokta' else f"{q['buyukluk']} mm² yüzey") for q in L[:4]),
                   ayrinti=dict(liste=[{**q, 'xyz': [round(float(v), 3) for v in q['xyz']]} for q in L[:40]]) if L else None)
        # bütün işlemlerden sonra duran malzeme
        k = canli & (A > 0); s.kalan_hacim = dict(mm3_tum_parca=round(float(A[k].sum()*S), 2))
        if k.any(): u = ck.ag_uzaklik(P[k], *s.parca.a, 10.); j = int(u.argmax()); s.kalan_hacim.update(yuzeyden_en_uzak_mm=round(float(u[j]), 3), xyz=np.round(P[k][j], 3).tolist(), yarim_mm_uzak_hacim_mm3=round(float(A[k][u > .5].sum()*S), 2))
        # kalan malzeme haritası
        s.kalan = {}; s.harita = dict(P=Q, N=N, kalan=kal, etiket=np.array(s.etad)[E], islem=yerop, satir=yersat, torna=torna)
        for j, e in list(enumerate(s.etad))+[(-1, 'TOPLAM')]:
            k = ((E == j) if j >= 0 else np.ones(len(E), bool)); m = k & ~torna
            if not k.any(): continue
            v = kal[m]; c = dict(nokta=int(k.sum()), ham_yuzey_yuzde=round(100*float(torna[k].mean()), 1))
            if m.any():
                i = np.flatnonzero(m); y = i[v.argmax()]; w = i[v.argmin()]
                c.update(ortalama=v.mean(), yuzde95=np.percentile(v, 95), yuzde99=np.percentile(v, 99), en_cok=v.max(), icinde_0_01=100*(v <= .01).mean(), icinde_0_02=100*(v <= .02).mean(), icinde_0_05=100*(v <= .05).mean(),
                         dokunulmamis=100*(yerop[m] < 0).mean(), dalma=max(0., -v.min())); c = {a: round(float(b), 4) if isinstance(b, (float, np.floating)) else b for a, b in c.items()}
                c['en_cok_yer'] = np.round(Q[y], 3).tolist(); c['dalma_yer'] = dict(xyz=np.round(Q[w], 3).tolist(), op=int(yerop[w]), satir=int(yersat[w])) if v.min() < -5e-4 else None
            s.kalan[e] = c

    def ham_kalinlik(s, Q, N):
        """Yüzey noktasından normal boyunca ham parçanın çıkışına ya da karşı yüzeye uzaklık (en çok UST)."""
        def G(t): p = Q+t[:, None]*N; return ck.cokgen_uz(s.stk, np.hypot(p[:, 0], p[:, 1]), p[:, 2])
        n = len(Q); lo = np.zeros(n); hi = np.full(n, UST); bitti = np.zeros(n, bool)
        for t in np.arange(.02, UST+1e-9, .02):
            d = ~bitti & (G(np.full(n, t)) > 0); hi[d] = t; lo[d] = t-.02; bitti |= d
        for _ in range(12): m = (lo+hi)/2; d = G(m) > 0; hi = np.where(bitti & d, m, hi); lo = np.where(bitti & ~d, m, lo)
        return np.minimum(hi, ck.isin_boy(Q, N, UST, *s.parca.a))

    def yuk(s, o, a, b, P, A, kc, ks, an, sat, uc, ek, hv, canli, T, v1, kal, torna, E):
        """İşlem özeti: kaldırılan hacim, 1 mm yol başına kesit, takım boyunca/yanda kavrama, sıçramalar, süre."""
        c = uc+T['hk']*ek; l = np.r_[0., (np.linalg.norm(np.diff(uc, axis=0), axis=1)+np.linalg.norm(np.diff(c, axis=0), axis=1))/2]; l[hv] = 0; cu = np.cumsum(l); kut = np.floor(cu).astype(np.int64); n = kut[-1]+1
        w = [np.zeros(n), np.full(n, 1e9), np.full(n, -1e9), np.full(n, 1e9), np.full(n, -1e9)]; ck.yuk_topla(P, kc, ks, an, A, sat, uc, ek, s.MM[a:b], kut, n, *w)
        L = np.maximum(np.bincount(kut, l, n), 1.); kes = w[0]/L; d = w[0] > 0; sm = s.MM[a:b]; y = np.linalg.norm(sm[:, 3:6], axis=1); t = s.tur[a:b]; vf = s.z['vf'][a:b].astype(float); g = t > 0
        c = dict(no=o, tip=s.isl[o].get('tip'), takim=s.isl[o]['takim'], satir=int(b-a), kesme_yolu_mm=round(float(y[t == 1].sum()), 1), hizli_yolu_mm=round(float(y[t == 0].sum()), 1),
                 ilerleme_suresi_dk_tum_kopyalar=round(float((y[g]/np.maximum(vf[g], 1e-9)).sum())*s.S, 2), en_cok_eksen_degisimi_derece=round(math.degrees(sm[g, 12].max()) if g.any() else 0, 3),
                 kaldirilan_mm3_tum_kopyalar=round(float((A*(an >= 0).any(1)).sum()*s.S), 2))
        i, j = np.nonzero(an >= 0); c['baglanti_hareketinde_kaldirilan_mm3'] = round(float(A[i][t[sat[an[i, j]]] == 2].sum()), 2)
        r = np.zeros(n); ilks = np.searchsorted(kut, np.arange(n)); yb = a+sat[np.minimum(ilks, len(sat)-1)]
        if d.any():
            v = kes[d]; p95 = float(np.percentile(v, 95)); k = np.argsort(-kes)[:5]; ap = np.where(d, w[2]-w[1], 0); ae = np.where(w[4] > w[3], w[4]-w[3], 0)
            c.update(kesit_ortanca_mm2=round(float(np.median(v)), 4), kesit_95_mm2=round(p95, 4), kesit_en_cok_mm2=round(float(v.max()), 4), kavrama_boyu_en_cok_mm=round(float(ap.max()), 3), kesen_agiz_en_yuksek_h=round(float(w[2][d].max()), 3), yan_kavrama_en_cok_mm=round(float(ae.max()), 3),
                     en_yuklu_yerler=[dict(kesit_mm2=round(float(kes[j]), 4), boy_mm=round(float(ap[j]), 3), yan_mm=round(float(ae[j]), 3), **s.yer(int(yb[j]))) for j in k if d[j]])
            if v.max() > 3*p95 and v.max() > 20*v1: s.uyari.append(f"işlem {o}: yük sıçraması, kesit {v.max():.3f} mm² (genelde ≤ {p95:.3f}), satır {int(yb[k[0]])}")
        u = kal[~torna]; c['islem_sonrasi_kalan'] = {e: dict(ortalama=round(float(kal[q].mean()), 4), yuzde95=round(float(np.percentile(kal[q], 95)), 4), en_az=round(float(kal[q].min()), 4)) for j, e in enumerate(s.etad) for q in [(E == j) & ~torna] if q.any()}
        return c

    # ------------------------------------------------ rapor
    def rapor(s):
        kaldi = [k for k in s.K if k['durum'] == 'KALDI']; n = getattr(s, 'noktalar', {})
        return dict(surum=1, parca=s.d.get('parca'), kip='hizli' if s.hizli else 'tam', sonuc='KALDI' if kaldi else 'GECTI', kontroller=s.K, uyarilar=s.uyari, kalan=getattr(s, 'kalan', {}), kalan_hacim=getattr(s, 'kalan_hacim', {}), islemler=getattr(s, 'islem', []),
                    ag_kiris_tahmini=getattr(s, 'agsag', {}), nokta=n, sure_s=round(time.time()-s.t0, 1), sureler=s.sureler,
                    hata_payi=dict(kesici_parca='iki satır arası hareket dahil, ağa göre 0,0005 mm (ispatlı)', boyun_ve_hizli_parca='0,001 mm', tutucu_ve_baglama='0,005 mm; dönel cisim ağı ayrıca en çok 0,004 mm büyük (güvenli yönde)',
                                   stok_temasi=f"{n.get('malzeme_araligi', '?')} mm aralıklı noktalar + {n.get('yuzey_araligi', '?')} mm aralıklı yüzey dikmeleri; iki aralıktan da küçük temaslar kaçabilir", kalan='ışın boyunca 0,001 mm + ilerleme yönünde ayrık duruş payı: finiş 0,0005, kaba 0,002 mm (fazla gösterir)'))


def yazdir(r, yaz=print):
    im = dict(GECTI='GEÇTİ', KALDI='KALDI', UYARI='UYARI'); yaz(f"\nTAKIM YOLU DENETİMİ · {r['parca']} · {r['kip']} kip · {r['sure_s']} sn"); g = lambda v: '' if v is None else (f'{v:.4f}'.rstrip('0').rstrip('.') if isinstance(v, float) else str(v)).replace('.', ',')
    for k in r['kontroller']:
        s = f"{im[k['durum']]:6} {k['ad']}"
        if k['deger'] is not None: s += f": {'≥ ' if 'daha yakın yer yok' in k['aciklama'] else ''}{g(k['deger'])} (sınır {g(k['sinir'])})"
        if k['yer']: s += f"  işlem {k['yer']['op']} satır {k['yer']['satir']} xyz {k['yer']['xyz']}"
        if k['durum'] == 'KALDI' and k['ihlal_satir']: s += f"  [{k['ihlal_satir']} {'işlemde' if 'stok' in k['ad'] else 'ihlal'}]"
        if k['aciklama']: s += f"  {k['aciklama']}"
        yaz(s)
    if r['kalan']:
        yaz(f"\n{'Kalan malzeme (mm)':20}{'ort':>9}{'%95':>9}{'%99':>9}{'en çok':>9}{'≤0,01':>8}{'≤0,02':>8}{'≤0,05':>8}{'dalma':>9}{'hiç':>8}")
        for e, v in r['kalan'].items():
            if 'ortalama' in v: yaz(f"{e:20}{v['ortalama']:9.4f}{v['yuzde95']:9.4f}{v['yuzde99']:9.4f}{v['en_cok']:9.4f}{v['icinde_0_01']:7.1f}%{v['icinde_0_02']:7.1f}%{v['icinde_0_05']:7.1f}%{v['dalma']:9.4f}{v['dokunulmamis']:7.1f}%")
            else: yaz(f"{e:20}  ham parça yüzeyiyle aynı")
        v = r['kalan_hacim']; yaz(f"Duran malzeme: {v['mm3_tum_parca']} mm³"+(f", yüzeyden en uzağı {v['yuzeyden_en_uzak_mm']} mm {v['xyz']}, 0,5 mm'den uzak olan {v['yarim_mm_uzak_hacim_mm3']} mm³" if 'xyz' in v else ''))
    if r['islemler']:
        yaz(f"\n{'İşlem':>6} {'takım':6}{'yol mm':>10}{'hacim mm³':>11}{'kesit ort.':>11}{'%95':>9}{'en çok':>9}{'boy':>8}{'yan':>8}")
        for i in r['islemler']: yaz(f"{i['no']:6} {i['takim']:6}{i['kesme_yolu_mm']:10.0f}{i['kaldirilan_mm3_tum_kopyalar']:11.1f}{i.get('kesit_ortanca_mm2', 0):11.3f}{i.get('kesit_95_mm2', 0):9.3f}{i.get('kesit_en_cok_mm2', 0):9.3f}{i.get('kavrama_boyu_en_cok_mm', 0):8.2f}{i.get('yan_kavrama_en_cok_mm', 0):8.2f}")
    for u in r['uyarilar']: yaz('UYARI  '+u)
    yaz(f"\nSONUÇ: {im[r['sonuc']]}")


def dogrula(yol, hizli=False, yaz=print):
    import numba; numba.set_num_threads(min(4, numba.get_num_threads()))
    d, z, g = oku(yol); D = Dogrula(d, z, g, hizli, yaz); r = D.calis(); r['dosya'] = os.path.abspath(yol); return r, getattr(D, 'harita', None)


def main(a):
    sec = [x for x in a if not x.startswith('--')]; al = lambda k: a[a.index(k)+1] if k in a else None
    sec = [x for x in sec if x not in (al('--cikti'), al('--harita'))]
    if len(sec) != 1: print(__doc__); return 2
    try: r, h = dogrula(sec[0], '--hizli' in a)
    except (Dur, OSError, ValueError, KeyError) as e: print(f'KALDI  dosya okunamadı ya da denetlenemedi: {type(e).__name__}: {e}'); return 2
    c = al('--cikti') or (sec[0][:-9] if sec[0].endswith('.yol.json') else os.path.splitext(sec[0])[0])+'.dogrula.json'
    json.dump(r, open(c, 'w', encoding='utf8'), ensure_ascii=False, indent=1, default=lambda v: v.item() if hasattr(v, 'item') else v.tolist()); yazdir(r); print('Rapor:', c)
    if al('--harita') and h is not None: np.savez_compressed(al('--harita'), **h)
    return 0 if r['sonuc'] == 'GECTI' else 1


if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
