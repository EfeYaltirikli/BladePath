"""plan.json -> takım yolu.  Kullanım: calis.py <parça> [işlem no,işlem no...] [--cikti klasör]   (ana .venv)"""
import hashlib, json, os, pickle, sys, time
from scipy.ndimage import minimum_filter1d
import numpy as np
K = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, K)
import alan, eksen, kanal, kinematik, stok, takim, tur, uzat, yol, zones
from yol import birim, yay

# Bağlama (Efe, 22.12): delikten içten genleşen malafa (expand) + üstten kapak. Ölçüler varsayım.
ARBOR, TABLA, KAPAK, CIVATA = 60., 125., 4., 4.


def stok_profili(ag, k, dz=.02):
    """ön tornalanmış ham parça: parçanın dönel zarfı, (r,z) kapalı çokgen. Her z diliminde KESİN en büyük yarıçap; komşu dilimlerin büyüğü alınır (dışta kalır)."""
    T = ag.T; z0, z1 = T[:, :, 2].min(), T[:, :, 2].max(); n = int((z1-z0)/dz)+1; zz = np.linspace(z0, z1, n); h = zz[1]-zz[0]; ust = np.zeros(n)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        p, q = T[:, a], T[:, b]; sw = p[:, 2] > q[:, 2]; p, q = np.where(sw[:, None], q, p), np.where(sw[:, None], p, q); i0 = np.ceil((p[:, 2]-z0)/h-1e-9).astype(int); i1 = np.minimum(np.floor((q[:, 2]-z0)/h+1e-9).astype(int), n-1); m = np.maximum(i1-i0+1, 0); e = np.repeat(np.arange(len(T)), m); i = i0[e]+np.arange(len(e))-np.repeat(np.cumsum(m)-m, m)
        t = np.clip((zz[i]-p[e, 2])/np.maximum(q[e, 2]-p[e, 2], 1e-12), 0, 1); np.maximum.at(ust, i, np.hypot(p[e, 0]+t*(q[e, 0]-p[e, 0]), p[e, 1]+t*(q[e, 1]-p[e, 1])))
    r = np.hypot(ag.V[:, 0], ag.V[:, 1]); np.maximum.at(ust, np.clip(np.round((ag.V[:, 2]-z0)/h).astype(int), 0, n-1), r); u = np.maximum(ust, np.maximum(np.r_[ust[1:], 0], np.r_[0, ust[:-1]]))+.002; ic = r.min()-1e-3; P = np.c_[u, zz]; tut = [0]
    for i in range(1, n-1):                                                          # aynı doğrultudaki noktaları at
        if abs(np.interp(zz[i], [zz[tut[-1]], zz[i+1]], [u[tut[-1]], u[i+1]])-u[i]) > 1e-3 or i-tut[-1] > 60: tut.append(i)
    tut.append(n-1); return [[float(ic), float(z0-1e-3)], [float(u[0]), float(z0-1e-3)]]+[[float(a), float(b)] for a, b in P[tut]]+[[float(u[-1]), float(z1+1e-3)], [float(ic), float(z1+1e-3)]]


def ozet(*a):
    """değişiklik anahtarı: girdiler + hesap kodunun kendisi. Kod, parça, takım ya da önceki bir işlem değişirse önbellek geçersiz olur"""
    h = hashlib.sha256()
    for q in ('alan', 'blank', 'calis', 'eksen', 'kanal', 'kinematik', 'stok', 'takim', 'uzat', 'yol', 'zones'): h.update(open(os.path.join(K, q+'.py'), 'rb').read())
    for q in a: h.update(q if isinstance(q, bytes) else json.dumps(q, sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()[:32]


BOSLUK = 0.                                        # ek uzaklık yok: kabadan sonra kalan pay tek yerden, plandaki kalan_pay ile seçilir (varsayılan 0,026 inch, Efe)


class Is:
    def __init__(s, ad, plan, S, ilerle=lambda *a: print(*a, flush=True)):
        s.ad, s.plan, s.S, s.log = ad, plan, S, ilerle; f = os.path.join(K, 'veri', ad+'.ag.npz'); s.ag0 = alan.yukle(f); s.pay_t = float(plan.get('torna_payi', 1.016)); s.cap5 = plan.get('dis_cap_bitirme', '5eksen') == '5eksen'
        s.imza = [ad, hashlib.sha256(open(f, 'rb').read()).hexdigest(), s.pay_t, s.cap5, S, plan['tezgah'], plan['olcu']['delik_cap'], plan['olcu']['ara_kanat_sayisi']]
        s.ag = uzat.uzat(s.ag0, s.pay_t) if s.pay_t > 1e-6 else s.ag0; s.k = kanal.Kanal(s.ag, S); s.al = s.izgara(s.ag, '%s.izgara_%.3f.pkl' % (ad, s.pay_t), f); s.k.al = s.al; s.k.bolge = []; s.k.aile = plan['olcu'].get('aile', '')      # s.ag0 bitmiş parça, s.ag torna payı kadar yükseltilmiş hâli
        V = s.ag.V; zt = V[:, 2].max(); rb = np.hypot(*V[V[:, 2] > zt-.05][:, :2].T).max(); rd = np.hypot(*V[V[:, 2] < .05][:, :2].T); ro = plan['olcu']['delik_cap']/2; cv = min(rb-.3, s.k.H[:, 0].min()-1.6);      # kapak: kanada en yakın üst düzlüğe basar; göbek paslarına 1,6 mm yer kalır
        ab = min(.55*rd.max(), 18.)
        s.bagpoli = [[[0, -.02], [ab, -.02], [ab, -ARBOR], [0, -ARBOR]], [[0, -ARBOR], [TABLA, -ARBOR], [TABLA, -ARBOR-40], [0, -ARBOR-40]], [[0, zt+.02], [cv, zt+.02], [cv, zt+KAPAK], [min(cv, 5.), zt+KAPAK], [min(cv, 5.), zt+KAPAK+CIVATA], [0, zt+KAPAK+CIVATA]]]
        s.bag = eksen.Baglama(s.bagpoli); s.stok = s.ham(); s.malz = stok.Stok(s.al, s.stok, S); s.malz.zarf = eksen.Baglama([s.stok]); c = np.array([0, 0, zt/2]); s.mer = c; s.Rk = float(np.linalg.norm(V-c, axis=1).max()+36); s.ev = c+np.array([0, 0, s.Rk+5]); s._ek, s._yz, s.cikma = {}, {}, {}; s.tk = {t['id']: s.takim_kur(t) for t in plan['takimlar']}
        s.ara = plan['olcu']['ara_kanat_sayisi'] > 0; s.kanal_kural = {}; s.mrk = [(.55, 0.)]+([(.75, s.k.p/2)] if s.ara else []); s.rapor = {}

    def kesen_pay(s, y, t):
        """hareket boyunca takımın KESEN BOYUNUN tamamı (bilye + konik yan) ile parça arasında kalan en az pay; satır araları dahil"""
        U, A, T = y[0], y[1], y[3]; j = t.json(); h = np.array(j['profil']); hk = j['h_kesici']; H = np.r_[t.R, np.arange(t.R+.4, hk, .4), hk]; r = np.interp(H, h[:, 0], h[:, 1]); r[0] = t.R; i = np.flatnonzero(T[1:] > 0); en = 9.
        for w in (0., .5):
            a = A[i]*w+A[i+1]*(1-w); a = a/np.linalg.norm(a, axis=1)[:, None]; u = U[i]*w+U[i+1]*(1-w)
            for q, b in zip(H, r): en = min(en, float(s.k.ag.yakin(u+a*q)[0].min())-b)
        return max(round(en-.015, 3), 0.)

    def izgara(s, ag, ad, f):
        y = os.path.join(K, 'veri', ad)
        if os.path.exists(y) and os.path.getmtime(y) > max(os.path.getmtime(q) for q in (f, alan.__file__, uzat.__file__)): return pickle.load(open(y, 'rb'))
        al = alan.Alan(ag, s.S, pay=8); pickle.dump(al, open(y, 'wb')); return al

    def ham(s):
        """başlangıç malzemesi: önerilen torna ham parçası (blank.py) ya da pay 0 ise bitmiş zarf"""
        if s.pay_t <= 1e-6: return stok_profili(s.ag, s.k)
        import blank
        P = blank.propose(s.ad, s.pay_t)['profile']; return [[max(r-1e-3, 0) if r < P[0][0]+1e-6 else r, z-1e-3 if z < 1e-6 else z] for r, z in P]

    def bitmis(s):
        """bitmiş parça bağlamı (kanat ucu ve dış çap işlemleri için)"""
        if not hasattr(s, '_b'): k = kanal.Kanal(s.ag0, s.S); al = s.izgara(s.ag0, s.ad+'.izgara_0.pkl', os.path.join(K, 'veri', s.ad+'.ag.npz')); k.al = al; s._b = (k, al)
        return s._b

    def egim_ust(s):
        """en büyük eğim: tezgâh sınırı ve geri çekilince tutucu flanşının (Ø63) tablaya 3 mm'den fazla yaklaşmaması"""
        b = np.arange(60., 110.5, .5); r = np.radians(b); f = np.array([s.Rk+q for q in (55., 80., 110.)])[:, None]; z = (0*f+f*np.cos(r)-31.5*np.sin(r)).min(0); iyi = z > -ARBOR+3; return float(min(b[iyi].max(), kinematik.TEZGAH[s.plan['tezgah']]['a'][1]-8.))

    def takim_kur(s, t):
        """tutucudan çıkan boy: kanalın dibine çarpmadan inen EN KISA boy + %10 (Efe). plan'da 'cikma' verilirse o kullanılır, en kısadan azsa uyarır"""
        L = [i for i in s.plan['islemler'] if i['takim'] == t['id']]; pay = min([i['kalan_pay'] for i in L] or [0.]); et = lambda c: eksen.Eksen(s.k, s.al, takim.Takim(dict(t, cikma=c)), pay, s.bag, n=(23, 12, 7), bmax=s.egim_ust())
        kural = True; nokta = [None]
        def olmaz(c):
            e = et(c); i = (e.M >= 0) & (e.M <= 1)
            if not kural: return float(e.hicyok[i].mean())
            if nokta[0] is None:                                                       # eksen kuralla belli: aynı konumlarda yalnız boy değişir
                A, F, H = np.meshgrid(np.linspace(0, 1, 40), np.arange(24)*s.k.p/24, np.linspace(0, 1, 12)**1.5, indexing='ij'); C = eksen.it(s.k.ag, s.k.X(A, F, e.kat(A, H)).reshape(-1, 3), e.R0); y = yol.Isleyici(s.k, s.al, e.tk, pay, e); m, f, _ = s.k.ters(C); nokta[0] = C, y.kanal_ekseni(C, m, f)
            C, D = nokta[0]; return float((e.olc(C, D)[:, 0] < 0).mean())
        y = os.path.join(K, 'veri', 'cikma', ozet(s.imza, t, L)+'.json'); hazir = json.load(open(y)) if os.path.exists(y) else None
        alt = takim.Takim(dict(t, cikma=1.)).cikma; ust = max(70., alt+30); hed = 0 if hazir else olmaz(ust)+(.004 if s.k.aile == 'eksenel' else .05)                    # çark: konumların %95'inde sabit açı (Efe: az hareket, kısa takımdan önemli)
        if s.cap5 and s.pay_t > 1e-6 and any(i['tip'] == 'dis_cap' for i in L):              # takım dikken tutucu burnu ham parçanın üstünden geçmeli
            H = np.array(s.stok); r = H[:, 0].max()-s.pay_t+t['D']/2-takim.Takim(dict(t)).burun/2-1.3; alt = max(alt, float(H[H[:, 0] > r, 1].max()+2.2+t['R'])) if (H[:, 0] > r).any() else alt; ust = max(ust, alt+1)
        a, b = alt, ust
        def ham_ara(c):
            """tutucunun tornalı ham parçaya en yakın yeri, mm (kesilmemiş malzeme; denetçi en az 1 ister)"""
            if nokta[0] is None: olmaz(c)
            C, D = nokta[0]; T = takim.Takim(dict(t, cikma=c)); g = T.gov[T.gov[:, 2] == 2]; X = C[:, None]+(g[:, 0]-T.R)[None, :, None]*D[:, None]; B, r0, z0, q = s.malz.zarf.p; fr = np.clip((np.hypot(X[..., 0], X[..., 1])-r0)/q, 0, B.shape[0]-1.001).astype(int); fz = np.clip((X[..., 2]-z0)/q, 0, B.shape[1]-1.001).astype(int); return float((B[fr, fz]-g[:, 1]).min())
        if hazir: a = b = hazir['b']
        elif olmaz(a) <= hed: b = a
        while b-a > 1.: c = (a+b)/2; a, b = (a, c) if olmaz(c) <= hed else (c, b)
        if not hazir:
            uzun = max(ust, b*1.1)
            while b*1.1 < uzun and ham_ara(np.ceil(b*1.1)) < 2.5: b += 1.                  # eksen yolda kuraldan biraz ayrılır: 1 yerine 2,5 mm istenir
            os.makedirs(os.path.dirname(y), exist_ok=True); json.dump(dict(b=float(b)), open(y, 'w'))
        enk = float(np.ceil(b)); c = float(t.get('cikma') or np.ceil(b*1.1)); T = takim.Takim(dict(t, cikma=c)); f = T.esneme(); s.cikma[t['id']] = dict(en_kisa=enk, kullanilan=c, sehim_um_10N=round(f*1e4, 1)); s.log('Tool', t['id'], 'shortest safe stick-out %.0f mm, used %.0f mm, bends %.1f um at 10 N' % (enk, c, f*1e4), '' if c >= enk else 'WARNING: shorter than the safe length, the holder may hit'); return T

    def ek(s, t, pay):
        a = (t, round(pay, 4), json.dumps(s.k.bolge))
        if a not in s._ek: s._ek[a] = eksen.Eksen(s.k, s.al, s.tk[t], pay, s.bag, bmax=s.egim_ust())
        return s._ek[a]

    def yz(s, t, pay):
        a = (t, round(pay, 4), json.dumps(s.k.bolge))
        if a not in s._yz:
            e = s.ek(t, pay); s._yz[a] = [yol.kanat_yuzeyi(s.k, e, m, [q for q in s.mrk if q != m], e.R0) for m in s.mrk]
        return s._yz[a]

    # ---- kanat / dolgu
    def kanat(s, i, pay, yalniz_dolgu=False, onceki=None):
        t = s.tk[i['takim']]; e = s.ek(i['takim'], pay); cik = []; birlik = i['tip'] == 'kok_gobek_finis'; sat = []
        for b, Y in enumerate(s.yz(i['takim'], pay)):
            if Y is None: s.not_(i, 'kanat %d: takım kanala sığmıyor' % b); continue
            Y = dict(Y)
            if Y['eksik']: s.not_(i, 'kanat %d: %d kat atlandı' % (b, Y['eksik']))
            if yalniz_dolgu:
                Y = s.dolgu_yuzeyi(i, Y, onceki[b], e, b, birlik)
                if Y is None: continue
                if s.kanal_boyu(i): sat.append((b, Y['P'])); continue
            ham = Y['P']; Y['P'] = s.es(Y['P'], b); C, n = yol.kanat_sarmali(s.k, e, dict(Y, P=Y['P'][::-1]) if birlik else Y, e.R0, i['ae']); C = yol.kir(C, .06 if yalniz_dolgu else .16 if i['sinif'] == 'finis' else .22)      # birlik: göbek ortasından köke, oradan kanada (hep eş yönlü)
            if birlik: m = s.k.ters(C)[0]; w = np.clip(yol.gaussian_filter1d((((m > 0) & (m < 1)) | (s.k.agk.yakin(C)[0] < e.R0+.1)).astype(float), 5)*2-1, 0, 1)[:, None]; C = eksen.it(s.k.ag, C+w*(eksen.it(s.k.ag, C, e.R0, 12, True)-C), e.R0)
            else: C = yol.yana_yasla(s.k.ag, C, e.R0)
            C = s.kenardan_kaldir(C, e.R0); C, D, iyi, kop = s.isle(i, t, pay, C, True, birlik); C, D, iyi, kop = s.surekli(i, t, pay, C, D)
            if i['tip'] == 'kanat_finis': s.devret(i, b, dict(Y, P=ham), C, e)      # yükseklikler HAM sırada saklanır: es() yönü çevirirse kanadın iki yanı karışmasın
            cik.append((C, D, iyi, kop))
        return cik+(s.kanal_paslari(i, t, pay, e, sat, True, birlik) if sat else [])

    def kanal_boyu(s, i):
        """göbek ve kök pasları kanadın çevresinde mi dönsün, kanal boyunca ileri geri mi gitsin. i['gobek_yolu']: 'kanat' / 'kanal' / yoksa kendisi seçer:
        burulmuş kanadın ucu göbeğin üstüne sarkıyorsa takım kanadın kenarını dönerken bir yandan öbür yana geçemez (Efe, 24.12), o parçada kanal boyunca gider"""
        q = i.get('gobek_yolu') or s.plan.get('gobek_yolu')
        if q in ('kanat', 'kanal'): return q == 'kanal'
        if not hasattr(s, '_sark'): s._sark = s.sarkma()
        s.rapor.setdefault(i['no'], {})['sarkma'] = round(s._sark, 2); return s._sark > .2

    def sarkma(s):
        """kanat kökünün iki ucunun (giriş, firar) çevresinde, göbekten uca giden yön kanada çarpıyor mu: çarpan yerlerin oranı (büyüğü)"""
        t = min(s.tk.values(), key=lambda q: q.R); e = s.ek([a for a, q in s.tk.items() if q is t][0], 0.); h = yol.Isleyici(s.k, s.al, t, 0., e); en = 0.
        for b in range(len(s.mrk)):
            fn = lambda m: e.kat(m, 0*m); o = (e.R0+1.2)/s.k.LH; L = s.huc()[b].kat(fn, e.R0+.02, (-o, 1+o), (.04, .1, .17), e.R0, N=240)
            for q in L:
                if q is None: continue
                C = s.k.X(q[:, 0], q[:, 1], fn(q[:, 0])); D = h.kanal_ekseni(C, q[:, 0], q[:, 1]); en = max(en, float((h.en_az(h.olc3(C, D)) < 0).mean()))
        return en

    def erisilen(s, i, t, pay, L, ad=.5, adim=np.radians(9.)):
        """Pas uçları kanadın kenarını biraz döner; kanat oraya sarkıyorsa o kanaldan hiçbir takım yönü sığmaz. Pasın ortasından uca doğru, birbirine yakın sığan yönlerin zinciri izlenir; zincirin bittiği yerde pas kesilir (öbür kanalın pası karşıdan gelir)"""
        e = s.ek(i['takim'], pay); h = yol.Isleyici(s.k, s.al, t, pay, e); Y = eksen.yonler(900, e.bmax); K = (Y @ Y.T > np.cos(adim)).astype(np.float32); bas, son = [], []
        for q in L:
            g = yay(q); u = np.arange(0, g[-1]+ad, ad); c = yol.ornek(q, np.clip(u/g[-1], 0, 1)); c = eksen.it(s.k.ag, c, e.R0); n = len(c); E = eksen._tara2(np.ascontiguousarray(c), np.ascontiguousarray(np.broadcast_to(Y, (n,)+Y.shape)), t.govk, t.uc, t.R, e.pg, s.al.p, s.bag.p, pay, -.05) >= .02; o = n//2-n//8+int(np.argmax(E[n//2-n//8:n//2+n//8+1].sum(1))); uc = []
            for d in (-1, 1):
                x = E[o].astype(np.float32); z = o
                while 0 <= z+d < n:
                    x = ((K @ x > 0) & E[z+d]).astype(np.float32)
                    if x.sum() < 3: break
                    z += d
                uc.append(min(z*ad/g[-1], 1.) if 0 <= z+d < n else float(d > 0))
            bas.append(uc[0]*g[-1]); son.append((1-uc[1])*g[-1])
        from scipy.ndimage import maximum_filter1d
        bas, son = (yol.gaussian_filter1d(maximum_filter1d(np.array(q)+.5*(np.array(q) > 0), 5, mode='nearest'), 1.5, mode='nearest') for q in (bas, son)); r = s.rapor.setdefault(i['no'], {}); r['kirpilan_mm'] = round(max(r.get('kirpilan_mm', 0), float(bas.max()), float(son.max())), 1); out = []
        if max(bas.max(), son.max()) > 1 and not any('blade edge' in q for q in r.get('not', [])): s.not_(i, 'NOTE: the blade edge hangs over the hub; passes there stop up to %.1f mm early where no tool angle fits, the next channel reaches in from the other side. Check Stock left.' % max(bas.max(), son.max()))
        for q, a, b in zip(L, bas, son):
            g = yay(q); v = np.linspace(a, g[-1]-b, max(20, int((g[-1]-a-b)/.15)))
            if g[-1]-a-b > 2: out.append(yol.ornek(q, v/g[-1]))
        return out

    def kanal_paslari(s, i, t, pay, e, sat, pale, birlik):
        """sat: [(kanat no, satırlar (J,N,3))]; satır 0 kanal ortası (ya da en dış), son satır kanadın üstü; sütun 0 firar, N/2 giriş. Her kanalda bir kanadın kökünden ortaya, ortadan öbür kanadın köküne ileri geri"""
        S = dict(sat); k = s.k; nb = len(s.mrk); cik = []
        def yarim(b, art):
            P = S[b]; J, N = P.shape[:2]; Q = k.ag.yakin(P.reshape(-1, 3))[1].reshape(P.shape); g = np.r_[0, np.cumsum(np.maximum(np.percentile(yol.dik_aralik(P, Q), 98.5, axis=1), 1e-4))]; n = max(2, int(np.ceil(g[-1]/i['ae']))); jj = np.interp(np.linspace(0, g[-1], n+1), g, np.arange(J)); a = np.minimum(jj.astype(int), J-2); w = (jj-a)[:, None, None]; R = P[a]*(1-w)+P[a+1]*w
            ex = int(np.ceil(3.*e.R0/(yay(np.vstack([P[-1], P[-1][:1]]))[-1]/N))); c = np.arange(-ex, N//2+1+ex) % N if art else np.arange(N//2-ex, N+1+ex) % N; L = []
            for q in R:
                u = np.abs(k.agk.yakin(q)[0])-e.R0; q = q[c if np.median(u) < .5 else c[ex:len(c)-ex]]; m = k.ters(q)[0];      # yalnız köke değen paslar kenarı biraz döner
                dl = .8/k.LH; y = ((m > -dl) & (m < 1+dl)) | (np.abs(k.agk.yakin(q)[0]) < e.R0+.05); z = np.flatnonzero(y)
                if len(z) > 5: q = q[z[0]:z[-1]+1]; L.append(q if art else q[::-1])                       # hepsi firardan girişe
            return s.erisilen(i, t, pay, L)
        for a in range(nb):
            if a not in S or (a+1) % nb not in S: continue
            A, B = yarim(a, True), yarim((a+1) % nb, False)
            if a+1 == nb: c, z = np.cos(k.p), np.sin(k.p); B = [q @ np.array([[c, z, 0], [-z, c, 0], [0, 0, 1.]]) for q in B]
            for G in ([A[::-1]+B[1:]] if birlik or not pale else [A[::-1], B]):
                Y = [G[0]]
                for x, q in enumerate(G[1:]):
                    q = q[::-1] if x % 2 == 0 else q; d = q[0]-Y[-1][-1]; n = max(2, int(np.linalg.norm(d)/.2)); Y += [Y[-1][-1]+d*np.linspace(0, 1, n+1)[1:-1, None], q]
                C = yol.kir(np.vstack(Y), .1 if i['sinif'] == 'finis' else .2); m = k.ters(C)[0]; w = np.clip(yol.gaussian_filter1d((((m > 0) & (m < 1)) | (k.agk.yakin(C)[0] < e.R0+.1)).astype(float), 5)*2-1, 0, 1)[:, None]; C = eksen.it(k.ag, C+w*(eksen.it(k.ag, C, e.R0, 12, True)-C), e.R0)
                if pale: C = s.kenardan_kaldir(C, e.R0)
                C, D, _, _ = s.isle(i, t, pay, C, pale, pale, (s.mrk[a][1]+.1*k.p, s.mrk[a][1]+k.p/nb-.1*k.p)); cik.append(s.surekli(i, t, pay, C, D))
        s.rapor.setdefault(i['no'], {})['yol'] = 'kanal boyunca'; return cik

    def devret(s, i, b, Y, C, e):
        """kanat takımının kanatta indiği yükseklik (kanat çevresindeki 720 yer için). Geri çekildiği yerler de eklenir: kök takımı yalnız orada daha yukarı çıkar"""
        g = s.k.ag; s.gobek_ag(); _, Q, _ = s.pale().yakin(Y['P'][0]); hb = np.abs(s.gob.yakin(Q)[0]); d, q, I = g.yakin(C); y = (s.son_cekilme > .015) & np.isin(g.et(I), ['kanat', 'ara_kanat', 'kok_dolgu'])
        if y.any():
            h = np.abs(s.gob.yakin(q[y])[0]); al_ = h < np.median(hb)+2.5; r = s.rapor[i['no']]
            if (~al_).any(): r['ustte_kalan_nokta'] = r.get('ustte_kalan_nokta', 0)+int((~al_).sum())      # yukarıdaki çekilmeler kök takımının işi değil, ayrıca bildirilir
            y = np.flatnonzero(y)[al_]
        if np.size(y) and np.any(y):
            from scipy.spatial import cKDTree
            h = np.abs(s.gob.yakin(q[y])[0]); n = cKDTree(np.stack(s.k.ters(Q)[:2], 1)*[s.k.LH, 20.]).query(np.stack(s.k.ters(q[y])[:2], 1)*[s.k.LH, 20.])[1]; np.maximum.at(hb, n, h)
        from scipy.ndimage import maximum_filter1d
        hb = np.maximum(yol.gaussian_filter1d(maximum_filter1d(hb, 9, mode='wrap'), 4, mode='wrap'), hb); s.devir = getattr(s, 'devir', {}); s.devir[b] = [round(float(x), 3) for x in hb]; s.rapor[i['no']].setdefault('iner_mm', {})[str(b)] = [round(float(np.median(hb)), 2), round(float(hb.max()), 2)]

    def gobek_ag(s):
        if not hasattr(s, 'gob'): g = s.k.ag; k = g.etiket[g.Y] == 'gobek'; s.gob = alan.Ag(g.V, g.F[k], g.Y[k], g.etiket)
        return s.gob

    def pale(s):
        if not hasattr(s.k, 'pale'): g = s.k.ag; q = np.isin(g.etiket[g.Y], ['kanat', 'ara_kanat', 'kanat_kenari']); s.k.pale = type(g)(g.V, g.F[q], g.Y[q], g.etiket)
        return s.k.pale

    ORTUSME = 2                                                                        # kök takımı bitmiş kanada en çok bu kadar pas biner (Efe: 1-2 pas yeter)

    def dolgu_yuzeyi(s, i, Y, Yb, e, b, birlik):
        """kök takımının yüzeyi: üstte her yerde kanat takımının kaldığı yükseklik + ORTUSME pas (yarı finişte 0); altta kanat takımının göbekteki izi, birlik ise kanal ortası"""
        P = Y['P']; J, N = P.shape[:2]; Q = s.pale().yakin(P.reshape(-1, 3))[1]; h = np.maximum.accumulate(np.abs(s.gobek_ag().yakin(Q)[0]).reshape(J, N), axis=0); dv = getattr(s, 'devir', {}).get(b)
        if dv is None: dv = np.abs(s.gob.yakin(s.pale().yakin(Yb['P'][0])[1])[0]) if Yb is not None else np.full(N, 1.)
        if Yb is not None:                                                                # iki takım kenarı farklı yarıçapla döner: aynı sütun kenarda birkaç mm kayar, o pay kadar komşunun en yükseği alınır
            from scipy.ndimage import maximum_filter1d
            w = yay(np.vstack([P[0], P[0][:1]]))[-1]/N; Rb = max(q.R for q in s.tk.values()); dv = maximum_filter1d(np.asarray(dv, float), 2*int(np.ceil(1.6*max(Rb-e.R0, 0)/w))+1, mode='wrap')
        ust = np.asarray(dv)+(float(i.get('bindirme', s.ORTUSME))*i['ae'] if i['sinif'] == 'finis' else 0.); js = np.array([np.interp(ust[c], h[:, c]+1e-6*np.arange(J), np.arange(J)) for c in range(N)]); js = np.maximum(yol.gaussian_filter1d(js, 3, mode='wrap'), 2.); u = np.linspace(0, 1, 26)[:, None]*js; a = np.minimum(u.astype(int), J-2); w = (u-a)[..., None]; c = np.arange(N); P = P[a, c]*(1-w)+P[a+1, c]*w; mf = Y['mf'][0]
        if birlik:
            fn = lambda m: e.kat(m, 0*m); o = (e.R0+1.2)/s.k.LH; L = s.huc()[b].kat(fn, e.R0, (-o, 1+o), (.04, .1, .17, .25, .33, .41, .48)+((.5,) if s.kanal_boyu(i) else (.55,)), e.R0, N=N); s.orta_acik(i, b, L); L = [q for q in L if q is not None][::-1]
            if len(L) < 3: s.not_(i, 'kanat %d: göbek turu kapanmadı' % b); return None
            E = np.array([s.k.X(q[:, 0], q[:, 1], fn(q[:, 0])) for q in L])
        else: son = Yb['mf'][0]; q = np.array([mf+x*(son-mf) for x in np.linspace(1, 0, 9)[:-1]]); E = s.k.X(q[..., 0], q[..., 1], e.kat(q[..., 0], 0*q[..., 0])); E = eksen.it(s.k.ag, E.reshape(-1, 3), e.R0, 12, True).reshape(E.shape)
        return dict(Y, P=np.vstack([E, P]))

    # ---- kesintisiz turlar (Efe'nin süreci, 22.12)
    def huc(s):
        if not hasattr(s, '_huc'): s._huc = [tur.Hucre(s.k, f, s.ara) for _, f in s.mrk]
        return s._huc

    def es(s, P, b, disa=False):
        """halkaları (J,N,3) eş yönlü (climb) yap; başlangıç noktası (firar tarafı) aynı kalır. disa: malzeme kanadın karşı yanında (göbek)"""
        q = P[len(P)//2]; Q = s.huc()[b].own.yakin(q)[1]; v = birim(Q-q)*(-1 if disa else 1); r = birim(q*[1., 1., 0.]) if s.k.aile == 'eksenel' else birim(s.k.X(np.full(len(q), .5), s.k.ters(q)[1], .8)-s.k.X(np.full(len(q), .5), s.k.ters(q)[1], .2))
        return P if tur.es_yonlu(q, r, v) else np.roll(P[:, ::-1], 1, axis=1)

    def surekli(s, i, t, pay, C, D):
        """Yol hiç kopmaz: eksen sıçraması ara konumlara bölünür; sığmayan yerde takım KENDİ EKSENİ boyunca gerektiği kadar geri çekilip yumuşakça döner (çekilme hep güvenlidir: profil daralmaz)"""
        h = yol.Isleyici(s.k, s.al, t, pay, s.ek(i['takim'], pay)); w = np.degrees(np.arccos(np.clip((D[1:]*D[:-1]).sum(1), -1, 1))); n = np.clip(np.ceil(np.maximum(w/2., np.linalg.norm(np.diff(C, axis=0), axis=1)/.35)), 1, 90).astype(int); j = np.repeat(np.arange(len(n)), n); u = np.concatenate([np.arange(q)/q for q in n]); D = np.vstack([yol.slerp(D[j], D[j+1], u), D[-1:]]); C = np.vstack([C[j]+(C[j+1]-C[j])*u[:, None], C[-1:]]); x = yay(C); r = np.zeros(len(C)); mesafe = np.r_[0., .03, .08, .15, .3, .5, .8, 1.2, 1.8, 2.6, 4., 6., 9., 13., 18., 25., 35.]
        for tekrar in range(6):
            P = C+D*r[:, None]; e = s.ek(i['takim'], pay).kes(P, D); b = np.minimum(e[:, 0], e[:, 2]); q = np.flatnonzero(b < 0)
            _, kop = h.ara(P, D, b.copy()); kk = np.flatnonzero(kop); kk = np.unique(np.r_[kk, np.maximum(kk-1, 0)]).astype(int)
            if len(q) == 0 and len(kk) == 0: break
            y = r.copy(); kal = q
            for m in mesafe[1:]:
                if len(kal) == 0: break
                z = np.maximum(r[kal], 0)+m; e = s.ek(i['takim'], pay).kes(C[kal]+D[kal]*z[:, None], D[kal]); ok = np.minimum(e[:, 0], e[:, 2]) >= .01; y[kal[ok]] = z[ok]; kal = kal[~ok]
            y[kal] = r[kal]+35.; y[kk] = np.maximum(y[kk], r[kk]+.05*2**tekrar)
            for a, z in ((range(1, len(y)), -1), (range(len(y)-2, -1, -1), 1)):              # en çok ~25° eğimle kalk/in
                for v in a: y[v] = max(y[v], y[v+z]-.45*abs(x[v]-x[v+z]))
            r = y
        rp = s.rapor.setdefault(i['no'], {}); L = np.diff(x); rp['cekilme_mm'] = round(rp.get('cekilme_mm', 0)+float(L[r[1:] > .02].sum()), 1); rp['en_cok_cekilme'] = round(max(rp.get('en_cok_cekilme', 0), float(r.max())), 2); P = C+D*r[:, None]; e = s.ek(i['takim'], pay).kes(P, D); b = np.minimum(e[:, 0], e[:, 2]); _, kop = h.ara(P, D, b.copy())
        s.son_cekilme = r
        if (b < 0).any() or kop.any(): s.not_(i, 'kesintisiz yapılamayan %d nokta' % int((b < 0).sum()+kop.sum()))
        return P, D, b >= 0, kop

    def paket(s, i, pay):
        """Paket = İKİ KANADIN ARASI (Efe, 22.12). Her katta kanalın ortasından girer, kendi açtığı yerde iki duvara doğru genişleyen kesintisiz sarmal çizer, uçta (stoğun dışında) bir alt kata iner; kanal bitince sıradaki kanal.
        Genişleyecek yer yoksa kat tek pastır ve yön her katta değişir (boş dönüş yok). kalan_pay_kok verilirse pay köke doğru doğrusal artar"""
        t = s.tk[i['takim']]; k = s.k; R = t.R; dip = i.get('kalan_pay_dip', .5); kok = i.get('kalan_pay_kok') or pay; tz = max(s.pay_t-dip, 0.); ust = k.boy(np.linspace(0, 1, 50)).max()-dip+tz; n = int(np.ceil(ust/i['ap'])); H = ust*(1-np.arange(1, n+1)/n); tb = k.taban(R+dip); cik = []; r = s.rapor.setdefault(i['no'], {}); r['kat'] = n; ince = 9.; turlar = []; N = 240
        for a, b in s.kanallar():
            K = []; uc = 1; orta = s.kanal_ortasi(a, b); Ms = np.linspace(-.05, 1.05, 111); sg = np.full(len(Ms), 9.); o = np.clip(orta(Ms), a, b)
            for h in H:                                                                    # kanalın her istasyondaki en dar yeri: orada kalabilen pay BÜTÜN katlarda aynı tutulur (yoksa en alttaki katta bıçak boyu bütün duvarı bir kerede yontar)
                F = np.linspace(a, b, 160); A_, F_ = np.meshgrid(Ms, F, indexing='ij'); fm = np.interp(Ms, k._M, tb)+h/k.boy(Ms); q = k.X(A_, F_, np.repeat(fm[:, None], len(F), 1)).reshape(-1, 3); d = (np.abs(k.agk.yakin(q)[0])*np.sign(k.ag.yakin(q)[0])).reshape(A_.shape); w = np.abs(F_-o[:, None]) < .3*(b-a); y = np.interp(Ms, k._M, k.yuk) > h; sg = np.where(y, np.minimum(sg, np.where(w, d, -9).max(1)-R), sg)
            sg = yol.gaussian_filter1d(np.minimum(minimum_filter1d(sg, 7), pay+.5), 2.5)-.03
            for h in H:
                fn = lambda m, h=h: np.interp(m, k._M, tb)+h/k.boy(m); v = k._M[(k.yuk+tz > h) & (k._M > -.02) & (k._M < 1.02)]      # katlar tornalı stoğun ÜSTÜNDEN başlar: ilk paso da ap'den derin olmaz
                fw = lambda m, h=h: np.interp(m, k._M, tb)+np.minimum(h, np.maximum(np.interp(m, k._M, k.yuk)-R-dip-.3, 0.))/k.boy(m)                          # kanat ucunun üstündeki katlarda duvar, ucun hizasındaki duvardır (uç stoğu kesilmez)
                if len(v) < 3: continue
                R0 = R+pay+(kok-pay)*(1-min(h/ust, 1.)); M = np.linspace(v.min()-(R+.3)/k.LH, v.max()+(R+.3)/k.LH, 200); F = np.linspace(a-.15*k.p, b+.15*k.p, 240); A_, F_ = np.meshgrid(M, F, indexing='ij'); d = k.ag.yakin(k.X(A_, F_, fw(A_)).reshape(-1, 3)); d = (np.abs(k.agk.yakin(k.X(A_, F_, fw(A_)).reshape(-1, 3))[0])*np.sign(d[0])).reshape(A_.shape); o = np.clip(orta(M), a, b); Rm = R+np.clip(np.interp(M, Ms, sg), .12, R0-R); A, B = np.empty(len(M)), np.empty(len(M)); df = F[1]-F[0]; dar = np.zeros(len(M), bool); ok = np.ones(len(M), bool)
                for q in range(len(M)):                                                    # her istasyonda iki kanat arasında takımın sığdığı aralık
                    y = d[q] >= Rm[q]; e = np.diff(np.r_[0, y.astype(int), 0]); p0, p1 = np.flatnonzero(e == 1), np.flatnonzero(e == -1)-1; g = [z for z in range(len(p0)) if F[p1[z]] > a+.05*k.p and F[p0[z]] < b-.05*k.p]
                    if g:
                        z = min(g, key=lambda z: max(F[p0[z]]-o[q], o[q]-F[p1[z]], 0)-1e-3*(p1[z]-p0[z])); x, y_ = p0[z], p1[z]; A[q] = F[x]-(df*(d[q, x]-Rm[q])/max(d[q, x]-d[q, x-1], 1e-9) if x else 0); B[q] = F[y_]+(df*(d[q, y_]-Rm[q])/max(d[q, y_]-d[q, y_+1], 1e-9) if y_ < len(F)-1 else 0)
                    else: w = np.abs(F-o[q]) < .3*(b-a); x = np.flatnonzero(w)[np.argmax(d[q][w])]; A[q] = B[q] = F[x]; dar[q] = True; ok[q] = d[q, x] >= R+.12
                if not ok.all(): s.not_(i, 'kanal h=%.2f: takım sığmıyor, kat atlandı' % h); continue
                ka = []                                                                    # iki kanadın bu kattaki giriş/çıkış kenarı: yol yalnız ikisinin ARASINDA kalır (Efe: kanadın önünü arkasını boşaltma, onu yarı finiş alır)
                for Y, ff in ((A, a), (B, b)):
                    z = np.where(np.abs(F_-ff) < .15*k.p, d, 9.).min(1); z = np.flatnonzero(z < max(0., z.min()+.2)) if z.min() < R0 else []
                    if len(z): ka.append((z[0], z[-1]))
                A, B = np.maximum(A, a), np.minimum(B, b)
                if ka:                                                                     # ara kanat geride başlar: kanatlardan BİRİ varken o istasyonun gerçek sınırı kullanılır, çizgi yalnız ikisi de bitince sabit tutulur
                    p0, p1 = min(q[0] for q in ka), max(q[1] for q in ka); A0, B0 = A.copy(), B.copy()
                    for Y in (A, B): Y[:p0] = Y[p0]; Y[p1+1:] = Y[p1]
                    y = np.arange(len(M)); y = (y < p0) | (y > p1); x = np.maximum(A, A0) <= np.minimum(B, B0); A, B = np.where(y & x, np.maximum(A, A0), A), np.where(y & x, np.minimum(B, B0), B)       # tutulan çizgi duvara yaklaşmasın
                if ka:
                    p0, p1 = (min(q[0] for q in ka), max(q[1] for q in ka)); lo, hi = max(M[p0]-.5*R/k.LH, v.min()-.3*R/k.LH), min(M[p1]+.5*R/k.LH, v.max()+.3*R/k.LH); p0, p1 = max(np.searchsorted(M, lo)-1, 0), min(np.searchsorted(M, hi)+1, len(M)); M, A, B, o, d, F_, dar = M[p0:p1], A[p0:p1], B[p0:p1], o[p0:p1], d[p0:p1], F_[p0:p1], dar[p0:p1]
                A, B = np.maximum(A, a), np.minimum(B, b); x = A > B; A[x] = B[x] = (.5*(A+B))[x]; w = 3.; A2, B2 = np.maximum(A, yol.gaussian_filter1d(A, w, mode='nearest')), np.minimum(B, yol.gaussian_filter1d(B, w, mode='nearest')); x = A2 > B2; A2[x] = B2[x] = (.5*(A2+B2))[x]; A, B = A2, B2; c = np.clip(yol.gaussian_filter1d(np.clip(o, A, B), 4., mode='nearest'), A, B)
                X = lambda f, m=M: k.X(m, f, fn(m)); T = birim(np.gradient(X(c), axis=0)); e = X(c+1e-3)-X(c); dik = np.linalg.norm(e-(e*T).sum(1)[:, None]*T, axis=1)/1e-3; gen = np.maximum(B-c, c-A)*dik; ince = min(ince, float(d[dar].size and np.min(np.max(np.where(np.abs(F_-o[:, None]) < .3*(b-a), d, -9), 1)[dar])-R or pay) if dar.any() else pay)
                if gen.max() < .12*R: P = X(c); K.append(yol.kir(P[::-1] if uc else P, .22)); uc = 1-uc; turlar.append(.5); continue
                nt = max(1, int(np.ceil(gen.max()/i['ae']))); turlar.append(nt); u = np.linspace(0, 1, N//2); m = np.interp(u, np.linspace(0, 1, len(M)), M); y = lambda q: np.interp(m, M, q); cc, sag, sol = y(c), y(B)-y(c), y(c)-y(A); kap = np.clip(np.minimum(u, 1-u)/.06, 0, 1); kap = np.sqrt(1-(1-kap)**2)      # uçlarda yuvarlak dönüş (stoğun dışında)
                hal = lambda v: np.vstack([np.c_[m, cc+v*sag*kap][::-1], np.c_[m, cc-v*sol*kap]])       # firar ucundan başlar: sağ duvar boyunca girişe, sol duvar boyunca geri
                n_ = (nt-1)*N; ek_ = int(N*.14); vv = np.r_[1/nt+(1-1/nt)*np.arange(n_)/max(n_, 1), np.ones(N+ek_)]; e = np.tile(np.arange(N), nt+1)[:len(vv)]; iner = i['ap']*np.clip(1-np.arange(len(vv))/ek_, 0, 1)*(len(K) > 0); one, sif = hal(1.), hal(0.); L1, L0 = k.X(one[:, 0], one[:, 1], fn(one[:, 0])), k.X(sif[:, 0], sif[:, 1], fn(sif[:, 0])); rr = birim(L0*[1., 1., 0.]) if k.aile == 'eksenel' else birim(k.X(sif[:, 0], sif[:, 1], .8)-k.X(sif[:, 0], sif[:, 1], .2))
                if not tur.es_yonlu(L1, rr, birim(L1-L0+1e-9)): one, sif = np.vstack([one[N//2:][::-1], one[:N//2][::-1]]), np.vstack([sif[N//2:][::-1], sif[:N//2][::-1]])
                if not uc: one, sif = np.roll(one, -N//2, 0), np.roll(sif, -N//2, 0)
                q = sif[e]*(1-vv[:, None])+one[e]*vv[:, None]; K.append(yol.kir(k.X(q[:, 0], q[:, 1], fn(q[:, 0])+iner/k.boy(q[:, 0])), .22))      # yeni kata yol boyunca eğik iner, indiği yerin üstünden bir daha geçer
            if not K: s.not_(i, 'kanal: takım sığmıyor'); continue
            C = tur.katlari_bagla(K); g = np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)); C = yol.gaussian_filter1d(C, .3/max(g, 1e-3), axis=0, mode='nearest'); C = eksen.it(k.ag, C, R+.12); q = (r.get('kotu', 0), r.get('kopuk', 0)); C, D, _, _ = s.isle(i, t, .25, yol.kir(C, .25), False); r['kotu'], r['kopuk'] = q      # yan yüz duvardan 0,25 mm uzak istenir, sığmayan yerde 0,1'e iner (onu surekli denetler)
            z = s.surekli(i, t, .1, C, D); r['kotu'] += int((~z[2]).sum()); r['kopuk'] += int(z[3].sum()); cik.append(z); r['olculen_pay'] = round(min(r.get('olculen_pay', 9.), float(k.ag.yakin(z[0])[0].min())-R), 3)
        r.update(en_ince_pay=round(ince, 3), tur_kat=[float(min(turlar or [0])), float(max(turlar or [0]))])
        if ince < pay-.03: s.not_(i, 'dar yerde pay %.2f mm yerine %.2f mm kalıyor (takım + pay kanala sığmıyor)' % (pay, ince))
        return cik

    def kenar_ac(s, i, pay):
        """Seçenek (Efe, 22.12): giriş ve çıkış kenarının önünü/arkasını uçtan dibe açar. Kanaldan kanala kenarın çevresinden geçer, her katta yön değiştirip iner; kenar başına tek kesintisiz yol"""
        t = s.tk[i['takim']]; k = s.k; R = t.R; dip = i.get('kalan_pay_dip', .5); ust = k.boy(np.linspace(0, 1, 50)).max()-dip; n = int(np.ceil(ust/i['ap'])); H = ust*(1-np.arange(1, n+1)/n); tb = k.taban(R+dip); cik = []; R0 = R+pay
        for b, hc in enumerate(s.huc()):
            K = ([], [])
            for h in H:
                fn = lambda m, h=h: np.interp(m, k._M, tb)+h/k.boy(m); v = k._M[(k.yuk > h) & (k._M > -.02) & (k._M < 1.02)]
                if len(v) < 3: continue
                L = hc.kat(fn, R0, (v.min()-(R+.3)/k.LH, v.max()+(R+.3)/k.LH), (0,), R+.12)[0]
                if L is None: continue
                m = L[:, 0]; w = 1.6*R0/k.LH
                for q, y in enumerate((m < m.min()+w, m > m.max()-w)):
                    c = np.roll(L, -int(np.flatnonzero(~y)[0]), 0); y = np.roll(y, -int(np.flatnonzero(~y)[0])); z = np.flatnonzero(y)
                    if len(z) < 8: continue
                    c = c[z[0]:z[-1]+1]; P = yol.kir(k.X(c[:, 0], c[:, 1], fn(c[:, 0])), .22); K[q].append(P if len(K[q]) % 2 == 0 else P[::-1])
            for q in K:
                if len(q) < 2: continue
                C = tur.katlari_bagla(q); C = yol.gaussian_filter1d(C, 1.4, axis=0, mode='nearest'); C = eksen.it(k.ag, C, R+.12); C, D, _, _ = s.isle(i, t, .1, yol.kir(C, .25), False); z = s.surekli(i, t, .1, C, D); cik.append(z); r = s.rapor[i['no']]; r['olculen_pay'] = round(min(r.get('olculen_pay', 9.), float(k.ag.yakin(z[0])[0].min())-R), 3)
        return cik

    def orta_acik(s, i, b, L):
        """komşu iki kanadın turları kanal ortasında buluşmuyorsa sessiz kalma"""
        if L[-1] is None or {.5, .55} & set(s.huc()[b].kucuk): s.not_(i, 'WARNING blade %d: the hub loops do not meet in the middle of the channel, a strip of stock stays there' % b); s.log('WARNING: item %d leaves a strip of stock in the middle of the channel' % i['no'])

    def gobek_tur(s, i, pay):
        """göbek: kökten kanal ortasına kesintisiz sarmal; komşu kanadın sarmalıyla orta çizgide buluşur"""
        t = s.tk[i['takim']]; k = s.k; e = s.ek(i['takim'], pay); fn = lambda m: e.kat(m, 0*m); cik = []; o = (e.R0+.3)/k.LH; sat = []
        for b, hc in enumerate(s.huc()):
            L = hc.kat(fn, e.R0+.02, (-o, 1+o), (0, .08, .16, .25, .33, .41, .48, .55), e.R0); s.orta_acik(i, b, L)
            if s.kanal_boyu(i):
                L = hc.kat(fn, e.R0+.02, (-o, 1+o), (0, .08, .16, .25, .33, .41, .48, .5), e.R0); L = [q for q in L if q is not None][::-1]
                if len(L) > 2: sat.append((b, np.array([k.X(q[:, 0], q[:, 1], fn(q[:, 0])) for q in L])))
                continue
            q = hc.sarmal(fn, L, i['ae'], True) if L[0] is not None else None
            if q is None: s.not_(i, 'kanat %d: göbek turu kapanmadı' % b); continue
            P = yol.kir(s.es(q[0][None], b, True)[0], .2); m = k.ters(P)[0]; w = np.clip(yol.gaussian_filter1d(((m > 0) & (m < 1)).astype(float), 3)*2-1, 0, 1)[:, None]; P2 = eksen.it(k.ag, P, e.R0, 12, True); P = eksen.it(k.ag, P+w*(P2-P), e.R0)
            for _ in range(3): P = eksen.it(k.ag, yol.kir(P, .2), e.R0)
            C, D, _, _ = s.isle(i, t, pay, P, False); cik.append(s.surekli(i, t, pay, C, D))
        return cik+(s.kanal_paslari(i, t, pay, e, sat, False, True) if sat else [])

    def kenardan_kaldir(s, C, R0, h=.3):
        """dış çap ve kanat ucu önceden tornalı: oraya değmeden dön. Kaldırma, temas yönüyle SÜREKLİ artar (yüz etiketiyle açılıp kapanmaz, kenarda dalga yapmaz)"""
        g = s.k.ag; ys = lambda x, x0, x1: (lambda q: q*q*(3-2*q))(np.clip((x-x0)/(x1-x0), 0, 1))
        if not hasattr(s, 'uc_ag'): k = g.etiket[g.Y] == 'kanat_ucu'; s.uc_ag = alan.Ag(g.V, g.F[k], g.Y[k], g.etiket)
        d, Q, _ = g.yakin(C); N = birim(C-Q); du, _, I = s.uc_ag.yakin(Q); a = np.arctan2(Q[:, 1], Q[:, 0]); er = np.stack([np.cos(a), np.sin(a), 0*a], 1); Rm = np.hypot(*g.V[:, :2].T).max()
        uc = ys((N*s.uc_ag.yn[I]).sum(1), .35, .9)*ys(abs(du), .3, .02); dis = ys((N*er).sum(1), .35, .9)*ys(Rm-np.hypot(Q[:, 0], Q[:, 1]), .3, .05); w = np.maximum(uc, dis); L = yay(C); w = yol.gaussian_filter1d(w, .25/max(L[-1]/len(C), 1e-3)); return C+N*(h*w)[:, None]

    # ---- kanal katları
    def kanallar(s): return [(0., s.k.p/2), (s.k.p/2, s.k.p)] if s.ara else [(0., s.k.p)]

    def gobek(s, i, pay):
        t = s.tk[i['takim']]; e = s.ek(i['takim'], pay); Y = s.yz(i['takim'], pay); sfn = lambda m: e.kat(m, 0*m); m = np.linspace(-.02-(t.D/2+.6)/s.k.LH, 1.02+(t.D/2+.6)/s.k.LH, 320); cik = []
        if any(y is None for y in Y): s.not_(i, 'kanat çevresi kapanmıyor, göbek atlandı'); return []
        def yan(y, fc, ust):
            q = y['mf'][0]; N = len(q); q = q[:N//2+1] if ust else np.vstack([q[N//2:], q[:1]]); o = np.argsort(q[:, 0]); g = np.interp(m, q[o, 0], q[o, 1]-fc, left=0, right=0); return fc+g
        for a, b in s.kanallar():
            A = yan(Y[0 if a == 0 else 1], a, True); y = Y[1] if (s.ara and b < s.k.p) else Y[0]; fc = s.k.p/2 if (s.ara and b < s.k.p) else 0.; B = yan(y, fc, False)+(b-fc)
            cik += s.serit(i, t, pay, e, sfn, m, A, B, True)
        return cik

    def serit(s, i, t, pay, e, sfn, m, A, B, tasi, vf=None, orta=None):
        C0 = s.k.X(m, (A+B)/2, sfn(m)); D = e(m, (A+B)/2, 0*m, C0); f = birim(np.gradient(C0, axis=0)); ef = birim(s.k.X(m, (A+B)/2+1e-3, sfn(m))-C0); yon = 1 if (np.cross(f, D)*ef).sum() > 0 else -1
        L, gen = yol.duz_paslar(s.k, sfn, m, A, B, orta(m), i['ae'], yon) if orta is not None else yol.yaris(s.k, sfn, m, A, B, i['ae'], yon); T = []
        for q in L:
            P = s.k.X(q[:, 0], q[:, 1], sfn(q[:, 0])); P = yol.kir(P, .2 if i['sinif'] == 'finis' else .3)
            if tasi: ic = np.hypot(P[:, 0], P[:, 1]); mm = s.k.ters(P)[0]; o = (mm > 0) & (mm < 1); P2 = eksen.it(s.k.ag, P, e.R0, 12, True); w = np.clip(yol.gaussian_filter1d(o.astype(float), 3)*2-1, 0, 1)[:, None]; P = P+w*(P2-P); P = eksen.it(s.k.ag, P, e.R0)
            if tasi:
                for _ in range(3): P = eksen.it(s.k.ag, yol.kir(P, .2), e.R0)            # itince açılan aralıkları doldur (köşede kiriş kenarı kesmesin)
            T.append(s.isle(i, t, pay, P, False))
        return T

    def kanal_ortasi(s, a, b):
        """iki kanat arasındaki boşluğun orta çizgisi f(m): dip-uç ortalaması, 3. derece düzgün eğri; bütün kaba katlarda aynı"""
        if not hasattr(s, '_ort'): s._ort = {}
        if (a, b) not in s._ort:
            m = np.linspace(.05, .95, 46); f = np.linspace(a, b, 160); M, F = np.meshgrid(m, f, indexing='ij'); x, y = [], []
            for h in (.25, .5, .75):
                d = s.ag0.yakin(s.k.X(M, F, h).reshape(-1, 3))[0].reshape(M.shape)
                for q in range(len(m)):
                    o = np.flatnonzero(d[q] > 0); v = o[np.abs(o-len(f)/2) < .46*len(f)] if len(o) else o
                    if len(v) > 5: x.append(m[q]); y.append(np.average(f[v], weights=d[q][v]**2))
            s._ort[a, b] = np.polynomial.Polynomial.fit(x, y, 3)
        p = s._ort[a, b]; return lambda m: p(np.clip(m, .05, .95))+p.deriv()(np.clip(m, .05, .95))*(m-np.clip(m, .05, .95))

    def kaba(s, i, pay, ustmu):
        """merkeze bakan eksenle dene; çark kanalı buna izin vermiyorsa (kapsanan alan aranan eksenin %85'inden azsa) aranan ekseni kullan"""
        if s.k.aile == 'eksenel': return s.kaba_(i, pay, ustmu)
        s.kanal_kural[i['no']] = False; a = s.kaba_(i, pay, ustmu, True); s.kanal_kural[i['no']] = True; b = s.kaba_(i, pay, ustmu, True); s.kanal_kural[i['no']] = b >= .85*a; s.rapor.setdefault(i['no'], {})['merkeze_bakan_alan'] = round(b/max(a, 1e-9), 2); return s.kaba_(i, pay, ustmu)

    def kaba_(s, i, pay, ustmu, alan_=False):
        top = 0.
        t = s.tk[i['takim']]; Rb = t.D/2; e = s.ek(i['takim'], pay); k = s.k; hm = k.boy(np.linspace(0, 1, 50)).max(); H = np.arange(hm-t.R-pay-i['ap']*.6, 0, -i['ap']); H = np.r_[H, 0]; yard = yol.Isleyici(k, s.al, t, pay, e); cik = []
        for h in H:
            sfn = lambda m, h=h: np.minimum(np.interp(m, k._M, k.taban(t.R+pay))+h/k.boy(m), 3.); M = np.linspace(-.02-(Rb+1.2)/k.LH, 1.02+(Rb+1.2)/k.LH, 260); q = sfn(M); disi = (q-t.R/k.boy(M))*k.boy(M) > k.boy(M)+.3; son = np.flatnonzero(disi & (M > .1)); M = M[:son[0]+4] if len(son) else M
            tt = lambda m: (sfn(m)-e.kat(m, 0*m))/(1-e.kat(m, 0*m))
            def uy(P, m, f): D = yard.kanal_ekseni(P, m, f) if s.kanal_kural.get(i['no'], True) else e(m, f, tt(m), P); g = e.olc(P, D); return np.minimum(g[:, 0]-.05, g[:, 1]-pay-.05-BOSLUK)
            for a, b in s.kanallar():
                A, B = yol.sinirlar(k, e, sfn, uy, a, b, M);
                if alan_: top += np.nansum(np.maximum(B-A, 0)*k.rz(M, sfn(M))[:, 0]); continue
                y = np.isfinite(A) & (B-A > 1e-4); d = np.diff(np.r_[0, y.astype(int), 0]); p, r = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
                for u, v in zip(p, r):
                    if v-u < 6 or (u > 0 and v < len(M)): s.not_(i, 'kat h=%.2f: %.1f mm uzunlukta kapalı bölge atlandı' % (h, (v-u)*(M[1]-M[0])*k.LH)); continue
                    if u > 0: continue_ = True
                    A2, B2 = A[u:v].copy(), B[u:v].copy(); A2 = np.maximum(A2, yol.gaussian_filter1d(A2, 3)); B2 = np.minimum(B2, yol.gaussian_filter1d(B2, 3)); x = A2 > B2; A2[x] = B2[x] = (.5*(A2+B2))[x]
                    cik += [(h, a, z) for z in s.serit(i, t, pay, e, sfn, M[u:v], A2, B2, False, orta=s.kanal_ortasi(a, b))]
        if alan_: return float(top)
        s.rapor.setdefault(i['no'], {})['kat'] = len(H); return [c[2] for c in cik]

    # ---- kanat ucu (tip mill) ve dış çap
    def uclar(s, i):
        t = s.tk[i['takim']]; k, al = s.bitmis(); e = eksen.Eksen(k, al, t, 0., s.bag, bmax=s.egim_ust()); isl = yol.Isleyici(k, al, t, 0., e); cik = []; kat = [q for q in np.arange(s.pay_t-i['ap'], .12, -i['ap'])]+[.1, 0.]
        for mc, fc in s.mrk:
            M = np.linspace(0, 1, 300); f = np.linspace(-.3, .3, 241)*k.p; A, F = np.meshgrid(M, f, indexing='ij'); sn = []
            for h in (.86, .94):                                                       # ucun biraz altında ölç, 1'e uzat (uç yüzü tam dönel yüzeyde değildir)
                d = s.ag0.yakin(k.X(A, fc+F, h).reshape(-1, 3))[0].reshape(A.shape); d = np.where(abs(F) < .2*k.p, d, 1.); sn.append(((d < 0).any(1), f[np.argmax(d < 0, 1)], f[len(f)-1-np.argmax(d[:, ::-1] < 0, 1)]))
            var = sn[0][0] & sn[1][0]; j = np.flatnonzero(var); lo, hi = (sn[1][q][j]+(sn[1][q][j]-sn[0][q][j])*.75 for q in (1, 2)); lo, hi = (yol.gaussian_filter1d(q, 6, mode='nearest') for q in (lo, hi)); uz = (t.R+.8)/k.LU
            m = np.linspace(M[j[0]]-uz, min(M[j[-1]]+uz, 1.5), 260); a, b = np.interp(m, M[j], lo), np.interp(m, M[j], hi); g = np.linalg.norm(k.X(m, fc+b, 1.)-k.X(m, fc+a, 1.), axis=1).max(); ek_ = .65/np.maximum(k.rz(m, 0*m+1)[:, 0], 1.); a, b, g = a-ek_, b+ek_, g+1.3; yo = []
            for no, o in enumerate(kat):
                n = max(2, int(np.ceil(g/(i['ae'] if o else i.get('ae_finis', .27))))+1)
                for q in range(n):
                    ff = fc+a+(b-a)*q/(n-1); P = k.X(m, ff, 1.); q2 = k.rz(m+1e-3, 0*m+1)-k.rz(m-1e-3, 0*m+1); q2 = birim(q2); u = k.rz(m, 0*m+1.1)-k.rz(m, 0*m+1); nn = np.stack([-q2[:, 1], q2[:, 0]], 1); nn *= np.sign((nn*u).sum(1))[:, None]; th = np.arctan2(P[:, 1], P[:, 0]); N = np.stack([nn[:, 0]*np.cos(th), nn[:, 0]*np.sin(th), nn[:, 1]], 1)
                    C = P+N*t.R; w = np.clip(yol.gaussian_filter1d(((m >= M[j[0]]) & (m <= M[j[-1]])).astype(float), 1.5), 0, 1)[:, None]; C2 = eksen.it(s.ag0, C, t.R, 15, True); uzk = np.linalg.norm(C2-C, axis=1) > .8; C2[uzk] = C[uzk]; C = eksen.it(s.ag0, C+w*(C2-C), t.R)+N*o; yo.append(C if len(yo) % 2 == 0 else C[::-1])
            Y = [yo[0]]
            for q in yo[1:]: n = max(3, int(np.linalg.norm(q[0]-Y[-1][-1])/.3)); u = np.linspace(0, 1, n+1)[1:-1, None]; Y += [Y[-1][-1]*(1-u)+q[0]*u, q]
            C = yol.kir(np.vstack(Y), .2); D, bo, kop = isl.eksen(C); r = s.rapor.setdefault(i['no'], {}); r['nokta'] = r.get('nokta', 0)+len(C); r['kotu'] = r.get('kotu', 0)+int((bo < 0).sum()); cik.append((C, D, bo >= 0, kop))
        return cik

    def dis_cap(s, i):
        """dış çap: takım dik, yan ağızla, eş yönlü. Tek dilim yay + taşma; kopyalar tamamlar"""
        t = s.tk[i['takim']]; g = s.ag0; r = np.hypot(g.T[:, :, 0], g.T[:, :, 1]); R = r.max(); k = (g.etiket[g.Y] == 'govde') & (r.min(1) > R-.02) & (abs(g.yn[:, 2]) < .5)
        if not s.cap5 or not k.any() or s.pay_t <= 1e-6: s.not_(i, 'dış çap işlenmiyor (seçim: tornada, ya da dış çap kanat ucuyla aynı)'); return []
        z0, z1 = g.T[k][:, :, 2].min(), g.T[k][:, :, 2].max()
        if z1-z0+t.R+.6 > t.L: s.not_(i, 'takım ağzı kısa: %.1f mm gerekli, %.1f var' % (z1-z0+t.R+.6, t.L)); return []
        a = np.linspace(s.k.p+np.radians(4), 0, 240); kat = [q for q in np.arange(s.pay_t-i['ae'], .12, -i['ae'])]+[.1, 0.]; Y = []
        for o in kat: q = R+t.D/2+o+2.5*(np.clip(1-np.arange(240)/14, 0, 1)**2+np.clip(1-np.arange(240)[::-1]/14, 0, 1)**2); Y.append(np.stack([q*np.cos(a), q*np.sin(a), 0*a+z0-.25], 1))
        s.rapor.setdefault(i['no'], {})['nokta'] = 240*len(Y); n = 240; return [(yol.kir(c, .25),)*1+(None,)*3 for c in Y]

    # ---- ortak
    def isle(s, i, t, pay, C, kapali, karma=False, kanalda=None):
        h = yol.Isleyici(s.k, s.al, t, pay, s.ek(i['takim'], pay)); D, b, kop = h.eksen(C, pale=kapali, karma=karma, kanalda=kanalda, kanal=not kapali and s.kanal_kural.get(i['no'], True)); r = s.rapor.setdefault(i['no'], {}); r['nokta'] = r.get('nokta', 0)+len(C); r['kotu'] = r.get('kotu', 0)+int((b < 0).sum()); r['kopuk'] = r.get('kopuk', 0)+int((kop & (b >= 0)).sum()); return C, D, b >= 0, kop

    def not_(s, i, m): s.rapor.setdefault(i['no'], {}).setdefault('not', []).append(m)

    def islem(s, i):
        s.k.bolge = zones.for_op(s.plan, i['no']); s.k.yarim = s.ara
        t = s.tk[i['takim']]; pay = i['kalan_pay']; tip = i['tip']; z = time.time()
        ozel = tip in ('kanat_ucu', 'dis_cap'); turlu = tip in ('paket', 'kenar_ac') or i.get('yontem') == 'sarmal'
        if tip == 'paket': L = s.paket(i, pay)
        elif tip == 'kenar_ac': L = s.kenar_ac(i, pay)
        elif tip.startswith('gobek') and turlu: L = s.gobek_tur(i, pay)
        elif tip.startswith('kanal_kaba'): L = s.kaba(i, pay, tip.endswith('ust'))
        elif tip in ('kanat_yari_finis', 'kanat_finis'): L = s.kanat(i, pay)
        elif tip.startswith('gobek'): L = s.gobek(i, pay)
        elif tip == 'kanat_ucu': L = s.uclar(i)
        elif tip == 'dis_cap': kn = np.radians(t.kn) if t.kure else 0.; L = [(c, yol.birim(np.c_[c[:, :2]/np.hypot(c[:, 0], c[:, 1])[:, None]*np.tan(kn), np.ones(len(c))]), np.ones(len(c), bool), np.zeros(len(c), bool)) for c, *_ in s.dis_cap(i)]
        elif tip.startswith('dolgu') or tip == 'kok_gobek_finis':
            b = [q for q in s.plan['islemler'] if q['tip'] == 'kanat_finis'][0]; L = []
            for q in range(i.get('paso', 1)-1, -1, -1): L += s.kanat(i, pay+q*i['ap'], True, s.yz(b['takim'], b['kalan_pay']))
        else: s.not_(i, 'kanat finişi sarmalı kenarı da işler; ayrı yol yok'); return None
        w = yol.Yazar(s.k, s.ek(i['takim'], .1 if tip in ('paket', 'kenar_ac') else pay), s.mer, s.Rk, s.ev, s.malz); vf = float(i['vf'])
        for C, D, iyi, kop in L:
            no = np.cumsum(kop | ~iyi)*2+iyi; u = np.flatnonzero(np.diff(np.r_[-1, no, -1]))                   # kesintisiz parçalar: iyi ve kopuksuz
            for a, b in zip(u[:-1], u[1:]):
                if not iyi[a]: a += 1
                if b-a < 5 or not iyi[a:b].all(): continue
                for c, d in ([(C[a:b], D[a:b])] if ozel else s.butun(i, C[a:b], D[a:b], t) if not tip.startswith('kanal_kaba') and (turlu or tip.startswith(('kanat', 'dolgu', 'kok'))) else s.parcala(i, C[a:b], D[a:b], t)):
                    q = yol.seyrelt(c-d*t.R, d, .0015 if i['sinif'] == 'finis' else .004); c, d = c[q], d[q]
                    U = c-d*t.R; w_ = s.kisa(w, U[0], d[0], t, pay)
                    if w_ is None: w.uzak(U[0], d[0], vf)
                    else: w.ekle(w_[0], w_[1], vf, 2)
                    dc, du = np.linalg.norm(np.diff(c, axis=0), axis=1), np.linalg.norm(np.diff(U, axis=0), axis=1); w.ekle(U[1:], d[1:], vf*np.clip(du/np.maximum(dc, 1e-6), .3, 3), 1)
        s.malz.islem_bitti()
        if w.d is None: return None
        U, A, F, T = w.bitir(vf); s.rapor[i['no']].update(kalan_mm3=round(s.malz.hacim()), sure_hesap=round(time.time()-z, 1), kesme_dk=round(s.sure(U, F, T), 2), satir=len(U)); s.log(i['no'], tip, i['takim'], json.dumps(s.rapor[i['no']], ensure_ascii=False)[:400]); return U, A, F, T

    def giris(s, C, D, e, L=1.2, h=.08):
        """finişte yüzeye teğet iner ve teğet ayrılır (iz bırakmasın)"""
        g = yay(C); C = C.copy()
        for x in (g, g[-1]-g):                                                       # iki uç ayrı; kaldırınca yan ağız karşıya yaklaşıyorsa o uç kaldırılmaz
            u = np.clip(1-x/L, 0, 1)**2; i = np.flatnonzero(u > 0); d, Q, _ = s.k.ag.yakin(C[i]); y = d < e.R0+.05; N = C[i]+birim(C[i]-Q)*(h*u[i]*y)[:, None]
            if len(i) and e.kes(N, D[i])[:, 0].min() >= 0 and (s.k.ag.yakin(N)[0]-d).min() >= -.0005: C[i] = N      # köşede bir duvardan kalkarken öbürüne girme
        return C

    def rampa(s, c, d, t):
        """malzemenin içinde başlamak zorundaysa: takım kendi ekseni boyunca yukarıdan, yol boyunca ilerleyerek eğik iner (en çok ~8°). Her konum geçerli bir konumun eksen boyunca çekilmişidir, bu yüzden parçaya çarpamaz"""
        U0 = c[0]-d[0]*t.R
        for h in np.arange(.5, 30., .5):
            if s.malz.dokunur((U0+d[0]*h)[None], d[:1], t, -.3)[0] == 0: break
        else: return None
        g = yay(c); L = min(7.*h, .8*g[-1])
        if L < 4*h: return None
        n = int(np.searchsorted(g, L)); r = h*(1-g[:n]/L); return np.vstack([c[:n]+d[:n]*r[:, None], c[n:], c[1:n+1]]) if np.linalg.norm(c[-1]-c[0]) < .5 else np.vstack([c[:n]+d[:n]*r[:, None], c[n:]]), np.vstack([d[:n], d[n:], d[1:n+1]]) if np.linalg.norm(c[-1]-c[0]) < .5 else d

    def butun(s, i, C, D, t):
        """yolu bölmeden: giriş malzemenin içindeyse rampa, finişte teğet giriş/çıkış; sapın malzemeye değdiği uzunluğu yaz"""
        r = s.rapor[i['no']]; g = yay(C); ad = max(1, int(.4/max(g[-1]/len(g), 1e-3))); j = np.unique(np.r_[np.arange(0, len(C), ad), len(C)-1]); v = s.malz.govde(C[j]-D[j]*t.R, D[j], t) > 0
        if v.any(): r['sap_degiyor_mm'] = round(r.get('sap_degiyor_mm', 0)+float(v.sum()*.4), 1)
        if s.malz.dokunur(C[:1]-D[:1]*t.R, D[:1], t)[0] > 2 and i['sinif'] != 'finis':
            y = s.rampa(C, D, t)
            if y is not None: C, D = y; r['rampa'] = r.get('rampa', 0)+1
        elif i['sinif'] == 'finis': C = s.giris(C, D, s.ek(i['takim'], i['kalan_pay']))
        r['kesilen_mm'] = round(r.get('kesilen_mm', 0)+float(yay(C)[-1]), 1); g = yay(C); ad = max(1, int(.2/max(g[-1]/len(g), 1e-3))); s.malz.kes((C-D*t.R)[::ad], D[::ad], t); return [(C, D)]

    def parcala(s, i, C, D, t, bos=3., pay=.8):
        """sırayla: (1) sapı malzemeye değen yeri at, (2) giriş malzemenin içindeyse boş bir noktadan iki yana kes, (3) boşta giden yeri at"""
        r = s.rapor[i['no']]; fin = i['sinif'] == 'finis'; g = yay(C); U = C-D*t.R; ad = max(1, int(.4/max(g[-1]/len(g), 1e-3))); j = np.unique(np.r_[np.arange(0, len(C), ad), len(C)-1]); v = s.malz.govde(U[j], D[j], t) > 0; say = lambda k, x: r.__setitem__(k, round(r.get(k, 0)+float(x), 1)); par = [(0, len(C))]
        if v.any():
            y = np.zeros(len(C), bool)
            for q in np.flatnonzero(v): y[max(0, j[max(q-1, 0)]):j[min(q+1, len(j)-1)]+1] = True
            say('sap_degiyor_mm', np.diff(g)[y[1:]].sum()); e = np.diff(np.r_[0, (~y).astype(int), 0]); par = [(a, b) for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)) if b-a >= 5]
        cik = []
        for a, b in par:
            c, d = C[a:b], D[a:b]; q = np.unique(np.r_[np.arange(0, len(c), ad), len(c)-1]); dol = s.malz.dokunur((c-d*t.R)[q], d[q], t) > 2; sira = [(c, d)]
            if dol[0] and not fin:
                bosta = np.flatnonzero(~dol)
                if len(bosta) == 0:
                    y = s.rampa(c, d, t)
                    if y is None: say('giris_yok_mm', yay(c)[-1]); continue
                    say('rampa', 1); sira = [y]; k = None
                else: k = q[bosta[0]]
                if k is not None: sira = [(c[k:], d[k:]), (c[:k+1][::-1], d[:k+1][::-1])]
            for c, d in sira:
                if len(c) < 5: continue
                g = yay(c); m = max(1, int(.25/max(g[-1]/len(g), 1e-3))); q = np.unique(np.r_[np.arange(0, len(c), m), len(c)-1]); v = s.malz.kes((c-d*t.R)[q], d[q], t)
                if fin: cik.append((s.giris(c, d, s.ek(i['takim'], i['kalan_pay'])), d)); continue
                k = q[v > 0]
                if len(k) == 0: say('bos_atilan_mm', g[-1]); continue
                x = np.flatnonzero(np.diff(g[k]) > bos+2*pay)
                for e0, e1 in zip(np.r_[0, x+1], np.r_[x, len(k)-1]):
                    p0, p1 = np.searchsorted(g, g[k[e0]]-pay), np.searchsorted(g, g[k[e1]]+pay)+1
                    if p1-p0 >= 5: cik.append((c[p0:p1], d[p0:p1])); say('kesilen_mm', g[min(p1, len(g))-1]-g[p0])
        return cik

    def boy_duzelt(s, P):
        """yol bittikten sonra: tutucu gerçek yolda ham parçaya 1,5 mm'den yakınsa takım uzatılır. Yol değişmez: uzayınca yalnız tutucu geri gider, yerine daha ince sap gelir"""
        B, r0, z0, q = s.malz.zarf.p; no = {i['no']: i['takim'] for i in s.plan['islemler']}
        def ara(T, L):
            g = T.gov[T.gov[:, 2] == 2]; en = 1e9
            for U, A in L:
                for h, r in zip(g[:, 0], g[:, 1]):
                    X = U+h*A; fr = np.clip((np.hypot(X[:, 0], X[:, 1])-r0)/q, 0, B.shape[0]-1.001).astype(int); fz = np.clip((X[:, 2]-z0)/q, 0, B.shape[1]-1.001).astype(int); en = min(en, float((B[fr, fz]-r).min()))
            return en
        for t in s.plan['takimlar']:
            L = [(p[0], p[1]) for p in P if no[int(p[4][0])] == t['id']]
            if not L or t['id'] not in s.cikma: continue
            d = s.cikma[t['id']]; c0 = c = d['kullanilan']
            while c < c0+80 and ara(takim.Takim(dict(t, cikma=c)), L) < 1.5: c += 1.
            if c == c0: continue
            if t.get('cikma'): s.log('Tool', t['id'], 'WARNING: with your stick-out of %.0f mm the holder reaches the uncut blank; %.0f mm is needed' % (c0, c)); d['gereken'] = c; continue
            T = takim.Takim(dict(t, cikma=c)); f = T.esneme(); s.tk[t['id']] = T; d.update(en_kisa=c, kullanilan=c, sehim_um_10N=round(f*1e4, 1)); s.log('Tool', t['id'], 'stick-out raised from %.0f to %.0f mm: the holder would reach the uncut blank. It now bends %.1f um at 10 N' % (c0, c, f*1e4))

    def sure(s, U, F, T): d = np.r_[0, np.linalg.norm(np.diff(U, axis=0), axis=1)]; return float((d[F > 0]/F[F > 0]).sum()+d[F == 0].sum()/15000)

    def kisa(s, w, p, a, t, pay, enuzun=9.):
        """yakın geçiş: doğrudan bağlantı; yol boyunca parça ve bağlama boşluğu kesin ölçülür"""
        if w.d is None or np.linalg.norm(p-w.d) > enuzun: return None
        c0, c1 = w.d+w.a*t.R, p+a*t.R; n = max(3, int(np.linalg.norm(c1-c0)/.15)+1, int(np.degrees(np.arccos(np.clip(w.a @ a, -1, 1)))/1.)+1); u = np.linspace(0, 1, n); A = yol.slerp(np.tile(w.a, (n, 1)), np.tile(a, (n, 1)), u); C = c0+(c1-c0)*u[:, None]; e = w.ek.kes(C, A)
        if min(e[:, 0].min(), e[:, 2].min()) < 0 or e[:, 1].min() < pay-.005 or s.malz.dokunur(C-A*t.R, A, t).any(): return None
        return (C-A*t.R)[1:], A[1:]


def calistir(ad, nolar=None, cik=None, plan=None):
    print('Preparing the part, the grid and the tools', flush=True)
    plan = plan or json.load(open(os.path.join(K, '..', 'ORTAK', 'plan', ad+'.plan.json'))); S = plan['olcu']['kanat_sayisi']; s = Is(ad, plan, S); P = []; isl = []
    yeni = [int(q) for q in os.environ.get('YOL_YENI', '').split(',') if q]; kod = '' if yeni else hashlib.sha256(b''.join(open(os.path.join(K, q+'.py'), 'rb').read() for q in ('alan', 'calis', 'eksen', 'kanal', 'stok', 'takim', 'tur', 'uzat', 'yol', 'zones'))).hexdigest()      # program değişince eski sonuç kullanılmaz (YOL_YENI yalnız geliştirme: sayılan işlemler yeniden)
    zincir = ozet(s.imza, kod) if kod else ozet(s.imza); ob = os.path.join(K, 'veri', 'islem'); os.makedirs(ob, exist_ok=True); kul = []
    for i in plan['islemler']:
        if nolar and i['no'] not in nolar: continue
        zincir = ozet(zincir, i, plan.get('gobek_yolu'), s.tk[i['takim']].json(), zones.for_op(plan, i['no'])); f = os.path.join(ob, zincir+'.npz'); kul.append(f)             # önceki işlemler de anahtarın içinde: stok onlara bağlı
        if os.path.exists(f) and i['no'] not in yeni:
            d = np.load(f, allow_pickle=False); s.malz.G = d['G']; s.rapor[i['no']] = json.loads(str(d['rapor'])); s.devir = {int(a): v for a, v in json.loads(str(d['devir'])).items()}; y = tuple(d[q] for q in 'UAFT') if 'U' in d else None; s.log(i['no'], i['tip'], 'önbellekten')
        else:
            s.log('Operation %d of %d (item %d, tool %s)' % (plan['islemler'].index(i)+1, len(plan['islemler']), i['no'], i['takim'])); y = s.islem(i); np.savez_compressed(f+'.tmp.npz', G=s.malz.G, rapor=json.dumps(s.rapor.get(i['no'], {}), ensure_ascii=False), devir=json.dumps(getattr(s, 'devir', {})), **(dict(zip('UAFT', y)) if y else {})); os.replace(f+'.tmp.npz', f)
        if y is None: continue
        P.append(y+(np.full(len(y[0]), i['no'], np.int32),)); isl.append(dict(no=i['no'], tip=i['tip'], takim=i['takim'], n=i['n'], vf=i['vf'], fz=i.get('fz'), z=s.tk[i['takim']].z, pay=round(min(i['kalan_pay'], i.get('kalan_pay_dip', .5), s.kesen_pay(y, s.tk[i['takim']])), 3) if i['tip'] in ('paket', 'kenar_ac') else i['kalan_pay'], pay_kanat=i['kalan_pay'], sinif=i['sinif'], yontem=i.get('yontem')))
    eski = sorted((q for q in (os.path.join(ob, x) for x in os.listdir(ob)) if q not in kul), key=os.path.getmtime)
    for q in eski[:-60]: os.remove(q)                                                   # yalnız kendi önbellek dosyaları; son 60 kalır
    atlanan = [i['no'] for i in plan['islemler'] if (not nolar or i['no'] in nolar) and i['no'] not in [q['no'] for q in isl] and i['tip'] != 'kenar_finis' and not (i['tip'] == 'dis_cap' and any('dış çap işlenmiyor' in q for q in s.rapor.get(i['no'], {}).get('not', [])))]
    if atlanan: s.log('UYARI: yolu ÇIKMAYAN işlemler', atlanan)
    s.boy_duzelt(P)
    cik = cik or os.path.join(K, 'cikti'); os.makedirs(cik, exist_ok=True); U, A, F, T, O = [np.concatenate([p[q] for p in P]) for q in range(5)]; np.savez_compressed(os.path.join(cik, ad+'.yol.npz'), uc=U, eks=A, vf=F, tur=T, op=O); R = max(q[0] for q in s.stok)
    json.dump(dict(surum=1, torna_payi=s.pay_t, parca=ad, ag=os.path.abspath(os.path.join(K, 'veri', ad+'.ag.npz')), simetri=S, emniyet=dict(r=float(R+5), z=float(max(s.ag.V[:, 2].max(), s.stok[-1][1])+6)), stok=s.stok, baglama=s.bagpoli, takimlar={q: t.json() for q, t in s.tk.items()}, islemler=isl, rapor=s.rapor, cikma=s.cikma, atlanan=atlanan), open(os.path.join(cik, ad+'.yol.json'), 'w'), ensure_ascii=False, indent=1); return s, P


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; calistir(a[0], [int(x) for x in a[1].split(',')] if len(a) > 1 else None)
