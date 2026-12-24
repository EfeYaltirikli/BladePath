"""Yollar: kanat sarmalı (kanat+kenar+kök dolgusu), göbek ve kaba katları (kanal boyunca, ortadan duvara), güvenli bağlantılar.
Küre merkezi hep parçaya R+pay uzaklıktaki yüzeydedir; son konum kesin uzaklıkla düzeltilir."""
import numpy as np
import zones
from contourpy import contour_generator
from scipy.ndimage import gaussian_filter1d
from numba import njit
from eksen import it, yonler, koni, _tara2, dp_yon, kanat_normali, yatma_maliyeti

birim = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def yay(P): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def ornek(P, u): g = yay(P); return np.stack([np.interp(u*g[-1], g, P[:, i]) for i in range(P.shape[1])], -1)


def slerp(a, b, t):
    w = np.arccos(np.clip((a*b).sum(-1, keepdims=True), -1, 1)); s = np.sin(w); t = np.asarray(t)[..., None]
    return birim(np.where(s < 1e-6, a*(1-t)+b*t, (np.sin((1-t)*w)*a+np.sin(t*w)*b)/np.maximum(s, 1e-9)))


# ------------------------------------------------------------------ kanat çevresi halkaları
def halka(k, R0, sfn, merkez, digerleri, m=(-.42, 1.42), n=(420, 260)):
    """bir katta parçaya R0 uzaklık eğrisi; 'merkez' (m,f) kanadını saran kapalı eğri. Döner (N,2) [m,f] ya da None"""
    M = np.linspace(*m, n[0]); f = merkez[1]+np.linspace(-.75, .75, n[1])*k.p; A, F = np.meshgrid(M, f, indexing='ij'); X = k.X(A, F, sfn(A)).reshape(-1, 3); d = k.al(X)                    # uzakta ızgara, eğri yakınında kesin uzaklık
    i = np.flatnonzero(abs(d-R0) < .35); g = k.ag.yakin(X[i], abs(d[i])+.1)[0]; d[i] = abs(k.agk.yakin(X[i], abs(d[i])+.6)[0])*np.sign(g); d = d.reshape(A.shape)-R0-.003
    from matplotlib.path import Path
    en = None
    for c in contour_generator(f, M, d).lines(0.):
        c = c[:, ::-1]
        if len(c) < 20 or np.linalg.norm(c[0]-c[-1]) > 1e-6: continue
        y = Path(c)
        if y.contains_points(np.c_[np.linspace(max(.02, merkez[0]-.6), .99, 40), np.full(40, merkez[1])]).any():
            if any(y.contains_point((q[0], q[1]+u*k.p)) for q in digerleri for u in (-1, 0, 1)): return None
            if en is None or len(c) > len(en): en = c
    return en


def hizala(k, c, fc, sfn, N):
    """halkayı firar tarafından başlat; giriş kenarı w=0,5 olsun. (N,2) döner, f artan yönde başlar"""
    c = c[:-1]; f = c[:, 1]-fc; ge = np.flatnonzero((f[:-1] < 0) & (f[1:] >= 0) | (f[:-1] >= 0) & (f[1:] < 0)); ge = np.r_[ge, [len(c)-1] if f[-1]*f[0] < 0 else []].astype(int)
    b = ge[np.argmax(c[ge, 0])]; g = ge[np.argmin(c[ge, 0])]; c = np.roll(c, -b-1, 0); g = (g-b-1) % len(c)
    if c[len(c)//8, 1] < fc: c = c[::-1]; g = len(c)-1-g
    c = np.vstack([c, c[:1]]); X = k.X(c[:, 0], c[:, 1], sfn(c[:, 0])); u = np.linspace(0, 1, N//2+1); par = lambda i, j: np.stack([np.interp(u, yay(X[i:j])/yay(X[i:j])[-1], c[i:j, e]) for e in (0, 1)], -1)
    return np.vstack([par(0, g+1)[:-1], par(g, len(c))[:-1]])


def kanat_yuzeyi(k, ek, merkez, digerleri, R0, N=720, nt=58, tas=.12):
    """B[j,i]: küre merkezleri; j kat (0 dip .. son uç), i kanat çevresi. En alt kat göbeği, en üst kat uç çizgisini izler, aradakiler kanat boyuna oranla yayılır.
    Kanat ucu yuvarlatılmaz (Efe, 24.12): sabit yükseklikteki katlar alçak yerde ucun üstünden dolanıyor ve komşu pasları kesiyordu. Kök dolgusu dipteki sık katlarla kapsanır."""
    ust = lambda m: 1-.02/k.boy(m)                                                   # küre merkezi uç çizgisinin hemen altında: temas hep yan yüzde
    m = np.linspace(0, 1, 60); a = ek.dip(m); X = k.X(m, 0*m+merkez[1], .5*(1+a)); ic = k.al(X) < 0; hm = ((1-a)*k.boy(m))[ic].max()+tas if ic.any() else 0; H = np.unique(np.r_[.012, .03, .06, .1, hm*np.linspace(.1, 1, nt-4)**1.7]); L, hh = [], []
    for h in H:
        fn = lambda m, h=h: ek.dip(m)+h/hm*(ust(m)-ek.dip(m)); c = halka(k, R0, fn, merkez, digerleri)
        if c is None: continue
        L.append(hizala(k, c, merkez[1], fn, N)); hh.append(h)
    if len(L) < 5: return None
    L, hh = np.array(L), np.array(hh); D = ek.dip(L[..., 0]); P = k.X(L[..., 0], L[..., 1], D+hh[:, None]/hm*(ust(L[..., 0])-D)); uc_yuzu(k.ag, k); alt = int((H < .8*hm).sum()-(hh < .8*hm).sum())
    return dict(mf=L, t=hh, P=yana_yasla(k.ag, P.reshape(-1, 3), R0).reshape(P.shape), eksik=alt)


def uc_yuzu(ag, k=None):
    """gerçek kanat ucu: normali dip -> uç yönüne bakan uç yüzleri (dış çapa oturan arka kenar da 'uç' etiketi alabilir, takım orada kanadın çevresinden dönmelidir)"""
    if not hasattr(ag, 'uc_ag'):
        q = np.flatnonzero(ag.etiket[ag.Y] == 'kanat_ucu'); m, f, t = k.ters(ag.T[q].mean(1)); m, t = np.clip(m, 0, 1), np.clip(t, .5, 1.1); q = q[(ag.yn[q]*birim(k.X(m, f, t)-k.X(m, f, t-.05))).sum(1) > .6]; ag.uc_ag = type(ag)(ag.V, ag.F[q], ag.Y[q], ag.etiket)
    return ag.uc_ag


def ucta(ag, C, pay=.03):
    """küre kanat ucuna ya da ucun kenarına mı değiyor"""
    return np.abs(uc_yuzu(ag).yakin(ag.yakin(C)[1])[0]) < pay


def yana_yasla(ag, C, R0):
    """küre merkezini yan yüze R0 uzaklığa getir; kanat ucu hizasında yalnız dışarı it (ucun üstüne çekme)"""
    C1, C2 = it(ag, C, R0), it(ag, C, R0, 12, True); w = np.clip(1-gaussian_filter1d((ucta(ag, C2) | ucta(ag, C1)).astype(float), 3)*2, 0, 1)[:, None]; return it(ag, C1+w*(C2-C1), R0)


def dik_aralik(P, Q):
    """komşu katlar arası DİK uzaklık (eğri boyunca kaymayı saymaz); merkezde ve temasta büyük olanı"""
    from scipy.spatial import cKDTree
    d = []
    for j in range(len(P)-1):
        e = []
        for X in (P, Q): y = np.vstack([X[j+1], X[j+1][:1]]); y = np.vstack([y[:-1]+(y[1:]-y[:-1])*u for u in (0, .25, .5, .75)]); e.append(cKDTree(y).query(X[j])[0])
        d.append(np.maximum(*e))
    return np.array(d)


def kanat_sarmali(k, ek, Y, R0, ae):
    """üstten dibe kesintisiz sarmal. ae: en büyük pas aralığı (temas yüzeyinde)"""
    P = Y['P']; J, N = P.shape[:2]; d, Q, I = k.ag.yakin(P.reshape(-1, 3)); Q = Q.reshape(P.shape); ad = dik_aralik(P, Q); govde = np.isin(k.ag.et(I), ['govde', 'kanat_ucu']).reshape(J, N); ad = np.where(govde[1:] | govde[:-1], 0, ad); g = np.r_[0, np.cumsum(np.maximum(np.percentile(ad, 98.5, axis=1), 1e-4))]   # her katta en geniş yere göre
    n = int(np.ceil(g[-1]/ae)); sig = np.r_[np.zeros(N), np.repeat(np.arange(n), N)*1.+np.tile(np.arange(N)/N, n), np.full(N+1, n)]/n; i = np.r_[np.tile(np.arange(N), n+2), 0]; jj = np.interp((1-sig)*g[-1], g, np.arange(J)); a = np.minimum(jj.astype(int), J-2); u = (jj-a)[:, None]
    C = P[a, i]*(1-u)+P[a+1, i]*u; return C, n


def kir(P, adim):
    """yayı en çok 'adim' aralıkla yeniden örnekle"""
    g = yay(P); n = max(2, int(np.ceil(g[-1]/adim))+1); return ornek(P, np.linspace(0, 1, n))


@njit(cache=True)
def _seyrelt(U, A, tol, lmax, wmax):
    """5 boyutlu seyreltme: uç ve eksenin 20 mm yukarısı kirişten tol'den fazla sapmaz"""
    n = len(U); tut = np.zeros(n, np.bool_); tut[0] = True; i = 0; V = U+20*A; cw = np.cos(wmax)
    while i < n-1:
        j = i+1; son = j
        while j < n:
            if np.sqrt(((U[j]-U[i])**2).sum()) > lmax or (A[j]*A[i]).sum() < cw: break
            iyi = True
            for W in (U, V):
                d = W[j]-W[i]; L = (d*d).sum()
                for k in range(i+1, j):
                    e = W[k]-W[i]; t = min(max((e*d).sum()/max(L, 1e-18), 0.), 1.); g = e-t*d
                    if (g*g).sum() > tol*tol: iyi = False; break
                if not iyi: break
            if not iyi: break
            son = j; j += 1
        tut[son] = True; i = son
    return tut


def seyrelt(U, A, tol=.0015, lmax=1.5, wmax=np.radians(2.5)): return _seyrelt(np.ascontiguousarray(U), np.ascontiguousarray(A), tol, lmax, wmax)


# ------------------------------------------------------------------ kanal boyunca kat
def sinirlar(k, ek, sfn, uygun, fa, fb, m, nf=150):
    """her m için [fa,fb] arasında kesicinin girebildiği en geniş aralık. uygun(P,m,f)->boşluk (>=0 iyi)"""
    f = np.linspace(fa, fb, nf); A, F = np.meshgrid(m, f, indexing='ij'); P = k.X(A, F, sfn(A)); c = uygun(P.reshape(-1, 3), A.ravel(), F.ravel()).reshape(A.shape); a, b = np.full(len(m), np.nan), np.full(len(m), np.nan); once = .5*(fa+fb)
    for i in range(len(m)):
        y = c[i] >= 0; d = np.diff(np.r_[0, y.astype(int), 0]); p, q = np.flatnonzero(d == 1), np.flatnonzero(d == -1)-1
        if len(p) == 0: continue
        e = np.argmax(q-p); p, q = p[e], q[e]; sf = f[1]-f[0]
        a[i] = f[p]-(sf*c[i, p]/(c[i, p]-c[i, p-1]) if p > 0 else 0); b[i] = f[q]+(sf*c[i, q]/(c[i, q]-c[i, q+1]) if q < nf-1 else 0)
    return a, b


def duz_paslar(k, sfn, m, a, b, orta, ae, yon, bol=.07):
    """Düzenli kaba (Efe, 22.12): kanat şeklini kopyalamaz, kanal boyunca BÜTÜN KATLARDA AYNI düzgün orta çizgiye paralel paslar. Duvara yaklaşan pas
    düzleştirilmiş sınırda kalır (rahat dönüş); tamamı sınıra yapışan pas atılır. Ortadan dışa, eş yönlü."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    w = max(5, int(bol/(m[1]-m[0]))); A = gaussian_filter1d(maximum_filter1d(a, 2*w+1, mode='nearest'), w/2, mode='nearest'); B = gaussian_filter1d(minimum_filter1d(b, 2*w+1, mode='nearest'), w/2, mode='nearest'); A, B = np.maximum(A, a), np.minimum(B, b); x = A > B; A[x] = B[x] = np.clip(orta, a, b)[x]
    c = np.clip(orta, A, B); X = lambda f: k.X(m, f, sfn(m)); T = birim(np.gradient(X(c), axis=0)); e = X(c+1e-3)-X(c); dik = np.linalg.norm(e-(e*T).sum(1)[:, None]*T, axis=1)/1e-3; adim = ae/np.maximum(gaussian_filter1d(dik, w, mode='nearest'), 1e-6); L = [np.c_[m, c][::yon]]; son = {1: c, -1: c}
    for q in range(1, 200):
        var = False
        for i, sg in ((1, 1), (-1, -1)):
            f = np.clip(c+sg*q*adim, A, B); f = np.clip(gaussian_filter1d(f, w/3, mode='nearest'), A, B)
            if np.abs((f-son[i])*dik).max() < .12*ae: continue
            var = True; son[i] = f; L.append(np.c_[m, f][::yon*sg])
        if not var: break
    return L, ae


def yaris(k, sfn, m, a, b, ae, yon):
    """ortadan duvarlara yarış pisti: her tur iki pas, ikisi de eş yönlü frezeleme. Kanal daralınca aradaki paslar biter (2'nin katlarına göre seyrelir),
    böylece pas aralığı her yerde ae'nin altında ama en çok yarısı kadar sık kalır. Döner: [(m,f) dizileri]"""
    X = lambda f: k.X(m, f, sfn(m)); orta = (a+b)/2; T = np.gradient(X(orta), axis=0); e = birim(X(orta+1e-3)-X(orta)); sn = np.sqrt(np.clip(1-((birim(T)*e).sum(1))**2, .05, 1)); w = np.linalg.norm(X(b)-X(a), axis=1)*sn/2; w = gaussian_filter1d(w, 2); n = max(1, int(np.ceil(w.max()/ae))); us = 0
    while n > 2 and us < 6 and np.percentile(w, 15) < ae*n/2**(us+1): us += 1
    n = int(np.ceil(n/2**us))*2**us; L = [np.c_[m, orta][::yon]]
    for q in range(1, n+1):
        v = us if q == n else min(us, (q & -q).bit_length()-1); et = np.ones(len(m), bool) if v >= us else w/n*2**(v+1) > ae; d = np.diff(np.r_[0, et.astype(int), 0])
        for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            if j-i < 6: continue
            c = slice(i, j); L.append(np.c_[m, orta+q/n*(b-orta)][c][::yon]); L.append(np.c_[m, orta+q/n*(a-orta)][c][::-yon])
    return L, w.max()/n


# ------------------------------------------------------------------ eksen + denetim
class Isleyici:
    """nokta dizisine eksen verir, yumuşatır, kesin denetler; geçmeyen yeri ayırır"""
    def __init__(s, k, al, tk, pay, ek): s.k, s.al, s.tk, s.pay, s.ek = k, al, tk, pay, ek; s.R0 = tk.R+pay; s.Yd = yonler(900, ek.bmax); s.kon = np.radians([2., 4., 7., 11., 16.]); s.alanli = False

    def pale_ekseni(s, C):
        """Kanat pasında istenen eksen (Efe, 22.12): takım ucu parçanın merkezine bakar (kanat boyunca durur), yüzeyden SABİT açıyla ayrılır.
        a = cos(b')·s + sin(b')·n;  s: kanat boyu yönü (dipten uca), n: yüzey normalinin s'ye dik kısmı, b' = b - asin(n·s). Böylece temas hep takımın aynı halkasında kalır, eksen yalnız b kadar bir koni çizer."""
        k = s.k; g = k.ag
        if not hasattr(k, 'pale'): e = g.etiket[g.Y]; q = np.isin(e, ['kanat', 'ara_kanat', 'kanat_kenari']); k.pale = type(g)(g.V, g.F[q], g.Y[q], g.etiket)
        d, Q, I = k.pale.yakin(C); n = birim(C-Q); m, f, h = k.ters(Q); p = k.p/2 if getattr(k, 'yarim', False) else k.p; f0 = np.round(f/p)*p; mm = np.clip(m, .02, .98)
        if getattr(k, 'aile', '') == 'eksenel': th = np.median(np.unwrap(k.tc(0*mm+.5, 0*mm+.5)+f0)); sp = np.tile([np.cos(th), np.sin(th), 0.], (len(C), 1))        # türbin: bütün kanat için tek yön (kanat merkezinden geçen yarıçap)
        else: sp = birim(k.X(mm, f0, 0*mm+.8)-k.X(mm, f0, 0*mm+.2))                                                                                              # çark: o istasyondaki göbek -> uç yönü
        lo, hi = zones.limits(getattr(k, 'bolge', None), k, Q, k.pale.et(I) == 'kanat_kenari', getattr(k, 'yarim', False), n); b = np.radians(lo+.4*(hi-lo)); sn = (n*sp).sum(1); y = birim(n-sn[:, None]*sp); b2 = b-np.arcsin(np.clip(sn, -.45, .45)); return birim(np.cos(b2)[:, None]*sp+np.sin(b2)[:, None]*y)

    def kanal_ekseni(s, C, m, f):
        """Kaba ve göbek pasında istenen eksen (aynı kural): takım ucu merkeze bakar. Türbinde noktanın kendi yarıçapı, çarkta aynı (m,f)'de göbek -> uç yönü.
        Küre uçta duvara 1,5 mm'den yakınken yüzeyden sabit açıyla ayrılır; parmak takım duvara paralel kalır."""
        k = s.k; mm = np.clip(m, .02, .98)
        if getattr(k, 'aile', '') == 'eksenel': sp = birim(C*[1., 1., 0.])
        else: sp = birim(k.X(mm, f, 0*mm+.8)-k.X(mm, f, 0*mm+.2))
        if not s.tk.kure: return sp
        d, Q, _ = k.agk.yakin(C); n = birim(C-Q); w = np.clip(1-(np.abs(d)-s.R0)/1.5, 0, 1); w = w*w*(3-2*w); sn = (n*sp).sum(1); y = n-sn[:, None]*sp; L = np.linalg.norm(y, axis=1); w = w*np.clip((L-.2)/.4, 0, 1); b = np.radians(10.)*w; return birim(np.cos(b)[:, None]*sp+np.sin(b)[:, None]*birim(y))

    def gobek_ekseni(s, C, m, f, t, D):
        """Göbek pasında merkeze bakan kural burulmuş kanatta komşu kanada çarpar; her pas kendi kaçış yönünü bulunca yol dolaşır (Efe, 24.12). Kural noktaların %4'ünden çoğunda sığmıyorsa
        bütün göbekte TEK yön alanı kullanılır: aranan çarpışmasız alan, yüzeyde komşu noktalarla (yan paslar dahil) ortalanır"""
        i = np.arange(0, len(C), max(1, len(C)//4000)); i = i[np.abs(s.k.agk.yakin(C[i])[0]) > s.R0+.3]
        if len(i) < 50 or (s.en_az(s.olc3(C[i], D[i])) < 0).mean() < .04: return D
        s.alanli = True; L = yay(C); return s.duzelt(C, s.ek(m, f, t, C), L)

    def duzelt(s, C, F, L, ad=.3, r=3., tur=60):
        from scipy.sparse import coo_matrix, diags
        from scipy.spatial import cKDTree
        j = np.unique(np.clip(np.searchsorted(L, np.arange(0, L[-1]+ad, ad)), 0, len(L)-1)); c = C[j]; x = F[j].copy(); n = birim(c-s.k.agk.yakin(c)[1]); d = cKDTree(c).sparse_distance_matrix(cKDTree(c), r, output_type='coo_matrix'); a, z = d.row, d.col; w = np.exp(-d.data**2/2/(r/2.)**2); W = coo_matrix((w, (a, z)), (len(j),)*2).tocsr()+diags(np.full(len(j), 1e-3)); W = diags(1/np.asarray(W.sum(1)).ravel()) @ W; b = s.en_az(s.olc3(c, x))
        for _ in range(tur):
            g = birim(W @ x); y = np.flatnonzero(((g-x)**2).sum(1) > 1e-8)
            if len(y) == 0: break
            e = s.en_az(s.olc3(c[y], g[y])); o = (e >= .05) | (e >= b[y]); k = y[o]; x[k] = g[k]; b[k] = e[o]
        return birim(np.stack([np.interp(L, L[j], x[:, z]) for z in range(3)], 1))

    def eksen(s, C, m=None, f=None, t=None, pen=1.2, pale=False, kanal=False, karma=False, kanalda=None):
        k, ek = s.k, s.ek
        if m is None: m, f, q = k.ters(C)
        else: q = None
        if t is None: q = k.ters(C)[2] if q is None else q; a = ek.dip(m); t = (q-a)/(1-a)
        if kanalda is not None: o = .5*(kanalda[0]+kanalda[1]); f = np.clip(o+(f-o+np.pi) % (2*np.pi)-np.pi, *kanalda)      # yön alanı hep bu kanaldan okunur, kanadın öbür yanına atlamaz
        duz = (pale and s.tk.kure) or kanal; D = s.pale_ekseni(C) if pale and s.tk.kure else s.gobek_ekseni(C, m, f, t, s.kanal_ekseni(C, m, f)) if kanal else ek(m, f, t, C); s.refg = 6. if duz else .3
        if karma: w = np.clip((np.abs(k.pale.yakin(C)[0])-s.R0-.2)/1.2, 0, 1); w = (w*w*(3-2*w))[:, None]; D = birim(D*(1-w)+s.gobek_ekseni(C, m, f, t, s.kanal_ekseni(C, m, f))*w)      # kanatta sabit açı, göbekte merkeze bakan eksen; arası yumuşak
        if karma and s.alanli:                                                        # kanadın dibinde sabit açı da sığmıyorsa orada da aynı alan
            i = np.arange(0, len(C), max(1, len(C)//4000)); i = i[w[i, 0] < .5]
            if len(i) > 50 and (s.en_az(s.olc3(C[i], D[i])) < 0).mean() > .04: D = s.duzelt(C, ek(m, f, t, C), yay(C))
        D0 = D.copy(); adim = max(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)), 1e-3); sg = pen/adim; D = birim(gaussian_filter1d(D, sg, axis=0, mode='nearest'))
        Dk = D.copy(); e = s.olc3(C, D); L = yay(C); pn = 2.5
        for tur in range(5):
            i = np.flatnonzero(s.en_az(e) < 0)
            if len(i) == 0: break
            g = np.split(i, np.flatnonzero(np.diff(L[i]) > pn)+1); deg = np.zeros(len(C), bool); son = -1
            for w in g:                                                                 # her kötü öbek: çevresindeki pencerede en az dönen geçerli eksen dizisi
                a, b = max(son+1, np.searchsorted(L, L[w[0]]-pn)), min(len(C)-1, np.searchsorted(L, L[w[-1]]+pn))
                if b-a < 3: continue
                D[a:b+1] = s.dp(C[a:b+1], np.vstack([D[a:a+1], D0[a+1:b], D[b:b+1]]) if s.refg > 1 else D[a:b+1], L[a:b+1]-L[a], a > 0, b < len(C)-1, .12+.06*tur); deg[max(0, a-1):b+2] = True; son = b
            if tur < 3: j = np.flatnonzero(deg); g = birim(gaussian_filter1d(D, max(1., .35/adim), axis=0, mode='nearest')); D[j] = g[j]
            i = np.flatnonzero(deg); e[i] = s.olc3(C[i], D[i]); pn *= 1.6
        e = ek.kes(C, D); D, e = s.onar(C, D, e, L); b = s.en_az(e); b, kop = s.ara(C, D, b)
        if s.tk.kure:                                                                 # komşu pasları uyumlu yap; güvenlik kötüleşiyorsa eskisi kalır
            y = s.uyumla(C, Dk, D, L)
            if y is not None:
                e2 = ek.kes(C, y); y, e2 = s.onar(C, y, e2, L); b2, kop2 = s.ara(C, y, s.en_az(e2)); don = lambda D: float((((D[1:]*D[:-1]).sum(1)-1)**2).sum())
                if ((b2 < 0) | kop2).sum() <= ((b < 0) | kop).sum() and don(y) < don(D): D, e, b, kop = y, e2, b2, kop2
        s.son = e; return D, b, kop

    def uyumla(s, C, Dk, D, L, ad=.3, r=2.5, tur=40):
        """Kuraldan sapılan yerde (kanat kökün üstüne sarkıyor gibi) her pas kendi çözümünü bulmuştu ve komşu paslar farklı yöne yatıyordu. Sapma, aynı yüzeydeki komşu noktalarla
        (yan paslar dahil) ortalanarak yayılır; ortalaması parçaya değen nokta eski değerinde kalır. Döner: yeni eksenler ya da None"""
        from scipy.sparse import coo_matrix, diags
        from scipy.spatial import cKDTree
        j = np.unique(np.clip(np.searchsorted(L, np.arange(0, L[-1]+ad, ad)), 0, len(L)-1)); v = (D-Dk)[j]; q = np.linalg.norm(v, axis=1) > .02
        if not q.any(): return None
        c = C[j]; uz = cKDTree(c[q]).query(c)[0]; i = np.flatnonzero(uz < 6+r); ic = uz[i] < 6; c = c[i]; n = birim(c-s.k.agk.yakin(c)[1]); d = cKDTree(c).sparse_distance_matrix(cKDTree(c), r, output_type='coo_matrix'); a, z = d.row, d.col; w = np.exp(-d.data**2/2/(r/2.5)**2)*((n[a]*n[z]).sum(1) > .3)
        W = coo_matrix((w, (a, z)), (len(i), len(i))).tocsr(); W = W+diags(np.full(len(i), 1e-3)); W = diags(1/np.asarray(W.sum(1)).ravel()) @ W; x = v[i]; K = Dk[j[i]]
        for _ in range(tur):
            g = .985*(W @ x); y = np.flatnonzero(ic & (np.linalg.norm(g-x, axis=1) > 1e-4))
            if len(y) == 0: break
            b = s.en_az(s.olc3(c[y], birim(K[y]+g[y]))); x = x.copy(); k = y[b >= .02]; x[k] = g[k]
        v[i] = x; return birim(Dk+np.stack([np.interp(L, L[j], v[:, z]) for z in range(3)], 1))

    def onar(s, C, D, e, L):
        """Izgaralı aramanın kaçırdığı yerler (takım boyu komşu kanadın ucuna değiyor gibi): kalan kötü öbeklerin çevresinde ızgarasız KESİN uzaklıkla en az dönen geçerli eksen dizisi aranır. Yalnız kötü nokta azalırsa kabul edilir"""
        if not s.tk.kure: return D, e
        ac = np.radians([1, 2, 3.5, 5.5, 8, 11, 15, 20, 26, 34]); al = np.concatenate([np.full(max(6, int(4+q*40)), q) for q in ac]); fi = np.concatenate([np.arange(n)*2*np.pi/n for n in (max(6, int(4+q*40)) for q in ac)]); D = D.copy()
        for pn in (2.5, 5., 10., 18.):
            i = np.flatnonzero(s.en_az(e) < 0)
            if len(i) == 0: break
            son = 0
            for w in np.split(i, np.flatnonzero(np.diff(L[i]) > pn)+1):
                a, b = max(son, np.searchsorted(L, L[w[0]]-pn)), min(len(C)-1, np.searchsorted(L, L[w[-1]]+pn))
                if b-a < 3: continue
                n = int(np.clip((L[b]-L[a])/.3, 6, 160))+1; u = np.linspace(L[a], L[b], n); j = np.clip(np.searchsorted(L, u), 1, len(L)-1); t = ((u-L[j-1])/np.maximum(L[j]-L[j-1], 1e-9)).clip(0, 1)[:, None]; c = C[j-1]*(1-t)+C[j]*t; r = birim(D[j-1]*(1-t)+D[j]*t)
                p = birim(np.cross(r, np.where(np.abs(r[:, 2:]) < .9, [[0., 0., 1.]], [[1., 0., 0.]]))); q = np.cross(r, p); Y = np.concatenate([r[:, None], r[:, None]*np.cos(al)[None, :, None]+(p[:, None]*np.cos(fi)[None, :, None]+q[:, None]*np.sin(fi)[None, :, None])*np.sin(al)[None, :, None]], 1); K = Y.shape[1]
                E = s.en_az(s.ek.kes(np.repeat(c, K, 0), Y.reshape(-1, 3))).reshape(n, K); E[Y[..., 2] < np.cos(np.radians(s.ek.bmax))] = -9.; mal = np.where(E < .03, 400.*(.03-np.maximum(E, -3.))+20.*(E < .003), 0.)+.02*np.degrees(np.r_[0., al])**2/100; bas = np.full(K, 1e9); bas[0] = 0.
                if b == len(C)-1: son_m = np.zeros(K)
                else: son_m = np.full(K, 1e9); son_m[0] = 0.
                if a == 0: bas[:] = 0.
                y = bas+mal[0]; g = np.zeros((n, K), int); ds = u[1]-u[0]
                for z in range(1, n): d = np.degrees(np.arccos(np.clip(Y[z-1]@Y[z].T, -1, 1))); T = y[:, None]+(d/6.)**2/ds*.3+np.where(d > 12, 50., 0.); g[z] = T.argmin(0); y = T.min(0)+mal[z]
                k = np.empty(n, int); k[-1] = (y+son_m).argmin()
                for z in range(n-1, 0, -1): k[z-1] = g[z, k[z]]
                yol_ = Y[np.arange(n), k]; o = np.arange(a, b+1); v = np.clip(np.searchsorted(u, L[o]), 1, n-1); t = ((L[o]-u[v-1])/ds).clip(0, 1)[:, None]; eski = int((s.en_az(e[a:b+1]) < 0).sum()); en = None
                for yum in (3, 1, 0):                                                       # en yumuşak geçerli olanı al
                    z = yol_.copy()
                    for _ in range(yum): z[1:-1] = birim(z[:-2]+2*z[1:-1]+z[2:])
                    y2 = birim(z[v-1]*(1-t)+z[v]*t); e2 = s.ek.kes(C[o], y2); kt = int((s.en_az(e2) < 0).sum())
                    if en is None or kt < en[0]: en = (kt, y2, e2)
                    if kt == 0: break
                if en[0] < eski: D[a:b+1] = en[1]; e[a:b+1] = en[2]; son = b
        return D, e

    def dp(s, C, D, L, uc0, uc1, hedef):
        n = max(3, min(90, int(L[-1]/.45)+1)); u = np.linspace(0, L[-1], n); i = np.clip(np.searchsorted(L, u), 1, len(L)-1); t = ((u-L[i-1])/np.maximum(L[i]-L[i-1], 1e-9))[:, None]; c = C[i-1]*(1-t)+C[i]*t; r = birim(D[i-1]*(1-t)+D[i]*t); Y = np.concatenate([koni(r, s.kon), np.broadcast_to(s.Yd, (n,)+s.Yd.shape)], 1)
        if s.tk.kure: nk, w, lo, hi = kanat_normali(s.k, c, s.R0); yat = yatma_maliyeti((Y*nk[:, None]).sum(-1), w[:, None], lo[:, None], hi[:, None], 1.5)
        else: yat = np.zeros(Y.shape[:2])
        E = _tara2(np.ascontiguousarray(c), np.ascontiguousarray(Y), s.tk.govk, s.tk.uc, s.tk.R, s.ek.pg, s.al.p, s.ek.bag.p, s.pay, -.05); E[Y[..., 2] < np.cos(np.radians(s.ek.bmax))] = -1.; ds = np.full(n, max(u[1], 1e-3)); k = dp_yon(E, np.ascontiguousarray(Y), ds, D[0], D[-1], np.ascontiguousarray(r), hedef, 20., yat, s.refg)
        q = Y[np.arange(n), k].copy()
        for _ in range(2): q[1:-1] = birim(q[:-2]+2*q[1:-1]+q[2:])
        if uc0: q[0] = D[0]
        if uc1: q[-1] = D[-1]
        j = np.clip(np.searchsorted(u, L, side='right')-1, 0, n-2); return slerp(q[j], q[j+1], (L-u[j])/u[1])

    def ara(s, C, D, b, donme=9.):
        """noktalar ARASINI da denetler: ara konumlar kesin ölçülür. kop[i]=True: i-1 -> i arası kesilerek gidilemez"""
        w = np.degrees(np.arccos(np.clip((D[1:]*D[:-1]).sum(1), -1, 1))); kop = np.r_[False, w > donme]; n = np.clip(np.ceil(w/1.5), 1, 8).astype(int); r = np.zeros(len(C), bool)
        i = np.repeat(np.arange(len(n)), n); u = np.concatenate([(np.arange(k)+.5)/k for k in n]) if len(n) else np.empty(0); A = slerp(D[i], D[i+1], u); P = C[i]+(C[i+1]-C[i])*u[:, None]
        q = s.en_az(s.olc3(P, A)); q = np.minimum(q, s.k.ag.yakin(P)[0]-s.R0) if s.tk.kure and len(P) else q; r = np.zeros(len(n), bool); np.logical_or.at(r, i, q < (-.003 if s.pay < .05 else -.006)); kop[1:] |= r
        return b, kop

    def en_az(s, e): return np.minimum(np.minimum(e[:, 0], e[:, 2]), 9. if s.tk.kure else e[:, 1]-s.pay+.012)

    def olc3(s, C, D):
        """önce ızgarayla ölç; 0,1 mm'den yakın görünenleri kesin ölç"""
        g = s.ek.olc(C, D); e = np.c_[g, np.minimum(g[:, 0], 9.)]; b = np.minimum(g[:, 0], 9. if s.tk.kure else g[:, 1]-s.pay); i = np.flatnonzero(b < .1)
        if len(i): e[i] = s.ek.kes(C[i], D[i], s.pay+.3)
        return e


# ------------------------------------------------------------------ bağlantı ve kayıt
class Yazar:
    """Bağlantı kuralı: takım kendi ekseni boyunca çekilir. Profil uçtan tutucuya hiç daralmadığı için çekilirken süpürdüğü hacim
    zaten bulunduğu hacmin içindedir (çarpma olamaz). Uzak geçiş, parçayı saran kürenin dışından yapılır."""
    def __init__(s, k, ek, merkez, Rk, ev, malz, hizli_mesafe=1.5): s.malz = malz; s.ham = getattr(malz, 'zarf', None); s.k, s.ek, s.mer, s.Rk, s.ev, s.hm = k, ek, np.asarray(merkez, float), Rk, ev, hizli_mesafe; s.uc, s.eks, s.vf, s.tur = [], [], [], []; s.d = s.a = None

    def ekle(s, p, a, vf, tur): s.uc.append(np.atleast_2d(p)); s.eks.append(np.atleast_2d(a)); n = len(s.uc[-1]); s.vf.append(np.broadcast_to(np.asarray(vf, float), n)); s.tur.append(np.full(n, tur, np.uint8)); s.d, s.a = s.uc[-1][-1], s.eks[-1][-1]

    def cikis(s, p, a):
        """eksen boyunca, saran küreye kadar"""
        v = p-s.mer; b = v @ a; return p+a*max(0., -b+np.sqrt(max(b*b-(v @ v-s.Rk**2), 0)) if v @ v < s.Rk**2 else 0)

    def ham_uzak(s, C, a):
        """bütün takımın ham parçanın DÖNEL zarfına uzaklığı: hızlı hareket yalnız zarfın dışında (ince artık parçaya bile değemez)"""
        g = s.ek.tk.gov; R = s.ek.tk.R; h = np.r_[g[:, 0]-R, 0.]; r = np.r_[g[:, 1], s.ek.tk.D/2]; X = C[:, None]+h[None, :, None]*a; B, r0, z0, q = s.ham.p; fr = np.clip((np.hypot(X[..., 0], X[..., 1])-r0)/q, 0, B.shape[0]-1.001); fz = np.clip((X[..., 2]-z0)/q, 0, B.shape[1]-1.001); i, j = fr.astype(int), fz.astype(int); u, v = fr-i, fz-j
        return ((B[i, j]*(1-v)+B[i, j+1]*v)*(1-u)+(B[i+1, j]*(1-v)+B[i+1, j+1]*v)*u-r).min(1)

    def kalkis(s, p, a, L):
        """eksen boyunca ne kadar ilerlemeyle çekilince bütün takım parçadan >= 0,35 mm uzak olur"""
        h = np.r_[np.arange(s.hm, min(L, 70.), .5), L]; h = h[h <= L] if L > s.hm else np.array([L]); C = p+a*(h+s.ek.tk.R)[:, None]; e = s.ek.olc(C, np.tile(a, (len(h), 1))); b = np.minimum(e[:, 0], e[:, 1] if len(s.ek.tk.uc) == 1 else e[:, 1]); b = np.minimum(b, s.ham_uzak(C, a)) if s.ham is not None else b
        iyi = (b > .35) & (s.malz.dokunur(p+a*h[:, None], np.tile(a, (len(h), 1)), s.ek.tk, -.6) == 0); iyi = iyi & np.r_[[iyi[q:].all() for q in range(len(iyi))]]; return float(min(h[np.argmax(iyi)]+1.5, L)) if iyi.any() else float(h[-1])

    def uzak(s, p, a, vfb):
        """şimdiki yerden p,a'ya: çekil, küre dışından dolaş, eksen boyunca in"""
        if s.d is None: s.ekle(s.ev, [0, 0, 1.], 0, 0)
        d, da = s.d, s.a; c0 = s.cikis(d, da); c1 = s.cikis(p, a)
        if np.linalg.norm(c0-d) > 1e-6: s.ekle(d+da*s.kalkis(d, da, np.linalg.norm(c0-d)), da, vfb*3, 2); s.ekle(c0, da, 0, 0)
        for P, A in s.kavis(c0, da, c1, a): s.ekle(P, A, 0, 0)
        h = np.linalg.norm(c1-p)
        q = s.kalkis(p, a, h)
        if h > q: s.ekle(p+a*q, a, 0, 0)
        if q > s.hm: s.ekle(p+a*s.hm, a, vfb*3, 2)
        if h > 1e-6: s.ekle(p, a, vfb, 2)

    def kavis(s, c0, a0, c1, a1):
        def yol(x0, b0, x1, b1):
            u0, u1 = birim(x0-s.mer), birim(x1-s.mer); w = max(np.degrees(np.arccos(np.clip(u0 @ u1, -1, 1))), np.degrees(np.arccos(np.clip(b0 @ b1, -1, 1)))); n = max(2, int(w/2)+1); t = np.linspace(0, 1, n)[1:]; r = np.linalg.norm(x0-s.mer)*(1-t)+np.linalg.norm(x1-s.mer)*t; U = slerp(u0, u1, t); A = slerp(b0, b1, t)
            return s.mer+U*np.maximum(r, s.Rk)[:, None], A
        P, A = yol(c0, a0, c1, a1); u = birim(P-s.mer); iyi = ((u*A).sum(1) > 0).all() and s.bagla_bos(np.vstack([c0, P]), np.vstack([a0, A]))
        if iyi: return [(P, A)]
        z = np.array([0, 0, 1.]); t = s.mer+z*s.Rk; return [yol(c0, a0, t, z), yol(t, z, c1, a1)]

    def bagla_bos(s, P, A):
        """uzak geçiş: 0,25°'lik ara konumlarla; tutucu flanşı uzakta büyük yay çizer"""
        n = 8; i = np.repeat(np.arange(len(P)-1), n); u = np.tile(np.arange(n)/n, len(P)-1); Q = np.vstack([P[i]+(P[i+1]-P[i])*u[:, None], P[-1:]]); B = np.vstack([slerp(A[i], A[i+1], u), A[-1:]]); return s.ek.olc(Q+B*s.ek.tk.R, B).min() > .4

    def bitir(s, vfb):
        if s.d is not None:
            c0 = s.cikis(s.d, s.a); s.ekle(s.d+s.a*s.kalkis(s.d, s.a, max(np.linalg.norm(c0-s.d), 1e-3)), s.a, vfb*3, 2); s.ekle(c0, s.a, 0, 0); z = np.array([0, 0, 1.])
            for P, A in s.kavis(c0, s.a, s.ev, z): s.ekle(P, A, 0, 0)
            s.ekle(s.ev, z, 0, 0)
        return np.vstack(s.uc), np.vstack(s.eks), np.concatenate(s.vf), np.concatenate(s.tur)
