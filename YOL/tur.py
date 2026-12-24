"""Kesintisiz turlar (Efe'nin süreci, 22.12.2026): takım kanadın çevresinde döner, hiç kalkmaz.
Bir katta kanadın kendi 'hücresi' vardır: u = 0 kanattan istenen uzaklık, u = 0,5 komşu kanatla orta çizgi (akış uçlarında stoğun dışı). u'nun eş eğrileri kapalı turlardır;
paket boşaltma 0,5 -> 0 (ortadan kanada), göbek finişi 0 -> 0,5 (kökten ortaya) sarmaldır."""
import numpy as np
from contourpy import contour_generator
from matplotlib.path import Path
from scipy.ndimage import gaussian_filter1d
from yol import birim, dik_aralik, hizala, kir, yay


KAPAN = 4.      # akış uçlarında turların kapanma sıkılığı: büyüdükçe tur kanal ortasını uca kadar izler, sonra kenarın çevresinden döner


class Hucre:
    def __init__(s, k, fc, ara):
        """fc: kanadın orta açısı (0 ya da ara kanat için p/2)"""
        s.k, s.fc = k, fc; g = k.agk; m, f, h = k.ters(g.T.mean(1)); f = (f-fc+np.pi) % (2*np.pi)-np.pi; p = k.p/2 if ara else k.p; et = np.isin(g.etiket[g.Y], ['kanat', 'ara_kanat', 'kanat_kenari', 'kanat_ucu', 'kok_dolgu']); f = s.butunle(g, et, m, f); own = np.abs(f) < .5*p; yak = (np.abs(f) < 2.6*k.p) & ~own
        s.own, s.oth = (type(g)(g.V, g.F[q & et], g.Y[q & et], g.etiket) for q in (own, yak)); q = own & et; s.m0, s.m1 = np.percentile(m[q], [.2, 99.8]); s.adim = p; s.kom = {}
        for z in (-1, 1): y = yak & et & (np.abs(f-z*p) < .35*p); a, b = np.percentile(m[y], [.2, 99.8]) if y.any() else (s.m0, s.m1); s.kom[z] = (a+.04, b-.04)      # komşu kanadın gerçekten bulunduğu aralık (ara kanat geride başlar)

    @staticmethod
    def butunle(g, et, m, f):
        """Her kanat bir BÜTÜNDÜR: üçgenin kendi açısı değil, bağlı olduğu yüzeyin ortanca açısı kullanılır (çok burulan kanadın bir parçası komşu sayılmasın)"""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        q = np.flatnonzero(et); _, v = np.unique(np.round(g.V, 5), axis=0, return_inverse=True); F = v.ravel()[g.F[q]]; n = v.max()+1
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]]); _, c = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False); c = c[F[:, 0]]; f = f.copy(); y = f[q].copy()
        for z in np.unique(c):
            i = np.flatnonzero(c == z); o = i[(m[q[i]] > .35) & (m[q[i]] < .95)]; o = o if len(o) > 5 else i; a = np.angle(np.exp(1j*f[q[o]]).mean()); y[i] = a
        f[q] = y; return f

    def kat(s, sfn, R0, uc, U, Rmin=0., N=480, n=(300, 520)):
        """önce dar pencere; tur eksikse geniş pencere (çok burulan kanatta akış ucundaki tur yana kayar, dar pencereden taşınca kanal ortası işlenmeden kalıyordu)"""
        L = s.kat_(sfn, R0, uc, U, Rmin, N, n); eksik = [q for q, c in zip(U, L) if c is None or q in s.kucuk]
        if not eksik: return L
        a = s.kucuk, s.dar; L2 = s.kat_(sfn, R0, uc, U, Rmin, N, (n[0], int(n[1]*2.4/1.3)), 2.4); e2 = [q for q, c in zip(U, L2) if c is None or q in s.kucuk]
        if len(e2) < len(eksik): return L2
        s.kucuk, s.dar = a; return L

    def kat_(s, sfn, R0, uc, U, Rmin, N, n, gen=1.3):
        """U değerleri için turlar: [(N,2) m,f ya da None]; uc = (m başı, m sonu): u = 0,5 turunun akış yönünde ulaşacağı yerler.
        Dar yerde istenen pay sığmazsa pay iki kanat arasında eşit inceltilir (yarıçap Rmin'in altına inmez); s.dar = bulunan en küçük yarıçap"""
        k = s.k; L = k.LH; e0 = min(uc[0], s.m0-(R0+.15)/L); a = e0-(s.m0-e0-R0/L)/KAPAN
        if uc[1] > s.m1-.5*R0/L: e1 = max(uc[1], s.m1+(R0+.15)/L); b = e1+(e1-s.m1-R0/L)/KAPAN
        else: b = uc[1]+2*R0/L
        M = np.linspace(max(a, -k.uzat+.01), min(b, 1+k.uzat-.01), n[0]); F = s.fc+np.linspace(-gen, gen, n[1])*k.p; A, B = np.meshgrid(M, F, indexing='ij'); P = k.X(A, B, sfn(A)).reshape(-1, 3)
        d1 = np.abs(s.own.yakin(P)[0])*np.sign(k.ag.yakin(P)[0]); d2 = np.abs(s.oth.yakin(P)[0]); x = np.minimum((A-M[0]), (M[-1]-A)).ravel()*L*KAPAN; R = np.clip(.5*(d1+d2)-.1, Rmin, R0); g1, g2 = d1-R, np.minimum(d2-R, x); s.dar = R.reshape(A.shape), (M, F)
        u = np.where(g1 <= 0, g1, g1/np.maximum(g1+np.maximum(g2, 0), 1e-9)); u = np.where((g1 > 0) & (g2 <= 0), 1., u).reshape(A.shape); c0 = np.c_[np.linspace(s.m0+.02, s.m1-.02, 60), np.full(60, s.fc)]; out = []; ko = np.vstack([np.c_[np.linspace(*s.kom[z], 60), np.full(60, s.fc+z*s.adim)] for z in (-1, 1)]); cg = contour_generator(F, M, u); s.kucuk = {}
        def bul(q):
            en = None
            for c in cg.lines(float(q) if q > 0 else 1e-6):
                c = c[:, ::-1]
                if len(c) < 20 or np.linalg.norm(c[0]-c[-1]) > 1e-6: continue
                y = Path(c)
                if y.contains_points(c0).any() and not y.contains_points(ko).any() and (en is None or np.ptp(c[:, 1]) < np.ptp(en[:, 1])): en = c      # komşu kanadı da saran tur alınmaz (bilye kanadın öbür yanına atlar)
            return en
        for q in U:
            en = bul(q); q2 = q
            while en is None and q2-.01 > max([z for z in U if z < q], default=q): q2 -= .01; en = bul(q2)       # o genişlikte tur yoksa kanalda kalan en geniş tur
            if q2 != q and en is not None: s.kucuk[q] = round(q2, 2)
            if en is None: out.append(None); continue
            try: out.append(hizala(k, en, s.fc, sfn, N))
            except (ValueError, IndexError): out.append(None)
        return out

    def sarmal(s, sfn, L, ae, disa=False):
        """kat içi sarmal: turlar arası dik uzaklık <= ae; ilk ve son tur tam kapanır"""
        L = [q for q in L if q is not None]
        if len(L) < 2: return None
        L = np.array(L); L = gaussian_filter1d(L, 2, axis=1, mode='wrap') if not disa else L; P = s.k.X(L[..., 0], L[..., 1], sfn(L[..., 0])); g = np.r_[0, np.cumsum(np.maximum(np.percentile(dik_aralik(P, P), 97, axis=1), 1e-4))]; n = max(1, int(np.ceil(g[-1]/ae))); N = P.shape[1]
        sg = np.r_[np.zeros(N), np.arange(n*N)/(n*N), np.ones(N+1)]; i = np.r_[np.tile(np.arange(N), n+2), 0]; sg = sg if disa else 1-sg; j = np.interp(sg*g[-1], g, np.arange(len(g))); a = np.minimum(j.astype(int), len(g)-2); w = (j-a)[:, None]; return P[a, i]*(1-w)+P[a+1, i]*w, n


def es_yonlu(C, D, duvar):
    """eş yönlü (climb) mü: ilerleme x eksen, kesilecek yana bakmalı. duvar: her noktada kesilecek yöne birim vektör"""
    t = birim(np.gradient(C, axis=0)); return (np.cross(t, D)*duvar).sum(1).mean() > 0


def katlari_bagla(K):
    """katlar arası geçiş: son tur kanadın yanında, firar tarafında biter; açılmış yerden orta çizgiye, oradan alt kata iner. Hepsi stoğun dışında ya da boşaltılmış yerde"""
    Y = [K[0]]
    for q in K[1:]:
        a, b = Y[-1][-1], q[0]; n = max(6, int(np.linalg.norm(b-a)/.25)); u = np.linspace(0, 1, n+1)[1:-1, None]; Y += [a+(b-a)*(3*u**2-2*u**3), q]
    return np.vstack(Y)
