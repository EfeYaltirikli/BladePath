"""Takım: dönel yarı profil (uçtan h, yarıçap r) + çarpışma için küre/halka örnekleri (hep dıştan, güvenli taraf)."""
import numpy as np

CIKMA = 40.0                                           # tutucudan dışarıda kalan boy (varsayım; plan.json takımında "cikma" ile değişir)
# HAIMER ısıl geçme tutucu, HSK-A63, 4,5° (shop.haimer.com, 22.12.2026). sap: (burun çapı, konik sonu çapı, en az/en çok sap girişi, okunan ürün)
# 3 ve 5'te konik sonu çapı sayfada yok -> 4,5° koni 50 mm sürdürülür. 4 ve 12 sayfadan okunmadı: komşu boyla aynı sayıldı.
HAIMER = {3: (10., None, 9, 9, 'A63.147.03.1'), 4: (10., None, 9, 15, None), 5: (10., None, 15, 15, 'A63.147.05.1'), 6: (21., 27., 26, 36, 'A63.140.06.26'), 8: (21., 27., 26, 36, 'A63.140.08'), 10: (24., 32., 32, 42, 'A63.140.10.26'), 12: (24., 32., 32, 42, None),
          16: (27., 34., 40, 50, 'A63.140.16')}      # 16: D3 34, L 50, en çok giriş 50 shop.haimer.com 23.12.2026; en az giriş 40 öteki boylardaki 10 mm farktan


def sap_sec(D, buyuk):
    """takım çapına göre sap = tutucu deliği. Ø6'ya kadar Ø6 sap (karbür kataloglarında alışılmış), üstünde bir büyük boy"""
    return next((q for q in HAIMER if q >= max(6., D, buyuk)-1e-9), max(HAIMER))


def tutucu_profili(sap, own=None):
    if own: return [(0., own['nose']/2), (own['cone'], own['end']/2), (own['cone']+.01, max(31.5, own['end']/2)), (own['cone']+25, max(31.5, own['end']/2))]      # kullanıcının tutucusu, sonra HSK flanşı
    b, k, *_ = HAIMER[sap]; L = (k-b)/2/np.tan(np.radians(4.5)) if k else 50.; r = b/2+L*np.tan(np.radians(4.5)); return [(0., b/2), (L, r), (L+.01, 31.5), (L+25, 31.5)]      # sonra Ø63 HSK flanşı


class Takim:
    def __init__(s, t):
        cikma = float(t.get('cikma') or CIKMA); s.own = t.get('holder'); sap = t.get('sap') or sap_sec(float(t['D']), float(t['D'])+2*float(t['L_serbest'])*np.tan(np.radians(float(t.get('koniklik') or 0)))); s.sap = sap; tutucu = tutucu_profili(int(sap), s.own); s.burun = tutucu[0][1]*2
        s.ad, s.tip, s.D, s.L = t['id'], t['tip'], float(t['D']), float(t['L_serbest']); s.kn = float(t.get('koniklik') or 0); s.R = s.D/2 if s.tip in ('kure', 'konik_kure') else float(t['R']); s.z = t.get('z')
        Rt, R, a = s.D/2, s.R, np.radians(s.kn); n = max(16, int(np.ceil((np.pi/2)/(2*np.arccos(1-.001/max(R, .002)))))); u = np.linspace(0, np.pi/2-a, n+1); R2 = R/np.cos((u[1]-u[0])/2)    # dıştan yaklaşan yay
        p = [(0., 0.)]+[(max(0., R-R2*np.cos(q)), Rt-R+R2*np.sin(q)) for q in u]; h0, r0 = p[-1]
        boy = s.L                                                             # kanat boyu: tutucu bundan yukarıda kalır
        if a > 0 and r0+(s.L-h0)*np.tan(a) > sap/2+1e-9 and r0 < sap/2: s.L = h0+(sap/2-r0)/np.tan(a)      # uzun kanat: koni sap çapına varınca biter, düz sapla sürer
        r1 = r0+(s.L-h0)*np.tan(a); p.append((s.L, r1)); rs = max(sap/2, r1); hs = max(boy, s.L+(rs-r1)/np.tan(np.radians(15)) if rs > r1+1e-9 else s.L)
        cikma = max(cikma, hs+3); s.cikma = cikma; p += [(hs, rs)] if rs > r1 else []; p += [(cikma, rs)]+[(cikma+h, r) for h, r in tutucu]
        s.prof = np.array(p); s.kure = s.tip != 'bull'
        h1 = R if s.tip != 'bull' else h0; s.gov, s.govk = s._gov(h1, .15), s._gov(h1, .22)      # küreli takımda gövde, küre merkezinden başlar
        # uç: küre -> tek küre; bull -> köşe halkası + taban halkaları
        if s.kure: s.uc = np.array([[R, 0., R]])
        else: s.uc = np.array([[R, Rt-R, R]]+[[R, g, R] for g in np.arange(0, Rt-R, max(.35, R))])
        if s.kure: s.govk = s.govk[s.govk[:, 0]-R > max(.3, .4*R)]                    # kürenin dibi ızgara gürültüsünde kalır; onu kesin ölçüm denetler

    def paylar(s, pay):
        """istenen boşluk (kesici ağız, boyun/sap, tutucu): ızgarayla arama / kesin ölçüm. Ağız da işlemin bıraktığı paya uyar."""
        return np.array([pay-.008, max(.17, pay+.05), 1.25]), np.array([pay-.004, max(.12, pay+.02), 1.15])

    def _gov(s, h0, d0):
        """gövdeyi saran küreler: [h, rho, bölge 0 kesici 1 boyun/sap 2 tutucu]. Koni ve silindir: teğet küre zarfı; basamaklar: saran küre"""
        H, Q, S = [], [], []; h = h0; ks = np.unique(s.prof[:, 0])
        while h < s.prof[-1, 0]-1e-9:
            r = np.interp(h+1e-9, *s.prof.T); d = d0 if h < s.L else max(.3, .2*r); h2 = h+d; n = ks[ks > h+1e-9]; h2 = min(h2, n[0]) if len(n) else h2; bol = 0 if h2 <= s.L+1e-6 else 1 if h2 <= s.cikma+1e-6 else 2
            r1, r2 = np.interp(h+1e-9, *s.prof.T), np.interp(h2-1e-9, *s.prof.T); o = (h+h2)/2; r = (r1+r2)/2
            Q.append(r*(h2-h)/np.hypot(h2-h, r2-r1)+(h2-h)**2/(8*r) if bol < 2 else np.hypot(max(r1, r2), (h2-h)/2)); H.append(o); S.append(bol); h = h2
        return np.c_[H, Q, S]

    def esneme(s, E=600e3, oz=.8):
        """uca 1 N yan kuvvette sehim, mm/N: değişken kesitli konsol kiriş (karbür). Ağızlı bölgede öz çapı 0,8 D varsayılır"""
        h = np.linspace(max(s.R*.5, 1e-3), s.cikma, 4000); r = np.interp(h, *s.prof.T)*np.where(h < s.L, oz, 1.); M = h**2/(E*np.pi*np.maximum(r, 1e-3)**4/4); return float(((M[1:]+M[:-1])/2*np.diff(h)).sum())

    def json(s): return dict(tip=s.tip, D=s.D, R=s.R, koniklik=s.kn, L_kesme=s.L, profil=[[round(float(a), 6), round(float(b), 6)] for a, b in s.prof], h_kesici=s.L, h_tutucu=float(s.cikma), sap=float(s.sap), tutucu='own holder' if s.own else 'HAIMER HSK-A63 %s' % (HAIMER[int(s.sap)][4] or 'boy okunmadi'), en_az_takim_boyu=float(s.cikma+(3*s.sap if s.own else HAIMER[int(s.sap)][2])))
