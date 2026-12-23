"""Bağımsız 5 eksen G-kod okuyucu ve denetleyici.
Kullanım: UYGULAMA/.venv/bin/python YOL/dogrula/gkod_oku.py <ad>.yol.json <tezgah> [--yeniden cikti.yol.json] [--kopya k] [--isaret +1,+1]
Okuduğu: <ad>_<tezgah>.gkod.json içindeki G-kod dosyaları (metin) ve kaynak yol. Yazdığı: <ad>_<tezgah>.gkod_oku.json. Çıkış: 0 geçti, 1 kaldı, 2 okunamadı.
Postprocessor'ün (gkod.py, kinematik.py) hiçbir kodunu kullanmaz.

KİNEMATİK VE İŞARET. Tezgâh tabla-tabla: parça noktası p, tezgâhta T(a)·Rz(c)·p olur; T = Rx (A tezgâhı) ya da Ry (B tezgâhı), sağ el kuralı,
a ve c TABLANIN (parçanın) fiziksel dönüşüdür. Mil ekseni hep +Z'dir. Uçtan tutucuya yön w parça üstünde T(a)·Rz(c)·w = ez denkleminden
w = (T(a)·Rz(c))ᵀ·ez, yani T(a)·Rz(c) çarpımının üçüncü satırıdır:  A: (sin a·sin c, sin a·cos c, cos a)   B: (−sin b·cos c, sin b·sin c, cos b).
Programdaki açı = işaret × fiziksel açı. Varsayılan işaret (+1,+1): programdaki A/B ve C, tablanın sağ el dönüşüdür.
DİKKAT: ISO 841'e uyan kumandada tablanın + yönü bunun TERSİDİR (takımın parçaya göre dönüşü +'dır). Bu dosya o seçimi doğrulayamaz; makinede ölçülür (kapı G2).

BLOK ARASI. TCP açıkken uç parça koordinatında doğrusal, A(B) ve C kendi içinde doğrusal gider (Heidenhain PATHCTRL AXIS, Siemens ORIAXES, Fanuc G43.4).
"""
import os, sys, re, json, math, time, hashlib
import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads

TEZGAH = {  # egen: eğen eksen harfi; sinir: derece; dev: (eğen, C) dev/dk. Kaynak: ARASTIRMA_4/04 bölüm 1.1
    'hermle_c22': dict(kumanda='heidenhain', egen='A', sinir=(-135., 135.), dev=(25., 40.)),
    'dmg_dmu50_3rd': dict(kumanda='siemens', egen='B', sinir=(-35., 110.), dev=(30., 30.)),
    'makino_d300': dict(kumanda='fanuc', egen='A', sinir=(-120., 120.), dev=(125., 150.)),
    'siemens_ac': dict(kumanda='siemens', egen='A', sinir=(-110., 110.), dev=(25., 40.)), 'siemens_bc': dict(kumanda='siemens', egen='B', sinir=(-110., 110.), dev=(25., 40.)),
    'fanuc_ac': dict(kumanda='fanuc', egen='A', sinir=(-110., 110.), dev=(25., 40.)), 'fanuc_bc': dict(kumanda='fanuc', egen='B', sinir=(-110., 110.), dev=(25., 40.))}
KONUM, YON, YUVAR = .002, .001, .0001              # mm, derece, açı yuvarlama payı (4 ondalık, iki eksen)
SAP_KES, SAP_DIG, DIG_H = .005, .06, 60.           # kesmede ağız boyunda; diğerlerinde 60 mm'de (mm)
PAY_LIM, C_SIC, C_KES, EGIM_MIN = 2., 180., 10., 4.5
ARA = 20                                           # blok başına en az ara nokta
SOZ, KIP, TAK, KIL, NUM, YIN = 'Sözdizimi (beyaz liste)', 'Kip ve sıra (TCP, birim, sıfır, mil)', 'Takım ve devir', 'Kilit satırı ve uyarı yazısı', 'Blok numarası', 'Boş ya da yinelenen blok'
SIRA, KON, YONK, TUR, BES = 'Sıra ve eksiksizlik', 'Konum – kaynak yol (mm)', 'Takım yönü – kaynak yol (°)', 'Hızlı/kesme türü', 'İlerleme (mm/dk farkı)'
SK, SD, LIM, CS, CK, GEC = 'Blok arası sapma, kesme, ağız boyunda (mm)', 'Blok arası sapma, diğer, 60 mm\'de (mm)', 'Eğen eksen sınırı (2° payla)', 'C sıçraması (°/blok)', 'İlerlemeli blokta C değişimi (°)', 'Kopya geçişi zarf dışında'
KUT, HIZ, SAR, KUM = 'Kutba yakın kesme (blok)', 'Döner eksen hızı (yavaşlayan blok %)', 'C sargısı (en büyük |C|, °)', 'Kumandaya özgü notlar'
SIRALI = [SOZ, NUM, KIP, TAK, KIL, YIN, SIRA, KON, YONK, TUR, BES, SK, SD, LIM, CS, CK, GEC, KUT, HIZ, SAR, KUM]


class Dur(Exception): pass


class Kayit:
    """Denetim sonuçları: ad -> hata/uyarı sayısı, ilk örnekler, en kötü değer."""
    def __init__(s): s.k = {}; s.dosya = ''; s.satirlar = []
    def _a(s, ad): return s.k.setdefault(ad, dict(hata=0, uyari=0, ornek=[], deger=None, sinir=None))
    def yer(s, no): return dict(dosya=s.dosya, satir=int(no), metin=s.satirlar[no-1].strip()[:110] if 0 < no <= len(s.satirlar) else '')
    def hata(s, ad, no, ileti, adet=1):
        a = s._a(ad); a['hata'] += int(adet)
        if len(a['ornek']) < 12: a['ornek'].append(dict(durum='KALDI', ileti=ileti, **s.yer(no)))
    def uyari(s, ad, no, ileti, adet=1):
        a = s._a(ad); a['uyari'] += int(adet)
        if len(a['ornek']) < 12: a['ornek'].append(dict(durum='UYARI', ileti=ileti, **s.yer(no)))
    def deger(s, ad, v, sinir=None):
        a = s._a(ad); a['sinir'] = sinir if sinir is not None else a['sinir']
        if v is not None and np.isfinite(v) and (a['deger'] is None or v > a['deger']): a['deger'] = float(v)


# ================================================================ 1. metin -> bloklar
N4, NG = r'[+-]?\d+\.\d{4,}', r'[+-]?\d*\.?\d*'                 # sıkı: nokta ve en az 4 ondalık; gevşek: yalnız hata iletisi için


def _kalip(kum, e, n):
    es = '' if kum != 'siemens' else '='; b = ' L()' if kum == 'heidenhain' else r'(?: G([01]))?'; f = r'MAX|\d+(?:\.\d+)?' if kum == 'heidenhain' else r'\d+(?:\.\d+)?'
    r0 = '(?: R0)?' if kum == 'heidenhain' else ''
    return re.compile(b+''.join(f'(?: {h}{es if h in (e, "C") else ""}({n}))?' for h in ('X', 'Y', 'Z', e, 'C'))+r0+f'(?: F({f}))?').fullmatch


class Okuyucu:
    """Tek dosyayı durum makinesiyle okur. Tanımadığı her satır hatadır. Hareketler s.B: (satır, X, Y, Z, eğen, C, F, F payı, hızlı, C yazıldı)."""
    def __init__(s, metin, kum, e, T, n, k):
        s.kum, s.e, s.T, s.n, s.k = kum, e, T, n, k; s.v = [math.nan]*5; s.F = math.nan; s.ftol = .5; s.hz = None; s.B = []
        s.birim = kum == 'x'; s.mutlak = s.g94 = s.g17 = s.g40 = s.ofs = kum == 'heidenhain'; s.r0 = kum != 'heidenhain'; s.oriw = s.oria = kum != 'siemens'
        s.tcp = '?'; s.takim = None; s.D = None; s.mil = s.m0 = s.yazi = s.bitti = s.evde = s.on = s.son = s.sogut = False; s.ncagri = s.ntcp = 0; s.ad = None; s.hazir = False; s.ilk = True
        s.siki, s.gevsek = _kalip(kum, e, N4), _kalip(kum, e, NG); es = '=' if kum == 'siemens' else ''
        s.on_kalip = re.compile((r'L' if kum == 'heidenhain' else 'G0')+f' {e}{es}({N4}) C{es}({N4})'+(' R0 FMAX' if kum == 'heidenhain' else '')).fullmatch
        s.oku(metin)

    def oku(s, metin):
        L = metin.split('\n')
        if L and L[-1] == '': L.pop()
        else: s.k.hata(SOZ, len(L), 'dosya satır sonuyla bitmiyor (yarım kalmış olabilir)')
        L = s.k.satirlar = [x[:-1] if x.endswith('\r') else x for x in L]; h = s.kum == 'heidenhain'; siki, isle, yavas = s.siki, s.hareket, {'heidenhain': s.heidenhain, 'siemens': s.siemens, 'fanuc': s.fanuc}[s.kum]
        for no, x in enumerate(L, 1):
            if h:
                q, _, x = x.partition(' ')
                if q != str(no-1): s.k.hata(NUM, no, f'blok numarası {q[:12]!r}, beklenen {no-1}')
            if s.hazir:
                m = siki(' '+x)
                if m: isle(no, m.groups()); continue
            yavas(no, x)
        s.kapanis(len(L))

    def hareket(s, no, g):
        w, x, y, z, a, c, f = g; v = s.v
        if x: v[0] = float(x)
        if y: v[1] = float(y)
        if z: v[2] = float(z)
        if a: v[3] = float(a)
        if c: v[4] = float(c)
        if s.kum == 'heidenhain': s.hz = f == 'MAX'
        elif w: s.hz = w == '0'
        if f and f != 'MAX': s.F = float(f); s.ftol = .5*10.**-(len(f)-f.index('.')-1) if '.' in f else .5
        if not (x or y or z or a or c): s.k.hata(YIN, no, 'eksen sözcüğü olmayan hareket bloğu')
        if s.hz is None: s.k.hata(KIP, no, 'G0/G1 verilmeden hareket'); s.hz = True
        if not s.hz and not s.F > 0: s.k.hata(BES, no, 'kesme hareketinde ilerleme (F) hiç verilmemiş ya da sıfır')
        if s.ilk:
            s.ilk = False
            if not (x and y and z and a and c): s.k.hata(KIP, no, 'TCP açıldıktan sonraki ilk blokta beş eksenin hepsi yazılı değil')
            if not s.hz: s.k.hata(KIP, no, 'TCP açıldıktan sonraki ilk hareket hızlı değil')
        s.B.append((no, v[0], v[1], v[2], v[3], v[4], s.F, s.ftol, s.hz, c is not None)); s.evde = False

    def yavas_hareket(s, no, x):
        """Sıkı kalıba uymayan ya da kip hazır değilken gelen hareket. Hareket değilse False."""
        m = s.gevsek(' '+x)
        if not m or not (any(m.groups()) or x == 'L'): return False
        g = list(m.groups())
        for i in range(1, 6):
            if g[i] is None: continue
            if not re.fullmatch(N4, g[i]): s.k.hata(SOZ, no, f'sayı biçimi {g[i]!r}: ondalık nokta ve en az 4 basamak gerekir')
            try: float(g[i])
            except ValueError: g[i] = None
        if s.tcp != 'acik': s.k.hata(KIP, no, 'TCP kapalıyken parça koordinatında hareket')
        elif s.eksik: s.k.hata(KIP, no, 'eksik kip: '+', '.join(s.eksik))
        s.hareket(no, g); return True

    # ---- ortak durum geçişleri
    def tazele(s):
        s.eksik = [a for a, o in (('birim (mm)', s.birim), ('mutlak ölçü', s.mutlak), ('mm/dk ilerleme kipi', s.g94), ('G17 düzlemi', s.g17), ('yarıçap telafisi kapalı', s.g40 and s.r0), ('iş sıfırı G54', s.ofs), ('ORIWKS', s.oriw), ('ORIAXES', s.oria),
                                  ('takım', s.takim is not None), ('takım boyu', s.D not in (None, 0) or s.kum == 'heidenhain'), ('mil dönüyor', s.mil), ('M0 kilidi', s.m0), ('döner ön konum', s.on)) if not o]
        s.hazir = s.tcp == 'acik' and not s.eksik and not s.son

    def cagir(s, no, T):
        s.ncagri += 1; s.takim = T
        if s.ncagri > 1: s.k.hata(KIP, no, 'bir dosyada birden çok takım çağrısı')
        if s.tcp == 'acik': s.k.hata(KIP, no, 'takım değişimi TCP açıkken')
        elif s.tcp == '?':
            if s.kum == 'heidenhain': s.k.uyari(KUM, no, 'TOOL CALL, M129/RESET TCPM satırından önce: yarıda kesilip yeniden başlatılan programda TCPM açık kalmış olabilir; M129 TOOL CALL üstüne alınmalı')
            else: s.k.hata(KIP, no, 'takım değişiminden önce TCP kapatma satırı yok')
        if not s.evde and s.kum != 'heidenhain': s.k.hata(KIP, no, 'takım değişiminden önce Z emniyet konumuna çekilmemiş')
        if not s.m0: s.k.hata(KIL, no, 'takım çağrısından önce M0 kilit satırı yok')
        if T != s.T: s.k.hata(TAK, no, f'takım T{T}, işlemin takımı T{s.T}')

    def devir(s, no, n):
        if abs(n-s.n) > .5: s.k.hata(TAK, no, f'devir S{n}, işlemin devri {s.n}')
        s.devirli = True

    def eve(s, no):
        if s.tcp != 'kapali': s.k.hata(KIP, no, 'makine koordinatında çekilme TCP '+('açıkken' if s.tcp == 'acik' else 'durumu belirsizken'))
        s.evde = True

    def tcp_ac(s, no):
        s.ntcp += 1
        if s.ntcp > 1: s.k.hata(KIP, no, 'TCP bir dosyada ikinci kez açılıyor')
        if s.tcp != 'kapali': s.k.hata(KIP, no, 'TCP, kapatma satırı görülmeden açılıyor')
        if s.takim is None: s.k.hata(KIP, no, 'TCP takım çağrılmadan açılıyor')
        if not s.evde: s.k.hata(KIP, no, 'TCP, Z emniyet konumunda değilken açılıyor')
        s.tcp = 'acik'; s.ilk = True

    def on_konum(s, no, m):
        if s.tcp != 'kapali' or not s.evde: s.k.hata(KIP, no, 'döner eksen ön konumu: TCP kapalı ve Z emniyette olmalı')
        s.v[3], s.v[4] = float(m[1]), float(m[2]); s.on = True; s.hz = True; s.onC = (no, s.v[3], s.v[4])

    def yorum(s, y):
        if 'DENENMEMIS PROGRAM' in y.upper() and s.ncagri == 0 and not s.B: s.yazi = True

    def kilit(s, no, y):
        if y and 'KILIT' in y.upper(): s.m0 = True
        else: s.k.hata(KIL, no, 'M0 satırında KILIT açıklaması yok')

    def m_kod(s, no, x):
        """Ortak M kodları."""
        if x == 'M3': s.mil = getattr(s, 'devirli', False); s.mil or s.k.hata(TAK, no, 'M3 devir verilmeden')
        elif x == 'M5':
            s.mil = False
            if s.tcp == 'acik': s.k.hata(KIP, no, 'mil, TCP açıkken (parça üstünde) durduruluyor')
        elif x in ('M8', 'M9'): s.sogut = s.sogut or x == 'M8'
        elif x == 'M30':
            if s.tcp != 'kapali': s.k.hata(KIP, no, 'program sonunda TCP kapalı değil')
            if not s.evde: s.k.hata(KIP, no, 'program sonunda Z emniyet konumunda değil')
            if s.mil: s.k.hata(KIP, no, 'program sonunda mil durdurulmamış')
            s.son = True
        else: return False
        return True

    def kapanis(s, n):
        if not s.son: s.k.hata(KIP, n, 'M30 program sonu yok')
        if not s.bitti: s.k.hata(SOZ, n, 'dosyanın bitiş satırı yok (END PGM / %)') if s.kum != 'siemens' else None
        if s.tcp == 'acik': s.k.hata(KIP, n, 'dosya TCP açıkken bitiyor')
        if not s.m0: s.k.hata(KIL, 1, 'M0 KILIT satırı yok')
        if not s.yazi: s.k.hata(KIL, 1, 'DENENMEMIS PROGRAM uyarı yazısı başta yok')
        if not s.birim: s.k.hata(KIP, 1, 'birim (mm) satırı yok')
        if s.ncagri != 1: s.k.hata(TAK, 1, f'{s.ncagri} takım çağrısı (1 olmalı)')
        if not getattr(s, 'devirli', False): s.k.hata(TAK, 1, 'devir (S) yok')
        if not s.sogut: s.k.uyari(KUM, 1, 'soğutma (M8) hiç açılmıyor')

    # ---- kumandalar
    def heidenhain(s, no, x):
        k = s.k; m = None
        if s.bitti: k.hata(SOZ, no, 'END PGM sonrasında satır')
        elif x.startswith(';'): s.yorum(x)
        elif (m := re.fullmatch(r'BEGIN PGM (\S+) (MM|INCH)', x)):
            if no != 1: k.hata(SOZ, no, 'BEGIN PGM ilk satır değil')
            s.ad = m[1]; s.birim = m[2] == 'MM'
        elif (m := re.fullmatch(r'END PGM (\S+) (MM|INCH)', x)):
            if m[1] != s.ad or m[2] != 'MM': k.hata(SOZ, no, 'END PGM, BEGIN PGM ile uyuşmuyor')
            if not s.son: k.hata(KIP, no, 'END PGM öncesinde M30 yok')
            s.bitti = True
        elif s.son: k.hata(SOZ, no, 'M30 sonrasında satır')
        elif (m := re.fullmatch(r'M0(?: ;(.*))?', x)): s.kilit(no, m[1])
        elif (m := re.fullmatch(r'TOOL CALL (\d+) Z S(\d+)', x)): s.cagir(no, int(m[1])); s.devir(no, int(m[2])); s.evde = False
        elif x == 'M129':
            if s.tcp == 'acik': k.hata(KIP, no, 'FUNCTION TCPM, M129 ile kapatılıyor (FUNCTION RESET TCPM bekleniyor)')
            s.tcp = 'kapali'
        elif x == 'FUNCTION RESET TCPM': s.tcp = 'kapali'; s.evde = False
        elif x == 'FUNCTION TCPM F TCP AXIS POS PATHCTRL AXIS REFPNT TIP-TIP': s.tcp_ac(no)
        elif x == 'L Z+0 R0 FMAX M91': s.eve(no); s.r0 = True
        elif s.tcp != 'acik' and (m := s.on_kalip(x)): s.on_konum(no, m)
        elif s.m_kod(no, x) or s.yavas_hareket(no, x) or x in ('M126',): s.m126 = getattr(s, 'm126', False) or x == 'M126'
        else: k.hata(SOZ, no, f'tanınmayan satır: {x[:60]!r}')
        s.tazele()

    def siemens(s, no, x):
        k = s.k; m = None
        if x.startswith(';'): s.yorum(x)
        elif s.son: k.hata(SOZ, no, 'M30 sonrasında satır')
        elif (m := re.fullmatch(r'M0(?: ;(.*))?', x)): s.kilit(no, m[1])
        elif x and all(w in ('G17', 'G71', 'G710', 'G90', 'G94', 'G40', 'G54', 'ORIWKS', 'ORIAXES') for w in x.split(' ')):
            for w in x.split(' '):
                if w == 'G17': s.g17 = True
                elif w in ('G71', 'G710'): s.birim = True
                elif w == 'G90': s.mutlak = True
                elif w == 'G94': s.g94 = True
                elif w == 'G40': s.g40 = True
                elif w == 'G54': s.ofs = True
                elif w == 'ORIWKS': s.oriw = True
                else: s.oria = True
        elif x == 'TRAFOOF': s.tcp = 'kapali'; s.evde = False
        elif x == 'TRAORI':
            s.tcp_ac(no); s.ofs = False                          # TRAORI iş sıfırını düşürebilir, G54 yeniden yazılmalı
            if s.D in (None, 0): k.hata(KIP, no, 'TRAORI, takım boyu (D) seçilmeden')
        elif x == 'SUPA G0 Z0 D0': s.eve(no); s.D = 0; s.hz = True
        elif (m := re.fullmatch(r'T(\d+)(?: D(\d+))?', x)): s.cagir(no, int(m[1])); s.D = int(m[2]) if m[2] else s.D; s.dm6 = no if m[2] else None
        elif (m := re.fullmatch(r'D(\d+)', x)): s.D = int(m[1]); s.dm6 = None
        elif x == 'M6':
            s.m6 = True
            if s.takim is None: k.hata(KIP, no, 'M6, T olmadan')
            if s.tcp != 'kapali': k.hata(KIP, no, 'takım değişimi TCP kapalı değilken')
        elif (m := re.fullmatch(r'S(\d+) M3', x)):
            s.devir(no, int(m[1])); s.m_kod(no, 'M3')
            if not getattr(s, 'm6', False): k.hata(KIP, no, 'mil, M6 takım değişiminden önce açılıyor')
        elif s.tcp != 'acik' and (m := s.on_kalip(x)): s.on_konum(no, m)
        elif s.m_kod(no, x) or s.yavas_hareket(no, x): pass
        else: k.hata(SOZ, no, f'tanınmayan satır: {x[:60]!r}')
        if x == 'M30' and getattr(s, 'dm6', None): k.uyari(KUM, s.dm6, 'D1, M6\'dan önce yazılmış; bazı ayarlarda (MD20270/MD22550) M6 sonrası düşer. M6\'dan sonra D1 yeniden yazılmalı')
        s.tazele()

    def fanuc(s, no, x):
        k = s.k; m = None
        if s.bitti: k.hata(SOZ, no, 'bitiş % sonrasında satır')
        elif x == '%':
            if no > 1:
                s.bitti = True
                if not s.son: k.hata(KIP, no, '% öncesinde M30 yok')
        elif no == 1: k.hata(SOZ, no, 'ilk satır % değil')
        elif s.son: k.hata(SOZ, no, 'M30 sonrasında satır')
        elif (m := re.fullmatch(r'O(\d{4})(?: \([^()]*\))?', x)): s.ad = m[1]; k.hata(SOZ, no, 'O numarası ikinci satır değil') if no != 2 else None
        elif (m := re.fullmatch(r'\(([^()]*)\)', x)):
            s.yorum(m[1])
            if re.search('[a-z]', x): k.uyari(KUM, no, 'açıklamada küçük harf: bazı Fanuc ayarlarında alarm verir')
        elif (m := re.fullmatch(r'M0(?: \(([^()]*)\))?', x)): s.kilit(no, m[1])
        elif x and all(w in ('G17', 'G21', 'G90', 'G94', 'G40', 'G49', 'G80', 'G54') for w in x.split(' ')):
            for w in x.split(' '):
                if w == 'G17': s.g17 = True
                elif w == 'G21': s.birim = True
                elif w == 'G90': s.mutlak = True
                elif w == 'G94': s.g94 = True
                elif w == 'G40': s.g40 = True
                elif w == 'G54': s.ofs = True
                elif w == 'G49': s.tcp = 'kapali'; s.D = 0; s.evde = False
        elif x == 'G91 G28 Z0': s.eve(no); s.mutlak = False
        elif (m := re.fullmatch(r'T(\d+) M6', x)): s.cagir(no, int(m[1]))
        elif (m := re.fullmatch(r'S(\d+) M3', x)): s.devir(no, int(m[1])); s.m_kod(no, 'M3')
        elif (m := re.fullmatch(r'G43\.4 H(\d+)', x)):
            s.tcp_ac(no); s.D = int(m[1])
            if s.D != s.takim: k.hata(TAK, no, f'takım boyu H{s.D}, takım T{s.takim}')
            if not s.mutlak: k.hata(KIP, no, 'G43.4 artımlı kipte (G91)')
        elif s.tcp != 'acik' and (m := s.on_kalip(x)):
            s.on_konum(no, m)
            if not s.mutlak: k.hata(KIP, no, 'döner ön konum artımlı kipte (G91)')
        elif s.m_kod(no, x) or s.yavas_hareket(no, x): pass
        else: k.hata(SOZ, no, f'tanınmayan satır: {x[:60]!r}')
        s.tazele()


# ================================================================ 2. geometri çekirdeği
@njit(cache=True)
def yon(eg, a, c):
    """T(a)·Rz(c) çarpımının üçüncü satırı = parça üstünde takım yönü. a, c radyan, tablanın sağ el dönüşü."""
    sa, ca, sc, cc = math.sin(a), math.cos(a), math.sin(c), math.cos(c)
    if eg == 0: r0, r1, r2 = 0., sa, ca                          # Rx(a) üçüncü satırı
    else: r0, r1, r2 = -sa, 0., ca                               # Ry(b) üçüncü satırı
    return r0*cc+r1*sc, -r0*sc+r1*cc, r2                         # · Rz(c)


@njit(cache=True, parallel=True)
def yonler(eg, a, c):
    W = np.empty((len(a), 3))
    for i in prange(len(a)): W[i, 0], W[i, 1], W[i, 2] = yon(eg, a[i], c[i])
    return W


@njit(cache=True)
def yay(D, serbest):
    """Kaynakta i-1 -> i yön yayı: teğet B ve açı TH."""
    n = len(D); B = np.zeros((n, 3)); TH = np.zeros(n)
    for i in range(1, n):
        if serbest[i]: continue
        a, b = D[i-1], D[i]; k = a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; x, y, z = b[0]-k*a[0], b[1]-k*a[1], b[2]-k*a[2]; s = math.sqrt(x*x+y*y+z*z)
        if s > 1e-13: B[i, 0], B[i, 1], B[i, 2], TH[i] = x/s, y/s, z/s, math.atan2(s, k)
    return B, TH


@njit(cache=True)
def _aci(ax, ay, az, bx, by, bz):
    return 2*math.asin(min(1., .5*math.sqrt((ax-bx)**2+(ay-by)**2+(az-bz)**2)))


@njit(cache=True)
def _oturt(q, w, S, D, B, TH, i, tp, td):
    """Noktayı i-1 -> i doğru+yay parçasına oturtur; konum ve yön hatasını birlikte en aza indiren t. Döner: t, konum hatası, yön hatası, t belirsizliği."""
    dx, dy, dz = S[i, 0]-S[i-1, 0], S[i, 1]-S[i-1, 1], S[i, 2]-S[i-1, 2]; L2 = dx*dx+dy*dy+dz*dz; th = TH[i]; A = L2/tp**2; C = th*th/td**2; t = 0.
    if A+C > 0:
        u = ((q[0]-S[i-1, 0])*dx+(q[1]-S[i-1, 1])*dy+(q[2]-S[i-1, 2])*dz)/L2 if L2 > 0 else 0.
        v = math.atan2(w[0]*B[i, 0]+w[1]*B[i, 1]+w[2]*B[i, 2], w[0]*D[i-1, 0]+w[1]*D[i-1, 1]+w[2]*D[i-1, 2])/th if th > 0 else 0.
        t = min(1., max(0., (A*u+C*v)/(A+C)))
    c, s = math.cos(t*th), math.sin(t*th)
    ep = math.sqrt((q[0]-S[i-1, 0]-t*dx)**2+(q[1]-S[i-1, 1]-t*dy)**2+(q[2]-S[i-1, 2]-t*dz)**2)
    ed = _aci(w[0], w[1], w[2], D[i-1, 0]*c+B[i, 0]*s, D[i-1, 1]*c+B[i, 1]*s, D[i-1, 2]*c+B[i, 2]*s)
    return t, ep, ed, 1/math.sqrt(A+C) if A+C > 0 else 1.


@njit(cache=True)
def _kose(q, w, S, D, i):
    return math.sqrt((q[0]-S[i, 0])**2+(q[1]-S[i, 1])**2+(q[2]-S[i, 2])**2), _aci(w[0], w[1], w[2], D[i, 0], D[i, 1], D[i, 2])


@njit(cache=True)
def esle(Q, W, S, D, B, TH, serbest, tp, td, pencere):
    """G-kod noktalarını sırayla kaynak yola oturtur.
    kod: 0 köşe, 1 ara nokta, 2 kopya geçişinde ara nokta, 3 yön hatası, 4 konum hatası, 5 geri gidiş, 6 yolun sonundan sonra fazladan.
    par: üstünde gidilen kaynak parça, t0/t1: parçadaki yeri. kayip: atlanan kaynak köşeler."""
    n, m = len(Q), len(S); kod = np.zeros(n, np.int64); par = np.zeros(n, np.int64); t0 = np.zeros(n); t1 = np.zeros(n); ep = np.zeros(n); ed = np.zeros(n); kayip = np.zeros(m, np.bool_); i = 0; t = 0.
    for j in range(n):
        q, w = Q[j], W[j]
        while True:
            if i >= m: kod[j] = 6; par[j] = m-1; t0[j] = t1[j] = 1.; break
            par[j] = i; t0[j] = t; a, b = _kose(q, w, S, D, i)
            if a <= tp and b <= td: ep[j], ed[j], t1[j] = a, b, 1.; i += 1; t = 0.; break
            if i > 0 and not serbest[i]:
                u, c, d, e = _oturt(q, w, S, D, B, TH, i, tp, td)
                if c <= tp and d <= td:
                    kod[j] = 1 if u >= t-e else 5; ep[j], ed[j], t1[j] = c, d, max(u, t); t = max(u, t); break
            if j > 0 and i > 0:                                   # önceki nokta bu köşeyi zaten karşılıyor (kaynakta yinelenen satır)
                x, y = _kose(Q[j-1], W[j-1], S, D, i)
                if x <= 2e-4 and y <= 4e-6: i += 1; t = 0.; continue
            if a <= tp: kod[j] = 3; ep[j], ed[j], t1[j] = a, b, 1.; i += 1; t = 0.; break
            bul = -1
            for k in range(1, pencere+1):                         # ileride mi? aradaki köşeler atlanmış demektir
                if i+k >= m: break
                x, y = _kose(q, w, S, D, i+k)
                if x <= tp and y <= td: bul = i+k; break
                if not serbest[i+k]:
                    u, c, d, e = _oturt(q, w, S, D, B, TH, i+k, tp, td)
                    if c <= tp and d <= td: bul = i+k; break
            if bul >= 0:
                kayip[i:bul] = True; i = bul; t = 0.; continue
            if serbest[i]:
                if i == 0: kod[j] = 4; ep[j], ed[j], t1[j] = a, b, 1.; i += 1; t = 0.
                else: kod[j] = 2
                break
            u, c, d, e = _oturt(q, w, S, D, B, TH, i, tp, 1e3)    # yalnız konuma göre
            if c <= tp: kod[j] = 3; ep[j], ed[j], t1[j] = c, d, max(u, t); t = max(u, t); break
            kod[j] = 4; ep[j], ed[j], t1[j] = min(a, c), d, 1.
            if j+1 < n and i+1 < m:                               # bozuk köşe mi, fazladan nokta mı: sonraki noktaya bak
                x, y = _kose(Q[j+1], W[j+1], S, D, i)
                if x > tp: i += 1; t = 0.
            break
    while i < m and i > 0 and n > 0:                              # sondaki yinelenen köşeler
        x, y = _kose(Q[n-1], W[n-1], S, D, i)
        if x > 2e-4 or y > 4e-6: break
        i += 1
    kayip[i:] = True
    return kod, par, t0, t1, ep, ed, kayip


@njit(cache=True)
def _sapma1(eg, p0, p1, a0, a1, c0, c1, s0, s1, d0, b, th, t0, t1, H, enaz, cik):
    """Tek blok; sapma()nın gövdesi. Ayrı durur: aynı kod prange içinde yazılınca numba 0.60 yanlış derliyordu (hepsi ölçülmemiş görünüyordu)."""
    m = max(enaz, int(math.ceil(max(abs(a1-a0), abs(c1-c0))/.0087))); cik[:] = 0.
    for l in range(m+1):
        u = l/m; t = t0+u*(t1-t0); wx, wy, wz = yon(eg, a0+u*(a1-a0), c0+u*(c1-c0)); cs, sn = math.cos(t*th), math.sin(t*th)
        ex = wx-(d0[0]*cs+b[0]*sn); ey = wy-(d0[1]*cs+b[1]*sn); ez = wz-(d0[2]*cs+b[2]*sn)
        fx = p0[0]+u*(p1[0]-p0[0])-s0[0]-t*(s1[0]-s0[0]); fy = p0[1]+u*(p1[1]-p0[1])-s0[1]-t*(s1[1]-s0[1]); fz = p0[2]+u*(p1[2]-p0[2])-s0[2]-t*(s1[2]-s0[2])
        for k in range(len(H)):
            h = H[k]; cik[k] = max(cik[k], math.sqrt((fx+h*ex)**2+(fy+h*ey)**2+(fz+h*ez)**2))


@njit(cache=True, parallel=True)
def sapma(eg, P, a, c, S, D, B, TH, kod, par, t0, t1, serbest, H, enaz):
    """Kumandanın gittiği yol (uç doğrusal, açılar doğrusal) ile kaynak parça (uç doğrusal, yön yay) arasındaki en büyük uzaklık, takım boyunun H[k] yüksekliklerinde. Ölçülemeyen blok: -1."""
    R = np.full((len(a), len(H)), -1.)
    for j in prange(1, len(a)):
        i = par[j]
        if kod[j] <= 1 and kod[j-1] <= 1 and not serbest[i]: _sapma1(eg, P[j-1], P[j], a[j-1], a[j], c[j-1], c[j], S[i-1], S[i], D[i-1], B[i], TH[i], t0[j], t1[j], H, enaz, R[j])
    return R


def govde_disarida(p, w, prof, rz):
    """Takımın tamamı r>r_emn ya da z>z_emn bölgesinde mi. Dönel gövde, profil noktalarındaki dairelerle."""
    h, r = prof[:, 0], prof[:, 1]; s = math.sqrt(max(0., 1-w[2]**2))
    if (p[2]+h*w[2]-r*s).min() > rz[1]: return True
    x = p[:2]+h[:, None]*w[:2]; d = np.diff(x, axis=0); L = (d*d).sum(1); t = np.where(L > 0, np.clip(-(x[:-1]*d).sum(1)/np.where(L > 0, L, 1), 0, 1), 0)
    return bool(np.hypot(*(x[:-1]+t[:, None]*d).T).min()-r.max() > rz[0])


# ================================================================ 3. bir dosyanın denetimi
def kaynak_kur(z, no, S):
    m = np.flatnonzero(z['op'] == no)
    if len(m) == 0: raise Dur(f'kaynak yolda işlem {no} yok')
    if m[-1]-m[0]+1 != len(m): raise Dur(f'kaynak yolda işlem {no} satırları bitişik değil')
    p, w = z['uc'][m].astype(float), z['eks'][m].astype(float); w = w/np.linalg.norm(w, axis=1)[:, None]; P, D = [], []
    q = np.r_[True, (abs(np.diff(p, axis=0)) > 1e-9).any(1) | (abs(np.diff(w, axis=0)) > 1e-12).any(1)]; m, p, w = m[q], p[q], w[q]      # hiç hareket olmayan satırlar atılır
    for k in range(S):
        f = 2*math.pi*k/S; R = np.array([[math.cos(f), -math.sin(f), 0], [math.sin(f), math.cos(f), 0], [0, 0, 1.]]); P.append(p@R.T); D.append(w@R.T)
    se = np.zeros(len(m)*S, bool); se[::len(m)] = True
    return dict(n=len(m), S=np.concatenate(P), D=np.concatenate(D), vf=np.tile(z['vf'][m].astype(float), S), tur=np.tile(z['tur'][m].astype(int), S), serbest=se, sat=m, yinelenen=int((~q).sum()))


def kopya_basi(par, kod, i):
    """Kopyanın ilk köşesini (i) karşılayan G-kod noktası; köşe önceki noktayla aynıysa (ayrı blok yok) o nokta. Bulunamazsa -1."""
    j = np.flatnonzero((par == i) & (kod == 0))
    if len(j): return int(j[0])
    j = np.flatnonzero(par > i); return int(j[0])-1 if len(j) and j[0] > 0 else -1


def dosya_denetle(metin, ad, tz, islem, takim, z, S, rz, k, isaret=(1, 1)):
    """Metni okur, kaynakla karşılaştırır. Döner: özet ve yeniden kurma için ham veriler."""
    T = TEZGAH[tz]; eg = 0 if T['egen'] == 'A' else 1; k.dosya = ad; g = math.radians
    o = Okuyucu(metin, T['kumanda'], T['egen'], int(re.sub(r'\D', '', islem['takim'])), float(islem['n']), k)
    for a in SIRALI:
        if a not in (KUT, HIZ, SAR, KUM) and not (a == NUM and T['kumanda'] != 'heidenhain'): k._a(a)
    if len(o.B) < 2: k.hata(SIRA, 1, 'dosyada hareket yok'); return dict(dosya=ad, blok=len(o.B)), None
    b = np.array(o.B, float); no = b[:, 0].astype(np.int64); P = b[:, 1:4]; A, C, F, ft = b[:, 4]*isaret[0], b[:, 5]*isaret[1], b[:, 6], b[:, 7]; hz = b[:, 8] > 0
    if not np.isfinite(b[:, 1:6]).all():
        k.hata(KIP, no[np.argmax(~np.isfinite(b[:, 1:6]).all(1))], 'konumu bilinmeyen eksenle hareket', (~np.isfinite(b[:, 1:6]).all(1)).sum()); P, A, C = [np.nan_to_num(x) for x in (P, A, C)]
    ar, cr = np.radians(A), np.radians(C); W = yonler(eg, ar, cr); s = kaynak_kur(z, islem['no'], S); B, TH = yay(s['D'], s['serbest'])
    kod, par, t0, t1, ep, ed, kayip = esle(P, W, s['S'], s['D'], B, TH, s['serbest'], KONUM, g(YON+YUVAR), 64); ed = np.degrees(ed); ks = s['sat'][par % s['n']]
    d = np.r_[np.full((1, 5), np.nan), np.diff(np.c_[P, A, C], axis=0)]; boy = np.linalg.norm(d[:, :3], axis=1); dA, dC = abs(d[:, 3]), abs(d[:, 4])

    def ilk(ad_, m, f):
        """m maskesindeki ihlalleri kaydeder; örnek olarak ilk dördü."""
        i = np.flatnonzero(m)
        for q, j in enumerate(i[:4]): k.hata(ad_, no[j], f(j), len(i)-min(len(i), 4)+1 if q == 0 else 1)
    ayni = (abs(d) < 1e-9).all(1); ilk(YIN, ayni, lambda j: 'hiçbir eksen değişmiyor (yinelenen blok)')
    ok = kod <= 1; k.deger(KON, ep[(kod <= 1) | (kod == 4)].max(initial=0), KONUM); k.deger(YONK, ed[(kod <= 1) | (kod == 3)].max(initial=0), YON+YUVAR)
    ilk(KON, kod == 4, lambda j: f'kaynak yoldan {ep[j]:.4f} mm uzak (kopya {par[j]//s["n"]}, kaynak satır {ks[j]})')
    ilk(YONK, kod == 3, lambda j: f'yön {ed[j]:.4f}° farklı (kopya {par[j]//s["n"]}, kaynak satır {ks[j]})')
    ilk(SIRA, kod == 5, lambda j: 'kaynak yolda geri gidiyor'); ilk(SIRA, kod == 6, lambda j: 'kaynak yol bittikten sonra hareket')
    if kayip.any():
        q = np.flatnonzero(kayip); j = min(np.searchsorted(par, q[0]), len(no)-1); k.hata(SIRA, no[j], f'{len(q)} kaynak satır G-kodda yok; ilki kopya {q[0]//s["n"]} satır {s["sat"][q[0] % s["n"]]}', len(q))
    k.deger(SIRA, float(kayip.sum()), 0)
    # tür ve ilerleme: üstünde gidilen kaynak parçaya göre
    tur = s['tur'][par]; vf = s['vf'][par]; bak = (kod != 6) & (kod != 2); hzl = np.where(s['serbest'][par], True, tur == 0)
    ilk(TUR, bak & hz & ~hzl, lambda j: f'kaynakta ilerlemeli (tür {tur[j]}, {vf[j]:.0f} mm/dk), G-kodda hızlı'); ilk(TUR, bak & ~hz & hzl, lambda j: 'kaynakta hızlı, G-kodda ilerlemeli')
    m = bak & ~hz & ~hzl; fark = np.where(m, abs(F-vf), 0.); fark = np.where(np.isfinite(fark), fark, np.inf); k.deger(BES, fark[np.isfinite(fark)].max(initial=0), .5); ilk(BES, fark > ft+1e-6, lambda j: f'F{F[j]:g}, kaynak {vf[j]:.2f} mm/dk')
    # blok arası gerçek hareket
    h_kes, h_tut, h_ust = float(takim['h_kesici']), float(takim['h_tutucu']), float(max(q[0] for q in takim['profil']))
    R = sapma(eg, P, ar, cr, s['S'], s['D'], B, TH, kod, par, t0, t1, s['serbest'], np.array([h_kes, DIG_H, h_tut, h_ust]), ARA); kes = ~hz & (tur == 1); dig = ~kes & (R[:, 1] >= 0)
    k.deger(SK, R[kes, 0].max(initial=0), SAP_KES); k.deger(SD, R[dig, 1].max(initial=0), SAP_DIG)
    olc = (kod[1:] <= 1) & (kod[:-1] <= 1) & ~s['serbest'][par[1:]]; j = np.flatnonzero(olc & ~(R[1:, 0] >= 0))+1
    if len(j): k.hata(SK, no[j[0]], 'sapma ölçülemedi', len(j))
    ilk(SK, kes & (R[:, 0] > SAP_KES), lambda j: f'ağız boyunda ({h_kes:g} mm) {R[j, 0]:.4f} mm, eğim {A[j]:.2f}°, ΔC {dC[j]:.2f}°')
    ilk(SD, dig & (R[:, 1] > SAP_DIG), lambda j: f'60 mm\'de {R[j, 1]:.4f} mm, eğim {A[j]:.2f}°, ΔC {dC[j]:.2f}°')
    # sınırlar. Açılar blok içinde doğrusal: uçlar yeter.
    pa = b[:, 4]; lo, hi = T['sinir'][0]+PAY_LIM, T['sinir'][1]-PAY_LIM; k.deger(LIM, max(lo-pa.min(), pa.max()-hi), 0.)
    ilk(LIM, (pa < lo) | (pa > hi), lambda j: f"{T['egen']} {pa[j]:.3f}°, izin {lo:g}…{hi:g}°")
    k.deger(CS, np.nanmax(dC), C_SIC); ilk(CS, dC > C_SIC, lambda j: f'C bir blokta {dC[j]:.1f}° dönüyor')
    ilr = ~hz & np.isfinite(dC); k.deger(CK, dC[ilr].max(initial=0), C_KES); ilk(CK, ilr & (dC > C_KES), lambda j: f'C {dC[j]:.2f}° (eğim {A[j]:.2f}°)')
    if getattr(o, 'onC', None) and (abs(o.onC[1]-b[0, 4]) > 1e-6 or abs(o.onC[2]-b[0, 5]) > 1e-6): k.hata(KIP, no[0], 'TCP açıkken ilk blok, döner eksenleri ön konumdan farklı yere götürüyor')
    egim = np.degrees(np.arccos(np.clip(W[:, 2], -1, 1))); kut = kes & (egim < EGIM_MIN); k.deger(KUT, float(kut.sum()), 0)
    if kut.any(): j = np.flatnonzero(kut)[np.argmin(egim[kut])]; k.uyari(KUT, no[j], f'{ad}: kesmenin %{100*kut.sum()/max(1, kes.sum()):.2f} kadarı eğim {EGIM_MIN}° altında, en az {egim[j]:.2f}°; bunların C değişimi en çok {dC[kut].max():.2f}°', kut.sum())
    # döner hız: blok süresi uç yolu / F; sınırı aşan blokta tezgâh yavaşlar
    wA, wC = T['dev'][0]*360, T['dev'][1]*360; jh = np.flatnonzero(~hz & np.isfinite(boy) & (F > 0)); sure = boy[jh]/F[jh]; ger = np.maximum(dA[jh]/wA, dC[jh]/wC); yavas = ger > sure*(1+1e-9)
    say = lambda x, w: float((x[jh][sure > 0]/sure[sure > 0]/w).max(initial=0)); oran = 100*yavas.mean() if len(jh) else 0.; k.deger(HIZ, oran, 0); durgun = (boy[jh] < 1e-3) & (dA[jh]+dC[jh] > .01)
    if yavas.any(): q = jh[np.argmax(np.where(yavas, ger-sure, 0))]; k.uyari(HIZ, no[q], f'{ad}: ilerlemeli blokların %{oran:.2f} kadarı döner hız sınırını aşıyor; istenen en çok {T["egen"]} {say(dA, wA)*T["dev"][0]:.0f}, C {say(dC, wC)*T["dev"][1]:.0f} dev/dk; süre {sure.sum():.1f} → {np.maximum(sure, ger).sum():.1f} dk', yavas.sum())
    if durgun.any(): k.uyari(KUM, no[jh[np.argmax(durgun)]], 'uç dururken yalnız döner eksenle ilerlemeli blok: F derece/dk sayılabilir', durgun.sum())
    cm = abs(b[:, 5]).max(); k.deger(SAR, cm, 360.)
    if cm > 360: k.uyari(SAR, no[np.argmax(abs(b[:, 5]))], f'{ad}: C {b[:, 5].min():.0f}…{b[:, 5].max():.0f}° sarıyor. Kumanda C\'yi 0–360 (modulo) tutuyorsa sonuç ayara bağlı: Heidenhain M126, Siemens DC()/MD30455, Fanuc 1006/1008; kablolu C\'de tur sınırı aşılır')
    # kopya geçişleri: kaynak yok, takımın tamamı zarf dışında olmalı
    prof = np.array(takim['profil'], float); gs = 0; dis = lambda p, w: (w[2] > 1-1e-8 and p[2] > rz[1]) or govde_disarida(p, w, prof, rz)
    for j in np.flatnonzero(s['serbest'][par] & (kod != 6)):
        if j == 0: gir = [(P[0], W[0])]
        else: gs += kod[j] == 0; gir = [(P[j-1]+u*(P[j]-P[j-1]), np.array(yon(eg, ar[j-1]+u*(ar[j]-ar[j-1]), cr[j-1]+u*(cr[j]-cr[j-1])))) for u in np.linspace(0, 1, ARA+1)]
        if not hz[j]: k.hata(GEC, no[j], 'kopya geçişi hızlı hareket değil')
        if not all(dis(p, w) for p, w in gir): k.hata(GEC, no[j], 'kopya geçişinde takım emniyet zarfının içinde')
    if not dis(P[-1], W[-1]): k.hata(GEC, no[-1], 'son nokta emniyet zarfının içinde')
    k.deger(GEC, None, 0)
    oz = dict(dosya=ad, islem=int(islem['no']), sha256=hashlib.sha256(metin.encode('latin1')).hexdigest(), satir=len(k.satirlar), blok=len(b), kaynak_satir=int(len(s['S'])), ara_nokta=int((kod == 1).sum()), gecis=int(gs), hizli=int(hz.sum()), kesme=int(kes.sum()),
              egen_aralik=[float(pa.min()), float(pa.max())], C_aralik=[float(b[:, 5].min()), float(b[:, 5].max())], kesmede_en_az_egim=float(egim[kes].min(initial=180)), sapma_agiz=float(R[kes, 0].max(initial=0)), sapma_60=float(R[dig, 1].max(initial=0)),
              sapma_tutucu_dibi=float(R[:, 2].max()), sapma_takim_ustu=float(R[:, 3].max()), ilerleme_dk=float(sure.sum()), ilerleme_dk_doner_sinirla=float(np.maximum(sure, ger).sum()), yavaslayan_yuzde=float(oran),
              doner_istek_dev_dk=[say(dA, wA)*T['dev'][0], say(dC, wC)*T['dev'][1]], isaret_degisimi_kesmede=int((kes[1:] & (np.sign(A[1:])*np.sign(A[:-1]) < 0)).sum()))
    return oz, dict(P=P, a=ar, c=cr, eg=eg, F=F, hz=hz, par=par, kod=kod, tur=tur, n=s['n'], R=R, no=islem['no'], h=h_ust, bas=[kopya_basi(par, kod, q*s['n']) for q in range(S)])


# ================================================================ 4. kumandanın yürüteceği yolu tek dilim olarak yaz
def yeniden_yaz(yol, d, kaynak, ham, S, kopya, isaret, tol=.003):
    """Bir kopyanın bloklarını, takımın en üst noktasında tol mm'den iyi uyacak sıklıkta örnekleyip .yol biçiminde yazar. Nokta ve açılar yalnız G-koddan; kesme/bağlantı ayrımı (tür 1/2) kaynaktan."""
    X = [[] for _ in range(5)]
    for r in ham:
        if r is None or r['bas'][kopya] < 0: raise Dur(f'kopya {kopya} başlangıcı G-kodda bulunamadı, yeniden kurulamadı')
        i0 = r['bas'][kopya]; i1 = r['bas'][kopya+1] if kopya+1 < S else len(r['P'])
        if i1 <= i0: raise Dur('kopya sınırları bozuk, yeniden kurulamadı')
        if kopya+1 < S:                                           # sonraki kopyaya geçiş blokları dilime girmez
            while i1 > i0 and r['par'][i1-1] >= (kopya+1)*r['n']: i1 -= 1
        j = np.arange(i0+1, i1); R = r['R'][j, 3]; da = np.maximum(abs(r['a'][j]-r['a'][j-1]), abs(r['c'][j]-r['c'][j-1]))
        m = np.where(R >= 0, np.ceil(np.sqrt(np.maximum(R, 0)/tol)), np.ceil(np.degrees(da)/.25)).astype(int).clip(1, 100000)
        q = np.repeat(j, m); ilk = np.repeat(np.cumsum(m)-m, m); u = (np.arange(len(q))-ilk+1)/np.repeat(m, m); f = -2*math.pi*kopya/S; Q = np.array([[math.cos(f), -math.sin(f), 0], [math.sin(f), math.cos(f), 0], [0, 0, 1.]])
        p = r['P'][q-1]+u[:, None]*(r['P'][q]-r['P'][q-1]); w = yonler(r['eg'], r['a'][q-1]+u*(r['a'][q]-r['a'][q-1]), r['c'][q-1]+u*(r['c'][q]-r['c'][q-1]))
        p = np.r_[r['P'][i0:i0+1], p]@Q.T; w = np.r_[yonler(r['eg'], r['a'][i0:i0+1], r['c'][i0:i0+1]), w]@Q.T; w /= np.linalg.norm(w, axis=1)[:, None]
        hz = np.r_[True, r['hz'][q]]; t = np.where(hz, 0, np.where(np.r_[0, r['tur'][q]] == 2, 2, 1)); v = np.where(hz, 0., np.r_[0., r['F'][q]])
        for l, x in zip(X, (p, w, v, t.astype(np.uint8), np.full(len(p), r['no'], np.int32))): l.append(x)
    X = [np.concatenate(l) for l in X]; y = yol[:-5] if yol.endswith('.json') else yol; np.savez_compressed(y+'.npz', **dict(zip(('uc', 'eks', 'vf', 'tur', 'op'), X)))
    d = {a: b for a, b in d.items() if a != 'rapor'}
    if d.get('ag') and not os.path.isabs(d['ag']) and os.path.isfile(os.path.join(os.path.dirname(kaynak), d['ag'])): d['ag'] = os.path.abspath(os.path.join(os.path.dirname(kaynak), d['ag']))
    d['rapor'] = dict(kaynak='gkod_oku.py: G-koddan yeniden kuruldu', yol=os.path.abspath(kaynak), kopya=kopya, isaret=list(isaret)); json.dump(d, open(y+'.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); return len(X[0])


# ================================================================ 5. bütün iş
def denetle(yol, tz, yeniden=None, kopya=0, isaret=(1, 1), metinler=None):
    """metinler: {dosya adı: metin} verilirse diskteki yerine o kullanılır (sınama için)."""
    if tz not in TEZGAH: raise Dur(f'bilinmeyen tezgâh {tz}: {", ".join(TEZGAH)}')
    set_num_threads(min(4, get_num_threads())); t = time.time(); T = TEZGAH[tz]; kok = yol[:-9] if yol.endswith('.yol.json') else os.path.splitext(yol)[0]; d = json.load(open(yol, encoding='utf8')); z = np.load(kok+'.yol.npz', allow_pickle=False); z = {a: z[a] for a in z.files}
    gj = json.load(open(f'{kok}_{tz}.gkod.json', encoding='utf8')); k = Kayit(); S = int(d['simetri']); rz = (float(d['emniyet']['r']), float(d['emniyet']['z'])); ozet, ham = [], []
    if gj.get('tezgah') != tz or gj.get('kumanda') != T['kumanda'] or gj.get('tip') != T['egen']+'C': raise Dur(f"gkod.json başka tezgâh/kumanda için: {gj.get('tezgah')}, {gj.get('kumanda')}, {gj.get('tip')}")
    if not 0 <= kopya < S: raise Dur(f'kopya 0…{S-1} olmalı')
    dos = {x['no']: x['dosya'] for x in gj['dosyalar']}; nos = [i['no'] for i in d['islemler']]
    if [x['no'] for x in gj['dosyalar']] != nos: k.hata(SIRA, 0, f"işlemler {nos}, G-kod dosyaları {[x['no'] for x in gj['dosyalar']]}")
    for i in d['islemler']:
        if i['no'] not in dos: continue
        ad = os.path.basename(dos[i['no']]); ham_b = metinler[ad].encode('latin1') if metinler and ad in metinler else open(os.path.join(os.path.dirname(os.path.abspath(yol)), ad), 'rb').read(); metin = ham_b.decode('latin1'); k.dosya = ad
        if not ham_b.isascii() or re.search(rb'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\t]', ham_b): k.hata(SOZ, 0, 'dosyada ASCII dışı ya da denetim karakteri var')
        o, h = dosya_denetle(metin, ad, tz, i, d['takimlar'][i['takim']], z, S, rz, k, isaret); ozet.append(o); ham.append(h)
    kon = [dict(ad=a, durum='KALDI' if k.k[a]['hata'] else 'UYARI' if k.k[a]['uyari'] else 'GECTI', **k.k[a]) for a in SIRALI if a in k.k]
    r = dict(parca=d.get('parca'), tezgah=tz, kumanda=T['kumanda'], isaret=dict(zip((T['egen'], 'C'), isaret)), kural="parça p -> T(a)·Rz(c)·p; takım yönü w = (T(a)·Rz(c))ᵀ·ez; programdaki açı = işaret × tablanın sağ el dönüşü",
             sonuc='KALDI' if any(x['durum'] == 'KALDI' for x in kon) else 'GECTI', kontroller=kon, dosyalar=ozet, yeniden=None,
             denetlenemeyen=['döner eksen işareti ve sıfırı (A/B, C)', 'takım boyu, iş sıfırı ve X/Y/Z stroku', 'emniyet Z konumundan ilk noktaya iniş ve döner ön konum', 'kumanda ayarları: modulo C, hızlı harekette doğrusal enterpolasyon, köşe yumuşatma toleransı', 'ivme'])
    if yeniden:
        try: r['yeniden'] = dict(dosya=os.path.abspath(yeniden), satir=yeniden_yaz(yeniden, d, os.path.abspath(yol), ham, S, kopya, isaret), kopya=kopya)
        except Dur as e: r['yeniden'] = dict(hata=str(e)); r['sonuc'] = 'KALDI'
    r['sure_s'] = round(time.time()-t, 1); return r


def yazdir(r, yaz=print):
    im = dict(GECTI='GEÇTİ', KALDI='KALDI', UYARI='UYARI'); g = lambda v: f'{v:.4f}'.rstrip('0').rstrip('.').replace('.', ',')
    yaz(f"\nG-KOD DENETİMİ · {r['parca']} · {r['tezgah']} ({r['kumanda']}) · {r['sure_s']} sn")
    for k in r['kontroller']:
        x = f"{im[k['durum']]:6} {k['ad']}"
        if k['deger'] is not None: x += f": {g(k['deger'])}"+(f" (sınır {g(k['sinir'])})" if k['sinir'] is not None and k['ad'] not in (KUT, HIZ, SAR) else '')
        if k['hata']: x += f"  [{k['hata']} ihlal]"
        yaz(x)
        for o in [o for o in k['ornek'] if o['durum'] == ('KALDI' if k['hata'] else 'UYARI')][:3]: yaz(f"         {o['dosya']} satır {o['satir']}: {o['ileti']}  | {o['metin'][:70]}")
    for o in r['dosyalar']:
        if 'satir' in o: yaz(f"{o['dosya']}: {o['blok']} blok, {o['kaynak_satir']} kaynak satır, {o['ara_nokta']} ara nokta, {o['gecis']} kopya geçişi, eğen {o['egen_aralik'][0]:.1f}…{o['egen_aralik'][1]:.1f}°, ilerleme süresi {o['ilerleme_dk']:.1f} dk (döner sınırla {o['ilerleme_dk_doner_sinirla']:.1f})")
    if r['yeniden']: yaz('Yeniden kurulan yol: '+(r['yeniden'].get('hata') or f"{r['yeniden']['dosya']} ({r['yeniden']['satir']} satır, kopya {r['yeniden']['kopya']})"))
    yaz(f"İşaret kuralı: {', '.join(f'{a} {b:+d}' for a, b in r['isaret'].items())} (programdaki açı = tablanın sağ el dönüşü). Makinede ölçülmeden doğrulanmış sayılmaz.\nSONUÇ: {im[r['sonuc']]}")


def main(a):
    al = lambda k, v=None: a[a.index(k)+1] if k in a and a.index(k)+1 < len(a) else v
    sec = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or a[i-1] not in ('--yeniden', '--kopya', '--isaret'))]
    if len(sec) != 2 or [x for x in a if x.startswith('--') and x not in ('--yeniden', '--kopya', '--isaret')]: print(__doc__); return 2
    try:
        isa = tuple(int(x) for x in al('--isaret', '+1,+1').split(','))
        if len(isa) != 2 or set(map(abs, isa)) != {1}: raise Dur('--isaret +1,+1 biçiminde olmalı')
        r = denetle(sec[0], sec[1], al('--yeniden'), int(al('--kopya', 0)), isa)
    except (Dur, OSError, ValueError, KeyError) as e: print(f'KALDI  okunamadı ya da denetlenemedi: {type(e).__name__}: {e}'); return 2
    c = f"{sec[0][:-9] if sec[0].endswith('.yol.json') else os.path.splitext(sec[0])[0]}_{sec[1]}.gkod_oku.json"; json.dump(r, open(c, 'w', encoding='utf8'), ensure_ascii=False, indent=1, default=lambda v: v.item()); yazdir(r); print('Rapor:', c)
    return 0 if r['sonuc'] == 'GECTI' else 1


if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
