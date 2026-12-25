"""Plan denetleyici. Planlayıcıdan bağımsızdır: planı kim yazarsa yazsın (kural, yapay zekâ, insan) aynı hesapla sınar.
Kullanım: denetle.py <plan.json>   -> kaldı / uyarı / geçti listesi. Çıkış kodu 1 = plan geçmedi."""
import json, math, sys
import bilgi
YENI = dict(paket=0, kenar_ac=1, kanat_ucu=2, kanat_yari_finis=3, kanat_finis=4, gobek_yari_finis=5, dolgu_yari_finis=6, kok_gobek_finis=7, dis_cap=8)      # surec='tek_takim' sırası (Efe, 22.12, YOL/surec.py)
DAR = .25                                                                           # yeni süreçte cep takımı dar yerde en az bu payı bırakır (surec.ball_for)
SIRA = ['kaba', 'yari_finis', 'kanat_finis', 'gobek_finis', 'dolgu_finis']          # P01
EKSIK_TEZGAH = ('liechti_gomill600', 'siemens_ac', 'siemens_bc', 'fanuc_ac', 'fanuc_bc')      # motor tanır (YOL/kinematik.py) ama 04_tezgahlar.json'da yok: devir ve hız sınırı BİLİNMİYOR, o maddeler atlanır
E_KARBUR = 600e3                                                                    # N/mm², kabul
SINIR = dict(incelik_uyari=6., incelik=12., sehim_finis=.02, sehim_kaba=.08, bosluk=.1)     # mühendislik kabulü, kaynaktan değil


def cap(t, y):
    """Takım ucundan y mm yukarıdaki çap."""
    R = t['R']; D0 = t['D']
    if t['tip'] in ('kure', 'konik_kure') and y < R: return 2*math.sqrt(max(0, R*R-(R-y)**2))
    return D0+2*max(0, y-R)*math.tan(math.radians(t.get('koniklik') or 0))


def denetle(p):
    S = []; o = p.get('olcu', {}); m = p.get('malzeme')
    def y(kod, no, iyi, acik, deger=None, sinir=None, uyari=False): S.append(dict(kod=kod, islem=no, durum='gecti' if iyi else ('uyari' if uyari else 'kaldi'), aciklama=acik, deger=None if deger is None else round(deger, 4), sinir=None if sinir is None else round(sinir, 4)))
    eksik = [k for k in ('malzeme', 'tezgah', 'olcu', 'takimlar', 'islemler') if not p.get(k)]
    y('D01', None, not eksik, 'eksik alan: '+', '.join(eksik) if eksik else 'zorunlu alanlar var')
    if eksik: return S
    if m not in bilgi.AD: y('D01', None, False, 'bilinmeyen malzeme '+str(m)); return S
    try: T = bilgi.tezgah(p['tezgah'])
    except StopIteration:
        if p['tezgah'] not in EKSIK_TEZGAH: y('D01', None, False, 'bilinmeyen tezgâh '+str(p['tezgah'])); return S
        T = None; y('D08', None, False, 'tezgâh sınırları bilinmiyor (%s): devir ve ilerleme üst sınırı denetlenmedi' % p['tezgah'], uyari=True)
    tk = {t['id']: t for t in p['takimlar']}; ids = bilgi.kaynak_idleri(); h = o['kanat_yuksekligi_max']; dip, uc = o['kanal_min_dip'] or o['kanal_min'], o['kanal_min_uc'] or o['kanal_min']
    aks = {e['ad']: e for e in T['eksenler']} if T else {}; X = aks.get('X'); vfm = X['hiz_max']*(1000 if X['hiz_unit'] == 'm/min' else 1) if X else math.inf; eg = next((e for a, e in aks.items() if a in 'AB' and e['max'] is not None), None)
    kc, mc = bilgi.KC[m]; tepe = .0063*(p.get('hedef_Ra') or 1.6)/1.6; onceki = -1; kapsam = set(); pay = {}; yeni = p.get('surec') == 'tek_takim'; buyuk = 0.
    for q in p['islemler']:
        no = q.get('no'); t = tk.get(q.get('takim'))
        if t is None: y('D01', no, False, 'takım listede yok: '+str(q.get('takim'))); continue
        gerek = [k for k in ('tip', 'hedef', 'sinif', 'vc', 'fz', 'n', 'vf', 'ap', 'ae', 'kalan_pay') if q.get(k) is None]
        if gerek or min(q['vc'], q['fz'], q['n'], q['vf'], q['ap'], q['ae'], t['D'], t['L_serbest']) <= 0: y('D01', no, False, 'eksik ya da sıfır değer '+', '.join(gerek)); continue
        fin = q['sinif'] == 'finis'; D = t['D']; ust = q['tip'].endswith('_ust'); bos = SINIR['bosluk']; pk = q['kalan_pay']
        der = h/2 if ust else h; ap = q['ap']; kose = yeni and q['tip'] == 'dolgu_yari_finis'
        if yeni and q['sinif'] == 'yari_finis' and not kose:                      # gerçek derinlik önceki işlemin bıraktığıdır; planda yazan değil
            ap = max([ap]+[pay.get(x, pay.get('kanal', pk+ap))-pk for x in q['hedef']]); y('D17', no, q['ap'] >= ap*.99, 'planda yazan derinlik gerçekte alınandan küçük', q['ap'], ap, True)
        pk2 = pk
        if yeni and q['tip'] in ('paket', 'kenar_ac'): pk2 = DAR; y('D02', no, max(cap(t, .3*der), D) <= dip-2*pk-bos, 'dar yerde pay istenenden ince kalır', D, dip-2*pk-bos, True)
        # 02 takım kanala sığıyor mu (dipte, ve gövdesi kanat ucunda)
        w = uc if ust else dip; g = max(cap(t, min(max(t['R'], .3*der), der)), D if t['tip'] == 'bull' else 0); y('D02', no, g <= w-2*pk2-bos, 'dipte takım çapı / kanal', g, w-2*pk2-bos)
        g = cap(t, der); y('D02', no, g <= uc-2*pk2-bos, 'kanat ucu hizasında gövde çapı / kanal', g, uc-2*pk2-bos)
        if 'kok_dolgu' in q['hedef']:
            y('D03', no, bool(o['kok_radyusu']) and t['R'] <= o['kok_radyusu']*1.01, 'takım uç yarıçapı kök radyüsünden büyük olamaz', t['R'], o['kok_radyusu'] or 0)
            if t['tip'] == 'bull': y('D03', no, False, 'kökte küre veya konik küre daha güvenli; köşe radyüslü takımın düz alnı göbeğe dalabilir', uyari=True)
        y('D04', no, t['L_serbest'] >= der+1, 'serbest boy / gereken boy', t['L_serbest'], der+1)
        De = cap(t, t['L_serbest']/2) if t.get('koniklik') else D; inc = t['L_serbest']/De
        y('D05', no, inc <= SINIR['incelik'], 'boy / çap oranı (kabul)', inc, SINIR['incelik'])
        if SINIR['incelik_uyari'] < inc <= SINIR['incelik']: y('D05', no, False, 'ince takım, titreşim riski (kabul)', inc, SINIR['incelik_uyari'], True)
        R = bilgi.satirlar(m, q['sinif']); v = [r['vc'] for r in R if r['vc']]; f = [(r['fz'][0]/r['D_mm'], r['fz'][2]/r['D_mm']) for r in R if r['fz'] and r['D_mm']]
        a, b = min(x[0] for x in v), max(x[2] for x in v); y('D06', no, a*.99 <= q['vc'] <= b*1.01, 'kesme hızı, kaynak aralığı %.0f–%.0f m/dk' % (a, b), q['vc'], b if q['vc'] > b else a, yeni and q['vc'] < a and q['n'] >= 19900)      # küçük kürede devir sınırı (surec: 20000) hızı düşürür; takım seçimi çözemez, uyarı kalır
        a, b = min(x[0] for x in f), max(x[1] for x in f); y('D07', no, a*.99 <= q['fz']/D <= b*1.01, 'fz/çap, kaynak aralığı %.4f–%.4f' % (a, b), q['fz']/D, b if q['fz']/D > b else a)
        if T: y('D08', no, q['n'] <= T['mil_devir_max'], 'devir / tezgâh üst sınırı', q['n'], T['mil_devir_max'])
        n = 1000*q['vc']/(math.pi*D); y('D08', no, abs(n/q['n']-1) < .03, 'devir, vc ve çap ile tutarlı', q['n'], n)
        vf = q['n']*q['fz']*t['z']; y('D09', no, abs(vf/q['vf']-1) < .03 and q['vf'] <= vfm, 'ilerleme, n·fz·z ile tutarlı', q['vf'], vf)
        if t['tip'] in ('kure', 'konik_kure'): y('D01', no, abs(D-2*t['R']) < .02*D, 'küre uçta çap = 2 × yarıçap olmalı', D, 2*t['R'])
        tek = q.get('yontem') == 'kalem' and o['kok_radyusu'] and t['R'] >= .95*o['kok_radyusu']      # takım radyüsü köke eşitse tek hat yeter
        if fin and q.get('yontem') != 'yanak' and not tek:
            R0 = t['R']; c = R0-math.sqrt(max(0, R0*R0-(q['ae']/2)**2)) if q['ae'] < 2*R0 else R0; y('D10', no, c <= tepe*1.05, 'yan adımın bıraktığı tepe (mm)', c, tepe)
        else: y('D10', no, q['ae'] <= D and ap <= 2*D, 'yan adım ve derinlik takım çapına uygun', max(q['ae']/D, ap/(2*D)), 1.)
        s = YENI.get(q['tip'], 9) if yeni else 0 if 'kaba' in q['tip'] else 1 if q['sinif'] == 'yari_finis' else 3 if 'gobek' in q['hedef'] else 4 if 'kok_dolgu' in q['hedef'] else 2
        y('D11', no, s >= onceki and s < 9, 'işlem sırası: %s' % (q['tip'] if yeni else 'P01 '+SIRA[s])); onceki = max(onceki, s)
        if fin: kapsam |= set(q['hedef']) | ({'kanat_kenari'} if yeni and q['tip'] == 'kanat_finis' and q.get('yontem') == 'sarmal' else set())      # sarmal, kenarların çevresinden döner
        top_ap = q['ap']*(q.get('paso') or 1)
        if yeni and q['tip'] in ('kanat_yari_finis', 'kanat_finis'): buyuk = max(buyuk, t['R'])
        if kose: g = .414*max(0, buyuk-max(t['R'], o['kok_radyusu'] or 0))-pk; y('D17', no, top_ap+.4*ap >= g*.99, 'büyük kürenin kökte bıraktığı köşe alınıyor mu: ap × paso / köşe', top_ap+.4*ap, g)
        for x in ([] if yeni and q['sinif'] != 'finis' or 'kaba' in q['tip'] else q['hedef']):
            od = pay.get(x, pay.get('kanal')); y('D17', no, od is None or top_ap >= (od-pk)*.99, 'önceki paydan kalan malzeme alınıyor mu (%s): ap × paso / alınacak' % x, top_ap, (od or 0)-pk)
        for x in q['hedef']:
            if x in pay: y('D13', no, pk <= pay[x], 'kalan pay azalmalı (%s)' % x, pk, pay[x])
            pay[x] = pk
        if yeni and q['tip'] == 'paket': pay['gobek'] = q.get('kalan_pay_dip', pk)
        if fin: y('D13', no, pk == 0, 'finişte kalan pay sıfır olmalı', pk, 0)
        I = math.pi*(.8*De)**4/64; F = kc*ap*q['fz']**(1-mc)*(1 if fin else 1.5); se = F*t['L_serbest']**3/(3*E_KARBUR*I); lim = SINIR['sehim_finis' if fin else 'sehim_kaba']
        y('D14', no, se <= lim, 'tahmini takım sehimi, mm (kaba hesap)', se, lim, uyari=se <= 3*lim)
        k = q.get('kaynak') or []; yok = [x for x in k if x not in ids]; y('D15', no, bool(k) and not yok, 'kaynak: '+(', '.join(yok)+' bankada yok' if yok else 'yok' if not k else 'tamam'))
        e = q.get('egim') or {}; top = abs(e.get('lead', 0))+abs(e.get('tilt', 0)); y('D16', no, eg is None or top <= 60, 'takım eğimi makul', top, 60)
    ger = {'kanat', 'gobek', 'kanat_kenari'} | ({'ara_kanat'} if o['ara_kanat_sayisi'] else set()) | ({'kok_dolgu'} if o['kok_radyusu'] else set())
    y('D12', None, not ger-kapsam, 'finişi olmayan yüzey: '+', '.join(sorted(ger-kapsam)) if ger-kapsam else 'bütün yüzeylerin finişi var')
    y('D12', None, any('kaba' in q.get('tip', '') or q.get('tip') == 'paket' for q in p['islemler']), 'kaba işlem var mı')
    return S


def ozet(S): return {k: sum(s['durum'] == k for s in S) for k in ('gecti', 'uyari', 'kaldi')}


if __name__ == '__main__':
    S = denetle(json.load(open(sys.argv[1]))); print(ozet(S))
    for s in S:
        if s['durum'] != 'gecti': print('  %-5s %s işlem %s: %s  (değer %s, sınır %s)' % (s['durum'].upper(), s['kod'], s['islem'], s['aciklama'], s['deger'], s['sinir']))
    sys.exit(any(s['durum'] == 'kaldi' for s in S))
