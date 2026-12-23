"""Yapay zekâsız referans planlayıcı: ölçü + malzeme + tezgâh -> plan.json. Makalede kıyas noktası.
Kullanım: planla.py <olcu.json> <Ti64|IN718> <tezgah id> <parça adı> [Ra µm]"""
import json, math, sys, statistics as st
import bilgi
BOY = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12]           # yaygın karbür çapları (mm)
KON = 3.0                                               # konik küre yarım açısı (P05)


def kesme_sec(m, sinif, tip, D, L):
    R = bilgi.satirlar(m, sinif); ay = [r for r in R if r['takim_tipi'] == tip]
    V = [r for r in (ay if len([r for r in ay if r['vc']]) >= 3 else R) if r['vc']]; F = [r for r in R if r['fz'] and r['D_mm']]
    v = sorted(r['vc'][1] for r in V); q = .15 if L/D > 3 else .3                                   # uzun takımda alt uç
    vc = v[int(q*(len(v)-1))]; o = st.median(sorted(r['fz'][1]/r['D_mm'] for r in F)); fz = o*D
    kv = min(V, key=lambda r: abs(r['vc'][1]-vc))['id']; kf = min(F, key=lambda r: (abs(r['fz'][1]/r['D_mm']-o), abs(r['D_mm']-D)))['id']
    return vc, fz, sorted({kv, kf})


def planla(o, malzeme, tez, parca, Ra=1.6):
    T = bilgi.tezgah(tez); nmax = T['mil_devir_max']; h = o['kanat_yuksekligi_max']; dip, uc = o['kanal_min_dip'] or o['kanal_min'], o['kanal_min_uc'] or o['kanal_min']
    P1, P2 = min(.5, .12*dip), .1; tk, op = [], []                                                    # kaba payı, yarı finiş payı (P07)
    tepe = .0063*Ra/1.6                                                                             # Rz 6,3 µm ~ Ra 1,6 (P15)
    def takim(tip, D, R, L, z, kon=0.):
        for t in tk:
            if (t['tip'], t['D'], t['R']) == (tip, D, R): t['L_serbest'] = max(t['L_serbest'], round(L, 1)); return t
        t = dict(id='T%d' % (len(tk)+1), tip=tip, D=D, R=R, koniklik=kon, L_serbest=round(L, 1), z=z); tk.append(t); return t
    def ekle(tip, hedef, t, sinif, ap, ae, pay, yontem, gerekce, kay, alan=None, hacim=None, paso=1):
        vc, fz, k = kesme_sec(malzeme, sinif, t['tip'], t['D'], t['L_serbest']); n = min(1000*vc/(math.pi*t['D']), nmax); vc = n*math.pi*t['D']/1000; vf = n*fz*t['z']
        s = (hacim/(ap*ae*vf) if hacim else paso*alan/(ae*vf))
        op.append(dict(no=10*(len(op)+1), tip=tip, hedef=hedef, takim=t['id'], sinif=sinif, yontem=yontem, eksen='5_eszamanli', vc=round(vc, 1), fz=round(fz, 4), n=round(n), vf=round(vf), ap=round(ap, 3), ae=round(ae, 3), paso=paso, kalan_pay=pay,
                       egim=dict(lead=15, tilt=0) if t['tip'] != 'bull' else dict(lead=3, tilt=0), sure_dk=round(s, 1), gerekce=gerekce, kaynak=sorted(set(k+kay))))
    enb = lambda s, l=BOY: max([d for d in l if d <= s] or [l[0]])
    L = h+2
    D1 = enb(min(uc-2*P1, 12)); D2 = enb(min(dip-2*P1-.2, 12)); V = o['kanal_hacmi']
    t = takim('bull', D1, min(.5, D1/8), L*.5+2 if D1 > D2 else L, 4)
    kanat = ['kanat'] + (['ara_kanat'] if o['ara_kanat_sayisi'] else [])
    if D1 > D2:
        ekle('kanal_kaba_ust', ['kanal'], t, 'kaba', .25*D1, .5*D1, P1, 'katmanli', 'Üst yarıda kanal en az %.1f mm; Ø%g sığar. Üstten alta inilir, kanadın altı dolu kaldığı için rijit durur.' % (uc, D1), ['P08', 'P11'], hacim=.55*V)
        t = takim('bull', D2, min(.5, D2/8), L, 4, 3. if L/D2 > 4 else 0.);      # derine giren takım konik (Efe, 22.12)
        ekle('kanal_kaba_alt', ['kanal'], t, 'kaba', .25*D2, .5*D2, P1, 'katmanli', 'Dipte kanal %.1f mm; iki yandaki pay düşülünce en büyük Ø%g girer.' % (dip, D2), ['P08'], hacim=.45*V)
    else: ekle('kanal_kaba', ['kanal'], t, 'kaba', .25*D1, .5*D1, P1, 'katmanli', 'Kanal en az %.1f mm; Ø%g sığar.' % (dip, D1), ['P08', 'P11'], hacim=V)
    # konik küre: uç çapı dipte, gövdesi yukarıda sığmalı
    sig = [d for d in BOY if d <= dip-2*P2-.2 and d+2*h*math.tan(math.radians(KON)) <= uc-2*P2]; Dk = max(sig or [BOY[0]]); k = takim('konik_kure', Dk, Dk/2, L, 4 if Dk >= 3 else 2, KON); ad = lambda R, e: 2*math.sqrt(2*R*e)
    Ak, Ag, Ad, Ae = o['alan_kanat'], o['alan_gobek'], o['alan_dolgu'], o['alan_kenar']
    ekle('kanat_yari_finis', kanat+['kanat_kenari'], k, 'yari_finis', P1-P2, min(ad(Dk/2, tepe*6), .25*Dk), P2, 'nokta', 'Kanatta %.1f mm eşit pay bırakır; finişte yük sabit kalır.' % P2, ['P01', 'P07'], alan=Ak+Ae)
    ekle('gobek_yari_finis', ['gobek'], k, 'yari_finis', P1-P2, min(ad(Dk/2, tepe*6), .25*Dk), P2, 'nokta', 'Tabandaki kaba payı %.1f mm kalana kadar alınır.' % P2, ['P07'], alan=Ag)
    rk = o['kok_radyusu']
    if rk:
        Df = max([d for d in [.5, .6, .8]+BOY if d/2 <= rk] or [.5]); f = k if Df >= Dk else takim('konik_kure', Df, Df/2, L, 2, 5. if L/Df > 10 else KON); Dc = f['D']; ps = math.ceil(round((P1-P2)/(.15*Dc), 6))
        ekle('dolgu_yari_finis', ['kok_dolgu'], f, 'yari_finis', (P1-P2)/ps, min(ad(Dc/2, tepe*6), .25*Dc), P2, 'nokta', 'Kökte kaba takımın giremediği malzeme %d pasoda alınır; bu yapılmazsa son finiş takımı aşırı yüklenir.' % ps, ['P07'], alan=Ad, paso=ps)
    ekle('kanat_finis', kanat, k, 'finis', P2, ad(Dk/2, tepe), 0., 'nokta', 'Konik gövde ince uçtan daha rijittir. Yan adım, %.1f µm tepe yüksekliğine göre hesaplandı.' % (tepe*1000), ['P01', 'P05'], alan=Ak)
    ekle('kenar_finis', ['kanat_kenari'], k, 'finis', P2, ad(Dk/2, tepe), 0., 'nokta', 'Giriş ve çıkış kenarı kanatla aynı takımla, takım değiştirmeden bitirilir.', ['P01'], alan=Ae)
    ekle('gobek_finis', ['gobek'], k, 'finis', P2, ad(Dk/2, tepe), 0., 'nokta', 'Kanatlar bittikten sonra taban işlenir.', ['P01'], alan=Ag)
    if rk: ekle('dolgu_finis', ['kok_dolgu'], f, 'finis', P2, ad(Dc/2, tepe), 0., 'nokta', 'Kök radyüsü %.2f mm; küre yarıçapı bundan büyük olamaz. Kök en son işlenir.' % rk, ['P01'], alan=Ad)
    return dict(surum=1, parca=parca, malzeme=malzeme, tezgah=tez, hedef_Ra=Ra, olcu=o, stok=dict(tip='on_tornalanmis', aciklama='Dış profil, uç yüzeyi ve delik önceden tornalanır.'),
                baglama=dict(tip='merkez_civata', aciklama='Merkez delikten cıvata ile plakaya, konum pimi ile (P17). İşlem boyunca tek bağlama.', kaynak=['P17']), takimlar=tk, islemler=op, toplam_kesme_dk=round(sum(q['sure_dk'] for q in op), 1),
                uyari=['Süreler yalnız kesme süresidir; boş hareket ve takım değişimi yoktur.', 'Kesme değerleri yayımlanmış kaynaktandır, tezgâhta denenmemiştir.'], uretici='kural')


if __name__ == '__main__': print(json.dumps(planla(json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]) if len(sys.argv) > 5 else 1.6), ensure_ascii=False, indent=1))
