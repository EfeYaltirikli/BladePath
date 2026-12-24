"""yol.npz -> G kodu (takım ucu programlanır, TCP/RTCP açık, döner eksen açılarıyla).
Kullanım: gkod.py <ad>.yol.json <tezgah> [--kopya 1]     Çıktı: <ad>_<tezgah>_<no>.<uzantı> + <ad>_<tezgah>.gkod.json
UYARI: çıktı tezgâhta denenmemiştir. Her dosya, silinene kadar programı durduran bir kilit bloğuyla başlar."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import datum
import kinematik as K
import surec
from yol import slerp, birim

DON_ENB, SAPMA = 5.0, .002       # kesme bloğunda en çok döner eksen adımı (derece); eksen enterpolasyonunun yön sapması x ağız boyu (mm)


def ara_nokta(U, A, F, T, O, tez, Lk):
    """Kumanda A ve C'yi DOĞRUSAL, doğrulanan yol ekseni büyük çemberde (slerp) gezdirir. Fark sınırı aşan blok bölünür."""
    for tur in range(25):
        a, c, ok = K.eklem(A, tez); w = K.ileri((a[1:]+a[:-1])/2, (c[1:]+c[:-1])/2, tez['tip']); h = birim(A[1:]+A[:-1]); sp = np.linalg.norm(w-h, axis=1)
        dik = (np.hypot(A[1:, 0], A[1:, 1]) < 1e-4) | (np.hypot(A[:-1, 0], A[:-1, 1]) < 1e-4); L = np.where(T[1:] == 1, Lk, 60.); sin = np.where(T[1:] == 1, SAPMA, .05); dn = np.maximum(abs(np.diff(a)), abs(np.diff(c)))
        b = ~dik & ((sp*L > sin) | (dn > np.where(T[1:] == 1, DON_ENB, np.where(T[1:] == 2, 8., 1e9))))
        if not b.any(): break
        i = np.flatnonzero(b)+1; U, A, F, T, O = np.insert(U, i, (U[i]+U[i-1])/2, 0), np.insert(A, i, slerp(A[i-1], A[i], np.full(len(i), .5)), 0), np.insert(F, i, F[i]), np.insert(T, i, T[i]), np.insert(O, i, O[i])
    else: raise RuntimeError('eksen sapması bölmeyle giderilemedi (%d blok)' % b.sum())
    return U, A, F, T, O, a, c, ok


class Yaz:
    def __init__(s, kum, ad, t, i, malz): s.k, s.l, s.n, s.son = kum, [], 0, {}; s.ad, s.t, s.i, s.m = ad, t, i, malz

    def e(s, x):
        s.l.append(('%d %s' % (s.n, x)) if s.k == 'heidenhain' else x); s.n += 1

    def bas(s, E):
        a, c = E; t, i = s.t, s.i; nt = '%s T%s D%g R%g konik %g boy %g, %s' % (i['tip'], i['takim'][1:], t['D'], t['R'], t['koniklik'], t['h_tutucu'], s.m)
        if s.k == 'heidenhain':
            for x in ['BEGIN PGM %s MM' % s.ad, '; %s' % nt, '; DENENMEMIS PROGRAM. Tezgah yonleri, sifir, takim boyu onaylanmadan CALISTIRMA', *('; '+q for q in s.sifir), 'M0 ; KILIT: onaydan sonra bu satir silinir', 'M129', 'TOOL CALL %s Z S%d' % (i['takim'][1:], i['n']), 'L Z+0 R0 FMAX M91', 'M3', 'L %s%s C%s R0 FMAX' % (s.eg, s.s(a), s.s(c)), 'FUNCTION TCPM F TCP AXIS POS PATHCTRL AXIS REFPNT TIP-TIP', 'M8']: s.e(x)
        elif s.k == 'siemens':
            for x in ['; %s' % s.ad, '; %s' % nt, '; DENENMEMIS PROGRAM. Tezgah yonleri, sifir, takim boyu onaylanmadan CALISTIRMA', *('; '+q for q in s.sifir), 'M0 ; KILIT: onaydan sonra bu satir silinir', 'G17 G71 G90 G94 G40', 'TRAFOOF', 'SUPA G0 Z0 D0', 'T%s' % i['takim'][1:], 'M6', 'D1', 'S%d M3' % i['n'], 'G54', 'G0 %s=%s C=%s' % (s.eg, s.s(a), s.s(c)), 'TRAORI', 'G54', 'ORIWKS', 'ORIAXES', 'M8']: s.e(x)
        else:
            for x in ['%', 'O%04d (%s)' % (i['no'], s.ad), '(%s)' % nt.replace('(', '').replace(')', '').upper(), '(DENENMEMIS PROGRAM. TEZGAH YONLERI, SIFIR, TAKIM BOYU ONAYLANMADAN CALISTIRMA)', *('('+q.replace('(', '').replace(')', '').upper()+')' for q in s.sifir), 'M0 (KILIT: ONAYDAN SONRA BU SATIR SILINIR)', 'G90 G21 G94 G17 G40 G49 G80', 'G91 G28 Z0', 'G90', 'T%s M6' % i['takim'][1:], 'S%d M3' % i['n'], 'M8', 'G54', 'G0 %s%s C%s' % (s.eg, s.s(a), s.s(c)), 'G43.4 H%s' % i['takim'][1:]]: s.e(x)

    def s(s, v): v = round(float(v), 4)+0.; return ('%+.4f' if s.k == 'heidenhain' else '%.4f') % v

    def sat(s, p, a, c, f):
        """tek blok; yalnız değişen sözcükler"""
        w = []
        for ad, v in zip(('X', 'Y', 'Z', s.eg, 'C'), (*p, a, c)):
            q = s.s(v)
            if s.son.get(ad) != q: w.append(ad+('=' if s.k == 'siemens' and ad in (s.eg, 'C') else '')+q); s.son[ad] = q
        if not w: return
        fs = 'MAX' if f == 0 else '%d' % max(1, round(f)); g = 'G0' if f == 0 else 'G1'
        if s.k == 'heidenhain': fw = (' F'+fs) if (f == 0 or s.son.get('F') != fs) else ''; s.son['F'] = fs if f else None; s.e('L '+' '.join(w)+(' R0' if s.son.get('ilk') is None else '')+fw); s.son['ilk'] = 1
        else:
            r = ([g] if s.son.get('G') != g else [])+w; s.son['G'] = g
            if f and s.son.get('F') != fs: r.append('F'+fs); s.son['F'] = fs
            s.e(' '.join(r))

    def bas_v(s):
        """Siemens, yön vektörüyle: kumanda kendi döner eksenlerini hesaplar; ORIVECT büyük çember gider (doğrulanan yolun aynısı)"""
        t, i = s.t, s.i; nt = '%s T%s D%g R%g taper %g stickout %g mm' % (i['tip'], i['takim'][1:], t['D'], t['R'], t['koniklik'], t['h_tutucu'])
        for x in ['; %s' % s.ad, '; %s' % nt, '; UNPROVEN PROGRAM. Do not run before work offset, tool length, axis limits and start position are approved', *('; '+q for q in s.sifir), 'M0 ; LOCK: delete this line only after approval', 'G17 G71 G90 G94 G40', 'TRAFOOF', 'T%s' % i['takim'][1:], 'M6', 'D1', 'S%d M3' % i['n'], '; START: part axis parallel to the spindle, tool at least 100 mm in front of the part', 'M0', 'TRAORI', 'G54', 'ORIWKS', 'ORIVECT', 'M8']: s.e(x)

    def sat_v(s, p, a, f):
        w = ['%s%.4f' % (q, round(float(v), 4)+0.) for q, v in zip('XYZ', p)]+['%s=%.7f' % (q, round(float(v), 7)+0.) for q, v in zip(('A3', 'B3', 'C3'), a)]; g = 'G0' if f == 0 else 'G1'; r = ([g] if s.son.get('G') != g else [])+w; s.son['G'] = g
        if f: q = '%d' % max(1, round(f)); r += ['F'+q] if s.son.get('F') != q else []; s.son['F'] = q
        s.e(' '.join(r))

    def son_v(s):
        for x in ['M9', 'TRAFOOF', 'M5', 'M30']: s.e(x)

    def son_(s):
        for x in {'heidenhain': ['FUNCTION RESET TCPM', 'M9', 'L Z+0 R0 FMAX M91', 'M5', 'M30', 'END PGM %s MM' % s.ad], 'siemens': ['TRAFOOF', 'M9', 'SUPA G0 Z0 D0', 'M5', 'M30'], 'fanuc': ['G49', 'M9', 'G91 G28 Z0', 'G90', 'M5', 'M30', '%']}[s.k]: s.e(x)


def feeds(j):
    """no G-code from a path whose feed does not match its rpm, teeth and feed per tooth"""
    if any('fz' not in i or 'vf' not in i for i in j['islemler']): raise ValueError('This toolpath was made by an older version and its feed cannot be checked. Generate the toolpath again.')
    surec.check_feeds(dict(takimlar=[dict(id=t, z=next((i['z'] for i in j['islemler'] if i['takim'] == t), None) or 2) for t in j['takimlar']], islemler=j['islemler']))


def yaz(yj, tezgah, kopya=None):
    j = json.load(open(yj)); feeds(j); d = np.load(yj.replace('.json', '.npz')); tez = K.TEZGAH[tezgah]; S = j['simetri']; ad0 = os.path.basename(yj).replace('.yol.json', ''); kl = os.path.dirname(os.path.abspath(yj)); rap = dict(tezgah=tezgah, kumanda=tez['kumanda'], tip=tez['tip'], dosyalar=[]); top = 0
    g54 = datum.load(j['parca']); fa = -np.radians(g54['ang']); Rz = np.array([[np.cos(fa), -np.sin(fa), 0], [np.sin(fa), np.cos(fa), 0], [0, 0, 1]]); d = {q: d[q] for q in d.files}; d['uc'], d['eks'] = (d['uc']-[0, 0, g54['z']]) @ Rz.T, d['eks'] @ Rz.T; V = np.load(paths.mesh(j))['V'][:, 2]; sifir = datum.text(g54, float(np.ptp(V))); rap['g54'] = g54
    for i in j['islemler']:
        k = d['op'] == i['no']; t = j['takimlar'][i['takim']]; y = Yaz(tez['kumanda'], '%s_%d' % (ad0, i['no']), t, i, ''); y.sifir = sifir; y.eg = 'A' if tez['tip'] == 'AC' else 'B'; sc = 0.; ilk = True; sure = 0.; enA, enC, kut = 0, 0, 180.; tamam = True; kop = range(S if kopya is None else kopya)
        if tez.get('vektor'):
            y.bas_v(); U, A, F = d['uc'][k], d['eks'][k], d['vf'][k]; L = np.linalg.norm(np.diff(U, axis=0), axis=1); sure = (L/np.where(F[1:] > 0, F[1:], tez['hizli'])).sum()*len(kop)
            for q in kop:
                f = 2*np.pi*q/S; R = np.array([[np.cos(f), -np.sin(f), 0], [np.sin(f), np.cos(f), 0], [0, 0, 1]]); V, B = U @ R.T, A @ R.T
                for n in range(len(V)): y.sat_v(V[n], B[n], F[n])
            y.son_v(); dos = '%s_%s_%d.mpf' % (ad0, tezgah, i['no']); open(os.path.join(kl, dos), 'w', encoding='ascii').write('\n'.join(y.l)+'\n'); rap['dosyalar'].append(dict(no=i['no'], dosya=dos, blok=len(y.l), sure_dk=round(float(sure), 1), en_cok_egim=round(float(np.degrees(np.arccos(A[:, 2].min()))), 1))); top += sure; continue
        for q in kop:
            f = 2*np.pi*q/S; R = np.array([[np.cos(f), -np.sin(f), 0], [np.sin(f), np.cos(f), 0], [0, 0, 1]]); U, A, F, T, O, a, c, ok = ara_nokta(d['uc'][k] @ R.T, d['eks'][k] @ R.T, d['vf'][k], d['tur'][k], d['op'][k], tez, t['h_kesici']); tamam &= ok
            c = c+360*np.round((sc-c[0])/360) if not ilk else c-360*np.round(c[0]/360)
            if ilk: y.bas((a[0], c[0])); ilk = False
            for n in range(len(U)): y.sat(U[n], a[n], c[n], F[n])
            sc = c[-1]; L = np.linalg.norm(np.diff(U, axis=0), axis=1); da, dc = abs(np.diff(a)), abs(np.diff(c)); hz = np.where(F[1:] > 0, F[1:], tez['hizli']); sure += np.maximum.reduce([L/hz, da/360/tez['hiz_a'], dc/360/tez['hiz_c']]).sum(); ke = T[1:] == 1; enA, enC = max(enA, da[ke].max()), max(enC, dc[ke].max()); kut = min(kut, abs(a[1:][ke]).min())
        y.son_(); dos = '%s_%s_%d.%s' % (ad0, tezgah, i['no'], {'heidenhain': 'h', 'siemens': 'mpf', 'fanuc': 'nc'}[tez['kumanda']]); open(os.path.join(kl, dos), 'w').write('\n'.join(y.l)+'\n')
        rap['dosyalar'].append(dict(no=i['no'], dosya=dos, blok=len(y.l), sure_dk=round(float(sure), 1), eksen_siniri_icinde=bool(tamam), kesmede_en_cok_donus=[round(float(enA), 2), round(float(enC), 2)], kesmede_en_az_egim=round(float(kut), 1))); top += sure
    rap['toplam_dk'] = round(float(top), 1); rap['isaret_olculdu'] = K.ISARET[tezgah] is not None; rap['uyari'] = 'Döner eksen işareti/sıfırı ve X/Y/Z strokları tezgâhta ölçülmedi; süre ivmesiz tahmindir.'; json.dump(rap, open(os.path.join(kl, '%s_%s.gkod.json' % (ad0, tezgah)), 'w'), ensure_ascii=False, indent=1); return rap


if __name__ == '__main__':
    a = sys.argv[1:]; r = yaz(a[0], a[1], int(a[a.index('--kopya')+1]) if '--kopya' in a else None)
    for q in r['dosyalar']: print(q)
    print('toplam', r['toplam_dk'], 'dk')
