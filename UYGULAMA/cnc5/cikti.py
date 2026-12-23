"""Takim yolu ciktisi: tezgahtan bagimsiz APT benzeri CL dosyasi ve islem tablosu."""
import csv


def cl_yaz(yol, plan, ad):
    with open(yol, 'w', encoding='utf-8') as f:
        f.write('$$ %s - DENEME CIKTISI. Postprocessor, baglama ve tezgah kontrolu yapilmadan KESIMDE KULLANILMAZ.\n' % ad)
        f.write('$$ Koordinatlar STL koordinatinda, mm. GOTO takim ucu; TLAXIS takim ekseni.\nUNITS/MM\n')
        for i, I in enumerate(plan.islemler, 1):
            a = I.eksen
            f.write('TOOL PATH/OP%02d %s,TOOL,%s\nTLAXIS/%.6f,%.6f,%.6f\nLOADTL/%d\nCUTTER/%.3f,%.3f\nSPINDL/RPM,%d,CLW\n' % (
                i, I.tur, I.takim.ad, *a, i, I.takim.d, I.takim.r if I.takim.kure else 0, I.devir))
            son = None
            for p, k in zip(I.yol, I.k):
                if k != son:
                    f.write('RAPID\n' if k == 0 else 'FEDRAT/MMPM,%d\n' % {1: I.ilerleme, 2: .5 * I.ilerleme, 3: 1500, 4: I.ilerleme}[int(k)]); son = k
                elif k == 0:
                    f.write('RAPID\n')
                f.write('GOTO/%.4f,%.4f,%.4f\n' % tuple(p))
            f.write('END-OF-PATH\n')


def tablo_yaz(yol, plan):
    with open(yol, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['No', 'İşlem', 'Takım', 'Yön', 'Devir', 'İlerleme mm/dk', 'vc m/dk', 'SFM', 'fz mm', 'ap mm', 'ae mm', 'Süre dk', 'Alınan hacim mm3'])
        for i, I in enumerate(plan.islemler, 1):
            w.writerow([i, I.tur, I.takim.ad, I.yon, I.devir, I.ilerleme] + [('%.*f' % (d, v)).replace('.', ',') for v, d in
                       [(I.vc, 1), (I.vc * 3.28084, 0), (I.fz, 3), (I.ap, 2), (I.ae, 2), (I.sure, 1), (I.hacim, 0)]])
