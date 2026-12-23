"""Bilgi bankasını okur: kaynaklı kesme verisi, proses kuralları, tezgâhlar."""
import csv, json, os
KOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'KAYNAKLAR', 'ARASTIRMA_3')
AD = {'Ti64': 'Ti-6Al-4V', 'IN718': 'Inconel 718'}
# Kienzle katsayıları: Seco kataloğu (bkz. 02_kesme_verisi.md). Sehim yalnız büyüklük mertebesi için.
KC = {'Ti64': (1500., .24), 'IN718': (2530., .21)}


def _f(x):
    try: return float(x)
    except ValueError: return None


def kesme():
    R = []
    for r in csv.DictReader(open(os.path.join(KOK, '02_kesme_verisi.csv'), encoding='utf-8')):
        d = {k: _f(r[k]) for k in ('D_mm', 'z', 'vc_m_dk', 'vc_min', 'vc_max', 'fz_mm', 'fz_min', 'fz_max', 'ap_mm', 'ae_mm')}; d.update({k: r[k] for k in ('id', 'malzeme', 'islem', 'takim_tipi', 'okuma', 'kaynak')})
        d['yumusak'] = any(s in r['durum'] for s in ('HRB', 'tavlı', 'untreated'))
        v = [x for x in (d['vc_m_dk'], d['vc_min'], d['vc_max']) if x]; f = [x for x in (d['fz_mm'], d['fz_min'], d['fz_max']) if x]
        d.update(vc=(min(v), d['vc_m_dk'] or sum(v)/len(v), max(v)) if v else None, fz=(min(f), d['fz_mm'] or sum(f)/len(f), max(f)) if f else None); R.append(d)
    return R


def satirlar(malzeme, sinif):
    """sinif: kaba | yari_finis | finis. Yalnız özetten okunan kayıtlar kullanılmaz. Türbin parçası yaşlandırılmış (sert) kabul edilir;
    tavlı / yumuşak malzemede yapılmış Inconel deneyleri bu yüzden dışarıda kalır."""
    k = {'kaba': ('kaba',), 'yari_finis': ('yari_finis', 'finis', 'yanak'), 'finis': ('finis',)}[sinif]
    return [r for r in kesme() if r['malzeme'].startswith(AD[malzeme]) and r['islem'] in k and r['okuma'] != 'ozet' and not r['yumusak']]


def kurallar(): return {r['id']: r for r in json.load(open(os.path.join(KOK, '04_proses_kurallari.json'), encoding='utf-8'))}
def tezgah(ad): return next(t for t in json.load(open(os.path.join(KOK, '04_tezgahlar.json'), encoding='utf-8')) if t['id'] == ad)
def kaynak_idleri(): return {r['id'] for r in kesme()} | set(kurallar())
