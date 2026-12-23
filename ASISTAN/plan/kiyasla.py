"""Planları aynı ölçüyle karşılaştırır: denetim sonucu ve aynı formülle hesaplanan kesme süresi. Kullanım: kiyasla.py plan1.json plan2.json ..."""
import json, sys
import denetle as d


def sure(p):
    o = p['olcu']; A = dict(kanat=o['alan_kanat'], gobek=o['alan_gobek'], kok_dolgu=o['alan_dolgu'], kanat_kenari=o['alan_kenar'], ara_kanat=0); kb = [q for q in p['islemler'] if q['sinif'] == 'kaba']; pay = {len(kb): 1/max(1, len(kb))}
    T = []
    for q in p['islemler']:
        if q['sinif'] == 'kaba': w = (.55 if q['tip'].endswith('_ust') else .45) if len(kb) == 2 else pay[len(kb)]; T.append(o['kanal_hacmi']*w/(q['ap']*q['ae']*q['vf']))
        else: T.append((q.get('paso') or 1)*sum(A.get(h, 0) for h in q['hedef'])/(q['ae']*q['vf']))
    return T


if __name__ == '__main__':
    for y in sys.argv[1:]:
        p = json.load(open(y)); S = d.denetle(p); z = d.ozet(S); T = sure(p) if not any(q.get('ae') is None for q in p['islemler']) else []
        print('%-34s %-6s geçti %3d uyarı %2d kaldı %2d  kesme %.0f dk  işlem %d  takım %d' % (y.split('/')[-1], p['malzeme'], z['gecti'], z['uyari'], z['kaldi'], sum(T), len(T), len(p['takimlar'])))
