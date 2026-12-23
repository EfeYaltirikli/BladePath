"""Bütün üretilen parçalar için tanıma → ölçüm → plan → denetim. Çıktı: ASISTAN/veri/planlar.jsonl
tanı aşaması (.venv_step): toplu.py tani <parça klasörü> <geçici> <kalan> <bölen>;  plan aşaması (.venv): toplu.py plan <parça klasörü> <geçici> <çıktı>"""
import glob, json, os, sys
B = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [B, os.path.join(B, '..', 'tanima')]
if sys.argv[1] == 'tani':
    import tani, numpy as np; k, g, i, n = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    for y in sorted(glob.glob(k+'/*.npz'))[i::n]:
        a = os.path.basename(y)[:-4]; c = os.path.join(g, a+'.npz')
        if not os.path.exists(c):
            try: np.savez_compressed(c, **tani.tani(os.path.join(B, '../tanima/model.pkl'), y[:-4]+'.step'))
            except Exception as h: print('HATA', a, h, flush=True)
else:
    import numpy as np, olcum, planla, denetle; k, g, c = sys.argv[2:5]; E = dict(N=[], ara=[], rf=[], delik=[], cap=[]); n = dict(ok=0, kaldi=0, olcu=0); neden = {}
    with open(c, 'w') as f:
        for y in sorted(glob.glob(g+'/*.npz')):
            a = os.path.basename(y)[:-4]; q = json.load(open(os.path.join(k, a+'.json')))['param']
            try: o = olcum.olc(dict(np.load(y)))
            except Exception as h: n['olcu'] += 1; print('ÖLÇÜ', a, h); continue
            E['N'].append(o['kanat_sayisi'] == q['N']); E['ara'].append(o['ara_kanat_sayisi'] == (q['N'] if q.get('ara') else 0)); E['cap'].append(abs(o['dis_cap']/2/q['R2']-1)); E['delik'].append(abs(o['delik_cap']/2/q['rb']-1))
            if q['rf'] and o['kok_radyusu']: E['rf'].append(o['kok_radyusu']/q['rf']-1)
            for m in ('Ti64', 'IN718'):
                p = planla.planla(o, m, 'hermle_c22', a); s = denetle.denetle(p); z = denetle.ozet(s); n['ok' if not z['kaldi'] else 'kaldi'] += 1
                for x in {(x['kod'], x['aciklama'][:45]) for x in s if x['durum'] == 'kaldi'}: neden[x] = neden.get(x, 0)+1
                f.write(json.dumps(dict(plan=p, denetim=z, sorun=[x for x in s if x['durum'] != 'gecti']), ensure_ascii=False)+'\n')
    print(n); print('kanat sayısı doğru %%%.1f, ara kanat doğru %%%.1f, çap hatası en çok %%%.2f, delik en çok %%%.2f, kök radyüsü hatası ortanca %%%.1f, en kötü %%5: %%%.1f' % (100*np.mean(E['N']), 100*np.mean(E['ara']), 100*max(E['cap']), 100*max(E['delik']), 100*np.median(np.abs(E['rf'])), 100*np.percentile(np.abs(E['rf']), 95)))
    for x, v in sorted(neden.items(), key=lambda t: -t[1])[:8]: print('  ', v, x)
