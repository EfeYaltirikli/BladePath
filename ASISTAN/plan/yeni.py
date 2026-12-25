"""Measured part -> plan in the new process (surec='tek_takim', YOL/surec.py). Used by the local model experiments."""
import math, os, sys
B = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [B]; sys.path.append(os.path.join(B, '..', '..', 'YOL'))
import planla as pl, surec


def sure(p):
    """Cutting time estimate per item, minutes. Areas and volume from the measured part; no air moves, no tool change."""
    o = p['olcu']; A = dict(kanat_yari_finis=o['alan_kanat']+o['alan_kenar'], kanat_finis=o['alan_kanat']+o['alan_kenar'], gobek_yari_finis=o['alan_gobek'], dolgu_yari_finis=o['alan_dolgu'], kok_gobek_finis=o['alan_dolgu']+o['alan_gobek'])
    for q in p['islemler']: q['sure_dk'] = round(o['kanal_hacmi']/(q['ap']*q['ae']*q['vf']) if q['tip'] == 'paket' else (q.get('paso') or 1)*A.get(q['tip'], 0)/(q['ae']*q['vf']), 1)
    p['toplam_kesme_dk'] = round(sum(q['sure_dk'] for q in p['islemler']), 1); return p


def plan(o, malzeme, tez, parca, Ra=1.6, stock=1.016): return sure(surec.convert(pl.planla(o, malzeme, tez, parca, Ra), stock))
