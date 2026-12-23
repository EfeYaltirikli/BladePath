"""Path quality (not safety): is each finishing pass smooth, and how close to the hub does each tool stay clean?
Usage: quality.py <name>.yol.json [inch|mm]     Writes <name>.quality.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import alan
KINK, SIDE, EDGE = 15., 9., 25.          # limits (our choice, to be tuned on real cuts): path kink deg; tool turn deg/mm on blade sides / around edges and tips
BIN = .25                                # mm


def rate(yj):
    j = json.load(open(yj)); d = np.load(yj.replace('.json', '.npz')); ag = alan.yukle(paths.mesh(j)); et = ag.etiket[ag.Y]; hub = alan.Ag(ag.V, ag.F[et == 'gobek'], ag.Y[et == 'gobek'], ag.etiket); r = []
    for i in j['islemler']:
        if i['sinif'] != 'finis' or i['tip'] in ('kanat_ucu', 'dis_cap'): continue
        k = d['op'] == i['no']; t = j['takimlar'][i['takim']]; U, E, T = d['uc'][k], d['eks'][k], d['tur'][k]; C = U+E*t['R']; s = np.diff(C, axis=0); L = np.linalg.norm(s, axis=1); cut = T[1:] == 1; u = s/np.maximum(L, 1e-9)[:, None]
        kink = np.r_[0, np.degrees(np.arccos(np.clip((u[1:]*u[:-1]).sum(1), -1, 1)))*(cut[1:] & cut[:-1] & (L[1:] > .02) & (L[:-1] > .02))]; turn = np.degrees(np.arccos(np.clip((E[1:]*E[:-1]).sum(1), -1, 1)))/np.maximum(L, .05)*cut; _, Q, I = ag.yakin(C[1:]); f = ag.et(I); h = np.abs(hub.yakin(Q)[0]); side = np.isin(f, ['kanat', 'ara_kanat', 'kok_dolgu', 'gobek']); stop = np.r_[(T[1:-1] == 1) & (T[2:] == 2), False] & side
        bk, bt, bs = kink > KINK, turn > np.where(side, SIDE, EDGE), stop; bad = (bk | bt | bs) & cut; q = dict(no=i['no'], op=i['tip'], tool=i['takim'], length_mm=round(float(L[cut].sum())), rough_mm=round(float(L[bad].sum()), 1), rough_percent=round(100*float(L[bad].sum()/max(L[cut].sum(), 1e-9)), 2), kinks=int((bk & cut).sum()), tool_swings=int((bt & cut).sum()), breaks=int(bs.sum()), worst_turn_side=round(float(turn[side].max(initial=0)), 1), worst_kink=round(float(kink.max()), 1))
        if i['tip'] == 'kanat_finis':                                                  # blade sides only: lowest height above the hub down to which every 0.25 mm band is clean
            m = cut & np.isin(f, ['kanat', 'ara_kanat']); b = (h/BIN).astype(int); n = b[m].max()+1; tot, ba = np.bincount(b[m], L[m], n), np.bincount(b[m], L[m]*bad[m], n); ok = ba <= .01*tot+1e-9; low = int(np.flatnonzero(tot > 0)[0]); c = n-1
            q['bands'] = [[round(x*BIN, 2), round(100*float(ba[x]/tot[x]), 1)] for x in range(n) if tot[x] > 0 and not ok[x]]; bad_b = np.flatnonzero(~ok & (tot > 0)); q.update(reaches_mm=round(low*BIN, 2), clean_down_to_mm=round((bad_b.max()+1)*BIN, 2) if len(bad_b) else round(low*BIN, 2), blade_height_mm=round(n*BIN, 2))
        r.append(q)
    return r


def text(r, inch=True):
    u = (lambda v: '%.3f in' % (v/25.4)) if inch else (lambda v: '%.2f mm' % v); o = []
    for q in r:
        s = '%d %s (%s): %.1f%% uneven' % (q['no'], q['op'], q['tool'], q['rough_percent'])
        if 'reaches_mm' in q: s += '. Clean everywhere it cuts, down to %s above the hub' % u(q['reaches_mm']) if not q['bands'] else '. Uneven bands at %s above the hub' % ', '.join(sorted({u(x) for x, _ in q['bands']})[:8])
        o.append(s+'. Kinks %d, tool swings %d, stops on the surface %d.' % (q['kinks'], q['tool_swings'], q['breaks']))
    return o


if __name__ == '__main__': r = rate(sys.argv[1]); json.dump(r, open(sys.argv[1][:-9]+'.quality.json', 'w'), indent=1); print('\n'.join(text(r, 'mm' not in sys.argv)))
