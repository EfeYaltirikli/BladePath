"""How the ball meets the blade: angle between tool axis and blade surface. 0 = tool lies along the blade (cuts with the cheek), 90 = stands on its tip.
Usage: lean.py <name>.yol.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
import alan, kanal, zones


def lean(yj):
    j = json.load(open(yj)); d = np.load(yj.replace('.json', '.npz')); a = alan.yukle(paths.mesh(j)); r = []; P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ORTAK', 'plan', j['parca']+'.plan.json'))); ch = kanal.Kanal(a, j['simetri']); half = P['olcu']['ara_kanat_sayisi'] > 0
    for i in j['islemler']:
        t = j['takimlar'][i['takim']]
        if t['tip'] == 'bull' or i['tip'] in ('kanat_ucu', 'gobek_finis', 'gobek_yari_finis'): continue
        k = (d['op'] == i['no']) & (d['tur'] == 1); R = t['R']; E = d['eks'][k]; C = d['uc'][k]+E*R; D, Q, I = a.yakin(C); y = np.isin(a.et(I), ['kanat', 'ara_kanat']) & (D < R+i['pay']+.02)
        if not y.any(): continue
        b = np.degrees(np.arcsin(np.clip((E[y]*(C[y]-Q[y])).sum(1)/D[y], -1, 1))); r.append(dict(no=i['no'], tool=i['takim'], median=round(float(np.median(b)), 1), p95=round(float(np.percentile(b, 95)), 1), over_30=round(100*float((b > 30).mean()), 1), speed=round(100*float(np.median(np.cos(np.radians(b)))), 0)))
        f = a.et(I); y2 = np.isin(f, ['kanat', 'ara_kanat', 'kanat_kenari']) & (D < R+i['pay']+.02); b2 = np.degrees(np.arcsin(np.clip((E[y2]*(C[y2]-Q[y2])).sum(1)/D[y2], -1, 1))); ed = f[y2] == 'kanat_kenari'; r[-1]['zones'] = []
        for z in zones.for_op(P, i['no']) or [dict(side='both', h=[0, 100], m=[0, 100], deg=list(zones.DEFAULT))]:
            h, m, sd = zones.where(ch, Q[y2], half, C[y2]-Q[y2]); u = (h >= z['h'][0]) & (h <= z['h'][1]) & (m >= z['m'][0]) & (m <= z['m'][1]) & {'both': ed | ~ed, 'edges': ed, 'concave': (sd < 0) & ~ed, 'convex': (sd > 0) & ~ed}[z['side']]; q = b2[u]
            r[-1]['zones'].append(dict(z, points=int(u.sum()), inside=round(100*float(((q >= z['deg'][0]-1) & (q <= z['deg'][1]+1)).mean()), 1) if len(q) else None, median=round(float(np.median(q)), 1) if len(q) else None))
    json.dump(r, open(yj[:-9]+'.lean.json', 'w'), indent=1); return r


if __name__ == '__main__':
    for q in lean(sys.argv[1]): print('%(no)d %(tool)s: tool-to-blade angle median %(median)s deg, 95%% below %(p95)s; steeper than 30 deg: %(over_30)s%% of points; cutting speed %(speed)d%% of nominal' % q); [print('     zone %s, height %s%%, flow %s%%, wanted %s deg: %s%% inside, median %s' % (z['side'], z['h'], z['m'], z['deg'], z['inside'], z['median'])) for z in q['zones']]
