"""STEP -> checked part + machining plan.  Usage: new_part.py <file.step> <name> <Ti64|IN718> <machine> [stock mm]
Prints progress; last line is JSON. Exit code 3 = part refused with a plain reason."""
import json, os, subprocess, sys
import numpy as np
import paths
sys.path[:0] = [paths.YOL, os.path.join(paths.ROOT, 'ASISTAN', 'plan')]


class Refused(Exception): pass


DMAX = 600                                             # mm, largest blisk diameter in the go-Mill 600 data sheet (gfms.com)


def check_wheel(name, o):
    """geometry gates that do not trust the recognition"""
    import alan, kanal
    ag = alan.yukle(os.path.join(paths.DATA, name+'.ag.npz')); S, warn = o['kanat_sayisi'], []
    if ag.acik_kenar > 60: raise Refused('The surface mesh is not closed (%d open edges). Repair the solid in CAD and export again.' % ag.acik_kenar)
    if ag.acik_kenar: warn.append('The surface mesh has %d tiny open edges.' % ag.acik_kenar)
    if S < 3: raise Refused('Fewer than 3 open blades found. Closed impellers (with a shroud) and parts without blades are not supported.')
    if o['ara_kanat_sayisi'] not in (0, S): raise Refused('%d main blades but %d splitters. Only one splitter per blade is supported.' % (S, o['ara_kanat_sayisi']))
    if not 15 <= o['dis_cap'] <= DMAX: raise Refused('Outer diameter %.1f mm (%.2f in) is outside the supported 15-%d mm (0.6-%.1f in). %d mm is the largest wheel the Liechti go-Mill 600 takes.' % (o['dis_cap'], o['dis_cap']/25.4, DMAX, DMAX/25.4, DMAX))
    if o['dis_cap'] > 150: warn.append('Large wheel: the toolpath can take an hour or more to calculate. So far only one test wheel of this size was calculated and checked.')
    if not o['delik_cap']: o['delik_cap'] = 0.; warn.append('No centre bore: the expanding mandrel does not fit. The path is calculated with a plain support under the wheel; plan the clamping yourself.')
    V = ag.T[np.isin(ag.etiket[ag.Y], ['kanat', 'kanat_kenari', 'kanat_ucu', 'kok_dolgu'])].reshape(-1, 3); V = V[np.random.default_rng(0).permutation(len(V))[:20000]]; e, tilt, off, left = pattern(ag, V, S)
    if e > .03 and left < .25: raise Refused('The blades are drawn around an axis that does not match the hub axis (tilt %.2f degrees, offset %.3f mm / %.4f in), so they are not at equal positions. Correct the blade pattern axis in CAD and export again.' % (tilt, off, off/25.4))
    if e > .03: raise Refused('The blades are not evenly spaced or not identical: turning the part by one blade (%d blades) leaves %.3f mm difference.' % (S, e))
    try: import uzat; uzat.uzat(ag, 1.)
    except Exception: raise Refused('The solid has badly formed tiny faces that could not be cleaned (usually at the root fillets). Simplify or rebuild the fillets in CAD and export again.')
    try: k = kanal.Kanal(ag, S)
    except Exception: raise Refused('Hub and blade tip curves could not be found. The faces were probably recognised wrongly; look at the colours.')
    m = np.linspace(.15, .9, 24); f = np.linspace(.08, .92, 13)*k.p; M, F = np.meshgrid(m, f, indexing='ij'); h = k.boy(M); g = np.full(M.shape, 9.)
    for t in np.linspace(.03, .35, 12)*o['dis_cap']/2: g = np.minimum(g, ag.yakin(k.X(M, F, 1+t/h).reshape(-1, 3))[0].reshape(M.shape))
    if (g < 0).mean() > .15: raise Refused('The channels are covered (closed impeller with a shroud). Only open wheels are supported.')
    if k.yuk[(k._M > .1) & (k._M < .9)].min() < .5: raise Refused('Blade height is almost zero in places; hub and tip were not recognised correctly.')
    return warn


def pattern(ag, V, S):
    """turn the part by one blade: largest difference, tilt (deg) and offset (mm) of the blade pattern axis against the hub axis, difference left without them"""
    c, s = np.cos(2*np.pi/S), np.sin(2*np.pi/S); M = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); Q = V @ M.T; d, _, I = ag.yakin(Q); n = ag.yn[I]; A = np.c_[n, np.cross(Q, n)]; k = np.ones(len(d), bool)
    for _ in range(4): x = np.linalg.lstsq(A[k], -d[k], rcond=None)[0]; r = np.abs(d+A @ x); k = r <= np.percentile(r, 95)
    B = (np.eye(3)-M)[:2, :2]; f = lambda v: float(np.hypot(*np.linalg.solve(B, v))); return float(np.percentile(np.abs(d), 99.5)), np.degrees(f(x[3:5])), f(x[:2]), float(np.percentile(r, 95)/max(np.percentile(np.abs(d), 95), 1e-9))


def build(step, name, mat, machine, stock=1.016):
    say = lambda t: print(t, flush=True); r = subprocess.Popen([paths.python(True), os.path.join(paths.YOL, 'import_step.py'), os.path.abspath(step), name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', cwd=paths.YOL); i, tail = {}, ['no message']
    for q in r.stdout:
        if q.startswith('@ '): say(q[2:].strip())
        elif q.startswith('{'): i = json.loads(q)
        elif q.strip(): tail.append(q.strip())
    r.wait()
    if 'error' in i: raise Refused(i['error'])
    if r.returncode or not i.get('ok'): raise RuntimeError('STEP import stopped: '+tail[-1][:300])
    import olcum, planla, bilgi
    import alan, heal, label; f = os.path.join(paths.DATA, name+'.ag.npz'); a = dict(np.load(f)); cleaned = False
    if not heal.usable(alan.Ag(a['V'], a['F'], a['Y'], a['etiket'])):
        say('Cleaning needle-thin triangles'); h = heal.heal(a['V'], a['F'], a['Y'], a['etiket'])
        if h: cleaned = True; a.update(V=h[0], F=h[1], Y=h[2]); np.savez_compressed(f, **a)
    say('Naming the faces: hub, blades, edges, tips, fillets'); i['confidence'] = round(label.relabel(os.path.join(paths.DATA, name+'.ag.npz'), os.path.join(paths.DATA, name+'.tani.npz')), 3)
    say('Measuring blades and channels')
    try: o = olcum.olc(dict(np.load(os.path.join(paths.DATA, name+'.tani.npz'))))
    except Exception: raise Refused('Blades could not be measured. The part is probably not an open bladed wheel, or its faces were not recognised (confidence %d%%).' % round(100*i['confidence']))
    say('Checking that the part is supported'); warn = check_wheel(name, o)
    if i['confidence'] < .75: warn.append('Recognition is only %d%% sure. Check the coloured faces before you trust the path.' % round(100*i['confidence']))
    if not i.get('valid', True): warn.append('CAD reports small geometry errors in this solid. The surface is closed, so it can be used; check the picture.')
    sharp = not o['kok_radyusu']
    if sharp: o['kok_radyusu'] = rk = round(float(np.clip(.06*o['kanat_yuksekligi_max'], .4, 1.5)), 2); o['alan_dolgu'] = round(1.57*rk*o['alan_kanat']/o['kanat_yuksekligi_max'], 1)
    if sharp: warn.append('No root fillet found: the blade meets the hub in a sharp corner. A ball cannot cut that, so a radius of about %.2f mm (%.3f in) stays there.' % (rk, rk/25.4))
    say('Planning tools and operations'); 
    try: base = bilgi.tezgah(machine)['id']
    except StopIteration: base = 'hermle_c22'                                          # generic machine: spindle limit of a small 5-axis
    p = planla.planla(o, mat, base, name); p['tezgah'] = machine; 
    for t in p['takimlar']: t['L_serbest'] = round(t['L_serbest']+stock, 2)
    p['dis_cap_bitirme'] = '5eksen'; ops = p['islemler']; ops.append(dict(ops[0], tip='dis_cap', hedef=['dis_cap'], sinif='finis', kalan_pay=0., yontem='yanak')); import surec; p = surec.convert(p, stock)
    surec.check_feeds(p); p.update(torna_payi=stock, boy_ekli=1, kaynak_dosya=os.path.basename(step), tanima_guven=i['confidence'], uyarilar=warn); os.makedirs(paths.PLAN, exist_ok=True); json.dump(p, open(os.path.join(paths.PLAN, name+'.plan.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1); return dict(ok=True, cleaned=cleaned, name=name, blades=o['kanat_sayisi'], splitters=o['ara_kanat_sayisi'], confidence=i['confidence'], warnings=warn, bodies=i['bodies'])


if __name__ == '__main__':
    a = sys.argv
    try: print(json.dumps(build(a[1], a[2], a[3], a[4], float(a[5]) if len(a) > 5 else 1.016)))
    except Refused as h:
        for f in [os.path.join(paths.DATA, a[2]+q) for q in ('.ag.npz', '.tani.npz')]+[os.path.join(paths.PART, a[2]+'.step')]:                # a refused part leaves nothing behind
            if os.path.exists(f): os.remove(f)
        print(json.dumps(dict(refused=str(h)))); sys.exit(3)
