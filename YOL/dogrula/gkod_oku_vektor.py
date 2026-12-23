"""Independent reader for Siemens 840D files written with tool vectors (TRAORI, ORIWKS, ORIVECT, A3/B3/C3).
Uses only the file text and the toolpath file. Usage: gkod_oku_vektor.py <name>.yol.json <machine>"""
import json, os, re, sys
import numpy as np
W = re.compile(r'^(?:(G[01]) )?X(-?\d+\.\d{4}) Y(-?\d+\.\d{4}) Z(-?\d+\.\d{4}) A3=(-?\d\.\d{7}) B3=(-?\d\.\d{7}) C3=(-?\d\.\d{7})(?: F(\d+))?$')
HEAD = ['G17 G71 G90 G94 G40', 'TRAFOOF', None, 'M6', 'D1', None, 'M0', 'TRAORI', 'G54', 'ORIWKS', 'ORIVECT', 'M8']; TAIL = ['M9', 'TRAFOOF', 'M5', 'M30']


def check(text, op, U, A, F, T, S, env, zero=(0., 0.)):
    """list of faults (empty = passed)"""
    e = []; L = text.split('\n')
    if L and L[-1] == '': L.pop()
    if not any('UNPROVEN PROGRAM' in q for q in L[:4]) or not any(q.startswith('M0 ; LOCK') for q in L[:8]): e.append('warning or lock line missing')
    C = [q for q in L if not q.startswith(';') and not q.startswith('M0 ; LOCK')]; h, t = C[:len(HEAD)], C[-len(TAIL):]
    want = list(HEAD); want[2], want[5] = 'T%s' % op['takim'][1:], 'S%d M3' % op['n']
    if h != want: e.append('start block differs: %s' % next((a+' / '+b for a, b in zip(want, h) if a != b), 'too short'))
    if t != TAIL: e.append('end block differs')
    B = C[len(HEAD):-len(TAIL)]; n = len(U)
    if len(B) != n*S: e.append('%d motion blocks, %d expected' % (len(B), n*S)); return e
    P, V, f, g = np.empty((n*S, 3)), np.empty((n*S, 3)), np.empty(n*S), np.empty(n*S, int); G = None; fe = 0.
    for i, l in enumerate(B):
        m = W.match(l)
        if not m: e.append('block %d not understood: %s' % (i, l[:60])); return e
        if m[1]: G = m[1]
        if m[8]: fe = float(m[8])
        if G is None: e.append('no G0/G1 before first motion'); return e
        P[i] = [float(m[q]) for q in (2, 3, 4)]; V[i] = [float(m[q]) for q in (5, 6, 7)]; f[i] = fe; g[i] = G == 'G1'
    m1, m2 = re.search(r'^; G54 Z0 = (-?[\d.]+) mm ', text, re.M), re.search(r'^; G54 X\+ = (-?[\d.]+) deg ', text, re.M)
    if not m1 or not m2 or abs(float(m1[1])-zero[0]) > 1e-4 or abs(float(m2[1])-zero[1]) > 1e-4: e.append('work zero written in the file is missing or not the chosen one')
    q = -np.radians(zero[1]); qz = np.array([[np.cos(q), -np.sin(q), 0], [np.sin(q), np.cos(q), 0], [0, 0, 1]]); U, A, env = (U-[0, 0, zero[0]]) @ qz.T, A @ qz.T, env-zero[0]
    a = 2*np.pi*np.repeat(np.arange(S), n)/S; c, s = np.cos(a), np.sin(a); X = np.tile(U, (S, 1)); Y = np.tile(A, (S, 1)); rot = lambda q: np.stack([c*q[:, 0]-s*q[:, 1], s*q[:, 0]+c*q[:, 1], q[:, 2]], 1); X, Y = rot(X), rot(Y); FF, TT = np.tile(F, S), np.tile(T, S)
    d = np.linalg.norm(P-X, axis=1).max(); w = np.degrees(2*np.arcsin(np.clip(np.linalg.norm(V/np.linalg.norm(V, axis=1)[:, None]-Y, axis=1)/2, 0, 1))).max()
    if d > .002: e.append('position differs from toolpath by %.4f mm' % d)
    if w > .001: e.append('tool direction differs by %.4f deg' % w)
    if abs(np.linalg.norm(V, axis=1)-1).max() > 1e-6: e.append('direction vector length is not 1')
    if (g != (TT > 0)).any(): e.append('rapid and feed moves mixed up (%d blocks)' % (g != (TT > 0)).sum())
    k = TT > 0
    if (abs(f-np.maximum(FF, 1))[k] > .51).any(): e.append('feed differs')
    turn = np.degrees(np.arccos(np.clip((Y[1:]*Y[:-1]).sum(1), -1, 1)))
    if turn[TT[1:] == 1].max(initial=0) > 10: e.append('more than 10 deg tool turn in one cutting block')
    if turn.max(initial=0) > 170: e.append('direction reverses in one block, path undefined')
    j = np.arange(1, S)*n
    if len(j) and (np.linalg.norm(X[j]-X[j-1], axis=1).max() > 1e-6 or X[j][:, 2].min() < env): e.append('blade-to-blade change is not at the safe point')
    return e


def main(yj, mach):
    j = json.load(open(yj)); d = np.load(yj.replace('.json', '.npz')); name = os.path.basename(yj)[:-9]; D = os.path.dirname(os.path.abspath(yj)); bad = 0; r = []
    z = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ORTAK', 'plan', j['parca']+'.g54.json'); z = json.load(open(z)) if os.path.exists(z) else dict(z=0., ang=0.); zero = (z['z'], z['ang'])
    for i in j['islemler']:
        k = d['op'] == i['no']; f = '%s_%s_%d.mpf' % (name, mach, i['no']); p = os.path.join(D, f)
        e = check(open(p, encoding='ascii').read(), i, d['uc'][k], d['eks'][k], d['vf'][k], d['tur'][k], j['simetri'], j['emniyet']['z'], zero) if os.path.exists(p) else ['file missing']; bad += bool(e); r.append(dict(file=f, faults=e)); print('PASS' if not e else 'FAIL', f, '; '.join(e))
    json.dump(dict(passed=not bad, files=r), open(os.path.join(D, '%s_%s.gcheck.json' % (name, mach)), 'w'), indent=1); print('RESULT:', 'PASS' if not bad else 'FAIL'); print('Not checked: axis limits and names, tool length, work offset, start position, machine collisions.'); return bad


if __name__ == '__main__': sys.exit(1 if main(sys.argv[1], sys.argv[2]) else 0)
