"""Proposed turned blank from the finished part.  Run: UYGULAMA/.venv/bin/python YOL/blank.py K1 [--stock 0.040] [--units inch|mm]
Stock is left on blade tips, blade edges and the outer diameter. Back face, bore and the top clamping flat are turned to final size.
Writes ORTAK/blank/<part>.blank.json (profile, mm), .csv, .png and .step"""
import csv, json, os, subprocess, sys
import numpy as np
K = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, K)


STOCK_IN = .040                     # default stock per side (Efe, 22.12.2026); usual range .020-.080


def propose(part, stock=STOCK_IN*25.4, nose_r=.8):
    import pyclipr as pc
    from scipy.spatial import cKDTree
    import alan, calis, kanal
    ag = alan.yukle(os.path.join(K, 'veri', part+'.ag.npz')); E = np.array(calis.stok_profili(ag, None)); E[:, 1] = np.clip(E[:, 1], ag.V[:, 2].min(), ag.V[:, 2].max()); z0, z1, bore, R = E[:, 1].min(), E[:, 1].max(), E[:, 0].min()+1e-3, E[:, 0].max()
    blade = np.vstack([kanal._sik(ag, q) for q in ('kanat_ucu', 'kanat_kenari')]); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1))]; D = np.interp(np.arange(0, u[-1], .05), u, E[:, 0]), np.interp(np.arange(0, u[-1], .05), u, E[:, 1]); D = np.stack(D, 1)
    m = (cKDTree(blade).query(D)[0] < .1) | (D[:, 0] > R-.05); T = np.gradient(D, axis=0); flat = abs(T[:, 1]) < .05*np.linalg.norm(T, axis=1)+1e-9
    for q in (range(1, len(D)), range(len(D)-2, -1, -1)):                             # a flat face that starts on a blade gets stock over its full width
        for i in q: j = i-1 if q.step > 0 else i+1; m[i] |= m[j] and flat[i]
    d = np.diff(np.r_[0, m.astype(int), 0]); runs = [D[a:b] for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b-a > 2]
    def off(paths, r, end):
        o = pc.ClipperOffset(); o.scaleFactor = 100000
        for q in paths: o.addPath(q, pc.JoinType.Round, end)
        return o.execute(r)
    def boolean(a, b, op):
        c = pc.Clipper(); c.scaleFactor = 100000; c.addPaths(a, pc.Subject); c.addPaths(b, pc.Clip); return c.execute(op, pc.FillRule.NonZero)
    P = boolean([E], off(runs, stock, pc.EndType.Round), pc.Union); P = off(off(P, nose_r, pc.EndType.Polygon), -nose_r, pc.EndType.Polygon)      # inside corners get the lathe insert radius
    P = boolean(P, [np.array([[bore, z0], [R+9, z0], [R+9, z1], [bore, z1]])], pc.Intersection); P = max(P, key=lambda q: abs(area(q))); P = np.asarray(P)[:, :2]; P = P if area(P) > 0 else P[::-1]; i = np.argmin(P[:, 0]-bore+P[:, 1]-z0); P = np.roll(P, -i, 0); keep = rdp(np.vstack([P, P[:1]]), .003)[:-1]
    chk = signed(ag.V[::7], keep); return dict(part=part, units='mm', stock=stock, insert_radius=nose_r, profile=[[round(float(a), 4), round(float(b), 4)] for a, b in keep], finished=[[round(float(a), 4), round(float(b), 4)] for a, b in rdp(E, .003)], bore_dia=round(2*bore, 3), outer_dia=round(2*float(keep[:, 0].max()), 3), length=round(float(z1-z0), 3), worst_part_outside_blank=round(float(chk), 4))


def area(q): q = np.asarray(q); x, y = q[:, 0], q[:, 1]; return .5*float((x*np.roll(y, -1)-np.roll(x, -1)*y).sum())


def rdp(P, tol):
    k = np.zeros(len(P), bool); k[[0, -1]] = True; st = [(0, len(P)-1)]
    if np.allclose(P[0], P[-1]): j = int(np.linalg.norm(P-P[0], axis=1).argmax()); k[j] = True; st = [(0, j), (j, len(P)-1)]
    while st:
        a, b = st.pop()
        if b-a < 2: continue
        v = P[b]-P[a]; w = P[a+1:b]-P[a]; t = np.clip((w @ v)/max(v @ v, 1e-18), 0, 1); d = np.linalg.norm(w-t[:, None]*v, axis=1); i = int(d.argmax())
        if d[i] > tol: c = a+1+i; k[c] = True; st += [(a, c), (c, b)]
    return P[k]


def signed(V, P):
    """largest distance of a part point outside the blank profile, mm (0 = all inside)"""
    from matplotlib.path import Path
    q = np.c_[np.hypot(V[:, 0], V[:, 1]), V[:, 2]]; o = q[~Path(P).contains_points(q)]
    if not len(o): return 0.
    B = np.roll(P, -1, 0); d = np.full(len(o), 1e9)
    for a, b in zip(P, B): v = b-a; t = np.clip(((o-a) @ v)/max(v @ v, 1e-18), 0, 1); d = np.minimum(d, np.linalg.norm(o-a-t[:, None]*v, axis=1))
    return d.max()


def draw(b, f, inch):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    k, u, n = (1/25.4, 'in', 4) if inch else (1, 'mm', 2); P, F = np.array(b['profile'])*k, np.array(b['finished'])*k; g, a = plt.subplots(figsize=(11, 7.5))
    for s in (1, -1): a.fill(s*P[:, 0], P[:, 1], fc='#e8d2a6', ec='#7a5510', lw=1.6, label='Turned blank' if s > 0 else None); a.fill(s*F[:, 0], F[:, 1], fc='#b9c4ca', ec='#4a565e', lw=.9, label='Finished part envelope' if s > 0 else None)
    z0, z1, R, r = P[:, 1].min(), P[:, 1].max(), P[:, 0].max(), b['bore_dia']/2*k; h = z1-z0; a.axvline(0, color='#1d6076', lw=.8, ls='-.')
    def dim(x0, x1, y, t): a.annotate('', (x0, y), (x1, y), arrowprops=dict(arrowstyle='<->', color='#1f2a33', lw=1)); a.text((x0+x1)/2, y-.02*h, t, ha='center', va='top', fontsize=11)
    dim(-R, R, z0-.12*h, 'Ø%.*f' % (n, 2*R)); dim(-r, r, z1+.2*h, 'Ø%.*f bore (final)' % (n, 2*r)); a.annotate('', (R*1.12, z0), (R*1.12, z1), arrowprops=dict(arrowstyle='<->', color='#1f2a33', lw=1)); a.text(R*1.14, (z0+z1)/2, '%.*f' % (n, h), rotation=90, va='center', fontsize=11)
    a.set_aspect('equal'); a.axis('off'); a.set_xlim(-R*1.25, R*1.3); a.set_ylim(z0-.35*h, z1+.42*h); a.legend(loc='upper right', frameon=False); a.set_title('%s: proposed turned blank   (%s, stock %.*f on blade tips, edges and outer diameter)' % (b['part'], u, n, b['stock']*k), fontsize=12); g.savefig(f, dpi=130, bbox_inches='tight')


STEP = """import json,sys
from OCP.gp import gp_Pnt,gp_Ax1,gp_Dir
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon,BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
from OCP.STEPControl import STEPControl_Writer,STEPControl_AsIs
from OCP.BRepCheck import BRepCheck_Analyzer
b=json.load(open(sys.argv[1]));p=BRepBuilderAPI_MakePolygon();[p.Add(gp_Pnt(r,0,z)) for r,z in b['profile']];p.Close()
s=BRepPrimAPI_MakeRevol(BRepBuilderAPI_MakeFace(p.Wire(),True).Face(),gp_Ax1(gp_Pnt(0,0,0),gp_Dir(0,0,1))).Shape()
w=STEPControl_Writer();w.Transfer(s,STEPControl_AsIs);w.Write(sys.argv[2]);print('STEP valid:',BRepCheck_Analyzer(s).IsValid())"""

if __name__ == '__main__':
    a = sys.argv; inch = 'mm' not in a; st = float(a[a.index('--stock')+1])*(25.4 if inch else 1) if '--stock' in a else STOCK_IN*25.4; o = os.path.join(K, '..', 'ORTAK', 'blank'); os.makedirs(o, exist_ok=True); st <= 0 and sys.exit('stock must be above 0'); not .0199 <= st/25.4 <= .0801 and print('NOTE: stock %.3f in is outside the usual .020-.080 in' % (st/25.4)); b = propose(a[1], st); f = os.path.join(o, a[1]+'.blank'); json.dump(b, open(f+'.json', 'w'), indent=1)
    k = 1/25.4 if inch else 1; w = csv.writer(open(f+'.csv', 'w', newline='')); w.writerow(['diameter_'+('in' if inch else 'mm'), 'z_'+('in' if inch else 'mm')]); [w.writerow(['%.5f' % (2*r*k), '%.5f' % (z*k)]) for r, z in b['profile']]; draw(b, f+'.png', inch)
    print(a[1], 'outer', round(b['outer_dia']*k, 4), 'length', round(b['length']*k, 4), 'points', len(b['profile']), 'part outside blank (mm)', b['worst_part_outside_blank'], flush=True); subprocess.run([__import__('paths').python(True), '-c', STEP, f+'.json', f+'.step'], check=True)
