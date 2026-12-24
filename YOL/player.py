"""Machining player: the tool moves along the calculated path and removes material from the blank (fine cells, about 0.1 mm / 0.004 in, around the blade being cut, 0.25 mm elsewhere; for viewing only: the safety check uses its own exact method)."""
import json, os, pickle
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter
from PySide6 import QtCore, QtWidgets as W
import fastcut, paths, stok, takim

CELLS = 5e7                                            # most cells for the view away from the blade being cut; a large wheel gets coarser cells


class Player(W.QWidget):
    def __init__(s, app):
        super().__init__(); s.app = app; s.on = False; s.ready = None; h = W.QHBoxLayout(s); h.setContentsMargins(10, 6, 10, 6); s.b = W.QPushButton('Watch machining'); s.b.setObjectName('ana'); s.sp = W.QComboBox(); [s.sp.addItem(t, v) for t, v in (('Slow', .4), ('Normal', 1.2), ('Fast', 4.), ('Very fast', 14.))]; s.sp.setCurrentIndex(1); s.bar = W.QSlider(QtCore.Qt.Horizontal); s.bar.setRange(0, 1000); s.nx = W.QPushButton('Next operation'); s.x = W.QPushButton('Stop'); s.l = W.QLabel(objectName='not')
        for q in (s.b, s.nx, s.x, W.QLabel('Speed'), s.sp): h.addWidget(q)
        h.addWidget(s.bar, 1); h.addWidget(s.l); s.t = QtCore.QTimer(s); s.t.setInterval(40); s.t.timeout.connect(s.step); s.b.clicked.connect(s.play); s.nx.clicked.connect(lambda: s.jump(s.o+1)); s.x.clicked.connect(s.stop); s.bar.sliderReleased.connect(s.seek); s.view(False)

    def view(s, on): [q.setVisible(on) for q in (s.nx, s.x, s.bar, s.sp)]

    # ---- data
    def load(s):
        a = s.app; n = a.part.currentText(); j = a.yol; d = a.d; f = os.path.join(paths.DATA, '%s.izgara_%.3f.pkl' % (n, j.get('torna_payi', 0))); al = pickle.load(open(f, 'rb')); p = np.array(j['stok']); st = stok.Stok(al, j['stok'], j['simetri'], max(.25, (4*p[:, 0].max()**2*np.ptp(p[:, 1])/CELLS)**(1/3))); g = st.G.shape; ax = [st.o[i]+np.arange(g[i])*st.h for i in range(3)]; al0 = os.path.join(paths.DATA, n+'.izgara_0.pkl'); al0 = pickle.load(open(al0, 'rb')) if os.path.exists(al0) else al; s.tip, s.far = np.zeros(g, bool), np.zeros(g, bool); Y = np.stack(np.meshgrid(ax[1], ax[2], indexing='ij'), -1).reshape(-1, 2)
        for k, x in enumerate(ax[0]): X = np.c_[np.full(len(Y), x), Y]; dis = al0(X).reshape(g[1:]); s.tip[k] = (al(X) <= 0).reshape(g[1:]) & (dis > .1); s.far[k] = dis > .13      # layer by layer: a large wheel does not fit in memory at once
        m = np.load(j['ag']); s.part = pv.PolyData(m['V'], np.c_[np.full(len(m['F']), 3), m['F']]); st.G |= s.tip.astype(np.uint8); s.st = st; s.G0 = st.G.copy(); s.plan = json.load(open(a.planf())); T = {t['id']: t for t in s.plan['takimlar']}; s.ops = []
        for i in j['islemler']:
            k = d['op'] == i['no']; U, E, R = d['uc'][k], d['eks'][k], d['tur'][k]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(U, axis=0), axis=1)*np.where(R[1:] == 0, .06, .35*(R[1:] == 2)+1.*(R[1:] == 1)))]      # links run faster on screen
            t = takim.Takim(dict(T[i['takim']], cikma=j['takimlar'][i['takim']]['h_tutucu'])); s.ops.append((i, U, E, R, L, t))
        s.snap = {0: s.G0}; c = np.vstack([U[R == 1] for _, U, E, R, L, t in s.ops[:2]] or [s.ops[0][1]]); m = s.ops[0][1][s.ops[0][3] == 1].mean(0); s.u = m*[1, 1, 0]/max(np.hypot(*m[:2]), 1e-6); r = max(ax[0][-1], 1.); s.lo = np.maximum(((c.min(0)-3-st.o)/st.h).astype(int), 0); s.hi = np.minimum(((c.max(0)+3-st.o)/st.h).astype(int)+1, np.array(g)); s.r = r; s.fine(al, al0, j); s.ready = (n, os.path.getmtime(a.path('.yol.npz')))

    B = 36                                                                             # cells per block; only blocks the tool touched are drawn again

    def fine(s, al, al0, j):
        """small cells around the blade being cut"""
        a, b = s.st.o+s.lo*s.st.h, s.st.o+(s.hi-1)*s.st.h; h = float(np.clip((np.prod(b-a)/7e6)**(1/3), .1, s.st.h)); f = stok.Stok.__new__(stok.Stok); f.S, f.h, f.o, f.is_ = s.st.S, h, a, []; n = ((b-a)/h).astype(int)+1; ax = [a[i]+np.arange(n[i])*h for i in range(3)]; from matplotlib.path import Path; G = np.zeros(n, np.uint8); far = np.zeros(n, bool); P = Path(np.array(j['stok'])); Y, Z = np.meshgrid(ax[1], ax[2], indexing='ij')
        for i, x in enumerate(ax[0]): q = P.contains_points(np.c_[np.hypot(x, Y).ravel(), Z.ravel()]); k = np.flatnonzero(q); v = al0(np.c_[np.full(len(k), x), Y.ravel()[k], Z.ravel()[k]]); g = np.zeros(Y.size, bool); g[k[v > .03]] = True; G[i] = g.reshape(Y.shape)
        f.G = G; s.fs = f; s.f0 = G.copy(); s.fsnap = {0: s.f0}; s.nb = (np.array(G.shape)+s.B-1)//s.B; s.blk = {}

    def block(s, b):
        lo = np.array(b)*s.B; g = s.fs.G; pad = 3; q = tuple(slice(max(l-pad, 0), min(l+s.B+1+pad, n)) for l, n in zip(lo, g.shape)); w = [(max(pad-l, 0), max(l+s.B+1+pad-n, 0)) for l, n in zip(lo, g.shape)]; v = g[q]
        if not v.any(): return None
        v = gaussian_filter(np.pad(v, w).astype(np.float32), .55)[tuple(slice(pad, pad+s.B+1) for _ in range(3))]
        if v.max() < .3: return None
        im = pv.ImageData(dimensions=v.shape, spacing=[s.fs.h]*3, origin=s.fs.o+lo*s.fs.h); im.point_data['v'] = v.ravel(order='F'); m = im.contour([.3], scalars='v'); return m if m.n_points else None

    def surf(s, lo, hi, cut=None):
        lo, hi = np.asarray(lo), np.asarray(hi); q = tuple(slice(a, b) for a, b in zip(lo, hi)); v = ((s.st.G[q] > 0) & s.far[q]).astype(np.float32)
        if cut is not None: a, b = cut; w = tuple(slice(max(x-l, 0), max(y-l, 0)) for x, y, l in zip(a, b, lo)); v[w] = 0
        v = np.pad(v, 1)
        if v.max() < .5: return None
        im = pv.ImageData(dimensions=v.shape, spacing=[s.st.h]*3, origin=s.st.o+(lo-1)*s.st.h); im.point_data['v'] = gaussian_filter(v, .7).ravel(order='F'); m = im.contour([.42], scalars='v'); return m if m.n_points else None

    def tool_mesh(s, t):
        h = t.prof; f = np.linspace(0, 2*np.pi, 41); out = []
        for a, b, c in ((0, t.L, '#d9a514'), (t.L, t.cikma, '#8d979d'), (t.cikma, t.cikma+45, '#39444b')):
            q = h[(h[:, 0] > a+1e-6) & (h[:, 0] < b-1e-6)]; q = np.vstack([[a, np.interp(a+1e-6, *h.T) if a else 0], q, [b, np.interp(b-1e-6, *h.T)]]); X = np.stack([q[:, 1, None]*np.cos(f), q[:, 1, None]*np.sin(f), np.repeat(q[:, :1], 41, 1)], -1); out.append((pv.StructuredGrid(X[..., 0:1], X[..., 1:2], X[..., 2:3]), c))
        return out

    # ---- control
    def play(s):
        a = s.app
        if s.on: s.t.stop() if s.t.isActive() else s.t.start(); s.b.setText('Pause' if s.t.isActive() else 'Continue'); return
        if a.d is None or a.proc: return a.statusBar().showMessage('Generate the toolpath first.')
        a.statusBar().showMessage('Preparing the machining view. A large part can take a minute or more, the window does not answer meanwhile…'); s.b.setText('Preparing…'); W.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor); W.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents); s.b.setText('Watch machining')
        try:
            if s.ready != (a.part.currentText(), os.path.getmtime(a.path('.yol.npz'))): s.load()
        except Exception as h: return a.note('The machining view could not be prepared: %s' % ('not enough memory' if isinstance(h, MemoryError) else str(h)[:160] or type(h).__name__))
        finally: W.QApplication.restoreOverrideCursor()
        s.on = True; s.view(True); s.b.setText('Pause'); s.jump(0); s.t.start()

    def stop(s):
        s.t.stop(); s.on = False; s.view(False); s.b.setText('Watch machining'); s.l.setText(''); s.app.load()

    def before(s, o):
        """stock before operation o (all blades), calculated once"""
        k = max(q for q in s.snap if q <= o); s.st.G = s.snap[k].copy(); s.fs.G = s.fsnap[k].copy()
        while k < o:
            i, U, E, R, L, t = s.ops[k]; c = np.flatnonzero(R == 1); [fastcut.cut(g, U[c], E[c], t, True) for g in (s.st, s.fs)]; s.app.statusBar().showMessage('Updating the part… item %d done' % i['no']); W.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents); k += 1; s.snap[k] = s.st.G.copy(); s.fsnap[k] = s.fs.G.copy()

    def jump(s, o):
        if not s.on: return
        if o >= len(s.ops): s.t.stop(); s.b.setText('Continue'); return s.app.statusBar().showMessage('Finished: this is the part after the last operation.')
        s.app.statusBar().showMessage('Updating the part…'); W.QApplication.processEvents(); s.o = o; s.before(o); s.fs.is_ = []; i, U, E, R, L, t = s.ops[o]; p = s.app.v.p; first = not hasattr(s, 'cam') or s.app.part.currentText() != s.cam; p.clear(); p.enable_lightkit(); p.add_mesh(s.part, color='#aebac2', smooth_shading=True, split_sharp_edges=True, specular=.35, reset_camera=False); g = np.array(s.st.G.shape); m = s.surf([0]*3, g, (s.lo, s.hi)); s.kw = dict(color='#d3a85c', smooth_shading=True, specular=.25, reset_camera=False)
        if m is not None: p.add_mesh(m, **s.kw)
        s.blk = {}; s.dirty = None; s.tool = [p.add_mesh(q, color=c, smooth_shading=True, reset_camera=False, opacity=1. if n < 2 else .45) for n, (q, c) in enumerate(s.tool_mesh(t))]; s.trail = None; s.x_ = 0.; s.i0 = 0; s.n = 0; s.redraw(); s.pose(0.)
        if first or o == 0: u = s.u; v = np.array([-u[1], u[0], 0]); r = s.r; z = .5*s.app.plan['olcu']['boy']; ax_ = s.app.plan['olcu'].get('aile') == 'eksenel'; p.camera_position = [tuple(u*r*(2.4 if ax_ else 1.9)+v*r*1.5+[0, 0, z+r*(1.5 if ax_ else 2.3)]), tuple(u*r*(.8 if ax_ else .45)+[0, 0, z]), (0, 0, 1)]; p.camera.zoom(1.25); s.cam = s.app.part.currentText()
        s.app.ot.blockSignals(True); r_ = [q['no'] for q in s.app.plan['islemler']]; s.app.ot.selectRow(r_.index(i['no'])) if i['no'] in r_ else None; s.app.ot.blockSignals(False); s.app.statusBar().showMessage('Tan: material still to be removed. Grey: finished part. Drag to turn the view, scroll to zoom.'); s.text(); s.app.v.render()

    def redraw(s):
        p = s.app.v.p; L = np.ndindex(*s.nb) if s.dirty is None else {tuple(q) for q in s.dirty}
        for b in L:
            if b in s.blk: p.remove_actor(s.blk.pop(b), reset_camera=False, render=False)
            m = s.block(b)
            if m is not None: s.blk[b] = p.add_mesh(m, render=False, **s.kw)
        s.dirty = set()

    def touched(s, U, E, t):
        """blocks near the cutting part of the tool"""
        if s.dirty is None: return
        r = t.prof[t.prof[:, 0] <= t.L+1e-6, 1].max()+4*s.fs.h; w = s.B*s.fs.h; h = np.arange(0, t.L+w/2, w/2); P = (U[:, None]+E[:, None]*h[None, :, None]).reshape(-1, 3)
        lo, hi = np.floor((P-r-s.fs.o)/w).astype(int), np.floor((P+r-s.fs.o)/w).astype(int); q = np.unique(np.c_[lo, hi], axis=0)
        for a in q:
            for b in np.ndindex(*(a[3:]-a[:3]+1)): c = tuple(int(v) for v in a[:3]+np.array(b)); s.dirty.add(c) if all(0 <= x < n for x, n in zip(c, s.nb)) else None

    def pose(s, x):
        i, U, E, R, L, t = s.ops[s.o]; k = int(np.clip(np.searchsorted(L, x), 1, len(L)-1)); w = np.clip((x-L[k-1])/max(L[k]-L[k-1], 1e-9), 0, 1); c = U[k-1]+(U[k]-U[k-1])*w; e = E[k-1]+(E[k]-E[k-1])*w; e /= np.linalg.norm(e); a = np.cross([0, 1., 0] if abs(e[1]) < .9 else [1., 0, 0], e); a /= np.linalg.norm(a); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = a, np.cross(e, a), e, c
        for q in s.tool: q.user_matrix = M
        return k

    def advance(s, x):
        i, U, E, R, L, t = s.ops[s.o]; k = int(np.searchsorted(L, x)); c = np.arange(s.i0, min(k, len(U))); c = c[R[c] == 1]
        if len(c): fastcut.cut(s.fs, U[c], E[c], t); s.touched(U[c][::3], E[c][::3], t)
        s.i0 = k

    def step(s):
        i, U, E, R, L, t = s.ops[s.o]; s.x_ += s.sp.currentData(); s.advance(min(s.x_, L[-1])); s.pose(min(s.x_, L[-1])); s.n += 1
        if s.n % 8 == 0: s.redraw()
        s.bar.setValue(int(1000*min(s.x_/L[-1], 1))) if not s.bar.isSliderDown() else None; s.text(); s.app.v.render()
        if s.x_ >= L[-1]: s.jump(s.o+1)

    def text(s): from_ = s.ops[s.o]; i, L = from_[0], from_[4]; from app import OPS; s.l.setText('%d %s, %s   %d%%' % (i['no'], OPS.get(i['tip'], i['tip']), i['takim'], 100*min(s.x_/L[-1], 1)))

    def seek(s):
        if not s.on: return
        L = s.ops[s.o][4]; x = s.bar.value()/1000*L[-1]
        if x < s.x_: s.before(s.o); s.fs.is_ = []; s.i0 = 0; s.dirty = None
        s.x_ = x; s.advance(x); s.redraw(); s.pose(x); s.text(); s.app.v.render()
