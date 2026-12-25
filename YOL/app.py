"""BladePath: desktop window for the 5-axis blade toolpath engine. Run: UYGULAMA/.venv/bin/python YOL/app.py
All data is stored in mm; the window shows and edits in inch (default) or mm."""
import html
import json, os, re, sys
import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets as W
os.environ['PYTHONUTF8'] = '1'                                                      # child programs print and read UTF-8 on Windows too
K = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(K); sys.path.insert(0, os.path.join(ROOT, 'UYGULAMA'))
from cnc5.gorunum import Gorunum
sys.path.insert(0, K)
import datum, toolbox, zones
from player import Player

OPS = {'kok_gobek_finis': 'Root + hub finish', 'kenar_ac': 'Spoke cut (LE/TE)', 'paket': 'Open pocket', 'kanal_kaba_ust': 'Channel roughing 1', 'kanal_kaba_alt': 'Channel roughing 2', 'kanal_kaba': 'Channel roughing', 'kanat_yari_finis': 'Blade semi-finish', 'gobek_yari_finis': 'Hub semi-finish', 'dolgu_yari_finis': 'Root rest semi-finish',
       'kanat_finis': 'Blade finish', 'kenar_finis': 'Edge finish (inside blade finish)', 'gobek_finis': 'Hub finish', 'kanat_ucu': 'Blade tip milling', 'dis_cap': 'Outer diameter finish', 'dolgu_finis': 'Root fillet finish'}
TIPS = {'bull': 'Bull nose', 'konik_kure': 'Taper ball', 'kure': 'Ball', 'fici': 'Barrel'}
MACH = {'liechti_gomill600': 'Liechti go-Mill 600 (Siemens 840D)'}
OTHER = {'hermle_c22': 'Hermle C 22', 'makino_d300': 'Makino D300', 'dmg_dmu50_3rd': 'DMG DMU 50'}      # older plans only
MAT = {'Ti64': 'Ti-6Al-4V', 'IN718': 'Inconel 718'}
CSS = """*{font-family:'Helvetica Neue','Segoe UI',Arial;font-size:13px;color:#1f2a33} QMainWindow,QWidget#yan{background:#f4f6f7} QToolBar{background:#fff;border:0;border-bottom:1px solid #d5dbdf;spacing:8px;padding:8px}
QTableWidget{background:#fff;border:1px solid #d5dbdf;gridline-color:#e8ecee;selection-background-color:#d8e8ee;selection-color:#1f2a33} QHeaderView::section{background:#eef1f3;border:0;border-bottom:1px solid #d5dbdf;padding:5px;font-weight:600}
QPushButton{background:#fff;border:1px solid #b9c3c9;border-radius:4px;padding:6px 12px} QPushButton:hover{background:#eef4f6} QPushButton#ana{background:#1d6076;color:#fff;border-color:#1d6076} QPushButton:disabled{color:#9aa5ac;background:#eef1f3}
QLineEdit{background:#fff;border:1px solid #b9c3c9;border-radius:4px;padding:5px 8px} QComboBox{background:#fff;border:1px solid #b9c3c9;border-radius:4px;padding:5px 8px} QTabWidget::pane{border:0;border-top:1px solid #d5dbdf} QTabBar::tab{padding:7px 14px;color:#5a6872;background:transparent;border-bottom:2px solid transparent} QTabBar::tab:selected{color:#1d6076;border-bottom:2px solid #1d6076;font-weight:600} QLabel#bas{font-weight:600;font-size:14px;padding-top:6px} QLabel#not{color:#5a6872} QStatusBar{background:#fff;border-top:1px solid #d5dbdf}
QDialog,QMessageBox{background:#f4f6f7} QComboBox QAbstractItemView{background:#fff;color:#1f2a33;border:1px solid #b9c3c9;selection-background-color:#d8e8ee;selection-color:#1f2a33} QLineEdit:disabled,QComboBox:disabled{color:#9aa5ac;background:#eef1f3} QCheckBox:disabled,QLabel:disabled{color:#9aa5ac}
QSpinBox{background:#fff;selection-background-color:#d8e8ee;selection-color:#1f2a33} QTableWidget QLineEdit{padding:0 3px;border-radius:0} QToolTip,QMenu{background:#fff;color:#1f2a33;border:1px solid #b9c3c9} QMenu::item:selected{background:#d8e8ee}"""


def light(q):
    """light windows also when Windows or macOS is set to dark: the texts of this program are dark"""
    h = q.styleHints()
    if hasattr(h, 'setColorScheme'): h.setColorScheme(QtCore.Qt.ColorScheme.Light)
    C = QtGui.QPalette; p = C(QtGui.QColor('#f4f6f7'))
    for r, c in ((C.Window, '#f4f6f7'), (C.Base, '#ffffff'), (C.AlternateBase, '#eef1f3'), (C.Button, '#ffffff'), (C.ToolTipBase, '#ffffff'), (C.WindowText, '#1f2a33'), (C.Text, '#1f2a33'), (C.ButtonText, '#1f2a33'), (C.ToolTipText, '#1f2a33'), (C.PlaceholderText, '#7d8a93'), (C.Highlight, '#d8e8ee'), (C.HighlightedText, '#1f2a33')): p.setColor(r, QtGui.QColor(c))
    for r in (C.WindowText, C.Text, C.ButtonText): p.setColor(C.Disabled, r, QtGui.QColor('#9aa5ac'))
    q.setPalette(p)


COL = {'kanat': ('#c8401e', 'blade'), 'ara_kanat': ('#e39a2d', 'splitter'), 'kanat_kenari': ('#1c7a45', 'blade edge'), 'kanat_ucu': ('#2050c0', 'tip'), 'gobek': ('#7f9aa6', 'hub'), 'kok_dolgu': ('#8a4fa0', 'root fillet'), 'delik': ('#333333', 'bore'), 'govde': ('#d5dade', 'body')}


class OpenDialog(W.QDialog):
    """what the program must know before it plans"""
    def __init__(s, ust, f, taken):
        super().__init__(ust); s.setWindowTitle('Open STEP'); s.taken = taken; L = W.QFormLayout(s); L.addRow('File', W.QLabel(os.path.basename(f))); s.name = W.QLineEdit(re.sub(r'[^A-Za-z0-9_-]+', '_', os.path.splitext(os.path.basename(f))[0]).strip('_')[:40] or 'part'); s.mat = W.QComboBox(); [s.mat.addItem(v, k) for k, v in MAT.items()]; s.mach = W.QComboBox(); [s.mach.addItem(v, k) for k, v in MACH.items()]
        for a, b in (('Part name', s.name), ('Material', s.mat), ('Machine', s.mach)): L.addRow(a, b)
        s.msg = W.QLabel('Everything stays on this computer.'); s.msg.setWordWrap(True); L.addRow(s.msg); b = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); b.button(W.QDialogButtonBox.Ok).setText('Open'); b.accepted.connect(s.ok); b.rejected.connect(s.reject); L.addRow(b)

    def ok(s):
        n = s.name.text().strip()
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}', n): return s.msg.setText('<b style="color:#b3261e">Use only letters, numbers, - and _ in the part name.</b>')
        if n in s.taken: return s.msg.setText('<b style="color:#b3261e">A part named %s already exists. Choose another name.</b>' % n)
        s.accept()


class App(W.QMainWindow):
    def __init__(s, part='K1'):
        super().__init__(); s.setWindowTitle('BladePath 0.5.9'); s.resize(1500, 900); s.setStyleSheet(CSS); s.inch = True; s.proc = None; s.new = None; s.fill = False
        b = s.addToolBar('main'); b.setMovable(False); s.part = W.QComboBox(); s.part.addItems(sorted(f[:-10] for f in os.listdir(os.path.join(ROOT, 'ORTAK', 'plan')) if f.endswith('.plan.json'))); s.part.setSizeAdjustPolicy(W.QComboBox.AdjustToContents); s.part.setMinimumWidth(130); s.unit = W.QComboBox(); s.unit.addItems(['inch', 'mm']); s.mach = W.QComboBox(); [s.mach.addItem(v, k) for k, v in MACH.items()]
        s.bt = [W.QPushButton(t) for t in ('Generate toolpath', 'Verify', 'Write G-code')]; s.bt[0].setObjectName('ana'); s.halt = W.QPushButton('Stop'); s.halt.setEnabled(False); s.halt.clicked.connect(s.stop)
        s.op = W.QPushButton('Open STEP'); s.op.clicked.connect(lambda: s.open_step()); s.col = W.QCheckBox('Face colours'); s.col.toggled.connect(lambda *_: s.load())
        for w in (s.op, W.QLabel('Part'), s.part, W.QLabel('Units'), s.unit, W.QLabel('Machine'), s.mach, *s.bt, s.halt, s.col): b.addWidget(w)
        sp = W.QSplitter(); s.setCentralWidget(sp); y = W.QWidget(objectName='yan'); L = W.QVBoxLayout(y); L.setContentsMargins(12, 8, 12, 8); s.info = W.QLabel(objectName='not'); L.addWidget(s.info); s.tabs = W.QTabWidget(); L.addWidget(s.tabs, 1); cur = [L]
        def tab(t): q = W.QWidget(objectName='yan'); cur[0] = W.QVBoxLayout(q); cur[0].setContentsMargins(0, 6, 0, 0); s.tabs.addTab(q, t)
        def head(t, n=''):
            cur[0].addWidget(W.QLabel(t, objectName='bas'))
            if n: q = W.QLabel(n, objectName='not'); q.setWordWrap(True); cur[0].addWidget(q)
        def row(*w):
            h = W.QHBoxLayout(); cur[0].addLayout(h); [h.addWidget(q) for q in w]; h.addStretch()
        tab('Items'); head('Machining items', 'Click one to see its path. Double-click a value to change it.'); s.ot = s.table(['Item', 'What it does', 'Tool', 'rpm', 'Feed', 'Depth', 'Step-over', 'Stock left']); cur[0].addWidget(s.ot, 5)
        tab('Tools'); head('Tools', 'Leave stick-out empty for the shortest safe length + 10%.'); s.tt = s.table(['ID', 'Type', 'Diameter', 'Corner R', 'Taper °', 'Flute', 'Stick-out', 'Tip bend']); cur[0].addWidget(s.tt, 3); s.ta, s.td = W.QPushButton('Add tool'), W.QPushButton('Remove tool'); row(s.ta, s.td, W.QLabel('Add tool: enter your own tool and holder, choose where it is used, keep it in my tools.', objectName='not'))
        tab('Tool angle'); head('Angle between tool and blade', 'Small angle: the tool lies along the blade and cuts with its side. Large angle: it cuts near the tip. Lower rows win. Without rows the program uses %g to %g degrees.' % zones.DEFAULT); s.zt = s.table(['Operation', 'Blade area', 'Height %', 'to', 'Flow %', 'to', 'Min °', 'Max °', 'Reached']); s.zt.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.Fixed); s.zt.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.Fixed); s.zt.setColumnWidth(0, 178); s.zt.setColumnWidth(1, 158); s.zt.horizontalHeader().setSectionResizeMode(8, W.QHeaderView.Stretch); cur[0].addWidget(s.zt, 3); s.za, s.zd = W.QPushButton('Add zone'), W.QPushButton('Remove zone'); row(s.za, s.zd); q = W.QLabel('Height: 0 = hub, 100 = blade tip. Flow: 0 = leading edge, 100 = trailing edge. "Reached" shows how much of the path stayed inside your range after the last calculation; collisions always come first.', objectName='not'); q.setWordWrap(True); cur[0].addWidget(q); cur[0].addStretch()
        tab('Stock and zero'); head('Turned blank', 'Stock per side left by turning. Usual range 0.020-0.080 in.'); s.stk = W.QLineEdit(); s.stk.setMaximumWidth(90); s.odf = W.QComboBox(); s.odf.addItem('Finish on the 5-axis', '5eksen'); s.odf.addItem('Finish on the lathe', 'torna'); s.stku = W.QLabel(); row(W.QLabel('Stock'), s.stk, s.stku, W.QLabel('   Outer diameter'), s.odf); s.stk.editingFinished.connect(s.blank); s.odf.activated.connect(s.blank)
        head('Stock on the blades after opening the pocket', 'More at the root keeps the blade stiff while it is cut down. Narrow channels may not have room for it; the program then leaves what fits and says so.'); s.rgh = W.QLineEdit(); s.rgh.setMaximumWidth(90); s.rgk = W.QLineEdit(); s.rgk.setMaximumWidth(90); s.rghu = W.QLabel(); row(W.QLabel('At the tip'), s.rgh, W.QLabel('   At the root'), s.rgk, s.rghu); s.rgh.editingFinished.connect(s.rough); s.rgk.editingFinished.connect(s.rough); s.hub = W.QLineEdit(); s.hub.setMaximumWidth(90); s.hubu = W.QLabel(); row(W.QLabel('On the hub'), s.hub, s.hubu); s.hub.editingFinished.connect(s.hubstock); head('Root and hub finish', 'The root tool overlaps the finished blade by this many passes, then goes on into the root and the hub.'); s.ovl = W.QSpinBox(); s.ovl.setRange(1, 6); s.ovl.setMaximumWidth(90); row(W.QLabel('Overlap on the blade'), s.ovl, W.QLabel('passes')); s.ovl.valueChanged.connect(s.overlap); s.hway = W.QComboBox(); [s.hway.addItem(t, v) for t, v in (('Automatic', ''), ('Back and forth between two blades', 'kanal'), ('Around each blade', 'kanat'))]; row(W.QLabel('Hub and root passes'), s.hway); s.hway.activated.connect(s.hubway); head('Leading and trailing edges'); s.edg = W.QCheckBox('Spoke cut after the pocket'); s.edt = W.QLabel(objectName='not'); row(s.edg, s.edt); s.edg.clicked.connect(s.edges); head('Blade tips'); s.tipm = W.QCheckBox('Mill the blade tips'); s.tipt = W.QLabel(objectName='not'); row(s.tipm, s.tipt); s.tipm.clicked.connect(s.tips)
        head('Work zero (G54)', 'X0 Y0 is always the rotation axis. This is written at the top of every G-code file.'); s.zm = W.QComboBox(); [s.zm.addItem(v, q) for q, v in datum.Z.items()]; s.zv = W.QLineEdit(); s.zv.setMaximumWidth(90); s.zu = W.QLabel(); s.am = W.QComboBox(); [s.am.addItem(v, q) for q, v in datum.ANG.items()]; row(W.QLabel('Z0 at'), s.zm, s.zv, s.zu, W.QLabel('   X+ at'), s.am); s.zm.activated.connect(s.zero); s.am.activated.connect(s.zero); s.zv.editingFinished.connect(s.zero); cur[0].addStretch(); cur[0] = L
        s.ta.clicked.connect(s.add_tool); s.td.clicked.connect(s.del_tool); s.za.clicked.connect(s.add_zone); s.zd.clicked.connect(s.del_zone)
        head('Safety check'); s.chk = W.QLabel(objectName='not'); s.chk.setWordWrap(True); L.addWidget(s.chk); sp.addWidget(y); s.v = Gorunum(); s.player = Player(s); s.cb = W.QComboBox(); [s.cb.addItem(t, v) for t, v in (('Path only', ''), ('Stock left on the part', 'left'), ('Tool turning along the path', 'turn'), ('Path depth order', 'order'), ('Blade shape check, 20 sections', 'sec20'), ('Blade shape check, 30 sections', 'sec30'))]; s.cb.activated.connect(lambda *_: s.load()); b.addWidget(W.QLabel('Colour by')); b.addWidget(s.cb); q = W.QWidget(); h = W.QVBoxLayout(q); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(0); h.addWidget(s.v, 1); h.addWidget(s.player); sp.addWidget(q); sp.setSizes([690, 810])
        s.part.setCurrentText(part); s.part.currentTextChanged.connect(s.load); s.unit.currentTextChanged.connect(s.units); s.ot.itemSelectionChanged.connect(s.draw); s.ot.itemChanged.connect(lambda i: s.edit(i, 0)); s.tt.itemChanged.connect(lambda i: s.edit(i, 1)); s.zt.itemChanged.connect(s.zone_edit)
        s.mach.activated.connect(s.machine); s.bt[0].clicked.connect(lambda: s.run(['calis.py', s.part.currentText()], 'Generating toolpath')); s.bt[1].clicked.connect(lambda: s.run(['dogrula/dogrula.py', s.path('.yol.json'), '--harita', s.path('.left.npz')], 'Verifying', ['lean.py', s.path('.yol.json')])); s.bt[2].clicked.connect(lambda: s.run(['gkod.py', s.path('.yol.json'), s.mach.currentData()], 'Writing G-code', ['dogrula/gkod_oku_vektor.py' if s.mach.currentData() == 'liechti_gomill600' else 'dogrula/gkod_oku.py', s.path('.yol.json'), s.mach.currentData()])); s.load()

    def open_step(s, f=None, opt=None):
        if s.proc: return
        if not f: f, _ = W.QFileDialog.getOpenFileName(s, 'Open STEP', '', 'STEP files (*.step *.stp *.STEP *.STP)')
        if not f: return
        taken = {s.part.itemText(i) for i in range(s.part.count())}
        if not opt:
            d = OpenDialog(s, f, taken)
            if d.exec() != W.QDialog.Accepted: return
            opt = d.name.text().strip(), d.mat.currentData(), d.mach.currentData()
        s.new = opt[0]; s.run(['new_part.py', f, *opt], 'Opening '+os.path.basename(f))

    def opened(s, c):
        l = [q for q in s.log.decode('utf8', 'ignore').splitlines() if q.startswith('{')]; r = json.loads(l[-1]) if l else {}; n, s.new = s.new, None
        if c == 0 and r.get('ok'):
            s.part.blockSignals(True); s.part.addItem(n) if s.part.findText(n) < 0 else None; s.part.setCurrentText(n); s.part.blockSignals(False); s.col.setChecked(True); s.load(); s.statusBar().showMessage('%s opened: %d blades, recognition %d%% sure. The path is NOT calculated yet: check the colours, then press Generate toolpath.' % (n, r['blades'], round(100*r['confidence']))); return
        t = r.get('refused') or 'The program stopped with an error. Last line: '+(s.log.decode('utf8', 'ignore').strip().splitlines() or ['none'])[-1][:300]; s.statusBar().showMessage('Part not opened: '+t); s.last = t; s.chk.setText('<b style="color:#b3261e">The new part was not opened.</b> The screen still shows the old part, %s.<br>%s' % (s.part.currentText(), html.escape(t)))
        if QtGui.QGuiApplication.platformName() != 'offscreen': W.QMessageBox.warning(s, 'Part not opened', t)

    def table(s, h):
        t = W.QTableWidget(0, len(h)); t.setHorizontalHeaderLabels(h); t.verticalHeader().hide(); t.setSelectionBehavior(W.QTableWidget.SelectRows); t.setSelectionMode(W.QTableWidget.SingleSelection); t.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeToContents); t.horizontalHeader().setSectionResizeMode(1, W.QHeaderView.Stretch); t.verticalHeader().setDefaultSectionSize(29); return t

    def path(s, e): return os.path.join(K, 'cikti', s.part.currentText()+e)
    def planf(s): return os.path.join(ROOT, 'ORTAK', 'plan', s.part.currentText()+'.plan.json')
    def u(s, v, d=4): return ('%.*f' % (d, v/25.4)) if s.inch else ('%.*f' % (max(1, d-1), v))
    def units(s, t): s.inch = t == 'inch'; s.show_()

    def load(s, *_):
        if s.player.on: s.player.on = False; s.player.t.stop(); s.player.view(False); s.player.b.setText('Watch machining'); s.player.l.setText('')
        s.plan = json.load(open(s.planf())); r = lambda e: json.load(open(s.path(e))) if os.path.exists(s.path(e)) else None; s.yol, s.dog = r('.yol.json'), r('.dogrula.json'); q = s.plan['tezgah']; s.mach.addItem(OTHER.get(q, q), q) if s.mach.findData(q) < 0 else None; s.mach.setCurrentIndex(s.mach.findData(q)); s.d = s.read_path()
        t = lambda f: os.path.getmtime(f) if os.path.exists(f) else 0; s.stale = t(s.planf()) > t(s.path('.yol.json')) or not s.yol; s.nochk = t(s.path('.dogrula.json')) < t(s.path('.yol.npz'))
        a = np.load(os.path.join(K, 'veri', s.part.currentText()+'.ag.npz')); p = s.v.p; p.clear(); p.enable_lightkit(); 
        if s.col.isChecked():
            e = np.asarray(a['etiket'])[a['Y']]
            for q, (c, t) in COL.items():
                if (e == q).any(): p.add_mesh(pv.PolyData(a['V'], np.c_[np.full((e == q).sum(), 3), a['F'][e == q]]), color=c, label=t)
            p.add_legend(bcolor='#eef1f4', face='rectangle', size=(.17, .24), loc='upper right')
        elif s.cb.currentData() == 'left' and s.left(a): pass
        elif (s.cb.currentData() or '').startswith('sec') and s.sections(int(s.cb.currentData()[3:])): pass
        else: p.add_mesh(pv.PolyData(a['V'], np.c_[np.full(len(a['F']), 3), a['F']]), color='#b9c4ca', smooth_shading=True, split_sharp_edges=True, specular=.3)
        s.act = []; s.show_(); s.ot.blockSignals(True); s.ot.selectRow(next((n for n, i in enumerate(s.plan['islemler']) if i['tip'] == 'kanat_finis'), 0)); s.ot.blockSignals(False); s.shown = s.part.currentText(); s.draw()      # always redraw: the 3D view must never show another part
        import surec; q = surec.repair(s.plan)
        if q: s.save(); s.note('Feed per tooth did not match the table feed in item %s. Corrected without raising the load; generate the toolpath again.' % ', '.join(map(str, q)))

    def left(s, a):
        """finished part coloured by the stock the safety check measured on it"""
        f = s.path('.left.npz')
        if not os.path.exists(f) or s.nochk: s.statusBar().showMessage('Run Verify first: it measures the stock left on the part.'); return False
        from scipy.spatial import cKDTree
        h = np.load(f); S = s.plan['olcu']['kanat_sayisi']; m = pv.PolyData(a['V'], np.c_[np.full(len(a['F']), 3), a['F']]); m = m.compute_normals(split_vertices=True, feature_angle=35, consistent_normals=False, auto_orient_normals=False); V, N = np.asarray(m.points, float), np.asarray(m.point_data['Normals'], float); t = cKDTree(np.c_[h['P'], h['N']]); en = np.full(len(V), 1e9); L = np.zeros(len(V)); k = 25.4 if s.inch else 1.
        for q in range(S): c, z = np.cos(2*np.pi*q/S), np.sin(2*np.pi*q/S); R = np.array([[c, z, 0], [-z, c, 0], [0, 0, 1.]]); d, i = t.query(np.c_[V @ R, N @ R]); y = d < en; en[y] = d[y]; L[y] = h['kalan'][i[y]]
        L[en > 1.2] = np.nan; m.point_data.clear(); m.point_data['left'] = np.maximum(L, 0)/k; u = .1016/k; s.v.p.add_mesh(m, scalars='left', clim=[0, u], cmap=['#c9d3d8', '#8fc7a0', '#e9d558', '#f0932b', '#c8401e'], n_colors=40, above_color='#7a2a86', nan_color='#e4e8ea', smooth_shading=True, scalar_bar_args=dict(title='Stock left (%s), purple = more' % ('in' if s.inch else 'mm'), color='#1f2a33', fmt='%.4f' if s.inch else '%.3f', n_labels=5)); return True

    def sections(s, n):
        """one blade cut into n sections, coloured by how far each one is from a smooth blade; the path is hidden meanwhile"""
        import sections as q
        W.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try: L, w, a = q.check(s.part.currentText(), s.plan['olcu']['kanat_sayisi'], n)
        except Exception as h: s.sec = 'Blade shape check did not work on this part (%s).' % h; return False
        finally: W.QApplication.restoreOverrideCursor()
        k = 25.4 if s.inch else 1.; u = q.limit(s.plan['olcu']['dis_cap'])
        for l in L: l.point_data['off'] = l.point_data['dev']/k; s.v.p.add_mesh(l, scalars='off', clim=[0, 1.5*u/k], cmap=['#2f8f5b', '#e9d558', '#c8401e'], line_width=5, render_lines_as_tubes=True, scalar_bar_args=dict(title='Distance from a smooth blade (%s)' % ('in' if s.inch else 'mm'), color='#1f2a33', fmt='%.4f' if s.inch else '%.3f', n_labels=4))
        m = np.load(os.path.join(K, 'veri', s.part.currentText()+'.ag.npz')); s.v.p.add_mesh(pv.PolyData(m['V'], np.c_[np.full(len(m['F']), 3), m['F']]), color='#b9c4ca', opacity=.25, smooth_shading=True, split_sharp_edges=True); s.sec = 'Blade shape is %s. Largest unevenness %s %s, at section %d of %d (1 = root).' % ('smooth: the model is not the cause of a rough path' if w < u else 'UNEVEN: check this place in CAD', s.u(w), 'in' if s.inch else 'mm', a, n); return True

    def read_path(s):
        """whole file into memory at once: a new calculation may replace it while the window is open"""
        if not s.yol: return None
        for _ in range(20):
            try:
                with np.load(s.path('.yol.npz')) as z: return {q: z[q] for q in z.files}
            except (OSError, ValueError, KeyError, EOFError, __import__('zipfile').BadZipFile): QtCore.QThread.msleep(150)
        return None

    def show_(s):
        s.fill = True; g = datum.load(s.part.currentText()); s.zm.setCurrentIndex(s.zm.findData(g['zmode'])); s.am.setCurrentIndex(s.am.findData(g['angmode'])); s.zv.setText(s.u(g['z'], 4)); s.zv.setEnabled(g['zmode'] == 'custom'); s.zu.setText(('in' if s.inch else 'mm')+' above back face'); s.stk.setText(s.u(s.plan.get('torna_payi', 1.016), 3)); s.stku.setText('in' if s.inch else 'mm'); s.rgh.setText(s.rough_text()); s.rgk.setText(s.root_text()); em = any(i['tip'] == 'kenar_ac' for i in s.plan['islemler']); s.edg.setChecked(em); s.edt.setText('' if em else 'Off: the blade semi-finish takes this stock.'); tm = any(i['tip'] == 'kanat_ucu' for i in s.plan['islemler']); s.tipm.setChecked(tm); s.tipt.setText('' if tm else 'Off: %s %s of turned stock stays on the tips.' % (s.u(s.plan.get('torna_payi', 1.016), 3), 'in' if s.inch else 'mm')); s.rghu.setText('in' if s.inch else 'mm'); s.hubu.setText('in' if s.inch else 'mm'); s.hub.setText(s.hub_text()); q = s.root_item(); s.ovl.setEnabled(bool(q)); s.ovl.setValue(int((q or {}).get('bindirme', 2))); s.hway.setCurrentIndex(max(0, s.hway.findData(s.plan.get('gobek_yolu') or ''))); s.odf.setCurrentIndex(s.odf.findData(s.plan.get('dis_cap_bitirme', '5eksen'))); P, o = s.plan, s.plan['olcu']; q = 'in' if s.inch else 'mm'; s.info.setText('%s   ·   Ø%s × %s %s   ·   %d blades%s' % (MAT[P['malzeme']], s.u(o['dis_cap'], 3), s.u(o['boy'], 3), q, o['kanat_sayisi'], ' + %d splitters' % o['ara_kanat_sayisi'] if o['ara_kanat_sayisi'] else ''))
        def put(t, rows, ed):
            t.setRowCount(len(rows))
            for n, r in enumerate(rows):
                for c, v in enumerate(r):
                    i = W.QTableWidgetItem(str(v)); i.setFlags(i.flags() if c in ed else i.flags() & ~QtCore.Qt.ItemIsEditable)
                    if c > 1: i.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                    t.setItem(n, c, i)
        put(s.ot, [[i['no'], OPS.get(i['tip'], i['tip']), i['takim'], i['n'], s.u(i['vf'], 2), s.u(i['ap']), s.u(i['ae']), s.u(i['kalan_pay'])] for i in P['islemler']], (2, 3, 4, 5, 6, 7)); ck = (s.yol or {}).get('cikma', {})
        put(s.tt, [[t['id'], TIPS[t['tip']], s.u(t['D']), s.u(t['R']), '%g' % t['koniklik'], s.u(t['L_serbest'], 3), s.u(t['cikma'], 3) if t.get('cikma') else ('auto  '+s.u(ck[t['id']]['kullanilan'], 3) if t['id'] in ck else 'auto'), ('%.5f' % (ck[t['id']]['sehim_um_10N']/25400) if s.inch else '%.1f µm' % ck[t['id']]['sehim_um_10N']) if t['id'] in ck else '–'] for t in P['takimlar']], (2, 3, 4, 5, 6))
        s.show_zones()
        s.fill = False
        if s.stale: m = '<b style="color:#a35a00">Plan changed.</b> Generate the toolpath again.' if s.yol else '<b style="color:#a35a00">No toolpath yet.</b> Check the colours and the tools, then press Generate toolpath.'
        elif s.nochk or not s.dog: m = '<b style="color:#a35a00">Not verified yet.</b> Run Verify before writing G-code.'
        elif s.yol.get('atlanan'): m = '<b style="color:#b3261e">Operation %s has no path.</b> The next tools would cut too much, so G-code is locked.' % ', '.join(map(str, s.yol['atlanan']))
        else: ok = s.dogok(); m = '<b style="color:%s">%s</b> by the independent checker. Simulation only, not proven on a machine.' % (('#1c7a45', 'Passed') if ok else ('#b3261e', 'Failed'))
        if s.dog and not s.stale and not s.nochk:                                    # passed = no collision; stock that stays is told separately
            for et, v in (s.dog.get('kalan') or {}).items():
                y = 100-v.get('icinde_0_05', 100)
                if et in ('gobek', 'kanat', 'ara_kanat', 'kok_dolgu') and y > 1: m += '<br><b style="color:#a35a00">Stock stays on the %s:</b> %.0f%% of it, up to %s %s. See Colour by: Stock left on the part.' % (COL[et][1], y, s.u(v['en_cok'], 3), 'in' if s.inch else 'mm')
        w_ = s.plan.get('uyarilar') or []; m += ''.join('<br>• '+x for x in w_); s.chk.setText(m); s.bt[2].setEnabled(not s.stale and not s.nochk and bool(s.dog) and s.dogok() and not s.yol.get('atlanan')); s.statusBar().showMessage('Lengths: %s   Feed: %s/min   Tip bend is for a 10 N (2.2 lbf) side load.' % (q, q))

    def dogok(s): return s.dog.get('sonuc') == 'GECTI'

    def note(s, t): s.show_(); s.statusBar().showMessage(t)

    def add_tool(s):
        d = toolbox.ToolDialog(s, s.plan, max(s.tt.currentRow(), 0), s.inch, OPS)
        if d.exec() == W.QDialog.Accepted: s.save(); s.note('%s added. Press Generate toolpath, then Verify.' % d.new['id'])

    def del_tool(s):
        n = s.tt.currentRow(); T = s.plan['takimlar']
        if n < 0: return s.note('Select a tool first.')
        u = [str(i['no']) for i in s.plan['islemler'] if i['takim'] == T[n]['id']]
        if u: return s.note('%s is used by operation %s. Give those another tool first.' % (T[n]['id'], ', '.join(u)))
        T.pop(n); s.save()

    def add_zone(s): s.plan.setdefault('angle_zones', []).append(dict(op='all', side='both', h=[0, 100], m=[0, 100], deg=list(zones.DEFAULT))); s.save()

    def del_zone(s):
        n = s.zt.currentRow()
        if n < 0: return s.note('Select a zone first.')
        s.plan['angle_zones'].pop(n); s.save()

    def show_zones(s):
        Z = s.plan.get('angle_zones', []); f = s.path('.lean.json'); r = json.load(open(f)) if os.path.exists(f) and not s.stale else []; s.zt.setRowCount(len(Z)); ops = [('All blade operations', 'all')]+[('%d %s' % (i['no'], OPS.get(i['tip'], i['tip'])), str(i['no'])) for i in s.plan['islemler'] if i['tip'] in ('kanat_yari_finis', 'kanat_finis', 'dolgu_yari_finis', 'dolgu_finis')]
        for n, z in enumerate(Z):
            for c, (opt, val) in enumerate(((ops, str(z['op'])), ([(v, k) for k, v in zones.SIDES.items()], z['side']))):
                q = W.QComboBox(); [q.addItem(a, b) for a, b in opt]; q.setCurrentIndex(max(q.findData(val), 0)); q.activated.connect(lambda _, n=n, c=c, q=q: s.zone_pick(n, c, q.currentData())); s.zt.setCellWidget(n, c, q)
            hit = [y['inside'] for x in r for y in x.get('zones', []) if all(y.get(k) == z.get(k) for k in ('op', 'side', 'h', 'm', 'deg')) and y['inside'] is not None]
            for c, v in enumerate((*z['h'], *z['m'], *z['deg'], '%.0f %%' % min(hit) if hit else '–')): i = W.QTableWidgetItem(v if isinstance(v, str) else '%g' % v); i.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter); i.setFlags(i.flags() if c < 6 else i.flags() & ~QtCore.Qt.ItemIsEditable); s.zt.setItem(n, c+2, i)

    def zone_pick(s, n, c, v): s.plan['angle_zones'][n]['op' if c == 0 else 'side'] = v; s.save()

    def zone_edit(s, it):
        if s.fill or it.column() < 2 or it.column() > 7: return
        z = s.plan['angle_zones'][it.row()]; q = json.loads(json.dumps(z)); k = ('h', 'm', 'deg')[(it.column()-2)//2]
        try: q[k][(it.column()-2) % 2] = float(it.text().replace(',', '.').replace('%', '').replace('°', ''))
        except ValueError: return s.note('Not a valid number, value kept.')
        e = zones.problem(q, s.plan['takimlar'])
        if e: return s.note(e+' Value kept.')
        z.update(q); s.save()

    def edit(s, it, kind):
        if s.fill: return
        x = it.text().replace('auto', '').strip().replace(',', '.'); k = 25.4 if s.inch else 1.; c = it.column(); r = (s.plan['takimlar'] if kind else s.plan['islemler'])[it.row()]
        if not kind and c == 2:
            t = it.text().strip().upper()
            if t not in [q['id'] for q in s.plan['takimlar']]: return s.note('There is no tool %s. Add it in the Tools tab first.' % t)
            r['takim'] = t; return s.typed()
        try:
            f = ('id', '', 'D', 'R', 'koniklik', 'L_serbest', 'cikma')[c] if kind else ('no', '', '', 'n', 'vf', 'ap', 'ae', 'kalan_pay')[c]
            if f == 'cikma' and not x: r.pop('cikma', None)
            else:
                v = float(x)
                if v < 0 or (v == 0 and f not in ('kalan_pay', 'koniklik')): raise ValueError
                r[f] = max(int(v), 1) if f == 'n' else v if f == 'koniklik' else round(v*k, 5)
                if f == 'D' and r['tip'] != 'bull': r['R'] = r['D']/2
        except ValueError: s.statusBar().showMessage('Not a valid number, value kept.'); return s.show_()
        s.typed()

    def typed(s):
        """rpm, feed or tool typed by hand: those values stand, feed per tooth and cutting speed in the plan follow them"""
        import surec; T = {t['id']: t for t in s.plan['takimlar']}
        for i in s.plan['islemler']: i.update(surec.real(i, T[i['takim']]))
        s.save()

    def rough(s):
        if s.fill: return
        K_ = [i for i in s.plan['islemler'] if i['sinif'] == 'kaba']; semi = max([i['kalan_pay'] for i in s.plan['islemler'] if i['sinif'] == 'yari_finis'] or [0.])
        if s.rgh.text() == s.rough_text() and s.rgk.text() == s.root_text(): return
        try: v, r = (float(q.text().replace(',', '.'))*(25.4 if s.inch else 1) for q in (s.rgh, s.rgk)); assert semi+.05 <= v <= 3.5 and v-1e-3 <= r <= 3.5
        except (ValueError, AssertionError): return s.note('Stock must be between %s and %s %s, and the root cannot have less than the tip. Values kept.' % (s.u(semi+.05, 3), s.u(3.5, 3), 'in' if s.inch else 'mm'))
        for i in K_: i['kalan_pay'] = round(v, 4); i['kalan_pay_kok'] = round(r, 4) if r > v+2e-3 else None
        s.save()

    def root_text(s): q = next((i for i in s.plan['islemler'] if i['sinif'] == 'kaba'), {}); return s.u(q.get('kalan_pay_kok') or q.get('kalan_pay', 0), 3)

    def hub_text(s): return s.u(next((i.get('kalan_pay_dip', .5) for i in s.plan['islemler'] if i['tip'] == 'paket'), .5), 3)

    def root_item(s): return next((i for i in s.plan['islemler'] if i['tip'] in ('kok_gobek_finis', 'dolgu_finis')), None)

    def hubstock(s):
        if s.fill or s.hub.text() == s.hub_text(): return
        semi = max([i['kalan_pay'] for i in s.plan['islemler'] if i['sinif'] == 'yari_finis'] or [0.])
        try: v = float(s.hub.text().replace(',', '.'))*(25.4 if s.inch else 1); assert semi+.05 <= v <= 2.
        except (ValueError, AssertionError): return s.note('Hub stock must be between %s and %s %s. Value kept.' % (s.u(semi+.05, 3), s.u(2., 3), 'in' if s.inch else 'mm'))
        for i in s.plan['islemler']:
            if i['tip'] in ('paket', 'kenar_ac'): i['kalan_pay_dip'] = round(v, 4)
        s.save()

    def overlap(s, n):
        q = s.root_item()
        if s.fill or not q or int(q.get('bindirme', 2)) == n: return
        q['bindirme'] = int(n); s.save()

    def hubway(s, *_): s.plan['gobek_yolu'] = s.hway.currentData() or None; s.save()

    def edges(s, on):
        import surec; surec.set_edges(s.plan, on); s.save()

    def tips(s, on):
        import surec; surec.set_tips(s.plan, on); s.save()

    def rough_text(s): v = sorted({s.u(i['kalan_pay'], 3) for i in s.plan['islemler'] if i['sinif'] == 'kaba'}); return v[0] if len(v) == 1 else 'mixed'

    def zero(s, *_):
        if s.fill: return
        n = s.part.currentText()
        try: v = float(s.zv.text().replace(',', '.'))*(25.4 if s.inch else 1); assert abs(v) < 1000
        except (ValueError, AssertionError): s.show_(); return s.statusBar().showMessage('Not a valid distance, value kept.')
        old = datum.load(n); m = s.zm.currentData(); v = v if m == 'custom' and abs(v-old['z']) > 2e-3 else old['z']; q = datum.save(n, m, s.am.currentData(), v)
        if q != old: s.show_(); s.statusBar().showMessage('Work zero changed. Write the G-code again; older files use the previous zero.')

    def blank(s, *_):
        if s.fill: return
        try: v = float(s.stk.text().replace(',', '.'))*(25.4 if s.inch else 1); assert 0 < v <= 5
        except (ValueError, AssertionError): s.show_(); return s.statusBar().showMessage('Stock must be a number above 0 and up to 0.2 in (5 mm). Value kept.')
        if abs(v-s.plan.get('torna_payi', 1.016)) < 2e-3 and s.odf.currentData() == s.plan.get('dis_cap_bitirme', '5eksen'): return
        s.plan['torna_payi'] = round(v, 4); s.plan['dis_cap_bitirme'] = s.odf.currentData(); s.save()

    def machine(s, *_): s.plan['tezgah'] = s.mach.currentData(); s.save()
    def save(s):
        import surec; e = surec.feed_errors(s.plan)
        if e: s.plan = json.load(open(s.planf())); return s.note('Not saved. '+' '.join(e))
        json.dump(s.plan, open(s.planf(), 'w'), ensure_ascii=False, indent=1); s.stale = True; s.show_()

    def draw(s):
        if s.player.on: return
        p = s.v.p; [p.remove_actor(a) for a in s.act]; s.act = []; n = s.ot.currentRow()
        if (s.cb.currentData() or '').startswith('sec') and not s.col.isChecked(): s.statusBar().showMessage(s.sec); return s.v.render()
        if s.d is None or n < 0 or s.col.isChecked(): q = s.plan['olcu']['dis_cap']; p.camera_position = [(1.7*q, -1.7*q, 1.9*q), (0, 0, .4*s.plan['olcu']['boy']), (0, 0, 1)]; return s.v.render()
        k = s.d['op'] == s.plan['islemler'][n]['no']; U, E, T = s.d['uc'][k], s.d['eks'][k], s.d['tur'][k]
        if not len(U): return s.v.render()
        mode = s.cb.currentData()
        if mode in ('turn', 'order'):
            i = np.flatnonzero(T[1:] == 1); l = pv.PolyData(U, lines=np.c_[np.full(len(i), 2), i, i+1].ravel()); a = np.degrees(np.arccos(np.clip((E[1:]*E[:-1]).sum(1), -1, 1)))/np.maximum(np.linalg.norm(np.diff(U+E*s.yol['takimlar'][s.plan['islemler'][n]['takim']]['R'], axis=0), axis=1), .05); x = (a[i]*(25.4 if s.inch else 1) if mode == 'turn' else np.linspace(0, 100, len(i))); l.cell_data['c'] = x; s.act.append(p.add_mesh(l, scalars='c', cmap='turbo', line_width=2.4, clim=[0, 10*(25.4 if s.inch else 1)] if mode == 'turn' else [0, 100], reset_camera=False, scalar_bar_args=dict(title='Tool turning, degrees per '+('inch' if s.inch else 'mm') if mode == 'turn' else 'Order, % of the operation', color='#1f2a33', fmt='%.0f')))
        for t, c, w in ((1, '#c8401e', 1.6), (2, '#1c7a45', 1.6))[1 if mode in ('turn', 'order') else 0:]:
            i = np.flatnonzero(T[1:] == t)
            if len(i): s.act.append(p.add_mesh(pv.PolyData(U, lines=np.c_[np.full(len(i), 2), i, i+1].ravel()), color=c, line_width=w, reset_camera=False))
        i = np.flatnonzero(T == 1); m = U[i].mean(0); m = m/max(np.hypot(*m[:2]), 1e-6); g = np.array([95*m[0]-55*m[1], 95*m[1]+55*m[0], 105.]); g /= np.linalg.norm(g); q = E[i] @ g; w = np.abs(q-.05)+.6*np.maximum(.3-E[i][:, 2], 0); j = i[int(np.argmin(w))];      # holder shown side-on, not in front of the path
        t = s.yol['takimlar'][s.plan['islemler'][n]['takim']]; h = np.array(t['profil']); a = E[j]; b = np.cross(a, [1, 0, 0] if abs(a[0]) < .9 else [0, 1, 0]); b /= np.linalg.norm(b); g = np.cross(a, b); f = np.linspace(0, 2*np.pi, 49)
        for lo, hi, c in ((0, t['h_kesici'], '#d9a514'), (t['h_kesici'], t['h_tutucu'], '#8d979d'), (t['h_tutucu'], t['h_tutucu']+39, '#4a565e')):
            q = h[(h[:, 0] >= lo-1e-9) & (h[:, 0] <= hi)]; q = np.vstack([[lo+1e-6, np.interp(lo+1e-6, *h.T)], q, [hi, np.interp(hi, *h.T)]]) if lo else np.vstack([q, [hi, np.interp(hi, *h.T)]])
            X = U[j]+q[:, 0, None, None]*a+q[:, 1, None, None]*(np.cos(f)[None, :, None]*b+np.sin(f)[None, :, None]*g); s.act.append(p.add_mesh(pv.StructuredGrid(X[..., 0:1], X[..., 1:2], X[..., 2:3]), color=c, smooth_shading=True, reset_camera=False, opacity=1. if lo < t['h_tutucu'] else .35))
        m = U[T == 1].mean(0); m = m/max(np.hypot(*m[:2]), 1e-6); q = s.plan['olcu']['dis_cap']/66.; p.camera_position = [(95*m[0]*q-55*m[1]*q, 95*m[1]*q+55*m[0]*q, 105*q), (6*m[0]*q, 6*m[1]*q, .5*s.plan['olcu']['boy']), (0, 0, 1)]; p.camera.zoom(1.05); s.v.render()

    def stop(s):
        """ends the calculation; finished operations stay saved and are not calculated again"""
        if s.proc: s.halted = True; s.proc.kill()

    def run(s, a, what, then=None):
        if s.proc: return
        s.halted = False; s.halt.setEnabled('G-code' not in what)      # half-written G-code must not stay behind
        s.proc = QtCore.QProcess(s); s.proc.setWorkingDirectory(ROOT); s.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels); s.log = b''; [q.setEnabled(False) for q in (*s.bt, s.op, s.part)]; s.statusBar().showMessage(what+'…')
        t0 = QtCore.QElapsedTimer(); t0.start(); s.clock = QtCore.QTimer(s)
        def tick(): q = t0.elapsed()//1000; l = s.log[-4000:].decode('utf8', 'ignore').strip().splitlines(); s.statusBar().showMessage('%s · %d:%02d · %s' % (what, q//60, q % 60, l[-1][:130] if l else 'starting'))
        s.clock.timeout.connect(tick); s.clock.start(1000)
        def out(): s.log += bytes(s.proc.readAll()); tick()
        def end(c, _):
            s.clock.stop(); s.proc = None; s.halt.setEnabled(False); [q.setEnabled(True) for q in (*s.bt[:2], s.op, s.part)]
            if s.halted: s.new = None; s.load(); return s.statusBar().showMessage(what+' was stopped by you. Finished operations are kept.')
            if s.new: s.show_(); return s.opened(c)
            if then and c == 0: return s.run(then, 'Reading the G-code back' if 'gkod' in then[0] else 'Measuring tool angles')
            if c == 0 and a[0] in ('calis.py', 'dogrula/dogrula.py', 'lean.py'): s.col.blockSignals(True); s.col.setChecked(False); s.col.blockSignals(False)      # face colours hide the path
            s.load(); s.statusBar().showMessage((what+(' finished. Files are in '+os.path.join('YOL', 'cikti') if 'G-code' in what and c == 0 else ' finished.' if c == 0 else ' FAILED. Do not use the G-code files.' if 'G-code' in what else ' stopped with a problem, see the safety check.')))
        s.proc.readyRead.connect(out); s.proc.finished.connect(end); s.proc.start(sys.executable, [os.path.join(K, a[0])]+a[1:])


if __name__ == '__main__':
    sys.modules['app'] = sys.modules['__main__']
    q = W.QApplication(sys.argv); light(q); w = App(next((a for a in sys.argv[1:] if not a.startswith('-') and os.path.exists(os.path.join(ROOT, 'ORTAK', 'plan', a+'.plan.json'))), 'K1')); w.show(); w.raise_(); w.activateWindow()
    if '--shot' in sys.argv:
        f = sys.argv[sys.argv.index('--shot')+1]; [q.processEvents() for _ in range(20)]; w.grab().save(f+'_inch.png'); w.unit.setCurrentText('mm'); w.ot.selectRow(1); [q.processEvents() for _ in range(20)]; w.grab().save(f+'_mm.png'); sys.exit()
    sys.exit(q.exec())
