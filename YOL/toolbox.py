"""Tools the user defines: own list (kept in ORTAK/my_tools.json, so a program update does not touch it) and the window to define one."""
import json, os, re
from PySide6 import QtWidgets as W
import paths, surec, takim
FILE = os.path.join(paths.ROOT, 'ORTAK', 'my_tools.json'); TYPES = (('Ball nose', 'kure'), ('Taper ball nose', 'konik_kure')); KEYS = ('tip', 'D', 'R', 'koniklik', 'L_serbest', 'z', 'sap', 'cikma', 'holder')


def mine(): return json.load(open(FILE, encoding='utf-8')) if os.path.exists(FILE) else {}


def keep(name, t):
    L = mine(); L[name] = {k: t[k] for k in KEYS if t.get(k) is not None}; json.dump(L, open(FILE, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


def problem(t):
    """reason why this tool cannot be used, or None. Lengths in mm"""
    if not .3 <= t['D'] <= 25: return 'Diameter must be between 0.3 and 25 mm (0.012-0.98 in).'
    if not 0 <= t['koniklik'] <= 15: return 'Taper must be between 0 and 15 degrees per side.'
    if t['tip'] == 'konik_kure' and t['koniklik'] == 0: return 'A taper ball needs a taper angle. Choose Ball nose for a straight tool.'
    if not t['D']/2 < t['L_serbest'] <= 200: return 'Cutting length must be longer than the ball radius and at most 200 mm.'
    if not 1 <= t['z'] <= 12: return 'Number of teeth must be between 1 and 12.'
    if t.get('sap') and t['sap'] < t['D'] and not t.get('holder'): return 'The shank is thinner than the cutter: give your own holder size too.'
    if not t.get('holder') and (t.get('sap') or t['D']) > max(takim.HAIMER): return 'The built-in HAIMER list ends at a %d mm shank. Give your own holder size.' % max(takim.HAIMER)
    if not t.get('holder') and t.get('sap') and t['sap'] not in takim.HAIMER: return 'Built-in HAIMER holders exist for %s mm shanks. Choose one of these or give your own holder size.' % ', '.join(map(str, takim.HAIMER))
    h = t.get('holder')
    if h and not (max(t.get('sap') or t['D'], 1) < h['nose'] <= h['end'] <= 100 and 1 <= h['cone'] <= 200): return 'Holder: the nose must be thicker than the shank, the cone end at least as thick as the nose, and the cone 1-200 mm long.'
    if t.get('cikma') and t['cikma'] < t['L_serbest']+3: return 'Stick-out must be at least 3 mm more than the cutting length.'
    try: takim.Takim(dict(t, id='T0'))
    except Exception as e: return 'This tool shape cannot be built (%s).' % type(e).__name__


class ToolDialog(W.QDialog):
    def __init__(s, ust, plan, start, inch, names):
        super().__init__(ust); s.setWindowTitle('Define a tool'); s.k = 25.4 if inch else 1.; u = 'in' if inch else 'mm'; s.plan = plan; s.src = [('Copy of '+t['id'], t) for t in plan['takimlar']]+[('My tools: '+n, dict(t, name=n)) for n, t in mine().items()]; L = W.QFormLayout(s)
        s.base = W.QComboBox(); [s.base.addItem(n) for n, _ in s.src]; s.base.setCurrentIndex(start); L.addRow('Start from', s.base); s.tip = W.QComboBox(); [s.tip.addItem(a, b) for a, b in TYPES]; L.addRow('Type', s.tip); s.f = {}
        for q, t, h in (('D', 'Diameter (%s)' % u, ''), ('koniklik', 'Taper per side (degrees)', ''), ('L_serbest', 'Cutting length (%s)' % u, ''), ('z', 'Teeth', ''), ('sap', 'Shank diameter (%s)' % u, 'empty = automatic'), ('cikma', 'Stick-out from holder (%s)' % u, 'empty = shortest safe length + 10%')): s.f[q] = W.QLineEdit(); s.f[q].setPlaceholderText(h); L.addRow(t, s.f[q])
        s.own = W.QCheckBox('My own holder (otherwise HAIMER shrink fit, HSK-A63)'); L.addRow(s.own)
        for q, t in (('nose', 'Holder nose diameter (%s)' % u), ('end', 'Diameter where the cone ends (%s)' % u), ('cone', 'Cone length (%s)' % u)): s.f[q] = W.QLineEdit(); L.addRow(t, s.f[q])
        s.ops = []; L.addRow(W.QLabel('Use it in:'))
        for i in plan['islemler']: c = W.QCheckBox('%d  %s   (now %s)' % (i['no'], names.get(i['tip'], i['tip']), i['takim'])); L.addRow(c); s.ops.append((i['no'], c))
        s.fit = W.QCheckBox('Adjust rpm, feed, depth and step-over to the new diameter'); s.fit.setChecked(True); L.addRow(s.fit); s.name = W.QLineEdit(); s.name.setPlaceholderText('empty = only for this part'); L.addRow('Save in my tools as', s.name); s.msg = W.QLabel('Enter the sizes from the tool catalogue. After saving, generate and verify the path again.'); s.msg.setWordWrap(True); s.msg.setMinimumHeight(52); L.addRow(s.msg)
        b = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel); b.button(W.QDialogButtonBox.Ok).setText('Add tool'); b.accepted.connect(s.ok); b.rejected.connect(s.reject); L.addRow(b); s.base.currentIndexChanged.connect(s.fill); s.own.toggled.connect(s.show_own); s.tip.currentIndexChanged.connect(s.show_own); s.fill()

    def show_own(s, *_): [s.f[q].setEnabled(s.own.isChecked()) for q in ('nose', 'end', 'cone')]; s.f['koniklik'].setEnabled(s.tip.currentData() == 'konik_kure')

    def fill(s, *_):
        t = s.src[s.base.currentIndex()][1]; h = t.get('holder') or {}; g = lambda v, k=1.: '' if v is None else '%g' % round(v/k, 4); s.tip.setCurrentIndex(max(s.tip.findData(t['tip']), 0)); s.own.setChecked(bool(h)); s.name.setText(t.get('name', ''))
        for q in s.f: s.f[q].setText(g(t.get(q), 1. if q in ('koniklik', 'z') else s.k) if q not in ('nose', 'end', 'cone') else g(h.get(q), s.k))
        s.show_own()

    def tool(s):
        def g(q):
            x = s.f[q].text().strip().replace(',', '.')
            return None if not x else float(x) if q in ('koniklik', 'z') else round(float(x)*s.k, 4)
        t = dict(tip=s.tip.currentData(), **{q: g(q) for q in ('D', 'koniklik', 'L_serbest', 'z', 'sap', 'cikma')}); t['koniklik'] = t['koniklik'] if t['tip'] == 'konik_kure' else 0.
        if any(t[q] is None for q in ('D', 'koniklik', 'L_serbest', 'z')): raise ValueError
        t['z'] = int(t['z']); t['R'] = t['D']/2; t['sap'] = t['sap'] and (round(t['sap']) if abs(t['sap']-round(t['sap'])) < .02 else t['sap'])
        if s.own.isChecked(): t['holder'] = {q: g(q) for q in ('nose', 'end', 'cone')}
        if s.own.isChecked() and None in t['holder'].values(): raise ValueError
        return {k: v for k, v in t.items() if v is not None}

    def bad(s, m): s.msg.setText('<b style="color:#b3261e">%s</b>' % m)

    def ok(s):
        try: t = s.tool()
        except ValueError: return s.bad('Diameter, taper, cutting length and teeth (and all three holder sizes, if you use your own) must be numbers.')
        e = problem(t); n = s.name.text().strip()
        if e: return s.bad(e)
        if n and not re.fullmatch(r'[\w .,+-]{1,40}', n): return s.bad('Use only letters, numbers, spaces and . , + - in the name.')
        t['id'] = 'T%d' % (1+max(int(q['id'][1:]) for q in s.plan['takimlar'])); s.plan['takimlar'].append(t)
        for no, c in s.ops:
            if c.isChecked(): surec.give_tool(s.plan, no, t['id'], s.fit.isChecked())
        if n: keep(n, t)
        s.new = t; s.accept()
