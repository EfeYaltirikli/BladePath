"""Checks the whole program on this computer with our own sample wheel (no company data): STEP -> plan -> toolpath -> safety check -> G-code -> read back -> window.
Run TEST_WINDOWS.bat, or: UYGULAMA/.venv/bin/python YOL/selftest.py [--quick]     Result: selftest_report.txt"""
import glob, json, os, platform, subprocess, sys, time
import paths
N = 'selftest'; REF = os.path.join(paths.YOL, 'test', 'selftest_ref.json'); OK = []; LOG = []; ENV = dict(os.environ, PYTHONUTF8='1', QT_QPA_PLATFORM='offscreen')


def say(t): print(t, flush=True); LOG.append(t)


def step(what, args, good=lambda o: True):
    t = time.time(); r = subprocess.run([sys.executable]+args, capture_output=True, text=True, encoding='utf-8', errors='replace', cwd=paths.ROOT, env=ENV); o = r.stdout+r.stderr; ok = r.returncode == 0 and good(o); OK.append(ok); say('%-4s %-34s %5.0f s' % ('OK' if ok else 'FAIL', what, time.time()-t))
    if not ok: say('     '+'\n     '.join(o.strip().splitlines()[-12:]))
    return ok


def clean():
    for f in glob.glob(os.path.join(paths.DATA, N+'.*'))+glob.glob(os.path.join(paths.OUT, N+'[._]*'))+[os.path.join(paths.PART, N+'.step'), os.path.join(paths.PLAN, N+'.plan.json')]:
        if os.path.exists(f): os.remove(f)


WINDOW = """
import os, sys; sys.path.insert(0, %r); import app
q = app.W.QApplication([]); w = app.App(%r); w.show(); [q.processEvents() for _ in range(20)]; w.ot.selectRow(0); [q.processEvents() for _ in range(20)]; print('rows', w.ot.rowCount()); assert w.ot.rowCount() >= 6; w.close()
"""

if __name__ == '__main__':
    os.makedirs(paths.OUT, exist_ok=True); clean(); say('BladePath self test, %s, Python %s, %d processors' % (platform.platform(), platform.python_version(), os.cpu_count())); y = lambda *a: os.path.join(paths.YOL, *a); j = y('cikti', N+'.yol.json')
    a = step('Open STEP and plan', [y('new_part.py'), os.path.join(paths.PART, 'T1.step'), N, 'IN718', 'liechti_gomill600'], lambda o: '"ok": true' in o)
    if a and '--quick' not in sys.argv:
        a = step('Calculate toolpath', [y('calis.py'), N])
        a = a and step('Safety check', [y('dogrula', 'dogrula.py'), j]); a = a and step('Write G-code', [y('gkod.py'), j, 'liechti_gomill600']) and step('Read G-code back', [y('dogrula', 'gkod_oku_vektor.py'), j, 'liechti_gomill600'], lambda o: 'PASS' in o)
        if a:
            r = json.load(open(j, encoding='utf-8')); m = dict(items=len(r['islemler']), minutes=round(sum(q.get('kesme_dk', 0) for q in r.get('rapor', {}).values()), 2) if isinstance(r.get('rapor'), dict) else 0); d = json.load(open(j[:-9]+'.dogrula.json', encoding='utf-8')); m['check'] = d.get('sonuc')
            if '--ref' in sys.argv: json.dump(m, open(REF, 'w', encoding='utf-8'))
            f = json.load(open(REF, encoding='utf-8')); same = m['items'] == f['items'] and m['check'] == f['check'] and abs(m['minutes']-f['minutes']) <= .02*max(f['minutes'], 1); OK.append(same); say('%-4s Same result as on the Mac: %s / %s' % ('OK' if same else 'FAIL', m, f))
    step('Window opens', ['-c', WINDOW % (paths.YOL, N if a else 'K1')]); clean(); g = all(OK); say('RESULT: '+('PASS' if g else 'FAIL')); open(os.path.join(paths.ROOT, 'selftest_report.txt'), 'w', encoding='utf-8').write('\n'.join(LOG)+'\n'); sys.exit(0 if g else 1)
