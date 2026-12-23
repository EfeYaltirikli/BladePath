"""Folders and Python environments (Mac and Windows)."""
import os, sys
YOL = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(YOL); PLAN = os.path.join(ROOT, 'ORTAK', 'plan'); PART = os.path.join(ROOT, 'ORTAK', 'parca'); DATA = os.path.join(YOL, 'veri'); OUT = os.path.join(YOL, 'cikti')


def python(step=False):
    """main environment, or the separate one that reads STEP files (its libraries clash with the 3D view). The exe, and a Python that has both, do everything themselves."""
    if getattr(sys, 'frozen', False): return sys.executable                          # bladepath_start.py runs .py files like Python does
    if step:
        import importlib.util
        if importlib.util.find_spec('OCP') and importlib.util.find_spec('PySide6'): return sys.executable
    v = os.path.join(ROOT, 'UYGULAMA', '.venv_step' if step else '.venv'); f = os.path.join(v, 'Scripts', 'python.exe') if os.name == 'nt' else os.path.join(v, 'bin', 'python')
    if not os.path.exists(f):
        if step: raise RuntimeError('STEP reader is not installed (missing %s). Run the setup file first.' % f)
        return sys.executable
    return f


def mesh(j):
    """surface file of a result; results copied from another computer hold that computer's folder, then our own folder is used"""
    f = j.get('ag') or ''
    return f if os.path.isfile(f) else os.path.join(DATA, j['parca']+'.ag.npz')
