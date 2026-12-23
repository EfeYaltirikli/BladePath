"""The only file that is built into BladePath.exe: Python + libraries. The program itself stays as plain .py files next to it, so an update needs no new build.
BladePath.exe            opens the program
BladePath.exe --test     runs the self test"""
import os, sys

# standard library parts and packages the plain files need (PyInstaller cannot see those files)
import argparse, base64, bisect, collections, colorsys, contextlib, copy, csv, dataclasses, datetime, functools, glob, hashlib, heapq, importlib.util, io, itertools, json, logging, lzma, math, multiprocessing, pickle, platform, random, re, runpy, shutil, statistics, string, struct, subprocess, tempfile, textwrap, threading, time, traceback, types, uuid, warnings, zipfile
if False:
    import numpy, scipy, scipy.interpolate, scipy.ndimage, scipy.optimize, scipy.sparse, scipy.sparse.csgraph, scipy.spatial, scipy.spatial.transform, scipy.special, numba, contourpy, matplotlib, matplotlib.pyplot, matplotlib.backends.backend_agg, manifold3d, pyclipr, pyvista, vtk, PySide6.QtCore, PySide6.QtGui, PySide6.QtWidgets, vtkmodules.all, vtkmodules.qt.QVTKRenderWindowInteractor, vtkmodules.util.numpy_support


def root():
    """the program folder: where YOL/app.py is, looking upwards from the exe"""
    d = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, 'frozen', False) else __file__))
    for _ in range(5):
        if os.path.exists(os.path.join(d, 'YOL', 'app.py')): return d
        d = os.path.dirname(d)
    print('The folder YOL was not found. Keep BladePath.exe inside the program folder (it may stay in dist).'); input('Press Enter'); sys.exit(1)


def main():
    a = sys.argv[1:]; os.environ['PYTHONUTF8'] = '1'
    for f in (sys.stdout, sys.stderr):
        if f is not None and hasattr(f, 'reconfigure'): f.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
    if a and a[0] == '-c':                                                             # used by the program for its own helpers
        sys.argv = ['-c']+a[2:]; sys.path.insert(0, ''); exec(compile(a[1], '<string>', 'exec'), {'__name__': '__main__'}); return
    if a and a[0].endswith('.py') and os.path.exists(a[0]): f, a = a[0], a[1:]
    elif a and a[0] == '--test': f, a = os.path.join(root(), 'YOL', 'selftest.py'), a[1:]
    else: f = os.path.join(root(), 'YOL', 'app.py')
    f = os.path.abspath(f); sys.argv = [f]+a; sys.path.insert(0, os.path.dirname(f)); runpy.run_path(f, run_name='__main__')


if __name__ == '__main__': multiprocessing.freeze_support(); main()
