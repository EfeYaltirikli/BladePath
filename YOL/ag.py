"""STEP -> tanınmış, ince üçgen ağ (npz: V,F,Y,etiket). .venv_step ile.  Kullanım: ag.py <parça.step> <çıktı.npz> [sapma mm]"""
import os, sys, pickle
import numpy as np
K = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ASISTAN')
sys.path[:0] = [os.path.join(K, 'tanima'), os.path.join(K, 'parca')]
import tani as T
from stl import ag
from oznitelik import oku
from OCP.BRepTools import BRepTools

if __name__ == '__main__':
    d = T.tani(os.path.join(K, 'tanima', 'model.pkl'), sys.argv[1]); s = oku(sys.argv[1]); BRepTools.Clean_s(s)
    V, F, Y = ag(s, float(sys.argv[3]) if len(sys.argv) > 3 else .003, .08)
    q, u = d['q'], d['u']
    if abs(abs(u[2])-1) > 1e-6 or np.hypot(*q[:2]) > 1e-3: raise SystemExit('parca ekseni Z degil: once dondurulmeli')
    np.savez_compressed(sys.argv[2], V=V, F=F, Y=Y, etiket=d['etiket'], guven=d['guven']); print(len(V), len(F), dict(zip(*np.unique(d['etiket'], return_counts=True))), 'en dusuk guven', d['guven'].min().round(2))
