"""STEP -> tanınmış yüzler + ağ (npz). Kullanım: tani.py <model> <parça.step> <çıktı.npz>   (.venv_step ile)"""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'parca'))
import ogren
from oznitelik import cikar, oku
from stl import ag


def tani(model, step):
    s = oku(step); X, K, g, olc = cikar(s); m = ogren.Orman(); d = pickle.load(open(model, 'rb')); m.agac, m.nc, m.n = d['agac'], d['nc'], len(d['agac'])
    p = dict(G=ogren.komsu(X, np.array(K)), g=ogren.grup(X)); O = ogren.tahmin(m, p)
    V, F, Y = ag(s); kr = np.array([np.percentile(np.maximum(q['k'][:, 1], 0), 75) for q in olc])    # içbükey eğrilik (1/mm)
    return dict(V=V, F=F, Y=Y, K=np.array(K), etiket=np.array(ogren.S)[O.argmax(1)], guven=O.max(1), kopya=p['g'], icbukey=kr, q=g['q'], u=g['u'], alan=np.array([q['alan'] for q in olc]))


if __name__ == '__main__': np.savez_compressed(sys.argv[3], **tani(sys.argv[1], sys.argv[2]))
