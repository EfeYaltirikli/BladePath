"""Yüz sınıflandırıcı: rastgele ağaç ormanı (yalnız numpy). Bölme her zaman PARÇA veya AİLE bazında.
Kullanım: ogren.py dene <klasör>   -> aile içi + hiç görülmemiş aile sonuçları
          ogren.py kaydet <klasör> <model.npz>"""
import glob, os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
S = ['gobek', 'kanat', 'kanat_kenari', 'kanat_ucu', 'kok_dolgu', 'delik', 'govde']
BIR = dict(ara_kanat='kanat', hucum_kenari='kanat_kenari', firar_kenari='kanat_kenari')   # ara kanat / giriş-çıkış ayrımı kuralla yapılır


def komsu(X, K):
    n, m = X.shape; Sx = np.zeros((n, 3, m)); W = np.zeros((n, 3)); K = np.asarray(K, float).reshape(-1, 4)
    i, j, L = K[:, 0].astype(int), K[:, 1].astype(int), K[:, 2]; t = np.array([2, 0, 1])[K[:, 3].astype(int)]   # 0 teğet->2, 1 içbükey->0, -1 dışbükey->1
    for a, b in ((i, j), (j, i)): np.add.at(Sx, (a, t), L[:, None]*X[b]); np.add.at(W, (a, t), L)
    O = Sx.sum(1)/(W.sum(1)[:, None]+1e-9); O2 = np.zeros((n, m)); w = np.zeros(n)
    for a, b in ((i, j), (j, i)): np.add.at(O2, a, L[:, None]*O[b]); np.add.at(w, a, L)
    return np.hstack([X, (Sx/(W[..., None]+1e-9)).reshape(n, -1), O2/(w[:, None]+1e-9)]).astype(np.float32)


def grup(X):
    """Aynı yüzün dönel kopyaları: (alan, r, dönellik) neredeyse aynı olanlar."""
    a = np.round(np.c_[X[:, 5]*30, X[:, 9]*60, X[:, 15]*25, X[:, 8]*4]).astype(int); return np.unique(a, axis=0, return_inverse=True)[1].ravel()


def yukle(k):
    P = []
    for f in sorted(glob.glob(os.path.join(k, '*_[0-9][0-9][0-9][0-9].npz'))):
        d = np.load(f); y = np.array([S.index(BIR.get(a, a)) for a in d['y']]); ad = os.path.basename(f)[:-4]
        P.append(dict(ad=ad, aile=ad[:-5], X=d['X'], K=d['K'], y=y, G=komsu(d['X'], d['K']), g=grup(d['X']), ham=d['y']))
    return P


class Orman:
    def __init__(s, n=60, derin=16, tohum=0): s.n, s.derin, s.r = n, derin, np.random.default_rng(tohum)
    def ogret(s, X, y, w, nc):
        s.nc = nc; s.agac = []
        for _ in range(s.n):
            i = s.r.choice(len(y), len(y), p=w/w.sum()); s.agac.append(s._kur(X[i], np.eye(nc)[y[i]]))
        return s
    def _kur(s, X, Y):
        oz, es, sol, sag, yap = [], [], [], [], []
        def dugum(ix, d):
            no = len(oz); oz.append(-1); es.append(0.); sol.append(-1); sag.append(-1); c = Y[ix].sum(0); yap.append(c/c.sum())
            if d == 0 or len(ix) < 4 or c.max() == c.sum(): return no
            f = s.r.choice(X.shape[1], int(X.shape[1]**.5)*2, replace=False); A = X[ix][:, f]; lo, hi = A.min(0), A.max(0); en = (1e18, 0, 0)
            for _ in range(3):
                th = lo+(hi-lo)*s.r.random(len(f)); M = A <= th; L = M.T.astype(float) @ Y[ix]; R = c-L; nl, nr = L.sum(1), R.sum(1); q = (nl > 0) & (nr > 0)
                g = np.where(q, nl-(L**2).sum(1)/np.maximum(nl, 1)+nr-(R**2).sum(1)/np.maximum(nr, 1), 1e18); j = int(np.argmin(g))
                if g[j] < en[0]: en = (g[j], f[j], th[j])
            if en[0] > 1e17: return no
            m = X[ix, en[1]] <= en[2]; oz[no], es[no] = int(en[1]), float(en[2]); sol[no] = dugum(ix[m], d-1); sag[no] = dugum(ix[~m], d-1); return no
        dugum(np.arange(len(X)), s.derin); return [np.array(v) for v in (oz, es, sol, sag, yap)]
    def olas(s, X):
        O = np.zeros((len(X), s.nc))
        for oz, es, sol, sag, yap in s.agac:
            n = np.zeros(len(X), int)
            while True:
                a = oz[n] >= 0
                if not a.any(): break
                i = np.where(a)[0]; d = n[i]; n[i] = np.where(X[i, oz[d]] <= es[d], sol[d], sag[d])
            O += yap[n]
        return O/s.n


def hazirla(P, r):
    """Kopya kanatlar aynı örneğin tekrarıdır: her gruptan en çok 2 yüz; sınıf ve aile ağırlığı dengeli."""
    X, y, ai = [], [], []
    for p in P:
        i = np.concatenate([r.permutation(np.where(p['g'] == g)[0])[:2] for g in np.unique(p['g'])]); X.append(p['G'][i]); y.append(p['y'][i]); ai += [p['aile']]*len(i)
    X, y, ai = np.vstack(X), np.concatenate(y), np.array(ai); w = np.ones(len(y))
    for c in np.unique(y): w[y == c] /= (y == c).sum()**.5
    for a in np.unique(ai): w[ai == a] /= w[ai == a].sum()
    return X, y, w


def tahmin(m, p, oy=True):
    O = m.olas(p['G'])
    if oy:                                                  # dönel simetri: kopyalar aynı sınıfta olmalı
        for g in np.unique(p['g']): i = p['g'] == g; O[i] = O[i].mean(0)
    return O


def olcu(m, P, oy=True):
    y = np.concatenate([p['y'] for p in P]); t = [tahmin(m, p, oy).argmax(1) for p in P]; tam = np.mean([(a == p['y']).all() for a, p in zip(t, P)]); t = np.concatenate(t)
    C = np.zeros((len(S), len(S)), int); np.add.at(C, (y, t), 1); du = np.diag(C); F = 2*du/np.maximum(C.sum(0)+C.sum(1), 1); v = C.sum(1) > 0
    return dict(dogruluk=(t == y).mean(), makroF1=F[v].mean(), tam_parca=tam, F1={S[i]: round(float(F[i]), 3) for i in range(len(S)) if v[i]}, C=C, n=len(P), yuz=len(y))


def yaz(ad, o): print('%-34s parça=%d yüz=%d  doğruluk=%%%.1f  makroF1=%.3f  hatasız parça=%%%.0f  %s' % (ad, o['n'], o['yuz'], 100*o['dogruluk'], o['makroF1'], 100*o['tam_parca'], o['F1']), flush=True)


if __name__ == '__main__':
    P = yukle(sys.argv[2]); r = np.random.default_rng(0); A = sorted({p['aile'] for p in P})
    if sys.argv[1] == 'dene':
        ix = r.permutation(len(P)); b = len(P)//4; te, tr = [P[i] for i in ix[:b]], [P[i] for i in ix[b:]]
        m = Orman().ogret(*hazirla(tr, r), len(S)); yaz('aynı aileler, yeni parçalar', olcu(m, te)); yaz('  (simetri oylaması yok)', olcu(m, te, False))
        for a in A:
            m = Orman().ogret(*hazirla([p for p in P if p['aile'] != a], r), len(S)); T = [p for p in P if p['aile'] == a]; o = olcu(m, T); yaz('hiç görülmemiş aile: '+a, o); yaz('  (simetri oylaması yok)', olcu(m, T, False))
            C = o['C']; print('   en çok karışan:', sorted([(int(C[i, j]), S[i]+'→'+S[j]) for i in range(len(S)) for j in range(len(S)) if i != j and C[i, j]], reverse=True)[:4])
    else:
        import pickle; m = Orman(n=80).ogret(*hazirla(P, r), len(S)); pickle.dump(dict(agac=m.agac, nc=m.nc, S=S), open(sys.argv[3], 'wb')); print('kaydedildi', len(P), 'parça')
