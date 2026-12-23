"""Makale deneyi: hiç görülmemiş aile (eksenel türbin). 1) biçim çeşitliliğinin etkisi  2) yeni aileden kaç örnek yeter.  3 tohum."""
import sys, numpy as np, ogren as o
P = o.yukle(sys.argv[1]); no = lambda p: int(p['ad'][-4:]); R = [p for p in P if p['aile'] != 'eksenel_turbin']; E = [p for p in P if p['aile'] == 'eksenel_turbin']
s0, s1 = [p for p in R if no(p) < 500], [p for p in R if no(p) >= 500]; print('radyal stil0 %d, stil1 %d, eksenel %d (stil1 %d)' % (len(s0), len(s1), len(E), sum(no(p) >= 500 for p in E)))
def dene(tr, te, t): m = o.olcu(o.Orman(n=40, tohum=t).ogret(*o.hazirla(tr, np.random.default_rng(t)), len(o.S)), te); return m['dogruluk'], m['makroF1'], m['tam_parca']
def bas(ad, L): L = 100*np.array(L); print('%-46s doğruluk %5.1f ± %.1f   makroF1 %5.1f ± %.1f   hatasız parça %5.1f' % (ad, L[:, 0].mean(), L[:, 0].std(), L[:, 1].mean(), L[:, 1].std(), L[:, 2].mean()), flush=True)
n = min(len(s0), len(s1)); T = range(3); sec = lambda L, k, t: [L[i] for i in np.random.default_rng(t).permutation(len(L))[:k]]
bas('tek biçim (%d parça)' % n, [dene(sec(s0, n, t), E, t) for t in T]); bas('iki biçim, aynı sayıda (%d parça)' % n, [dene(sec(s0, n//2, t)+sec(s1, n-n//2, t), E, t) for t in T]); bas('iki biçim, hepsi (%d parça)' % len(R), [dene(R, E, t) for t in T])
for k in (1, 2, 4, 8, 16):
    L = []
    for t in T: x = sec(E, len(E), t); L.append(dene(R+x[:k], x[16:], t))
    bas('hepsi + %d eksenel örnek' % k, L)
