"""STL okuma/yazma, yuzey ornekleme, yukseklik haritasi."""
import struct
import numpy as np

BOS = -1e4  # haritada parca olmayan hucre


def stl_oku(yol):
    veri = open(yol, 'rb').read()
    n = struct.unpack('<I', veri[80:84])[0] if len(veri) >= 84 else -1
    if len(veri) == 84 + 50 * n:
        d = np.frombuffer(veri, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), offset=84)
        ucgen = d['v'].astype(float)
    else:
        s = [l.split()[1:4] for l in veri.decode('ascii', 'ignore').splitlines() if l.strip().startswith('vertex')]
        if not s or len(s) % 3:
            raise ValueError('STL dosyası okunamadı')
        ucgen = np.array(s, float).reshape(-1, 3, 3)
    if not np.isfinite(ucgen).all():
        raise ValueError('STL içinde geçersiz sayı var')
    alan = np.linalg.norm(np.cross(ucgen[:, 1] - ucgen[:, 0], ucgen[:, 2] - ucgen[:, 0]), axis=1)
    ucgen = ucgen[alan > 1e-9]
    if not len(ucgen):
        raise ValueError('STL içinde üçgen yok')
    return ucgen


def stl_yaz(yol, ucgen):
    d = np.zeros(len(ucgen), np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    d['v'] = ucgen
    d['n'] = normaller(ucgen)[0]
    with open(yol, 'wb') as f:
        f.write(b'cnc5'.ljust(80) + struct.pack('<I', len(ucgen)) + d.tobytes())


def normaller(t):
    c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    b = np.linalg.norm(c, axis=1)
    return c / b[:, None], b / 2


def acik_kenar(t):
    """Kapali olmayan kenar sayisi (0 = su gecirmez)."""
    _, k = np.unique(np.round(t.reshape(-1, 3), 4), axis=0, return_inverse=True)
    k = k.reshape(-1, 3)
    e = np.sort(np.concatenate([k[:, [0, 1]], k[:, [1, 2]], k[:, [2, 0]]]), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    return int((np.unique(e, axis=0, return_counts=True)[1] % 2).sum())


def yuzey_ornekle(t, aralik):
    """Ucgenleri satir/sutun kafesiyle ornekler (ince uzun ucgende de seyrek kalmaz, sismez)."""
    n, alan = normaller(t)
    L = np.stack([np.linalg.norm(t[:, (i + 1) % 3] - t[:, i], axis=1) for i in range(3)], 1)
    k = L.argmax(1)
    s = np.arange(len(t))
    A, B, C = t[s, k], t[s, (k + 1) % 3], t[s, (k + 2) % 3]
    nc = np.maximum(1, np.ceil(L.max(1) / aralik)).astype(int)
    nr = np.maximum(1, np.ceil(2 * alan / L.max(1) / aralik)).astype(int)
    P, N, W = [], [], []
    for c, r in np.unique(np.stack([nc, nr], 1), axis=0):
        i = np.where((nc == c) & (nr == r))[0]
        x, y = [g.ravel() for g in np.meshgrid(np.linspace(0, 1, c + 1), np.linspace(0, 1, r + 1))]
        ag = (1 - y) + 0.25 / r
        ag = ag / ag.sum()
        q = A[i][:, None] + (x * (1 - y))[None, :, None] * (B - A)[i][:, None] + y[None, :, None] * (C - A)[i][:, None]
        P.append(q.reshape(-1, 3)); N.append(np.repeat(n[i], len(x), 0)); W.append((alan[i][:, None] * ag).ravel())
    return np.concatenate(P), np.concatenate(N), np.concatenate(W)


def _tara(t, u0, v0, h, nu, nv):
    """Ucgenlerin hucre merkezlerindeki yuksekligi: (duz indis, z) parcalari."""
    for T in t:
        a, b, c = T
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        i0 = max(0, int(np.ceil((T[:, 0].min() - u0) / h))); i1 = min(nu - 1, int(np.floor((T[:, 0].max() - u0) / h)))
        j0 = max(0, int(np.ceil((T[:, 1].min() - v0) / h))); j1 = min(nv - 1, int(np.floor((T[:, 1].max() - v0) / h)))
        if i1 < i0 or j1 < j0:
            continue
        U = u0 + h * np.arange(i0, i1 + 1)[:, None]
        V = v0 + h * np.arange(j0, j1 + 1)[None, :]
        l1 = ((b[1] - c[1]) * (U - c[0]) + (c[0] - b[0]) * (V - c[1])) / den
        l2 = ((c[1] - a[1]) * (U - c[0]) + (a[0] - c[0]) * (V - c[1])) / den
        l3 = 1 - l1 - l2
        ic = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if ic.any():
            ii, jj = np.nonzero(ic)
            yield (ii + i0) * nv + jj + j0, (l1 * a[2] + l2 * b[2] + l3 * c[2])[ic]


def yukseklik(t, u0, v0, h, nu, nv):
    H = np.full(nu * nv, BOS, np.float32)
    for k, z in _tara(t, u0, v0, h, nu, nv):
        H[k] = np.maximum(H[k], z)
    return H.reshape(nu, nv)


def doluluk(t, x0, h, boyut):
    """Parca icindeki voksel merkezleri (Z isini, cift/tek kurali)."""
    nx, ny, nz = boyut
    e = 1.37e-4  # isin kenara denk gelmesin
    K, Z = [], []
    for k, z in _tara(t, x0[0] + e, x0[1] + e * 1.7, h, nx, ny):
        K.append(k); Z.append(z)
    fark = np.zeros((nx * ny, nz + 1), np.int32)
    K, Z = np.concatenate(K), np.concatenate(Z)
    iz = np.clip(np.ceil((Z - x0[2]) / h), 0, nz).astype(int)
    np.add.at(fark, (K, iz), 1)
    return (np.cumsum(fark, axis=1)[:, :nz] % 2 == 1).reshape(nx, ny, nz)
