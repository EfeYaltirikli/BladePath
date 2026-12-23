"""Fast material removal for the machining player only (the path calculation and the safety check use their own code).
Clears the same cells as stok._gez: positions are shared between the processor cores (order does not matter, a cell is only ever cleared) and columns the tool cannot reach are skipped."""
import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def _cut(P, A, pr, G, o, h):
    N = len(P); L = pr[-1, 0]; rm = pr[:, 1].max(); nx, ny, nz = G.shape; B = 32
    for b in prange((N+B-1)//B):
        for i in range(b*B, min(N, b*B+B)):
            q0, q1, q2 = P[i, 0], P[i, 1], P[i, 2]; a0, a1, a2 = A[i, 0], A[i, 1], A[i, 2]; s2 = a0*a0+a1*a1
            lo0 = int(np.ceil((min(q0, q0+L*a0)-rm-o[0])/h)); hi0 = int((max(q0, q0+L*a0)+rm-o[0])/h); lo1 = int(np.ceil((min(q1, q1+L*a1)-rm-o[1])/h)); hi1 = int((max(q1, q1+L*a1)+rm-o[1])/h)
            if hi0 < 0 or hi1 < 0 or lo0 >= nx or lo1 >= ny: continue
            zb, zt = min(q2, q2+L*a2)-rm, max(q2, q2+L*a2)+rm
            for x in range(max(lo0, 0), min(hi0, nx-1)+1):
                X = o[0]+x*h-q0
                for y in range(max(lo1, 0), min(hi1, ny-1)+1):
                    Y = o[1]+y*h-q1; u = X*a0+Y*a1; zl, zh = zb, zt
                    if s2 > 1e-6:                                                      # part of this column within the largest tool radius of the axis
                        w = X*X+Y*Y-u*u-rm*rm; k = u*a2; D = k*k-s2*w
                        if D < 0: continue
                        D = np.sqrt(D); zl = max(zl, q2+(k-D)/s2-1e-9); zh = min(zh, q2+(k+D)/s2+1e-9)
                    elif X*X+Y*Y > rm*rm*1.01: continue
                    for z in range(max(0, int(np.ceil((zl-o[2])/h))), min(nz-1, int(np.floor((zh-o[2])/h)))+1):
                        if not G[x, y, z]: continue
                        Z = o[2]+z*h-q2; t = u+Z*a2
                        if t < 0 or t > L: continue
                        d = X*X+Y*Y+Z*Z-t*t; j = 1
                        while pr[j, 0] < t: j += 1
                        r = pr[j-1, 1]+(pr[j, 1]-pr[j-1, 1])*(t-pr[j-1, 0])/max(pr[j, 0]-pr[j-1, 0], 1e-12)
                        if r > 0 and d < r*r: G[x, y, z] = 0


def cut(st, U, A, tk, copies=False):
    """st: stok.Stok; copies=True also cuts the other blades"""
    p = st.pr(tk); U, A = np.asarray(U, float), np.asarray(A, float)
    for k in range(st.S if copies else 1): c, s = np.cos(2*np.pi*k/st.S), np.sin(2*np.pi*k/st.S); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); _cut(np.ascontiguousarray(U @ R.T), np.ascontiguousarray(A @ R.T), p, st.G, np.asarray(st.o, float), float(st.h))
