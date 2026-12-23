"""Tool-angle zones on the blade. plan['angle_zones'] = list, later rows win:
{"op": "all" or operation number, "side": both|concave|convex|edges, "h": [from, to] % of blade height (0 hub, 100 tip), "m": [from, to] % along the flow (0 leading, 100 trailing edge), "deg": [min, max]}"""
import numpy as np
DEFAULT = (6., 18.); SIDES = {'both': 'Both sides + edges', 'concave': 'Concave side', 'convex': 'Convex side', 'edges': 'Leading / trailing edge'}; SOFT = 6.      # % over which one zone blends into the next


def for_op(plan, no): return [z for z in plan.get('angle_zones', []) if str(z['op']) in ('all', str(no))]


def where(k, Q, half, N=None):
    """blade height %, flow %, side (+1 convex, -1 concave) of surface points. k: channel coordinates, half: splitters present"""
    m, f, s = k.ters(Q); p = k.p/2 if half else k.p; f = (f+p/2) % p-p/2; a = np.array(k.aralik); lo, hi = np.interp(s, k._s, a[:, 0]), np.interp(s, k._s, a[:, 1])
    if not hasattr(k, 'convex'): x = np.linspace(lo.mean(), hi.mean(), 41); t = k.tc(x, 0*x+.5); k.convex = 1. if (t-np.linspace(t[0], t[-1], 41)).mean() >= 0 else -1.
    if N is not None: r = np.maximum(np.hypot(Q[:, 0], Q[:, 1]), 1e-9); f = (N[:, 1]*Q[:, 0]-N[:, 0]*Q[:, 1])/r                 # side from the surface direction, not from position
    return np.clip(100*s, 0, 100), np.clip(100*(m-lo)/np.maximum(hi-lo, 1e-6), 0, 100), np.sign(f)*k.convex


def limits(zones, k, Q, edge, half, N=None):
    """wanted min and max angle (deg) at every surface point"""
    lo, hi = np.full(len(Q), DEFAULT[0]), np.full(len(Q), DEFAULT[1])
    if not zones: return lo, hi
    h, m, side = where(k, Q, half, N); up = lambda v, a, b: (1. if a <= 0 else np.clip((v-a)/SOFT+.5, 0, 1))*(1. if b >= 100 else np.clip((b-v)/SOFT+.5, 0, 1))
    for z in zones:
        w = up(h, *z.get('h', (0, 100)))*up(m, *z.get('m', (0, 100)))*np.ones(len(Q)); q = z.get('side', 'both'); w = w*{'both': np.ones(len(Q)), 'edges': edge*1., 'concave': (side < 0)*~edge*1., 'convex': (side > 0)*~edge*1.}[q]; lo, hi = lo+w*(z['deg'][0]-lo), hi+w*(z['deg'][1]-hi)
    return lo, hi


def problem(z, tools):
    """plain reason why a zone is not acceptable, or None"""
    a, b = z['deg']; t = max([q['koniklik'] for q in tools if q['tip'] != 'bull'] or [0])
    if not a < b: return 'The smallest angle must be below the largest.'
    if b-a < 3: return 'Leave at least 3 degrees between smallest and largest; the tool needs some freedom.'
    if a < 0 or b > 80: return 'Angles must be between 0 and 80 degrees.'
    if a < t+.5: return 'With a %g degree taper the tool would rub below %g degrees. Use %g or more.' % (t, t, t+1)
    if not (0 <= z['h'][0] < z['h'][1] <= 100 and 0 <= z['m'][0] < z['m'][1] <= 100): return 'From must be below To, both between 0 and 100 %.'
