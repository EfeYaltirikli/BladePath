"""STEP -> joined solid, axis on Z, bottom at 0, inlet up -> labelled mesh.  Runs in the STEP environment.
Usage: import_step.py <file.step> <name>    Prints one JSON line; exit code 3 = part refused, reason in "error"."""
import json, os, pickle, sys
import numpy as np
from paths import DATA, PART, ROOT
A = os.path.join(ROOT, 'ASISTAN'); sys.path[:0] = [os.path.join(A, 'tanima'), os.path.join(A, 'parca')]


def refuse(m): print(json.dumps(dict(error=m))); sys.exit(3)


def say(t): print('@ '+t, flush=True)


def solids(s):
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SOLID
    e = TopExp_Explorer(s, TopAbs_SOLID); l = []
    while e.More(): l.append(e.Current()); e.Next()
    return l


def volume(s):
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    g = GProp_GProps(); BRepGProp.VolumeProperties_s(s, g); return g.Mass()


def join(s):
    """several touching solids (blades + hub) -> one"""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.TopTools import TopTools_ListOfShape
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    l = solids(s)
    if not l: l = sew(s)
    if not l: refuse('No solid body in this file, only open surfaces. Export the part as a solid.')
    v = [abs(volume(q)) for q in l]; l = [q for q, w in zip(l, v) if w > 1e-6*max(v)]; n = len(l)      # empty scrap bodies are dropped
    if n > 200: refuse('%d separate bodies: this looks like an assembly. Export only the wheel.' % n)
    if n == 1: return l[0], n
    k = max(range(n), key=lambda i: volume(l[i])); best = None
    for fuzzy in (0., 2e-3, 1e-2):
        a, b = TopTools_ListOfShape(), TopTools_ListOfShape(); a.Append(l[k]); [b.Append(q) for i, q in enumerate(l) if i != k]; f = BRepAlgoAPI_Fuse(); f.SetArguments(a); f.SetTools(b)
        if fuzzy: f.SetFuzzyValue(fuzzy)
        f.Build()
        if not f.IsDone(): continue
        u = ShapeUpgrade_UnifySameDomain(f.Shape(), True, True, False); u.Build(); q = sorted(solids(u.Shape()), key=volume, reverse=True)
        if not q: continue
        one = len(q) == 1 or volume(q[1]) < 1e-4*volume(q[0]); best = best or q
        if one: return q[0], n
    if best is None: refuse('The %d bodies in the file could not be joined.' % n)
    refuse('The file has %d bodies that do not touch each other. Export only the wheel.' % len(best))


def sew(s):
    """surfaces only -> closed solid, if they fit together"""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopoDS import TopoDS
    from OCP.BRep import BRep_Tool
    w = BRepBuilderAPI_Sewing(.01); w.Add(s); w.Perform(); e = TopExp_Explorer(w.SewedShape(), TopAbs_SHELL); l = []
    while e.More():
        h = TopoDS.Shell_s(e.Current()); e.Next()
        if BRep_Tool.IsClosed_s(h): q = BRepBuilderAPI_MakeSolid(h).Solid(); l.append(q if volume(q) > 0 else q.Reversed())
    return l


def repair(s):
    """CAD validity flags are advisory: try a repair, keep it only if it helps. The closed-surface test comes later."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape
    if BRepCheck_Analyzer(s).IsValid(): return s, True
    f = ShapeFix_Shape(s); f.Perform(); q = solids(f.Shape())
    if len(q) == 1 and BRepCheck_Analyzer(q[0]).IsValid() and abs(volume(q[0])/volume(s)-1) < 1e-4: return q[0], True
    return s, False


def main(f, name):
    from OCP.gp import gp_Trsf, gp_Pnt, gp_Dir, gp_Ax3, gp_Vec, gp_Ax1
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepTools import BRepTools
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from oznitelik import oku, cikar, yuzler
    from stl import ag
    import ogren
    say('Reading the STEP file')
    try: s = oku(f)
    except Exception: refuse('The STEP file could not be read. It may be damaged or encrypted.')
    say('Joining bodies and measuring %d faces' % len(yuzler(s)[0])); s, n = join(s); X, K, g, olc = None, None, None, None
    try: X, K, g, olc = cikar(s)
    except RuntimeError: refuse('No rotation axis found. Only wheels (compressor, turbine, blisk) are supported.')
    q, u = np.array(g['q'], float), np.array(g['u'], float); H, z0 = g['H'], g['zmin']
    # which end is the inlet: the hub is smaller there
    d = np.vstack([np.c_[o['z'], o['R'], o['w']*o['alan']] for o in olc]); t = (d[:, 0]-z0)/H; r = [np.average(d[k, 1], weights=d[k, 2]+1e-12) if k.any() else 0 for k in (t < .3, t > .7)]; up = 1 if r[1] <= r[0]*1.02 else -1
    w = u*up; base = z0 if up > 0 else -(z0+H); T = gp_Trsf(); x = np.cross(w, [0, 1, 0] if abs(w[1]) < .9 else [1, 0, 0]); x /= np.linalg.norm(x); x = np.array([1., 0, 0]) if w[2] > 1-1e-9 else x
    T.SetTransformation(gp_Ax3(gp_Pnt(*(q+w*base)), gp_Dir(*w), gp_Dir(*x))); s = BRepBuilderAPI_Transform(s, T, True).Shape()
    s, valid = repair(s)
    os.makedirs(PART, exist_ok=True); os.makedirs(DATA, exist_ok=True); y = os.path.join(PART, name+'.step'); W = STEPControl_Writer(); W.Transfer(s, STEPControl_AsIs); W.Write(y)
    say('Turning the surfaces into triangles'); D = 2*g['Rm']; F_, _ = yuzler(s)
    if n > 1 or not valid or len(F_) != len(olc): s = oku(y); X, K, g, olc = cikar(s)      # joined or repaired solids: writing and reading once more cleans them, then measure again
    kr = np.array([np.percentile(np.maximum(o['k'][:, 1], 0), 75) for o in olc]); a = np.array([o['alan'] for o in olc]); V, F, Y = ag(s); e = np.full(len(olc), 'govde', dtype='<U12')
    r = dict(V=V, F=F, Y=Y, K=np.array(K), etiket=e, guven=np.ones(len(olc)), kopya=ogren.grup(X), icbukey=kr, q=np.zeros(3), u=np.array([0., 0, 1]), alan=a); BRepTools.Clean_s(s); V, F, Y = ag(s, min(.003, max(.0015, D*4.5e-5)), .08)
    np.savez_compressed(os.path.join(DATA, name+'.ag.npz'), V=V, F=F, Y=Y, etiket=r['etiket'], guven=r['guven']); np.savez_compressed(os.path.join(DATA, name+'.tani.npz'), **r)
    print(json.dumps(dict(ok=True, valid=valid, bodies=n, outer_dia=round(D, 3), length=round(H, 3), faces=len(a), confidence=1., triangles=len(F))))


if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
