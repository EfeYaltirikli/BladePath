"""CAD faces -> fine triangles. The whole part at once, so neighbouring faces fit together exactly. Runs where the STEP library is."""
import numpy as np


def fineness(D):
    """largest distance (mm) between triangles and the CAD surface: 0.003, slightly coarser above 150 mm diameter"""
    return min(.003, max(.0015, D*4.5e-5)) if D <= 150 else min(.006, .003*D/150)


def triangles(s, dev, angle=.08, smallest=.04, say=lambda t: None):
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from oznitelik import yuzler
    try: from OCP.IMeshTools import IMeshTools_Parameters
    except ImportError: IMeshTools_Parameters = None                                  # older library: no smallest edge length

    def mesh(q):
        if IMeshTools_Parameters is None: BRepMesh_IncrementalMesh(q, dev, False, angle, True); return
        p = IMeshTools_Parameters(); p.Deflection = dev; p.Angle = angle; p.InParallel = True; p.Relative = False; p.MinSize = smallest; BRepMesh_IncrementalMesh(q, p)
    BRepTools.Clean_s(s); F, _ = yuzler(s); say('Turning %d faces into triangles (the slowest step for complex blades)' % len(F)); mesh(s); say('Collecting the triangles')
    V, T, Y, k = [], [], [], 0
    for i, f in enumerate(F):
        l = TopLoc_Location(); tr = BRep_Tool.Triangulation_s(f, l)
        if tr is None: continue
        R = l.Transformation(); M = np.array([[R.Value(r, c) for c in range(1, 5)] for r in range(1, 4)]); p = np.array([(q.X(), q.Y(), q.Z()) for q in map(tr.Node, range(1, tr.NbNodes()+1))]) @ M[:, :3].T+M[:, 3]; t = np.array([tr.Triangle(j).Get() for j in range(1, tr.NbTriangles()+1)])-1
        V.append(p); T.append((t[:, ::-1] if f.Orientation() == TopAbs_REVERSED else t)+k); Y.append(np.full(len(t), i)); k += len(p)
    return np.vstack(V), np.vstack(T), np.concatenate(Y)
