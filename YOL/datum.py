"""Work zero (G54). The toolpath is always calculated with X0 Y0 on the rotation axis and Z0 on the back face; here it is moved for the G-code only.
Saved in ORTAK/plan/<part>.g54.json: z = height of G54 Z0 above the back face (mm), ang = CAD angle that becomes X+ (deg)."""
import json, os
import numpy as np
import paths
Z = {'back': 'Back face', 'front': 'Front face (inlet side)', 'blade': 'Blade centre', 'custom': 'Distance from back face'}; ANG = {'cad': 'As drawn in CAD', 'blade': 'First blade on X+'}


def file(name): return os.path.join(paths.PLAN, name+'.g54.json')


def load(name): return json.load(open(file(name))) if os.path.exists(file(name)) else dict(zmode='back', angmode='cad', z=0., ang=0.)


def blade(name):
    """area centre height of the blade surfaces and mean angle of the first blade"""
    d = np.load(os.path.join(paths.DATA, name+'.ag.npz')); T = d['V'][d['F']][np.isin(d['etiket'][d['Y']], ['kanat', 'kanat_kenari'])]; C = T.mean(1); w = np.linalg.norm(np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]), axis=1); S = json.load(open(os.path.join(paths.PLAN, name+'.plan.json')))['olcu']['kanat_sayisi']
    return float((C[:, 2]*w).sum()/w.sum()), float(np.degrees(np.angle((w*np.exp(1j*S*np.arctan2(C[:, 1], C[:, 0]))).sum())/S))


def save(name, zmode, angmode, z=0.):
    H = json.load(open(os.path.join(paths.PLAN, name+'.plan.json')))['olcu']['boy']; b = blade(name) if 'blade' in (zmode, angmode) else (0, 0); q = dict(zmode=zmode, angmode=angmode, z=round({'back': 0., 'front': H, 'blade': b[0], 'custom': float(z)}[zmode], 4), ang=round(b[1] if angmode == 'blade' else 0., 5)); json.dump(q, open(file(name), 'w')); return q


def text(q, length):
    return ['G54 X0 Y0 = rotation axis of the part', 'G54 Z0 = %.4f mm (%.5f in) above the back face, Z+ towards the inlet side. Part length %.4f mm' % (q['z'], q['z']/25.4, length), 'G54 X+ = %.5f deg from CAD X axis (%s)' % (q['ang'], ANG[q['angmode']])]
