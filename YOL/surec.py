"""Efe's process (22 Dec 2026): two tools, six continuous items, one tool change. Turns any older plan into it.
pocket -> blade semi -> blade finish -> hub semi | root rest semi -> root + hub finish in one motion.  Tip milling only if asked."""
import math

DEPTH = .3                                             # pocket layer depth / ball radius (Mitsubishi: < 0.3 R for IN718 ball noses; editable)


# Start values, effective cutting speed (m/min) and feed per tooth (mm) for finishing passes that cut with the side of the ball (tool lies along the blade, so effective = nominal).
# 'big' D3: OSG IB-TPBT taper ball (N-127), standard row, D3: 0.020 mm in Inconel at 20-40 m/min, 0.030 mm in Ti-6Al-4V at 60-80 m/min (KAYNAKLAR/ARASTIRMA_7, A5-OS-TPBT-18 and -13).
# OSG prints no hardness for that table, so aged IN718 (40-45 HRC) is not covered. Small balls: Sandvik 0.004-0.005 x D, inferred. Nothing here is proven on a machine.
FEEDS = {('IN718', 'big'): (40., .02), ('IN718', 'small'): (22., .005), ('Ti64', 'big'): (65., .03), ('Ti64', 'small'): (50., .006)}


def feeds(i, t, mat, size):
    v, f = FEEDS[mat, size]; f = f*min(t['D']/3., 1.3) if size == 'big' else f*t['D']/1.2; return set_feed(dict(i, n=round(min(1000*v/math.pi/t['D'], 20000))), t, f)


def real(i, t):
    """feed per tooth and cutting speed the machine really runs with this rpm and table feed"""
    return dict(i, fz=round(i['vf']/i['n']/t.get('z', 2), 5), vc=round(math.pi*t['D']*i['n']/1000, 1))


def set_feed(i, t, f):
    """rpm stays; table feed from feed per tooth"""
    vf = i['n']*f*t.get('z', 2); vf = round(vf, 1) if vf < 100 else round(vf); return real(dict(i, vf=vf), t)


def resize(i, a, b):
    """operation i, planned for tool a, now runs with tool b: same cutting speed; feed per tooth shrinks with the diameter but never grows (no source for more); table feed never rises"""
    k = b['D']/a['D']; i = dict(i, n=min(round(i['n']/k), 20000)); return set_feed(i, b, min(i['fz']*min(k, 1.), i['vf']/i['n']/b.get('z', 2)))


def feed_errors(plan, tol=.03):
    """operations whose table feed does not match rpm x teeth x feed per tooth"""
    T = {t['id']: t for t in plan['takimlar']}; e = []
    for i in plan['islemler']:
        f = i['n']*T[i['takim']].get('z', 2)*(i.get('fz') or 0)
        if not f or not abs(i['vf']/f-1) <= tol: e.append('Item %s: table feed %g mm/min, but rpm x teeth x feed per tooth gives %.1f.' % (i['no'], i['vf'], f))
    return e


def check_feeds(plan):
    e = feed_errors(plan)
    if e: raise ValueError('Feed check failed. '+' '.join(e))


def repair(plan):
    """older plans: the load on the tooth is never raised. Feed written too high -> written down to the real one; real feed too high -> table feed lowered. Returns the changed items"""
    T = {t['id']: t for t in plan['takimlar']}; bad = []
    for q, i in enumerate(plan['islemler']):
        t = T[i['takim']]; f = i['vf']/i['n']/t.get('z', 2); w = i.get('fz') or f
        if not i.get('fz') or abs(f/w-1) > .03: plan['islemler'][q] = set_feed(i, t, w) if f > w else real(i, t); bad.append(i['no'])
    return bad


def ball_for(plan, stock=1.016):
    """largest ball that still leaves the asked stock on both blades in the narrowest channel; else (small wheels) the largest that leaves at least 40% of it, stock then gets thinner only at the narrow spot"""
    o = plan['olcu']; w = min(o['kanal_min_dip'], o['kanal_min']); sizes = (8, 6, 5, 4, 3, 2.5, 2, 1.5, 1); old = next(i['takim'] for i in plan['islemler'] if i['tip'] == 'kanat_finis'); big = next(t['D'] for t in plan['takimlar'] if t['id'] == old)
    fit = [d for d in sizes if d+2*stock <= w and d <= big]; D = fit[0] if fit and fit[0] >= .7*big else next((d for d in sizes if d+.8*stock <= w and d <= big), sizes[-1])
    if (o['kanat_yuksekligi_max']+stock)/D > 8: D = max([D]+[d for d in sizes if d+2*.25 <= w])      # needle-thin tool: a thicker one is worth more than stock at the narrow spot (0.25 mm stays there)
    return D, w


def convert(plan, stock=1.016, tips=False):
    ops = {i['tip']: i for i in plan['islemler']}; semi, fin, rs, rf, hs, hf = (ops[q] for q in ('kanat_yari_finis', 'kanat_finis', 'dolgu_yari_finis', 'dolgu_finis', 'gobek_yari_finis', 'gobek_finis')); T = {t['id']: dict(t) for t in plan['takimlar']}; tb, tr = T[semi['takim']], dict(T[rf['takim']]); D0 = tb['D']; D, w = ball_for(plan, stock); k = D/D0; tb.update(D=D, R=D/2); tb.pop('cikma', None); need = round(1.15*(plan['olcu']['kanat_yuksekligi_max']+stock)+1.5, 1); [t.update(L_serbest=max(t['L_serbest'], need)) for t in (tb, tr)]      # cutting length covers the whole pocket depth, leaning included
    r = plan['olcu'].get('kok_radyusu') or tr['D']/2; Dr = next((q for q in (3, 2.5, 2, 1.5, 1.2, 1, .8, .6, .5) if q <= 2*r+1e-6 and q <= D), tr['D']); kr = Dr/tr['D']; tr.update(D=Dr, R=Dr/2); tr.pop('cikma', None); slim = math.degrees(math.atan(max(0., (plan['olcu'].get('kanal_min_uc') or w)-.2-D)/2/plan['olcu']['kanat_yuksekligi_max'])); [t.update(koniklik=next(q for q in (3., 2., 1.5, 1., .5, 0.) if q <= slim)) for t in (tb,) if D > D0 and t.get('koniklik', 0) > slim]      # biggest standard ball the root radius allows
    if tr['id'] == tb['id']:                                                          # one planned tool for both jobs: two numbers, or really one tool if the size is the same
        if Dr == D: tr = tb
        else: tr['id'] = 'T%d' % (1+max(int(q[1:]) for q in T))
    T0 = {t['id']: t for t in plan['takimlar']}; n = lambda i, b=tb: resize(i, T0[i['takim']], b)                 # from the tool the operation was planned for (the outside diameter comes from another cutter)
    sc = lambda i: dict(n(i), ae=round(i['ae']*math.sqrt(k), 3))                             # same cusp height
    left = .414*(D/2-max(tr['R'], plan['olcu'].get('kok_radyusu') or 0))-rs['kalan_pay']; paso = int(min(max(1, math.ceil(left/rs['ap']-.4)), 6))      # corner the blade ball could not reach, first pass at most 1.4 x normal depth
    pocket = dict(n(semi), tip='paket', hedef=['kanal'], sinif='kaba', yontem='sarmal', ap=round(DEPTH*D/2, 2), ae=round(.4*D, 2), kalan_pay=stock, kalan_pay_kok=None, kalan_pay_dip=.5, gerekce='One ball nose opens the channel: level by level from the outside, 1-3 loops per level around the blade.', kaynak=[q for q in semi.get('kaynak', []) if q[:1] != 'P'])
    semi = dict(sc(semi), ae=round(DEPTH*D, 2), ap=round(stock-semi['kalan_pay'], 3), yontem='sarmal'); L = [pocket, semi, dict(sc(fin), yontem='sarmal'), dict(sc(hs), yontem='sarmal'), dict(n(rs, tr), takim=tr['id'], yontem='sarmal', paso=paso, ae=round(.25*Dr, 3)), dict(rf, takim=tr['id'], tip='kok_gobek_finis', hedef=['kok_dolgu', 'gobek'], yontem='sarmal', ae=round(rf['ae']*math.sqrt(kr), 3))]
    mat = plan['malzeme']; L = [feeds(i, tb, mat, 'big') if i['tip'] == 'kanat_finis' else feeds(dict(i, bindirme=2), tr, mat, 'small') if i['tip'] == 'kok_gobek_finis' else i for i in L]
    if tips and 'kanat_ucu' in ops: L.insert(1, sc(ops['kanat_ucu']))
    if plan.get('dis_cap_bitirme') == '5eksen' and 'dis_cap' in ops: L.append(dict(n(ops['dis_cap']), takim=tb['id'], ae=.4))
    for a, i in enumerate(L): i['no'] = 10*(a+1)
    plan = dict(plan, takimlar=[tb] if tr is tb else [tb, tr], islemler=L, surec='tek_takim', uc_payi='left' if not tips else 'milled', kanal_en_dar=w); plan.pop('toplam_kesme_dk', None); return add_rougher(plan, stock)


def give_tool(plan, no, tid, fit=True):
    """another tool for one operation; fit: speed and feed by resize, depth and step-over by the rules above. Without fit rpm and table feed stay."""
    i = next(q for q in plan['islemler'] if q['no'] == no); T = {t['id']: t for t in plan['takimlar']}; a, b = T[i['takim']], T[tid]; i['takim'] = tid
    if not fit: i.update(real(i, b)); return plan
    k = b['D']/a['D']; i.update(resize(i, a, b))
    if i['tip'] in ('paket', 'kenar_ac'): i.update(ap=round(DEPTH*b['D']/2, 2), ae=round(.4*b['D'], 2))
    elif i['tip'] == 'kanat_yari_finis': i['ae'] = round(DEPTH*b['D'], 2)
    elif i['tip'] != 'dis_cap': i['ae'] = round(i['ae']*math.sqrt(k), 3)
    return plan


def add_rougher(plan, stock=1.016):
    """large wheel (Efe, 23 Dec 2026): a thicker tool of its own opens the pocket, one more tool change"""
    q = next(i for i in plan['islemler'] if i['tip'] == 'paket'); t = next(t for t in plan['takimlar'] if t['id'] == q['takim']); w = plan['kanal_en_dar']; D = next((d for d in (16, 12, 10) if d+2*stock+.5 <= w and d >= 1.2*t['D']), None)
    if plan['olcu']['dis_cap'] <= 150 or not D: return plan
    n = dict(t, id='T%d' % (1+max(int(x['id'][1:]) for x in plan['takimlar'])), D=D, R=D/2, tip='kure', koniklik=0.); plan['takimlar'].insert(0, n); return give_tool(plan, q['no'], n['id'])


def set_tips(plan, on):
    """tip milling is an option, off by default: the turned stock then stays on the blade tips"""
    L = [i for i in plan['islemler'] if i['tip'] != 'kanat_ucu']
    if on: q = next(n for n, i in enumerate(L) if i['tip'] == 'kanat_yari_finis'); L.insert(q, dict(L[q], tip='kanat_ucu', hedef=['kanat_ucu'], sinif='finis', kalan_pay=0., ae_finis=.27, no=L[q]['no']-5, yontem='nokta', gerekce='Asked by the user.'))
    plan['islemler'] = L; plan['uc_payi'] = 'milled' if on else 'left'; return plan


def set_edges(plan, on):
    """optional 'spoke cut' (Efe): right after the pocket (before it, the flank would cut 7.8 mm2 instead of 0.4), open the stock in front of the leading edge and behind the trailing edge (otherwise the blade semi-finish takes it)"""
    L = [i for i in plan['islemler'] if i['tip'] != 'kenar_ac']; q = next((n for n, i in enumerate(L) if i['tip'] == 'paket'), None)
    if on and q is not None: L.insert(q+1, dict(L[q], tip='kenar_ac', hedef=['kanat_kenari'], no=L[q]['no']+2, gerekce='Asked by the user.'))
    plan['islemler'] = L; return plan


if __name__ == '__main__':
    import json, os, sys, paths
    for q in sys.argv[1:]:
        f = os.path.join(paths.PLAN, q+'.plan.json'); p = json.load(open(f, encoding='utf-8'))
        if p.get('surec') == 'tek_takim': continue
        p = convert(p, p.get('torna_payi', 1.016)); check_feeds(p); json.dump(p, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(q, 'narrowest channel %.2f mm' % p['kanal_en_dar'], [(t['id'], t['D']) for t in p['takimlar']], [(i['no'], i['tip'], i['takim'], i['ap'], i['ae'], i['kalan_pay'], i['n'], i['vf']) for i in p['islemler']])
