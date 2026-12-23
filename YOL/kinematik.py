"""Tabla-tabla tezgâhın ters/ileri kinematiği. A/C: takım yönü (parça koordinatında) w = (sinA sinC, sinA cosC, cosA)·işaretler.
İşaretler ve sıfırlar makine verisidir; tezgâhta ölçülüp onaylanmadan KULLANILMAZ (ARASTIRMA_4/04, kapı G2)."""
import numpy as np

TEZGAH = {   # sınırlar KAYNAKLAR/ARASTIRMA_3/04_tezgahlar.json ve ARASTIRMA_4/04 §1.1
    'hermle_c22': dict(tip='AC', a=(-135., 135.), hiz_a=25., hiz_c=40., hizli=30000., kumanda='heidenhain'),
    'makino_d300': dict(tip='AC', a=(-120., 120.), hiz_a=125., hiz_c=150., hizli=60000., kumanda='fanuc'),
    'dmg_dmu50_3rd': dict(tip='BC', a=(-35., 110.), hiz_a=30., hiz_c=30., hizli=42000., kumanda='siemens'),
    # Liechti go-Mill 600: yatay mil + eğik döner tabla (satıcı sayfası). Eksen adı, sınırı, hızı BULUNAMADI -> yön vektörü yazılır, eğim takım yolu üretiminde yalnız çarpışmayla sınırlanır
    'liechti_gomill600': dict(tip='AC', a=(-180., 180.), hiz_a=1e9, hiz_c=1e9, hizli=30000., kumanda='siemens', vektor=True),
    # genel tezgâhlar: sınırlar VARSAYIM, gerçek tezgâhın değerleriyle değiştirilecek
    'siemens_ac': dict(tip='AC', a=(-110., 110.), hiz_a=25., hiz_c=40., hizli=30000., kumanda='siemens'), 'siemens_bc': dict(tip='BC', a=(-110., 110.), hiz_a=25., hiz_c=40., hizli=30000., kumanda='siemens'),
    'fanuc_ac': dict(tip='AC', a=(-110., 110.), hiz_a=25., hiz_c=40., hizli=30000., kumanda='fanuc'), 'fanuc_bc': dict(tip='BC', a=(-110., 110.), hiz_a=25., hiz_c=40., hizli=30000., kumanda='fanuc')}      # hiz: dev/dk


# Programlanan açının işareti: +1 = tablanın fiziksel sağ el dönüşü; ISO 841 tabla ekseni çoğu tezgâhta -1'dir. ÖLÇÜLMEDİ -> None: G kodu kilitli kalır.
ISARET = {'liechti_gomill600': None, 'hermle_c22': None, 'makino_d300': None, 'dmg_dmu50_3rd': None, 'siemens_ac': None, 'siemens_bc': None, 'fanuc_ac': None, 'fanuc_bc': None}


def ileri(a, c, tip='AC'):
    a, c = np.radians(a), np.radians(c)
    return np.stack([np.sin(a)*np.sin(c), np.sin(a)*np.cos(c), np.cos(a)], -1) if tip == 'AC' else np.stack([-np.sin(a)*np.cos(c), np.sin(a)*np.sin(c), np.cos(a)], -1)


def ters(w, tip='AC'):
    """iki çözüm: (a,c) ve (-a, c+180)"""
    a = np.degrees(np.arctan2(np.hypot(w[..., 0], w[..., 1]), w[..., 2])); c = np.degrees(np.arctan2(w[..., 0], w[..., 1]) if tip == 'AC' else np.arctan2(w[..., 1], -w[..., 0])); return a, c


def eklem(W, tez, pay=2.):
    """yön dizisi -> sürekli (a,c); her işlemde dönüşü az olan kol seçilir. Dik yönde (a<0,01) C önceki/sonraki değerde tutulur."""
    a, c = ters(W, tez['tip']); dik = a < .01; lo, hi = tez['a'][0]+pay, tez['a'][1]-pay; kol = []
    for s in (1, -1):
        A = s*a; C = c+(0 if s > 0 else 180); C = C.copy()
        if dik.any() and not dik.all(): i = np.arange(len(C)); g = np.flatnonzero(~dik); C[dik] = C[g[np.clip(np.searchsorted(g, i[dik]), 0, len(g)-1)]]
        elif dik.all(): C[:] = 0
        C = np.degrees(np.unwrap(np.radians(C))); ok = (A >= lo).all() and (A <= hi).all(); kol.append((not ok, abs(np.diff(A)).sum()+abs(np.diff(C)).sum(), A, C))
    k = min(kol, key=lambda q: (np.maximum(lo-q[2], 0).max()+np.maximum(q[2]-hi, 0).max(), q[1])); return k[2], k[3], not k[0]


def tabla(P, a, c, O, tip='AC'):
    """parça noktası -> tezgâh koordinatı (dönme merkezi O, parça sıfırı tabla üstünde D=0): sınır ve hız için"""
    a, c = np.radians(a), np.radians(c); x = np.cos(c)*P[..., 0]-np.sin(c)*P[..., 1]; y = np.sin(c)*P[..., 0]+np.cos(c)*P[..., 1]; z = P[..., 2]+O
    if tip == 'AC': return np.stack([x, np.cos(a)*y-np.sin(a)*z, np.sin(a)*y+np.cos(a)*z], -1)
    return np.stack([np.cos(a)*x+np.sin(a)*z, y, -np.sin(a)*x+np.cos(a)*z], -1)
