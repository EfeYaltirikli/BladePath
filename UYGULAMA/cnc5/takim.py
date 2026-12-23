"""Takim kutuphanesi ve kesme verisi (kaynaklar json dosyalarinda)."""
import json, math, os
import numpy as np
VERI = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'veri')
AZAMI_DEVIR = 18000


class Takim:
    def __init__(self, k, sap, tut):
        self.ad, self.kure, self.d, self.z = k['ad'], k['tip'] == 'kure', float(k['d1']), k['z']
        self.r, self.agiz, self.rahat = self.d / 2, float(k['l2']), float(k['l3'])
        self.sap_r = k['d2'] / 2
        self.cikma = float(k['l1'] - sap[str(k['d2'])])   # tutucu agzindan takim ucuna
        self.tut_r = tut[str(k['d2'])] / 2

    def parametre(self, m, kes):
        """devir (1/dk), ilerleme (mm/dk), vc (m/dk), fz."""
        v = kes['malzemeler'][m]
        fz = float(np.interp(self.d, kes['cap'], v['fz']))
        n = min(AZAMI_DEVIR, 1000 * v['vc'] / (math.pi * self.d))
        return round(n), round(n * self.z * fz), math.pi * self.d * n / 1000, fz


def kutuphane():
    j = json.load(open(os.path.join(VERI, 'takimlar.json'), encoding='utf-8'))
    return [Takim(k, j['sap_boyu'], j['tutucu_d']) for k in j['takimlar']]


def kesme():
    return json.load(open(os.path.join(VERI, 'kesme.json'), encoding='utf-8'))
