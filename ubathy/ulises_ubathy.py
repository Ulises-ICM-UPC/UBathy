import cv2
import datetime
import errno
import json
import matplotlib.pyplot as plt
import numpy as np
import os
import random
import shutil
import string
import subprocess
import time
from scipy import optimize # type: ignore
from scipy.sparse.linalg import svds, ArpackError, ArpackNoConvergence  # type: ignore
from scipy.spatial import ConvexHull, QhullError  # type: ignore
from shapely.geometry import Polygon  # type: ignore
#
# Wed Dec 23 10:01:22 2026, extract from Ulises by Gonzalo Simarro and Daniel Calvete
#
def AXY2CRToPpm_2602(AXY2CR):  # ref; 2000-01-01; lm:2025-05-01; lr:2026-10-10
    AXY2CR = np.asarray(AXY2CR, dtype=float)
    if AXY2CR.shape != (6,) or not np.all(np.isfinite(AXY2CR)):
        raise RuntimeError("Unexpected condition: invalid input AXY2CR")
    ppm = np.sqrt(np.abs(AXY2CR[0] * AXY2CR[4] - AXY2CR[1] * AXY2CR[3]))
    return ppm
def AllVarKeys(rangeC):  # ref; 2000-01-01; lm:2025-12-01; lr:2026-10-10
    if rangeC not in ['close', 'long']:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    if rangeC == 'close':
        allVarKeys = ['xc', 'yc', 'zc', 'ph', 'sg', 'ta', 'k1a', 'k2a', 'p1a', 'p2a', 'sca', 'sra', 'oc', 'or']  # WATCH OUT: cannot be changed
    elif rangeC == 'long':
        allVarKeys = ['x0', 'y0', 'z0', 'ph', 'sg', 'ta', 'sc', 'sr']  # WATCH OUT: cannot be changed
    return allVarKeys
def AllVarToDHor_2410(allVar, nc, nr, zr, rangeC):  # ref; 2000-01-01; lm:2026-09-01; lr:2026-10-12
    allVar = np.asarray(allVar, dtype=float)
    if rangeC not in ['close', 'long']:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    allVarKeys = AllVarKeys(rangeC)
    if allVar.shape != (len(allVarKeys),) or not np.all(np.isfinite(allVar)):
        raise RuntimeError("Unexpected condition: invalid input allVar: must be a ({},)-finite-float-ndarray".format(len(allVarKeys)))
    if not all(isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(item, (bool, np.bool_)) and np.isfinite(item) and np.isclose(item, round(item), atol=1.e-6) for item in [nc, nr]):  # WATCH OUT: epsilon
        raise RuntimeError("Unexpected condition: invalid input nc and/or nr: must be integers")
    nc, nr = [int(round(item)) for item in [nc, nr]]
    if not (nc > 0 and nr > 0):
        raise RuntimeError("Unexpected condition: invalid input nc and/or nr: must be positive")
    if not (isinstance(zr, (int, float, np.integer, np.floating)) and not isinstance(zr, (bool, np.bool_)) and np.isfinite(zr)):
        raise RuntimeError("Unexpected condition: invalid input zr: must be a finite float")
    zr = float(zr)
    if rangeC == 'close':
        dHor = {'nc': nc, 'nr': nr, 'rangeC': rangeC}
        rEarth, oHorizon = REarth_2410(), OHorizon_2410()
        dHor = dHor | {'rEarth': rEarth, 'oHorizon': oHorizon}
        dAllVar = dict(zip(allVarKeys, allVar))
        zr = min(zr, dAllVar['zc'] - 0.1 / rEarth)  # IMP*
        dHor = dHor | {'zr': zr}
        ef = UnitVectors_2502(dAllVar)[-1]  # dAngVar < dAllVar
        Pa11 = ArrayPx_2410(dAllVar, dAllVar, rangeC)  # {dExtVar, dCaSVar} < dAllVar
        a0, b0 = dAllVar['zc'] - 2 * zr, np.sqrt(2 * (dAllVar['zc'] - zr) * rEarth)
        den = np.clip(np.hypot(ef[0], ef[1]), 1.e-12, np.inf)  # WATCH OUT: epsilon; preserves a conventional result for vertical cameras instead of breaking the flow
        xA = dAllVar['xc'] + b0 * ef[0] / den
        yA = dAllVar['yc'] + b0 * ef[1] / den
        zA = -a0
        dHor = dHor | {'xA': xA, 'yA': yA, 'zA': zA}
        ac, bc = Pa11[0] * xA + Pa11[1] * yA + Pa11[2] * zA + Pa11[3], -Pa11[0] * ef[1] + Pa11[1] * ef[0]
        ar, br = Pa11[4] * xA + Pa11[5] * yA + Pa11[6] * zA + Pa11[7], -Pa11[4] * ef[1] + Pa11[5] * ef[0]
        ad, bd = Pa11[8] * xA + Pa11[9] * yA + Pa11[10] * zA + 1, -Pa11[8] * ef[1] + Pa11[9] * ef[0]
        ccUh1, crUh1, ccUh0 = br * ad - bd * ar, bd * ac - bc * ad, bc * ar - br * ac
        den = np.clip(np.hypot(ccUh1, crUh1), 1.e-12, np.inf)  # WATCH OUT: epsilon
        ccUh1, crUh1, ccUh0 = [item / den for item in [ccUh1, crUh1, ccUh0]]
        crUh1 = ClipWithSign(crUh1, 1.e-12, np.inf)  # WATCH OUT: epsilon
        dHor = dHor | {'ccUh1': ccUh1, 'crUh1': crUh1, 'ccUh0': ccUh0}
        cUhs = np.linspace(-0.1 * nc, +1.1 * nc, 31)
        rUhs = CUhToRUh_2601(cUhs, dHor)
        cDhs, rDhs, possG = CURUToCDRD_2410(cUhs, rUhs, dAllVar, dAllVar, rangeC, rtrnPossG=True)  # no nc nor nr for possG; just well recovered
        if len(possG) < len(cUhs):  # WATCH OUT
            dHor['ccDh'] = np.zeros(oHorizon + 1)
            dHor['ccDh'][0] = -99  # WATCH OUT: epsilon; constant
        else:
            try:
                ccDh = XYPolynomialRegression_2608(cDhs[possG], rDhs[possG], oHorizon)[0]
            except RuntimeError:
                ccDh = None
            if ccDh is not None and np.all(np.isfinite(ccDh)):
                errors = rDhs[possG] - np.polynomial.polynomial.polyval(cDhs[possG], ccDh)
            else:
                errors = np.asarray([np.inf])
            if not np.all(np.isfinite(errors)) or np.max(np.abs(errors)) >= 5.e-1:
                dHor['ccDh'] = np.zeros(oHorizon + 1)
                dHor['ccDh'][0] = -99  # WATCH OUT: epsilon; constant
            else:
                dHor['ccDh'] = ccDh
    else:  # 'long':
        dHor = {}  # WATCH OUT: missing
    return dHor
def AllVarToDMCS_2410(allVar, nc, nr, rangeC, incHor=True, zr=0.):  # ref; 2000-01-01; lm:2026-09-01; lr:2026-10-12
    allVar = np.asarray(allVar, dtype=float)
    if rangeC not in ['close', 'long']:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    allVarKeys = AllVarKeys(rangeC)
    if allVar.shape != (len(allVarKeys),) or not np.all(np.isfinite(allVar)):
        raise RuntimeError("Unexpected condition: invalid input allVar: must be a ({},)-finite-float-array".format(len(allVarKeys)))
    if not all(isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(item, (bool, np.bool_)) and np.isfinite(item) and np.isclose(item, round(item), atol=1.e-6) for item in [nc, nr]):  # WATCH OUT: epsilon
        raise RuntimeError("Unexpected condition: invalid input nc and/or nr: must be integers")
    nc, nr = [int(round(item)) for item in [nc, nr]]
    if not (nc > 0 and nr > 0):
        raise RuntimeError("Unexpected condition: invalid input nc and/or nr: must be positive")
    if not isinstance(incHor, (bool, np.bool_)):
        raise RuntimeError("Unexpected condition: invalid input incHor: must be a boolean")
    incHor = bool(incHor)
    if not (isinstance(zr, (int, float, np.integer, np.floating)) and not isinstance(zr, (bool, np.bool_)) and np.isfinite(zr)):
        raise RuntimeError("Unexpected condition: invalid input zr: must be a finite float")
    zr = float(zr)
    dMCS = {'nc': nc, 'nr': nr, 'rangeC': rangeC}
    dAllVar = dict(zip(allVarKeys, allVar))
    dMCS = dMCS | {'allVar': allVar, 'allVarKeys': allVarKeys, 'dAllVar': dAllVar}
    dMCS = dMCS | dAllVar  # IMP*: keys
    if rangeC == 'close':
        px = np.asarray([dAllVar['xc'], dAllVar['yc'], dAllVar['zc']])
        dMCS = dMCS | {'px': px, 'pc': px}
    else:  # 'long':
        px = np.asarray([dAllVar['x0'], dAllVar['y0'], dAllVar['z0']])
        dMCS = dMCS | {'px': px, 'p0': px}
    eu, ev, ef = UnitVectors_2502(dAllVar)  # dAngVar < dAllVar
    dMCS = dMCS | {'eu': eu, 'eux': eu[0], 'euy': eu[1], 'euz': eu[2]}
    dMCS = dMCS | {'ev': ev, 'evx': ev[0], 'evy': ev[1], 'evz': ev[2]}
    dMCS = dMCS | {'ef': ef, 'efx': ef[0], 'efy': ef[1], 'efz': ef[2]}
    R = np.asarray([eu, ev, ef])  # IMP*
    dMCS = dMCS | {'R': R}
    Px = ArrayPx_2410(dAllVar, dAllVar, rangeC)  # dExtVar, dCaSVar < dAllVar
    if rangeC == 'close':
        dMCS = dMCS | {'Px': Px, 'Pa11': Px}
    else:  # 'long':
        dMCS = dMCS | {'Px': Px, 'Po8': Px}
    if incHor:
        dHor = AllVarToDHor_2410(allVar, nc, nr, zr, rangeC)
        dMCS = dMCS | {'dHor': dHor}
        dMCS = dMCS | dHor  # IMP*: keys
    return dMCS
def ApplyAffineA01_2504(A01, xs0, ys0):  # ref; 2000-01-01; lm:2025-01-01; lr:2026-10-12
    A01, xs0, ys0 = [np.asarray(item, dtype=float) for item in [A01, xs0, ys0]]
    if not (A01.shape == (6,) and xs0.shape == ys0.shape and xs0.ndim == 1):
        raise RuntimeError("Unexpected condition: invalid A01 or xs0/ys0 shapes")
    if not all(np.all(np.isfinite(item)) for item in [A01, xs0, ys0]):
        raise RuntimeError("Unexpected condition: non-finite input A01/xs0/ys0")
    if xs0.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    A0, A1, A2, A3, A4, A5 = A01
    xs1 = A0 * xs0 + A1 * ys0 + A2
    ys1 = A3 * xs0 + A4 * ys0 + A5
    return xs1, ys1
def ArrayPx_2410(dExtVar, dCaSVar, rangeC, doCheck=False):  # ref; 2000-01-01; lm:2024-12-01; lr:2026-10-13
    if rangeC not in ['close', 'long']:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    if not isinstance(doCheck, (bool, np.bool_)):
        raise RuntimeError("Unexpected condition: invalid input doCheck: must be a boolean")
    P = MatrixK_2410(dCaSVar, rangeC, doCheck=doCheck) @ MatrixRt_2410(dExtVar, rangeC, doCheck=doCheck)
    if P.shape != (3, 4) or not np.all(np.isfinite(P)):
        raise RuntimeError("Unexpected condition: invalid P")
    if rangeC == 'close':
        if not np.isfinite(P[2, 3]) or abs(P[2, 3]) < 1.e-12:  # WATCH OUT: epsilon
            raise RuntimeError("Unexpected condition: P cannot be normalized with P[2, 3] = 1")
        Pa = P / P[2, 3]
        Px = np.hstack([Pa[0, :4], Pa[1, :4], Pa[2, :3]])
    else:  # rangeC == 'long'
        Po = P[:2, :]
        Px = np.hstack([Po[0, :4], Po[1, :4]])
    if not np.all(np.isfinite(Px)):
        raise RuntimeError("Unexpected condition: non-finite Px")
    return Px
def BasicWalmanFilter_2610(vs, es, ts, variability, tmem, eMax=np.inf):  # ref; 2000-01-01; lm:2026-10-01; lr:2026-11-30
    vs, es, ts = [np.asarray(item, dtype=float) for item in [vs, es, ts]]
    if not (vs.ndim == es.ndim == 2 and vs.shape == es.shape and min(vs.shape) >= 1):
        raise RuntimeError("Unexpected condition: invalid vs or es shapes")
    ns, nt = vs.shape  # IMP*
    if not (ts.shape == (nt,) and np.all(np.isfinite(ts)) and np.all(np.diff(ts) > 0)):
        raise RuntimeError("Unexpected condition: ts must contain nt finite, strictly increasing times")
    if np.any(np.isinf(vs)):
        raise RuntimeError("Unexpected condition: vs cannot contain infinities")
    if np.any(np.isfinite(es) & (es < 0)):
        raise RuntimeError("Unexpected condition: finite values of es must be non-negative")
    if not all(isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(item, (bool, np.bool_)) for item in [variability, tmem]):
        raise RuntimeError("Unexpected condition: variability and tmem must be numbers")
    if not (np.isfinite(variability) and not np.isnan(tmem)):
        raise RuntimeError("Unexpected condition: variability must be finite and tmem cannot be NaN")
    if not (variability >= 0 and tmem >= 0):
        raise RuntimeError("Unexpected condition: variability and tmem must be non-negative")
    if not (isinstance(eMax, (int, float, np.integer, np.floating)) and not isinstance(eMax, (bool, np.bool_)) and eMax >= 0):
        raise RuntimeError("Unexpected condition: eMax must be non-negative")
    vsKal, esKal = [np.full((ns, nt), np.nan) for _ in range(2)]
    valid = np.isfinite(vs) & np.isfinite(es) & (es <= eMax)  # IMP*
    poss0 = np.searchsorted(ts, ts - tmem, side='left')
    for posT in range(nt):
        vK, PK, tK = [np.full(ns, np.nan) for _ in range(3)]  # [V], [V^2], [T]
        for posH in range(poss0[posT], posT + 1):
            possV = valid[:, posH]  # ":" for space
            if not np.any(possV):
                continue
            possI = possV & np.isnan(vK)  # I for "to Initizalize"
            vK[possI] = vs[possI, posH]
            PK[possI] = es[possI, posH] ** 2
            tK[possI] = ts[posH]
            possU = possV & ~np.isnan(vK) & ~possI
            if not np.any(possU):
                continue
            Pminus = PK[possU] + variability * (ts[posH] - tK[possU])  # [V^2]
            R = es[possU, posH] ** 2  # [V^2]
            K = np.ones_like(Pminus)  # [-], use K = 1 when both variances are zero
            np.divide(Pminus, Pminus + R, out=K, where=(Pminus + R) > 0)
            vK[possU] = vK[possU] + K * (vs[possU, posH] - vK[possU])
            PK[possU] = K * R
            tK[possU] = ts[posH]
        possV = np.isfinite(tK)
        PK[possV] += variability * (ts[posT] - tK[possV])  # [V^2]
        vsKal[:, posT] = vK
        esKal[:, posT] = np.sqrt(np.maximum(PK, 0.))
    return vsKal, esKal
def CDRDToCURU_2410(cDs, rDs, dCaSVar, dDtrVar, rangeC, rtrnPossG=False, nc=None, nr=None, margin=0):  # ref; undistort; potentially expensive; 2000-01-01; lm:2025-03-01; lr:2026-10-13
    uDas, vDas = CRToUaVa_2410(cDs, rDs, dCaSVar, rangeC)
    uUas, vUas, possG = UDaVDaToUUaVUa_2410(uDas, vDas, dDtrVar, rangeC, rtrnPossG=rtrnPossG)  # WATCH OUT: potentially expensive
    cUs, rUs = UaVaToCR_2410(uUas, vUas, dCaSVar, rangeC)
    if rtrnPossG and len(possG) > 0 and nc is not None and nr is not None:
        cDsG, rDsG = [item[possG] for item in [cDs, rDs]]
        possGInPossG = CRToPossWithinImage_2502(cDsG, rDsG, nc, nr, margin=margin, case='')
        possG = possG[possGInPossG]
    return cUs, rUs, possG
def CDRDToXYZ_2410(cDs, rDs, dPlanes, dMCS, rtrnPossG=False, margin=0):  # ref; potentially expensive; 2000-01-01; lm:2025-03-01; lr:2026-10-13
    cDs, rDs = [np.asarray(item, dtype=float) for item in [cDs, rDs]]
    if not (cDs.shape == rDs.shape and cDs.ndim == 1 and np.all(np.isfinite(cDs)) and np.all(np.isfinite(rDs))):
        raise RuntimeError("Unexpected condition: invalid cDs or rDs: must be finite 1D arrays of the same shape")
    Px, rangeC, dAllVar, ef, nc, nr = [dMCS[item] for item in ['Px', 'rangeC', 'dAllVar', 'ef', 'nc', 'nr']]
    cUs, rUs, possG0 = CDRDToCURU_2410(cDs, rDs, dAllVar, dAllVar, rangeC, rtrnPossG=rtrnPossG, nc=nc, nr=nr, margin=margin)
    if True:
        possF = np.where(np.isfinite(cUs) & np.isfinite(rUs))[0]
        xs, ys, zs = [np.full(cDs.shape, np.nan) for _ in range(3)]
        possG = np.asarray([], dtype=int)
        if possF.size > 0:
            dPlanesF = {key: dPlanes[key][possF] for key in ['pxs', 'pys', 'pzs', 'pts']}
            xsF, ysF, zsF, possG1F = CURUToXYZ_2410(cUs[possF], rUs[possF], dPlanesF, Px, rangeC, rtrnPossG=rtrnPossG, dCamVar=dAllVar, ef=ef, nc=nc, nr=nr)
            xs[possF], ys[possF], zs[possF] = xsF, ysF, zsF
            possG = np.intersect1d(possG0, possF[possG1F], assume_unique=True)
    else:
        xs, ys, zs, possG1 = CURUToXYZ_2410(cUs, rUs, dPlanes, Px, rangeC, rtrnPossG=rtrnPossG, dCamVar=dAllVar, ef=ef, nc=nc, nr=nr)
        possG = np.intersect1d(possG0, possG1, assume_unique=True)
    return xs, ys, zs, possG
def CDRDZToXY_2410(cDs, rDs, zs, dMCS, rtrnPossG=False, margin=0):  # ref; potentially expensive; 2000-01-01; lm:2025-03-01; lr:2026-10-13
    cDs, rDs, zs = [np.asarray(item, dtype=float) for item in [cDs, rDs, zs]]
    if not (cDs.shape == rDs.shape == zs.shape and cDs.ndim == 1 and all(np.all(np.isfinite(item)) for item in [cDs, rDs, zs])):
        raise RuntimeError("Unexpected condition: invalid cDs, rDs or zs: must be finite 1D arrays of the same shape")
    dPlanes = {'pxs': np.zeros(zs.shape), 'pys': np.zeros(zs.shape), 'pzs': np.ones(zs.shape), 'pts': -zs}  # IMP*
    xs, ys, _, possG = CDRDToXYZ_2410(cDs, rDs, dPlanes, dMCS, rtrnPossG=rtrnPossG, margin=margin)
    return xs, ys, possG
def CR2CRIntegerAroundAndWeights_2504(cs, rs):  # ref; 2000-01-01; lm:2025-11-01; lr:2026-10-14
    cs, rs = [np.asarray(item, dtype=float) for item in [cs, rs]]
    if not (cs.shape == rs.shape and cs.ndim == 1 and np.all(np.isfinite(cs)) and np.all(np.isfinite(rs))):
        raise RuntimeError("Unexpected condition: invalid cs or rs")
    if cs.size == 0:
        csIA, rsIA, wsA = np.zeros((0, 4), dtype=int), np.zeros((0, 4), dtype=int), np.zeros((0, 4), dtype=float)
        return csIA, rsIA, wsA
    csFloor = np.floor(cs).astype(int); csDelta = np.clip(cs - csFloor, 1.e-12, 1-1.e-12)  # WATCH OUT: epsilon
    rsFloor = np.floor(rs).astype(int); rsDelta = np.clip(rs - rsFloor, 1.e-12, 1-1.e-12)  # WATCH OUT: epsilon
    csIA, rsIA, wsA = np.zeros((cs.size, 4), dtype=int), np.zeros((cs.size, 4), dtype=int), np.zeros((cs.size, 4), dtype=float)
    csIA[:, 0], rsIA[:, 0], wsA[:, 0] = csFloor + 0, rsFloor + 0, (1 - csDelta) * (1 - rsDelta)
    csIA[:, 1], rsIA[:, 1], wsA[:, 1] = csFloor + 1, rsFloor + 0, (0 + csDelta) * (1 - rsDelta)
    csIA[:, 2], rsIA[:, 2], wsA[:, 2] = csFloor + 0, rsFloor + 1, (1 - csDelta) * (0 + rsDelta)
    csIA[:, 3], rsIA[:, 3], wsA[:, 3] = csFloor + 1, rsFloor + 1, (0 + csDelta) * (0 + rsDelta)
    return csIA, rsIA, wsA
def CRToCRInteger_2504(cs, rs, case='round'):  # ref; 2000-01-01; lm:2026-09-01; lr:2026-10-12
    cs, rs = [np.asarray(item, dtype=float) for item in [cs, rs]]
    if not (cs.ndim == 1 and cs.shape == rs.shape and np.all(np.isfinite(cs)) and np.all(np.isfinite(rs))):
        raise RuntimeError("Unexpected condition: invalid cs/rs: must be finite 1D arrays of the same shape")
    if case not in ['round', 'floor']:
        raise RuntimeError("Unexpected condition: invalid case '{}'".format(case))
    if case == 'round':
        csI = np.round(cs).astype(int)
        rsI = np.round(rs).astype(int)
    else:  # case == 'floor'
        csI = np.floor(cs).astype(int)
        rsI = np.floor(rs).astype(int)
    return csI, rsI
def CRToPossWithinImage_2502(cs, rs, nc, nr, margin=0, case=''):  # ref; 2000-01-01; lm:2026-09-01; lr:2026-10-12
    cs, rs = [np.asarray(item, dtype=float) for item in [cs, rs]]
    if not (cs.ndim == 1 and cs.shape == rs.shape and np.all(np.isfinite(cs)) and np.all(np.isfinite(rs))):
        raise RuntimeError("Unexpected condition: invalid cs/rs: must be finite 1D arrays of the same shape")
    if not (0 < nc <= np.inf and 0 < nr <= np.inf and np.isfinite(margin) and nc > 2 * margin and nr > 2 * margin):
        raise RuntimeError("Unexpected condition: invalid nc, nr or margin")
    if case not in ['', 'round', 'floor']:
        raise RuntimeError("Unexpected condition: invalid case '{}'".format(case))
    if cs.size == 0:
        return np.asarray([], dtype=int)
    if case in ['round', 'floor']:
        cs, rs = CRToCRInteger_2504(cs, rs, case=case)
    cMin, cMax = -1 / 2 + margin, nc - 1 / 2 - margin  # IMP*: margin
    rMin, rMax = -1 / 2 + margin, nr - 1 / 2 - margin  # IMP*: margin
    possW = np.where((cs > cMin) & (cs < cMax) & (rs > rMin) & (rs < rMax))[0]  # WATCH OUT: "<" and ">" for safety
    return possW
def CRToUaVa_2410(cs, rs, dCaSVar, rangeC):  # ref; 2000-01-01; lm:2025-01-01; lr:2026-10-13
    cs, rs = [np.asarray(item, dtype=float) for item in [cs, rs]]
    if cs.shape != rs.shape:
        raise RuntimeError("Unexpected condition: invalid input cs or rs: must have the same shape")
    if rangeC == 'close':
        scaleC, scaleR = dCaSVar['sca'], dCaSVar['sra']
    elif rangeC == 'long':
        scaleC, scaleR = dCaSVar['sc'], dCaSVar['sr']
    else:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    signC = -1 if scaleC < 0 else 1  # zero -> +1
    signR = -1 if scaleR < 0 else 1  # zero -> +1
    scaleC = signC * max(abs(scaleC), 1.e-12)  # WATCH OUT: epsilon; as in ClipWithSign
    scaleR = signR * max(abs(scaleR), 1.e-12)  # WATCH OUT: epsilon; as in ClipWithSign
    uas = (cs - dCaSVar['oc']) * scaleC
    vas = (rs - dCaSVar['or']) * scaleR
    return uas, vas
def CRWithinImage2NormalizedLengthsAndAreas_2504(nc, nr, cs, rs, margin=0):  # ref; 2000-01-01; lm:2026-01-01; lr:2026-10-20
    cs, rs = [np.asarray(item, dtype=float) for item in [cs, rs]]
    if not (cs.shape == rs.shape and cs.ndim == 1):
        raise RuntimeError("Unexpected condition: cs and rs must be 1D arrays of the same shape")
    if len(CRToPossWithinImage_2502(cs, rs, nc, nr, margin=margin)) != len(cs):
        raise RuntimeError("Unexpected condition: cs/rs outside image")
    cMin, cMax = -1/2 + margin, nc - 1/2 - margin  # IMP*: margin
    rMin, rMax = -1/2 + margin, nr - 1/2 - margin  # IMP*: margin
    if (cMax <= cMin) or (rMax <= rMin):
        raise RuntimeError("Unexpected condition: invalid nc/nr/margin")
    lnT, arT = max(cMax - cMin, rMax - rMin), (cMax - cMin) * (rMax - rMin)
    lns = np.zeros((len(cs), 4))
    lns[:, 0], lns[:, 1] = cs - cMin, cMax - cs
    lns[:, 2], lns[:, 3] = rs - rMin, rMax - rs
    normalizedLns = np.min(lns, axis=1) / lnT
    ars = np.zeros((len(cs), 4))
    ars[:, 0], ars[:, 1] = (cs - cMin) * (rs - rMin), (cs - cMin) * (rMax - rs)
    ars[:, 2], ars[:, 3] = (cMax - cs) * (rs - rMin), (cMax - cs) * (rMax - rs)
    normalizedArs = np.min(ars, axis=1) / arT
    return normalizedLns, normalizedArs
def CURUToCDRD_2410(cUs, rUs, dCaSVar, dDtrVar, rangeC, rtrnPossG=False, nc=None, nr=None, margin=0):  # ref; 2000-01-01; lm:2025-03-01; lr:2026-10-13
    uUas, vUas = CRToUaVa_2410(cUs, rUs, dCaSVar, rangeC)
    uDas, vDas, possG = UUaVUaToUDaVDa_2410(uUas, vUas, dDtrVar, rangeC, rtrnPossG=rtrnPossG)
    cDs, rDs = UaVaToCR_2410(uDas, vDas, dCaSVar, rangeC)
    if rtrnPossG and len(possG) > 0 and nc is not None and nr is not None:
        cDsG, rDsG = [item[possG] for item in [cDs, rDs]]
        possGInPossG = CRToPossWithinImage_2502(cDsG, rDsG, nc, nr, margin=margin, case='')
        possG = possG[possGInPossG]
    return cDs, rDs, possG
def CURUToXYZ_2410(cUs, rUs, dPlanes, Px, rangeC, rtrnPossG=False, dCamVar=None, ef=None, nc=None, nr=None):  # ref; 2000-01-01; lm:2025-03-01; lr:2026-10-13
    cUs, rUs, Px = [np.asarray(item, dtype=float) for item in [cUs, rUs, Px]]
    dPlanes = {key: np.asarray(dPlanes[key], dtype=float) for key in ['pxs', 'pys', 'pzs', 'pts']}
    if not (cUs.ndim == 1 and cUs.shape == rUs.shape and np.all(np.isfinite(cUs)) and np.all(np.isfinite(rUs))):
        raise RuntimeError("Unexpected condition: invalid cUs or rUs: must be finite 1D arrays of the same shape")
    if not (all(item.shape == cUs.shape and np.all(np.isfinite(item)) for item in dPlanes.values())):
        raise RuntimeError("Unexpected condition: invalid dPlanes: plane coefficients must be finite 1D arrays of the same shape as cUs")
    if rangeC not in ['close', 'long']:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    if not (Px.shape == ((11,) if rangeC == 'close' else (8,)) and np.all(np.isfinite(Px))):
        raise RuntimeError("Unexpected condition: invalid Px: must be a finite (11,)- or (8,)-float-ndarray")
    if rangeC == 'close':
        A11s, A12s, A13s, bb1s = Px[0] - cUs * Px[8], Px[1] - cUs * Px[9], Px[2] - cUs * Px[10], cUs - Px[3]
        A21s, A22s, A23s, bb2s = Px[4] - rUs * Px[8], Px[5] - rUs * Px[9], Px[6] - rUs * Px[10], rUs - Px[7]
    else:  # 'long'
        A11s, A12s, A13s, bb1s = Px[0], Px[1], Px[2], cUs - Px[3]
        A21s, A22s, A23s, bb2s = Px[4], Px[5], Px[6], rUs - Px[7]
    A31s, A32s, A33s, bb3s = dPlanes['pxs'], dPlanes['pys'], dPlanes['pzs'], -dPlanes['pts']
    dens = A11s * (A22s * A33s - A23s * A32s) + A12s * (A23s * A31s - A21s * A33s) + A13s * (A21s * A32s - A22s * A31s)
    dens = ClipWithSign(dens, 1.e-12, np.inf)  # WATCH OUT: epsilon
    xs = (bb1s * (A22s * A33s - A23s * A32s) + A12s * (A23s * bb3s - bb2s * A33s) + A13s * (bb2s * A32s - A22s * bb3s)) / dens
    ys = (A11s * (bb2s * A33s - A23s * bb3s) + bb1s * (A23s * A31s - A21s * A33s) + A13s * (A21s * bb3s - bb2s * A31s)) / dens
    zs = (A11s * (A22s * bb3s - bb2s * A32s) + A12s * (bb2s * A31s - A21s * bb3s) + bb1s * (A21s * A32s - A22s * A31s)) / dens
    if rtrnPossG:
        cUsR, rUsR, possG = XYZToCURU_2410(xs, ys, zs, Px, rangeC, rtrnPossG=rtrnPossG, dCamVar=dCamVar, ef=ef, nc=nc, nr=nr)
        cUsG, rUsG, cUsRG, rUsRG = [item[possG] for item in [cUs, rUs, cUsR, rUsR]]
        possGInPossG = np.where(np.hypot(cUsRG - cUsG, rUsRG - rUsG) < 1.e-6)[0]  # WATCH OUT: epsilon
        possG = possG[possGInPossG]
        xsG, ysG, zsG = [item[possG] for item in [xs, ys, zs]]
        pxsG, pysG, pzsG, ptsG = [dPlanes[item][possG] for item in ['pxs', 'pys', 'pzs', 'pts']]
        possGInPossG = np.where(np.abs(pxsG * xsG + pysG * ysG + pzsG * zsG + ptsG) < 1.e-6)[0]  # WATCH OUT: epsilon
        possG = possG[possGInPossG]
    else:
        possG = np.asarray([], dtype=int)
    return xs, ys, zs, possG
def CUhToRUh_2601(cUhs, dHor):  # ref; 2000-01-01; lm:2025-12-01; lr:2026-10-13
    cUhs = np.asarray(cUhs, dtype=float)
    if not (cUhs.ndim == 1 and np.all(np.isfinite(cUhs))):
        raise RuntimeError("Unexpected condition: invalid cUhs: must be a finite 1D array")
    crUh1 = ClipWithSign(dHor['crUh1'], 1.e-12, np.inf)  # WATCH OUT: epsilon
    rUhs = - (dHor['ccUh1'] * cUhs + dHor['ccUh0']) / crUh1
    return rUhs
def CheckPCRXYZ_2604(cs, rs, xs, ys, zs):  # ref; 2000-01-01; lm:2025-07-01; lr:2026-10-12
    cs, rs, xs, ys, zs = [np.asarray(item, dtype=float) for item in [cs, rs, xs, ys, zs]]
    if not (cs.shape == rs.shape == xs.shape == ys.shape == zs.shape and cs.ndim == 1 and cs.size == 4):
        raise RuntimeError("Unexpected condition: invalid cs/rs/xs/ys/zs values: shape must be (4,)")
    if not all(np.all(np.isfinite(item)) for item in [cs, rs, xs, ys, zs]):
        raise RuntimeError("Unexpected condition: invalid cs/rs/xs/ys/zs values: non-finite values detected")
    if not (np.allclose(cs, np.round(cs), rtol=0., atol=1.e-6) and np.allclose(rs, np.round(rs), rtol=0., atol=1.e-6)):
        raise RuntimeError("Unexpected condition: invalid cs/rs values: not close to integers")
    cs, rs = np.round(cs).astype(int), np.round(rs).astype(int)
    if not ((cs[0] == cs[3] == 0) and (cs[1] == cs[2] > 0) and (rs[0] == rs[1] == 0) and (rs[2] == rs[3] > 0)):
        raise RuntimeError("Unexpected condition: invalid cs/rs values: shape must be (0, 0), (c>0, 0), (c>0, r>0), (0, r>0)")
    v01 = np.array([xs[1] - xs[0], ys[1] - ys[0]])
    v12 = np.array([xs[2] - xs[1], ys[2] - ys[1]])
    v23 = np.array([xs[3] - xs[2], ys[3] - ys[2]])
    v30 = np.array([xs[0] - xs[3], ys[0] - ys[3]])
    if any(np.linalg.norm(item) < 1.e-12 for item in [v01, v12, v23, v30]):  # WATCH OUT: epsilon
        raise RuntimeError("Unexpected condition: invalid xs/ys values: degenerate edges detected")
    if v01[0] * v12[1] - v01[1] * v12[0] >= 0:
        raise RuntimeError("Unexpected condition: invalid xs/ys values: not clockwise oriented")
    cos012 = np.dot(v01, v12) / (np.linalg.norm(v01) * np.linalg.norm(v12))
    cos123 = np.dot(v12, v23) / (np.linalg.norm(v12) * np.linalg.norm(v23))
    cos230 = np.dot(v23, v30) / (np.linalg.norm(v23) * np.linalg.norm(v30))
    cos301 = np.dot(v30, v01) / (np.linalg.norm(v30) * np.linalg.norm(v01))
    if not all(np.isclose(item, 0, atol=1.e-6) for item in [cos012, cos123, cos230, cos301]):  # WATCH OUT: epsilon
        raise RuntimeError("Unexpected condition: invalid xs/ys values: edges are not orthogonal")
    if np.std(zs) > 1.e-6:  # WATCH OUT: epsilon
        raise RuntimeError("Unexpected condition: invalid zs values: standard deviation is too large")
    ACR2XY = FindAffineA01_2504(cs, rs, xs, ys)
    if ACR2XY is None:
        raise RuntimeError("Unexpected condition: invalid cs/rs/xs/ys values: affine mapping error")
    xsR, ysR = ApplyAffineA01_2504(ACR2XY, cs, rs)
    if np.max(np.hypot(xs - xsR, ys - ysR)) > 1.e-3:  # WATCH OUT: epsilon
        raise RuntimeError("Unexpected condition: invalid cs/rs/xs/ys values: affine mapping error is too large")
    return None
def CleanAFld_2504(pathFld):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-12-23
    if os.path.islink(pathFld) or not os.path.isdir(pathFld):
        return None
    for item in os.listdir(pathFld):
        pathItem = os.path.join(pathFld, item)
        try:
            if os.path.isfile(pathItem) or os.path.islink(pathItem):
                os.remove(pathItem)
            elif os.path.isdir(pathItem):
                RmTreeSure_2604(pathItem)
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            pass
    return None
def ClipWithSign(xs, x0, x1):  # ref; 2000-01-01; lm:2025-01-01; lr:2026-10-14
    xs = np.asarray(xs, dtype=float)
    if not 0 < x0 < x1:
        raise RuntimeError("Unexpected condition: invalid input x0 or x1: must satisfy 0 < x0 < x1")
    if np.any(np.isnan(xs)):
        raise RuntimeError("Unexpected condition: invalid input xs: must not contain NaNs")
    signs = np.where(xs == 0, 1, np.sign(xs))
    xsC = signs * np.clip(np.abs(xs), x0, x1)
    if xsC.ndim == 0:
        xsC = float(xsC)
    return xsC
def CloudAndPpmToDPdf_2504(xs, ys, ppm, margin=0.):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-10-18
    if not (isinstance(ppm, (int, float, np.integer, np.floating)) and not isinstance(ppm, (bool, np.bool_)) and np.isfinite(ppm) and ppm > 0):
        raise RuntimeError("Unexpected condition: 'ppm' must be finite and positive")
    xUL, yUL, angle, xyLengthInC, xyLengthInR = CloudToXULYULAngleAndLengths_2602(xs, ys, margin=margin)
    if xyLengthInC <= 0. or xyLengthInR <= 0.:
        raise RuntimeError("Unexpected condition: rectangle is degenerate")
    dPdf = LoadDPdfFromPdfTxt_2601(xUL=xUL, yUL=yUL, angle=angle, xyLengthInC=xyLengthInC, xyLengthInR=xyLengthInR, ppm=ppm)
    return dPdf
def CloudOfPointsToConvexHull_2602(xs, ys):  # 2000-01-01; lm:2026-10-01; lr:2026-10-12
    xs, ys = [np.asarray(item, dtype=float) for item in (xs, ys)]
    if not (xs.shape == ys.shape and xs.ndim == 1 and xs.size >= 3):
        raise RuntimeError("Unexpected condition: 'xs' and 'ys' must be (n,)-float-ndarrays with n >= 3")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise RuntimeError("Unexpected condition: 'xs' and 'ys' must contain only finite coordinates")
    try:
        hull = ConvexHull(np.column_stack((xs, ys)))
    except QhullError as eTMP:
        raise RuntimeError("Unexpected condition: failed to obtain convex hull: {}".format(eTMP)) from eTMP
    xsH, ysH = xs[hull.vertices], ys[hull.vertices]
    return xsH, ysH
def CloudOfPointsToPossInsidePolyline_2508(xsC, ysC, polyline, eps_xy=1e-9):  # ref; 2000-01-01; lm:2025-09-01; lr:2026-10-13
    xsC, ysC = [np.asarray(item, dtype=float) for item in [xsC, ysC]]
    if not (xsC.shape == ysC.shape and xsC.ndim == 1 and np.all(np.isfinite(xsC)) and np.all(np.isfinite(ysC))):
        raise RuntimeError("Unexpected condition: invalid xsC or ysC: must be finite 1D arrays of the same shape")
    xsP, ysP = [np.asarray(polyline[item], dtype=float) for item in ['xs', 'ys']]
    if not (xsP.shape == ysP.shape and xsP.ndim == 1 and len(xsP) >= 3 and np.all(np.isfinite(xsP)) and np.all(np.isfinite(ysP))):
        raise RuntimeError("Unexpected condition: invalid polyline: coordinates must be finite 1D arrays of the same shape, with at least 3 points")
    if not (np.isfinite(eps_xy) and eps_xy > 0):
        raise RuntimeError("Unexpected condition: invalid eps_xy: must be finite and positive")
    if len(xsC) == 0:
        return np.array([], dtype=int)
    if np.hypot(xsP[0] - xsP[-1], ysP[0] - ysP[-1]) < eps_xy:  # removes the last duplicated point
        xsP, ysP = xsP[:-1], ysP[:-1]
    if not (xsP.shape == ysP.shape and xsP.ndim == 1 and len(xsP) >= 3):
        raise RuntimeError("Unexpected condition: invalid polyline")
    nP = len(xsP)
    possIn = []
    for posC, (xC, yC) in enumerate(zip(xsC, ysC)):
        count = 0
        for posP in range(nP):
            x0, y0 = xsP[posP], ysP[posP]
            x1, y1 = xsP[(posP + 1) % nP], ysP[(posP + 1) % nP]
            if (y0 > yC) != (y1 > yC):
                xI = (x1 - x0) * (yC - y0) / (y1 - y0) + x0
                if xC < xI:
                    count += 1
            dx, dy = x1 - x0, y1 - y0
            den = np.hypot(dx, dy)
            if den > 0:
                if True:
                    dot = (xC - x0) * dx + (yC - y0) * dy  # Sebastian
                    num = abs(dy * (xC - x0) - dx * (yC - y0))
                    if num <= eps_xy * den and -eps_xy * den <= dot <= den * den + eps_xy * den:  # Sebastian
                        count = 1
                        break
                else:
                    num = abs(dy * (xC - x0) - dx * (yC - y0))
                    if num <= eps_xy * den:  # (xC, yC) is in the line of the edge
                        if 0 <= (xC - x0) * dx + (yC - y0) * dy <= den * den:  # (xC, yC) is in the edge
                            count = 1
                            break  # IMP*
        if count % 2 == 1:  # odd number of crossings -> inside
            possIn.append(posC)
    possIn = np.asarray(possIn, dtype=int)
    return possIn
def CloudOfPointsToRectangleAux_2504(angle, xs, ys, margin=0.):  # ref; 2000-01-01; lm:2026-02-01; lr:2026-10-14
    sa, ca = np.sin(angle), np.cos(angle)
    lDs = -sa * xs + ca * ys  # signed-distances to D-line dir = (+cos, +sin) through origin (0, 0); positive above
    lDmin, lDmax = np.min(lDs), np.max(lDs)
    lD0 = {'lx': -sa, 'ly': +ca, 'lt': -(lDmin - margin)}  # down
    lD1 = {'lx': -sa, 'ly': +ca, 'lt': -(lDmax + margin)}  # up
    lPs = + ca * xs + sa * ys  # signed-distances to P-line dir = (+sin, -cos) through origin (0, 0); positive right
    lPmin, lPmax = np.min(lPs), np.max(lPs)
    lP0 = {'lx': +ca, 'ly': +sa, 'lt': -(lPmin - margin)}  # left
    lP1 = {'lx': +ca, 'ly': +sa, 'lt': -(lPmax + margin)}  # right
    xsC, ysC = [np.zeros(4) for _ in range(2)]
    xsC[0], ysC[0] = IntersectionOfTwoLines_2506(lD0, lP0)[:2]
    xsC[1], ysC[1] = IntersectionOfTwoLines_2506(lP0, lD1)[:2]
    xsC[2], ysC[2] = IntersectionOfTwoLines_2506(lD1, lP1)[:2]
    xsC[3], ysC[3] = IntersectionOfTwoLines_2506(lP1, lD0)[:2]
    area = (lDmax - lDmin + 2 * margin) * (lPmax - lPmin + 2 * margin)  # IMP*
    return xsC, ysC, area
def CloudOfPointsToRectangle_2602(xs, ys, margin=0.):  # ref; 2000-01-01; lm:2026-02-01; lr:2026-10-14
    xs, ys = [np.asarray(item, dtype=float) for item in [xs, ys]]
    if not (xs.shape == ys.shape and xs.ndim == 1 and xs.size >= 3 and np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise RuntimeError("Unexpected condition: invalid xs or ys")
    if not (isinstance(margin, (int, float, np.integer, np.floating)) and not isinstance(margin, (bool, np.bool_)) and np.isfinite(margin) and margin >= 0):
        raise RuntimeError("Unexpected condition: invalid margin")
    xsH, ysH = CloudOfPointsToConvexHull_2602(xs, ys)  # (m,)-float-ndarrays, with m <= n
    xsC, ysC, area = np.zeros(4), np.zeros(4), np.inf
    for pos in range(xsH.size):
        posN = (pos + 1) % xsH.size
        angleH = np.mod(np.arctan2(ysH[posN] - ysH[pos], xsH[posN] - xsH[pos]), np.pi / 2)
        xsCH, ysCH, areaH = CloudOfPointsToRectangleAux_2504(angleH, xsH, ysH, margin=margin)  # already oriented clockwise
        if areaH < area:
            xsC, ysC, area = xsCH, ysCH, areaH
    pos0 = np.argmin(np.hypot(xsC - xs[0], ysC - ys[0]))
    xsC, ysC = np.roll(xsC, -pos0), np.roll(ysC, -pos0)
    return xsC, ysC, area
def CloudToXULYULAngleAndLengths_2602(xs, ys, margin=0., doCheck=False):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-10-18
    if not isinstance(doCheck, (bool, np.bool_)):
        raise RuntimeError("Unexpected condition: 'doCheck' must be a boolean")
    (xUL, xUR, xDR, xDL), (yUL, yUR, yDR, yDL) = CloudOfPointsToRectangle_2602(xs, ys, margin=margin)[:2]  # IMP*
    angle = np.angle((xUR - xUL) + 1j * (yUR - yUL))  # angle = 0 -> axis x>0, angle = pi/2 -> axis y>0
    xyLengthInC = np.hypot(xUR - xUL, yUR - yUL)  # length of upper edge
    xyLengthInR = np.hypot(xUR - xDR, yUR - yDR)  # length of right edge
    if doCheck:
        assert np.isclose(xyLengthInC, np.hypot(xDR - xDL, yDR - yDL))  # lower edge
        assert np.isclose(xyLengthInR, np.hypot(xUL - xDL, yUL - yDL))  # left edge
    return xUL, yUL, angle, xyLengthInC, xyLengthInR
def CreatePlw_2504(dPlwPC, dImgs):  # ref; 2000-01-01; lm:2026-03-01; lr:2026-10-20
    cameras = [item for item in dImgs.keys() if item in dPlwPC['camerasOfUse']]
    if not all(dImgs[camera].ndim == 3 and dImgs[camera].shape[2] == 3 for camera in cameras):
        raise RuntimeError("Unexpected condition: images must have 3 channels")
    if len(cameras) == 0:
        return np.zeros((dPlwPC['nr'], dPlwPC['nc'], 3), dtype=np.uint8)
    wsPlw = 1.e-12 * np.ones(dPlwPC['nc'] * dPlwPC['nr'])  # WATCH OUT: epsilon
    for camera in cameras:
        plwPoss = dPlwPC[camera]['plwPoss']  # planview positions captured by the camera
        wsC = np.asarray(dPlwPC[camera]['ws'])
        if not (wsC.ndim == 1 and len(wsC) == len(plwPoss)):
            raise RuntimeError("Unexpected condition: invalid weights for camera '{}'".format(camera))
        wsPlw[plwPoss] += wsC  # add weight contribution camera given pixel position within the camera
    imgPlw = np.zeros((dPlwPC['nr'], dPlwPC['nc'], 3), dtype=np.float32)
    for camera in cameras:
        plwPoss = dPlwPC[camera]['plwPoss']  # planview positions captured by the camera
        csPlw, rsPlw = [dPlwPC[item][plwPoss] for item in ['cs', 'rs']]  # planview pixels captured by the camera
        wsC, img = np.asarray(dPlwPC[camera]['ws']), dImgs[camera]
        csIA, rsIA, wsA = dPlwPC[camera]['csIA'], dPlwPC[camera]['rsIA'], dPlwPC[camera]['wsA']  # (nT, 4)
        ws = (wsA * wsC[:, None] / wsPlw[plwPoss][:, None])[:, :, None]  # (nT, 4, 1)
        imgPlw[rsPlw, csPlw, :] += np.sum(img[rsIA, csIA, :] * ws, axis=1)
    imgPlw = np.clip(imgPlw, 0, 255).astype(np.uint8)
    return imgPlw
def DPlwPC_2504(dsDMCSs, dPdf, z):  # ref; 2000-01-01; lm:2026-03-01; lr:2026-10-20
    if not (isinstance(z, (int, float, np.integer, np.floating)) and not isinstance(z, (bool, np.bool_)) and np.isfinite(z)):
        raise RuntimeError("Unexpected condition: invalid z")
    ncP, nrP, csP, rsP, xsP, ysP = [dPdf[item] for item in ['nc', 'nr', 'cs', 'rs', 'xs', 'ys']]  # IMP*: csP, rsP, xsP and ysP are 1D-ndarrays; all the points
    zsP, cameras = z * np.ones(xsP.shape), sorted(dsDMCSs)  # IMP*: cameras are the keys of dsDMCSs
    dPlwPC = DPlwPC_basics_2603(ncP, nrP, csP, rsP, xsP, ysP, zsP, cameras, dsDMCSs)
    return dPlwPC
def DPlwPC_basics_2603(ncP, nrP, csP, rsP, xsP, ysP, zsP, cameras, dsDMCSs):  # ref; 2000-01-01; lm:2026-03-01; lr:2026-10-20
    if not (isinstance(ncP, int) and isinstance(nrP, int) and ncP > 0 and nrP > 0):
        raise RuntimeError("Unexpected condition: invalid ncP/nrP")
    csP, rsP, xsP, ysP, zsP = [np.asarray(item, dtype=float) for item in [csP, rsP, xsP, ysP, zsP]]
    if not (csP.shape == rsP.shape == xsP.shape == ysP.shape == zsP.shape and csP.ndim == 1 and csP.size == ncP * nrP):
        raise RuntimeError("Unexpected condition: csP/rsP/xsP/ysP/zsP must be 1D arrays of length ncP*nrP")
    if not (np.allclose(csP, np.round(csP)) and np.allclose(rsP, np.round(rsP))):
        raise RuntimeError("Unexpected condition: csP and rsP must contain integer values")
    csP, rsP = [np.round(item).astype(int) for item in [csP, rsP]]
    if not (np.all((0 <= csP) & (csP < ncP)) and np.all((0 <= rsP) & (rsP < nrP))):
        raise RuntimeError("Unexpected condition: csP or rsP outside planview")
    dPlwPC = {'nc': ncP, 'nr': nrP, 'cs': csP, 'rs': rsP, 'xs': xsP, 'ys': ysP, 'zs': zsP, 'cameras': cameras}
    camerasOfUse = []
    for camera in cameras:
        if camera not in dsDMCSs:
            raise RuntimeError("Unexpected condition: camera '{}' not found in dsDMCSs".format(camera))  # IMP*
        dMCS = dsDMCSs[camera]
        csC, rsC, plwPossC = XYZToCDRD_2410(xsP, ysP, zsP, dMCS, rtrnPossG=True, margin=1)  # WATCH OUT: epsilon
        if plwPossC.size == 0:  # camera does not look at planview domain
            continue
        csC, rsC = csC[plwPossC], rsC[plwPossC]
        wsC = CRWithinImage2NormalizedLengthsAndAreas_2504(dMCS['nc'], dMCS['nr'], csC, rsC)[0]  # IMP*: [0]
        csCIA, rsCIA, wsCA = CR2CRIntegerAroundAndWeights_2504(csC, rsC)
        dPlwPC |= {camera: {'plwPoss': plwPossC, 'ws': wsC, 'csIA': csCIA, 'rsIA': rsCIA, 'wsA': wsCA}}
        camerasOfUse.append(camera)
    dPlwPC |= {'camerasOfUse': camerasOfUse}
    return dPlwPC
def DateToDatenum_2504(date):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-10-10
    datenum = DatetimeToDatenum_2504(DateToDatetime_2504(date))
    return datenum
def DateToDatetime_2504(date, doCheck=False):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-10-10
    if not (isinstance(date, str) and len(date) in [17, 20] and date.isascii() and date.isdigit()):
        raise RuntimeError("Unexpected condition: 'date' ('{}') must be a string of length 17 or 20 and correspond to an integer".format(date))
    year, month, day = int(date[:4]), int(date[4:6]), int(date[6:8])
    hour, minute, second = int(date[8:10]), int(date[10:12]), int(date[12:14])
    if len(date) == 17:
        microsecond = int(date[14:]) * 1000  # IMP*: no rounding
    else:  # len(date) == 20
        microsecond = int(date[14:])  # IMP*: no rounding
    theDatetime = datetime.datetime(year, month, day, hour, minute, second, microsecond)
    if doCheck:  # avoidable check for readability
        if not DatetimeToDate_2504(theDatetime, length=len(date)) == date:
            raise RuntimeError("Unexpected condition: date mismatch after conversion")
    return theDatetime
def DatetimeToDate_2504(theDatetime, length=17):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-10-10
    if not isinstance(theDatetime, datetime.datetime):
        raise RuntimeError("Unexpected condition: 'theDatetime' must be datetime.datetime")
    if length not in [17, 20]:
        raise RuntimeError("Unexpected condition: length must be 17 or 20")
    year, month, day = str(theDatetime.year).zfill(4), str(theDatetime.month).zfill(2), str(theDatetime.day).zfill(2)
    hour, minute, second = str(theDatetime.hour).zfill(2), str(theDatetime.minute).zfill(2), str(theDatetime.second).zfill(2)
    if length == 17:
        millisecond = str(int(theDatetime.microsecond / 1.e+3)).zfill(3)  # IMP*: no rounding
        date = '{}{}{}{}{}{}{}'.format(year, month, day, hour, minute, second, millisecond)
    else:  # length == 20
        microsecond = str(int(theDatetime.microsecond)).zfill(6)  # IMP*: no rounding
        date = '{}{}{}{}{}{}{}'.format(year, month, day, hour, minute, second, microsecond)
    return date
def DatetimeToDatenum_2504(theDatetime):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-10-10
    if not isinstance(theDatetime, datetime.datetime):
        raise RuntimeError("Unexpected condition: 'theDatetime' must be datetime.datetime")
    base = theDatetime.toordinal()
    theDatetime0 = theDatetime.replace(hour=0, minute=0, second=0, microsecond=0)
    frac = (theDatetime - theDatetime0).total_seconds() / 86400.0
    datenum = base + frac + 366  # the 366 is to start in year 0, as matlab
    return datenum
def EnlargeClosedPolygon_2604(xs, ys, margin, eps_xy=1.e-12):  # 2000-01-01; lm:2026-01-01; lr:2026-10-14
    xs, ys = [np.asarray(item, dtype=float) for item in [xs, ys]]
    if not (xs.shape == ys.shape and xs.ndim == 1 and xs.size >= 3 and np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise RuntimeError("Unexpected condition: invalid xs or ys")
    realNumberTypes = (int, float, np.integer, np.floating)
    if not all(isinstance(item, realNumberTypes) and not isinstance(item, (bool, np.bool_)) and np.isfinite(item) for item in [margin, eps_xy]) or not (margin >= 0 and eps_xy > 0):
        raise RuntimeError("Unexpected condition: invalid margin or eps_xy")
    if np.hypot(xs[0] - xs[-1], ys[0] - ys[-1]) > eps_xy:
        xs, ys = np.append(xs, xs[0]), np.append(ys, ys[0])  # WATCH OUT: close the polygon
    if margin == 0.:
        return xs[:-1], ys[:-1]
    polygon = Polygon(list(zip(xs, ys)))
    if not polygon.is_valid:
        raise RuntimeError("Unexpected condition: input polygon is not valid")
    polygon_buffered = polygon.buffer(margin)
    if polygon_buffered.is_empty or polygon_buffered.geom_type != 'Polygon':
        raise RuntimeError("Unexpected condition: resulting polygon is empty or not a Polygon")
    xsE, ysE = [np.asarray(item)[:-1] for item in polygon_buffered.exterior.coords.xy]
    return xsE, ysE
def EstimateScatterSizeAux_2610(xs, ys):  # ref; 2000-01-01; lm:2026-11-26; lr:2026-11-26
    xs, ys = [np.asarray(item, dtype=float) for item in [xs, ys]]
    if not (xs.shape == ys.shape and xs.ndim == 1 and xs.size >= 2 and np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise RuntimeError("Unexpected condition: invalid xs or ys")
    xsys = np.unique(np.column_stack((xs, ys)), axis=0)
    xs, ys = xsys[:, 0], xsys[:, 1]
    if xs.size < 2:
        raise RuntimeError("Unexpected condition: fewer than two distinct points")
    dsMin = []
    nSel = min(max(1, int(np.ceil(0.10 * len(xs)))), 100, len(xs))
    for pos in np.random.default_rng(0).choice(len(xs), size=nSel, replace=False):
        ds = np.hypot(xs - xs[pos], ys - ys[pos])
        ds = ds[ds > 1.e-6]  # WATCH OUT: epsilon
        if ds.size > 0:
            dsMin.append(ds.min())
    if len(dsMin) == 0:
        raise RuntimeError("Unexpected condition: no sufficiently separated points")
    d = float(np.median(dsMin))
    nx = int(np.ceil(np.ptp(xs) / d)) + 1
    ny = int(np.ceil(np.ptp(ys) / d)) + 1
    dx, dy = (nx - 1) * d, (ny - 1) * d
    nAux = nx * ny
    return dx, dy, nAux
def EstimateScatterSize_2610(xs, ys, fw, fh, are_uniform=False, factor=0.7):  # ref; 2000-01-01; lm:2026-11-26; lr:2026-11-26
    xs, ys = [np.asarray(item, dtype=float) for item in [xs, ys]]
    if not (xs.shape == ys.shape and xs.ndim == 1 and np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise RuntimeError("Unexpected condition: invalid xs or ys")
    realNumberTypes = (int, float, np.integer, np.floating)
    if not all(isinstance(item, realNumberTypes) and not isinstance(item, (bool, np.bool_)) and np.isfinite(item) and item > 0 for item in [fw, fh, factor]):
        raise RuntimeError("Unexpected condition: invalid fw, fh or factor")
    if not isinstance(are_uniform, (bool, np.bool_)):
        raise RuntimeError("Unexpected condition: invalid are_uniform")
    if xs.size < 2 or np.ptp(xs) <= 1.e-12 or np.ptp(ys) <= 1.e-12:  # WATCH OUT: epsilon
        return 10.0
    if are_uniform:
        dx, dy, nAux = np.ptp(xs), np.ptp(ys), xs.size
    else:
        dx, dy, nAux = EstimateScatterSizeAux_2610(xs, ys)
    ipux, ipuy = fw / dx, fh / dy  # inches per unit x/y
    ppu = 72. * min(ipux, ipuy)  # points per unit x/y
    size = ppu ** 2 * dx * dy / nAux
    size = factor ** 2 * size  # WATCH OUT: epsilon
    return float(size)
def FindAffineA01_2504(xs0, ys0, xs1, ys1):  # ref; 2000-01-01; lm:2026-03-01; lr:2026-10-12
    xs0, ys0, xs1, ys1 = [np.asarray(item, dtype=float) for item in [xs0, ys0, xs1, ys1]]
    if not (xs0.shape == ys0.shape == xs1.shape == ys1.shape and xs0.ndim == 1 and xs0.size >= 3):
        return None  # IMP*
    if not all(np.all(np.isfinite(item)) for item in [xs0, ys0, xs1, ys1]):
        return None
    A, b = np.zeros((2 * len(xs0), 6)), np.zeros(2 * len(xs0))  # IMP*: initialize with zeroes
    poss0, poss1 = Poss0AndPoss1InFind2DTransform_2504(len(xs0))
    A[poss0, 0], A[poss0, 1], A[poss0, 2], b[poss0] = xs0, ys0, np.ones(xs0.shape), xs1
    A[poss1, 3], A[poss1, 4], A[poss1, 5], b[poss1] = xs0, ys0, np.ones(xs0.shape), ys1
    try:
        A01, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return None  # IMP*
    if rank < 6:
        return None  # IMP*
    return A01
def GHBathyBFMeshMAux_2603(pathFldMain, video, xsM0, ysM0, delta_M, rangeC='close'):  # ref; 2000-01-01; lm:2026-01-01; lr:2026-10-20
    if not (isinstance(delta_M, (int, float, np.integer, np.floating)) and not isinstance(delta_M, (bool, np.bool_)) and np.isfinite(delta_M) and delta_M > 0):
        raise RuntimeError("Unexpected condition: invalid delta_M")
    pathFldFrames = os.path.join(pathFldMain, 'data', 'videos', video, 'frames')  # IMP*: looks in data
    pathCalTxt, pathZsTxt = GHBathyPathFldFramesToPathsTxts_2602(pathFldFrames)[-2:]  # IMP*: pathFldFrames is not required to exist
    if pathCalTxt is None or pathZsTxt is None:
        return None, None, None, None, None
    dMCS = LoadDMCSFromCalTxt_2502(pathCalTxt, rangeC)
    zs = float(np.loadtxt(pathZsTxt))
    csM0, rsM0, possG = XYZToCDRD_2410(xsM0, ysM0, zs*np.ones(xsM0.shape), dMCS, rtrnPossG=True)
    if len(possG) == 0:
        return None, None, None, None, None
    csM0, rsM0 = [item[possG] for item in [csM0, rsM0]]
    csM, rsM = [np.round(item).astype(int) for item in [csM0, rsM0]]
    csrsM = np.unique(np.column_stack((csM, rsM)), axis=0)
    csM, rsM = csrsM[:, 0], csrsM[:, 1]
    xsM, ysM, possG = CDRDZToXY_2410(csM, rsM, zs*np.ones(csM.shape), dMCS, rtrnPossG=True)
    if len(possG) == 0:
        return None, None, None, None, None
    csM, rsM, xsM, ysM = [item[possG] for item in [csM, rsM, xsM, ysM]]
    possS = np.argsort((xsM - (np.mean(xsM0)-0)) ** 2 + (ysM - (np.mean(ysM0)-250.)) ** 2)
    csM, rsM, xsM, ysM = [item[possS] for item in [csM, rsM, xsM, ysM]]
    possK = [0]
    for pos in range(1, len(csM)):
        ds = np.hypot(xsM[pos] - xsM[possK], ysM[pos] - ysM[possK])
        if np.min(ds) >= 0.95 * delta_M:  # WATCH OUT: epsilon; we add points if they are far enough from the previous ones
            possK.append(pos)
    csM, rsM, xsM, ysM = [item[possK] for item in [csM, rsM, xsM, ysM]]
    if len(csM) < 3:  # IMP*: at least 3 points required for the convex hull in CreateMeshes
        return None, None, None, None, None
    ztsM = zs * np.ones(csM.shape)
    return csM, rsM, xsM, ysM, ztsM
def GHBathyClean_2603(pathFldMain, cleanScratch=True, cleanVideosInData=False):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-10-21
    if not (os.path.isdir(pathFldMain) and (cleanScratch or cleanVideosInData)):
        return None
    if cleanScratch:
        pathFldScr = os.path.join(pathFldMain, 'scratch')
        if os.path.isdir(pathFldScr):
            RmTreeSure_2604(pathFldScr)
    if cleanVideosInData:
        pathFldVids = os.path.join(pathFldMain, 'data', 'videos')
        if os.path.isdir(pathFldVids):
            for pathFldVid in [item.path for item in os.scandir(pathFldVids) if item.is_dir()]:
                CleanAFld_2504(pathFldVid)
    return None
def GHBathyIsVideoPlw_2604(pathFldMain, video):  # ref; 2000-01-01; lm:2025-08-01; lr:2026-10-17
    pathFldFrames = os.path.join(pathFldMain, 'data', 'videos', video, 'frames')  # IMP*: in data; .../video/frames may not exist; .../video is the one of interest
    pathPCRXYZTxt = GHBathyPathFldFramesToPathsTxts_2602(pathFldFrames)[0]
    isVidPlw = pathPCRXYZTxt is not None and os.path.isfile(pathPCRXYZTxt)
    return isVidPlw
def GHBathyLoadBounTxt(pathFldMain):  # ref; 2000-01-01; lm:2026-11-27; lr:2026-11-27
    pathBounTxt = os.path.join(pathFldMain, 'data', 'boundary_xy.txt')  # IMP*: nomenclature
    if not os.path.isfile(pathBounTxt):
        raise RuntimeError("Unexpected condition: file not found: '{}'".format(pathBounTxt))
    try:
        dataTMP = np.loadtxt(pathBounTxt, usecols=range(2), dtype=float, ndmin=2)
        xsBoun, ysBoun = [dataTMP[:, item] for item in range(2)]
        dBoun = {'xs': xsBoun, 'ys': ysBoun}
    except (OSError, ValueError) as eTMP:
        raise RuntimeError("Unexpected condition: failed to read '{}': {}".format(pathBounTxt, eTMP)) from eTMP
    if xsBoun.size < 3 or not (np.all(np.isfinite(xsBoun)) and np.all(np.isfinite(ysBoun))):
        raise RuntimeError("Unexpected condition: invalid boundary coordinates")
    return xsBoun, ysBoun, dBoun
def GHBathyLoadParAndVideos(pathFldMain, dVideosDNL=None):  # ref; 2000-01-01; lm:2025-08-01; lr:2026-10-15
    dPar = GHLoadPar(pathFldMain)
    dPar['videos4dates'] = GHBathyLoadVideos4Dates(pathFldMain) if dVideosDNL is None else dVideosDNL
    if not isinstance(dPar['videos4dates'], dict):
        raise RuntimeError("Unexpected condition: invalid videos4dates: expected dictionary")
    if not all(isinstance(sublist, list) and all(isinstance(item, str) for item in sublist) for sublist in dPar['videos4dates'].values()):
        raise RuntimeError("Unexpected condition: invalid videos4dates")
    videos = sorted(set(item for sublist in dPar['videos4dates'].values() for item in sublist))
    if len(videos) == 0:
        raise RuntimeError("Unexpected condition: no videos listed in '{}'".format(os.path.join(pathFldMain, 'data', 'videos4dates.json')))
    pathFldDVideos = os.path.join(pathFldMain, 'data', 'videos')  # IMP*: nomenclature
    if not os.path.isdir(pathFldDVideos):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldDVideos))
    if dVideosDNL is None:
        videosA = [item.name for item in os.scandir(pathFldDVideos) if item.is_dir()]  # IMP*: when cleaning, we empty the video folders we but keep them
    else:  # DNL
        videosA = [os.path.relpath(root, pathFldDVideos) for root, dirs, _ in os.walk(pathFldDVideos) if not dirs]
    videosM = set(videos) - set(videosA)
    if videosM:
        raise RuntimeError("Unexpected condition: missing videos in '{}': {}".format(pathFldDVideos, sorted(videosM)))
    return dPar, videos
def GHBathyLoadVideos4Dates(pathFldMain):  # ref; 2000-01-01; lm:2025-08-01; lr:2026-10-15
    if not os.path.isdir(pathFldMain):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldMain))
    pathJson = os.path.join(pathFldMain, 'data', 'videos4dates.json')  # IMP*: nomenclature
    try:
        with open(pathJson, 'r') as filein:
            dVideos4dates = json.load(filein)
    except (OSError, json.JSONDecodeError) as eTMP:
        raise RuntimeError("Unexpected condition: failed to read '{}': {}".format(pathJson, eTMP))
    if not isinstance(dVideos4dates, dict):
        raise RuntimeError("Unexpected condition: invalid content in '{}': expected dictionary".format(pathJson))
    return dVideos4dates
def GHBathyMeshMToCorners_2604(csM, rsM, xsM, ysM):  # ref; 2000-01-01; lm:2025-07-01; lr:2026-10-16
    csM, rsM, xsM, ysM = [np.asarray(item, dtype=float) for item in [csM, rsM, xsM, ysM]]
    if not all(np.all(np.isfinite(item)) for item in [csM, rsM, xsM, ysM]):
        raise RuntimeError("Unexpected condition: non-finite mesh coordinates")
    if not (csM.shape == rsM.shape == xsM.shape == ysM.shape and csM.ndim == 1 and csM.size >= 4):
        raise RuntimeError("Unexpected condition: invalid csM/rsM/xsM/ysM: all must be (n,)-ndarrays and n >= 4")
    if not (np.allclose(csM, np.round(csM), rtol=0, atol=1.e-6) and np.allclose(rsM, np.round(rsM), rtol=0, atol=1.e-6)):  # WATCH OUT: epsilon
        raise RuntimeError("Unexpected condition: invalid csM/rsM: not integer (atol '{}')".format(1.e-6))
    csM, rsM = np.round(csM).astype(int), np.round(rsM).astype(int)
    cMin, rMin, cMax, rMax = np.min(csM), np.min(rsM), np.max(csM), np.max(rsM)
    possUL = np.where((csM == cMin) & (rsM == rMin))[0]  # UL: upper-left
    possUR = np.where((csM == cMax) & (rsM == rMin))[0]  # UR: upper-right
    possDR = np.where((csM == cMax) & (rsM == rMax))[0]  # DR: down-right
    possDL = np.where((csM == cMin) & (rsM == rMax))[0]  # DL: down-left
    if not (len(possUL) == len(possUR) == len(possDR) == len(possDL) == 1):
        raise RuntimeError("Unexpected condition: mesh corners not unique")
    poss = [possUL[0], possUR[0], possDR[0], possDL[0]]
    csC, rsC, xsC, ysC = [np.asarray([item[pos] for pos in poss]) for item in [csM, rsM, xsM, ysM]]
    return csC, rsC, xsC, ysC
def GHBathyObliqueVidToPlwFrames_2612(pathFldMain, video, ppm, extsVids=None, fps=0., doRound=True, rangeC='close', margin=0., stamp='millisecond', extImg='png', overwrite=False):  # 2000-01-01; lm:2026-12-14; lr:2026-12-23
    pathFldDVid = os.path.join(pathFldMain, 'data', 'videos', video)  # IMP*: nomenclature
    if not os.path.isdir(pathFldDVid):
        raise RuntimeError("Unexpected condition: no folder found for video '{}'".format(pathFldDVid))
    pathDVid = GHLookFor0Or1PathVideoOrFail_2601(pathFldDVid, extsVids=extsVids)  # can return None
    if pathDVid is None:  # IMP*: oblique frames given by the user
        return False
    if GHBathyIsVideoPlw_2604(pathFldMain, video):  # IMP*: planview video
        return False
    pathFldSVid = os.path.join(pathFldMain, 'scratch', 'videos', video)  # IMP*: nomenclature
    pathFldSFrames = os.path.join(pathFldSVid, 'frames')  # IMP*: nomenclature
    pathSPCRXYZTxt = os.path.join(pathFldSVid, 'crxyz.txt')  # IMP*: nomenclature
    if os.path.isfile(pathSPCRXYZTxt) and os.path.isdir(pathFldSFrames) and len(os.listdir(pathFldSFrames)) > 0 and not overwrite:
        return True
    _, pathCalTxt, pathZsTxt = GHBathyPathFldFramesToPathsTxts_2602(os.path.join(pathFldDVid, 'frames'))  # IMP*: frames may not exist; looks in pathFldDVid
    if pathCalTxt is None or pathZsTxt is None:
        raise RuntimeError("Unexpected condition: cal.txt and zs.txt are required for oblique video '{}'".format(video))
    dMCS = LoadDMCSFromCalTxt_2502(pathCalTxt, rangeC)
    xsBoun, ysBoun = GHBathyLoadBounTxt(pathFldMain)[:2]  # IMP*
    dPdf = CloudAndPpmToDPdf_2504(xsBoun, ysBoun, ppm, margin=margin)
    zs = float(np.loadtxt(pathZsTxt))
    dPlwPC = DPlwPC_2504({'aux': dMCS}, dPdf, zs)
    pathFldTmp = pathFldSFrames + '_tmp'  # IMP*: nomenclature
    if os.path.isdir(pathFldTmp):  # IMP*: leftover from an interrupted run
        shutil.rmtree(pathFldTmp)
    os.makedirs(pathFldTmp)
    fun = lambda img: CreatePlw_2504(dPlwPC, {'aux': img})  # IMP*: img is oblique, output is planview
    PathVidToFrames_2602(pathDVid, pathFldTmp, fps=fps, doRound=doRound, stamp=stamp, extImg=extImg, overwrite=True, fun=fun)
    if len(os.listdir(pathFldTmp)) == 0:  # IMP*: PathVidToAllFramesNoFfmpeg_2603 empties the folder on writing failure
        shutil.rmtree(pathFldTmp)
        raise RuntimeError("Unexpected condition: no planview frames obtained for video '{}'".format(video))
    if os.path.isdir(pathFldSFrames):
        shutil.rmtree(pathFldSFrames)
    for item in os.scandir(pathFldSVid):
        if item.is_file() and item.name.endswith('.txt'):
            os.remove(item.path)
    os.rename(pathFldTmp, pathFldSFrames)
    WritePCRXYZTxt_2602(pathSPCRXYZTxt, dPdf['csC'], dPdf['rsC'], dPdf['xsC'], dPdf['ysC'], zs*np.ones(4))
    isDone = True
    return isDone
def GHBathyPathFldFramesToPathsTxts_2602(pathFldFrames):  # ref; 2000-01-01; lm:2025-08-01; lr:2026-10-17
    pathFldVid = os.path.dirname(os.path.normpath(pathFldFrames))  # IMP*: nomenclature
    if not os.path.isdir(pathFldVid):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldVid))
    pathsPCRXYZTxts, pathsCalTxts, pathsZsTxts = [], [], []
    for pathFl in [item.path for item in os.scandir(pathFldVid) if item.is_file()]:
        if 'crxyz' in os.path.basename(pathFl) and pathFl.endswith('.txt'):  # IMP*: nomenclature
            pathsPCRXYZTxts.append(pathFl)
        elif pathFl.endswith('cal.txt'):  # IMP*: nomenclature
            pathsCalTxts.append(pathFl)
        elif pathFl.endswith('zs.txt'):  # IMP*: nomenclature
            pathsZsTxts.append(pathFl)
    isPCRXYZ = len(pathsPCRXYZTxts) == 1 and len(pathsCalTxts) == len(pathsZsTxts) == 0
    isCalAndZs = len(pathsPCRXYZTxts) == 0 and len(pathsCalTxts) == len(pathsZsTxts) == 1
    if isPCRXYZ == isCalAndZs:
        raise RuntimeError("Unexpected condition: invalid .txt files for video {}".format(os.path.basename(pathFldVid)))
    if isPCRXYZ:
        pathPCRXYZTxt, pathCalTxt, pathZsTxt = pathsPCRXYZTxts[0], None, None
    else:  # isCalAndZs
        pathPCRXYZTxt, pathCalTxt, pathZsTxt = None, pathsCalTxts[0], pathsZsTxts[0]
    return pathPCRXYZTxt, pathCalTxt, pathZsTxt
def GHBathyPathFldPlwFramesToFpsPpm_2601(pathFldPlwFrames):  # ref; 2000-01-01; lm:2026-11-27; lr:2026-11-27
    if not os.path.isdir(pathFldPlwFrames):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldPlwFrames))
    fns = sorted([item.name for item in os.scandir(pathFldPlwFrames) if item.is_file()])  # IMP*: sorted
    if len(fns) < 2:
        return None, None
    seconds = np.asarray([GHBathyPlwFnToSecond_2602(fn) for fn in fns])
    if np.any(np.diff(seconds) <= 0):
        raise RuntimeError("Unexpected condition: non-increasing frame times at '{}'".format(pathFldPlwFrames))
    fps = 1 / np.mean(np.diff(seconds))  # IMP*
    pathPCRXYZTxt = GHBathyPathFldFramesToPathsTxts_2602(pathFldPlwFrames)[0]
    if pathPCRXYZTxt is None:
        raise RuntimeError("Unexpected condition: invalid .txt files at folder '{}'".format(os.path.dirname(os.path.normpath(pathFldPlwFrames))))
    cs, rs, xs, ys = ReadPCRXYZTxt_2602(pathPCRXYZTxt)[:4]
    ppm = PCRXYToPpm_2602(cs, rs, xs, ys, doCheck=True)  # IMP*: check
    return fps, ppm
def GHBathyPlotBath(pathImg, date, xs, ys, zbs, ezbs, min_depth, max_depth, fw, fh, fontsize, dpi=100, thereIsGT=False, zbsGT=None, title2='self error [m]'):  # ref; 2000-01-01; lm:2025-03-01; lr:2026-10-16
    if not (isinstance(pathImg, str) and isinstance(date, str)):
        raise RuntimeError("Unexpected condition: invalid pathImg/date")
    xs, ys, zbs, ezbs = [np.asarray(item, dtype=float) for item in [xs, ys, zbs, ezbs]]
    if not (xs.shape == ys.shape == zbs.shape == ezbs.shape and xs.ndim == 1 and xs.size >= 1):
        raise RuntimeError("Unexpected condition: invalid xs/ys/zbs/ezbs")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise RuntimeError("Unexpected condition: non-finite xs/ys")
    if not (np.isfinite(min_depth) and np.isfinite(max_depth) and 0 <= min_depth < max_depth):
        raise RuntimeError("Unexpected condition: invalid min_depth/max_depth")
    if not all(np.isfinite(item) and item > 0 for item in [fw, fh]):
        raise RuntimeError("Unexpected condition: invalid fw/fh")
    if not (isinstance(fontsize, int) and fontsize > 0 and isinstance(dpi, int) and dpi > 0):
        raise RuntimeError("Unexpected condition: invalid fontsize/dpi")
    if not isinstance(thereIsGT, bool) or not isinstance(title2, str):
        raise RuntimeError("Unexpected condition: invalid thereIsGT/title2")
    if thereIsGT:
        if zbsGT is None:
            raise RuntimeError("Unexpected condition: zbsGT is None while thereIsGT=True")
        zbsGT = np.asarray(zbsGT, dtype=float)
        if zbsGT.shape != zbs.shape:
            raise RuntimeError("Unexpected condition: invalid zbsGT")
    fw, fh = GHFwFh2FwFh(fw, fh, xs, ys)
    if thereIsGT:
        nOfC = 3
    else:
        nOfC = 2
    size = EstimateScatterSize_2610(xs, ys, fw, fh, are_uniform=False)
    fig = plt.figure(figsize=(nOfC*fw, fh))
    plt.rcParams.update(LoadParamsC(fontsize=fontsize))
    plt.suptitle('date = {}'.format(date))
    plt.subplot(1, nOfC, 1)
    plt.title(r'$z_b$ [m]')
    plt.plot(np.min(xs), np.min(ys), 'w.'); plt.plot(np.max(xs), np.max(ys), 'w.')
    sct = plt.scatter(xs, ys, marker='o', c=zbs, edgecolors='none', vmin=-max_depth, vmax=-min_depth, s=size, cmap='gist_earth')
    plt.colorbar(sct); plt.xlabel(r'$x$ [m]'); plt.ylabel(r'$y$ [m]'); plt.axis('equal')
    plt.subplot(1, nOfC, 2)
    plt.title(title2)
    plt.plot(np.min(xs), np.min(ys), 'w.'); plt.plot(np.max(xs), np.max(ys), 'w.')
    sct = plt.scatter(xs, ys, marker='o', c=ezbs, vmin=0, vmax=1, edgecolors='none', s=size, cmap='jet')  # IMP*: vmax
    plt.colorbar(sct); plt.xlabel(r'$x$ [m]'); plt.ylabel(r'$y$ [m]'); plt.axis('equal')
    if thereIsGT:
        plt.subplot(1, nOfC, nOfC)
        plt.title('error [m]')
        plt.plot(np.min(xs), np.min(ys), 'w.'); plt.plot(np.max(xs), np.max(ys), 'w.')
        sct = plt.scatter(xs, ys, marker='o', c=zbs-zbsGT, vmin=-2, vmax=2, edgecolors='none', s=size, cmap='seismic_r')  # IMP*: vmin, vmax
        plt.colorbar(sct); plt.xlabel(r'$x$ [m]'); plt.ylabel(r'$y$ [m]'); plt.axis('equal')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pathFld = os.path.dirname(pathImg)
    if pathFld != '':
        os.makedirs(pathFld, exist_ok=True)
    plt.savefig(pathImg, dpi=dpi)
    plt.close(fig)
    return None
def GHBathyPlotMesh(pathImg, xs, ys, fw, fh, fontsize, dpi=100, xsBoun=None, ysBoun=None):  # ref; 2000-01-01; lm:2025-03-01; lr:2026-10-16
    if not isinstance(pathImg, str):
        raise RuntimeError("Unexpected condition: invalid pathImg '{}'".format(pathImg))
    xs, ys = [np.asarray(item, dtype=float) for item in [xs, ys]]
    if not (xs.shape == ys.shape and xs.ndim == 1 and xs.size >= 1):
        raise RuntimeError("Unexpected condition: xs/ys must be 1D arrays of the same size >= 1")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise RuntimeError("Unexpected condition: non-finite xs/ys")
    if not (fw > 0 and fh > 0):
        raise RuntimeError("Unexpected condition: invalid fw/fh")
    if not (isinstance(fontsize, int) and fontsize > 0 and isinstance(dpi, int) and dpi > 0):
        raise RuntimeError("Unexpected condition: invalid fontsize/dpi")
    if (xsBoun is None) != (ysBoun is None):
        raise RuntimeError("Unexpected condition: invalid xsBoun/ysBoun (one is None and the other is not)")
    if xsBoun is not None and ysBoun is not None:  # boundary
        xsBoun, ysBoun = [np.asarray(item, dtype=float) for item in [xsBoun, ysBoun]]
        if not (xsBoun.shape == ysBoun.shape and xsBoun.ndim == 1 and xsBoun.size >= 3):
            raise RuntimeError("Unexpected condition: xsBoun/ysBoun must be 1D arrays of length >= 3")
        if not (np.all(np.isfinite(xsBoun)) and np.all(np.isfinite(ysBoun))):
            raise RuntimeError("Unexpected condition: non-finite xsBoun/ysBoun")
        xsAll, ysAll = np.concatenate((xs, xsBoun)), np.concatenate((ys, ysBoun))
    else:
        xsAll, ysAll = xs, ys
    fw, fh = GHFwFh2FwFh(fw, fh, xsAll, ysAll)
    size = np.sqrt(EstimateScatterSize_2610(xs, ys, fw, fh)) / 10  # WATCH OUT: np.sqrt() and epsilon (plot, not scatter)
    fig = plt.figure(figsize=(fw, fh))
    plt.rcParams.update(LoadParamsC(fontsize=fontsize))
    plt.plot(xs, ys, 'k.', markersize=size)
    if xsBoun is not None and ysBoun is not None:  # boundary
        plt.plot(list(xsBoun) + [xsBoun[0]], list(ysBoun) + [ysBoun[0]], 'm-', lw=3*size)  # IMP*: 'm-' and 3*
    plt.xlabel(r'$x$ [m]'); plt.ylabel(r'$y$ [m]'); plt.axis('equal')
    plt.tight_layout()
    pathFld = os.path.dirname(pathImg)
    if pathFld != '':
        os.makedirs(pathFld, exist_ok=True)
    plt.savefig(pathImg, dpi=dpi)
    plt.close(fig)
    return None
def GHBathyPlotModes(pathImg, xs, ys, phases, amplitudes, T, fw, fh, fontsize, dpi=100):  # ref; 2000-01-01; lm:2025-03-01; lr:2026-10-16
    if not isinstance(pathImg, str):
        raise RuntimeError("Unexpected condition: invalid pathImg '{}'".format(pathImg))
    xs, ys, phases, amplitudes = [np.asarray(item, dtype=float) for item in [xs, ys, phases, amplitudes]]
    if not (xs.shape == ys.shape == phases.shape == amplitudes.shape and xs.ndim == 1 and xs.size >= 1):
        raise RuntimeError("Unexpected condition: xs/ys/phases/amplitudes must be 1D arrays of the same size >= 1")
    if not all(np.all(np.isfinite(item)) for item in [xs, ys, phases, amplitudes]):
        raise RuntimeError("Unexpected condition: non-finite xs/ys/phases/amplitudes")
    if not all(np.isfinite(item) and item > 0 for item in [T, fw, fh]):
        raise RuntimeError("Unexpected condition: invalid T/fw/fh")
    if not (isinstance(fontsize, int) and fontsize > 0 and isinstance(dpi, int) and dpi > 0):
        raise RuntimeError("Unexpected condition: invalid fontsize/dpi")
    fw, fh = GHFwFh2FwFh(fw, fh, xs, ys)
    size = EstimateScatterSize_2610(xs, ys, fw, fh, are_uniform=False)  # IMP*: are_uniform=False
    fig = plt.figure(figsize=(2*fw, fh))
    plt.rcParams.update(LoadParamsC(fontsize=fontsize))
    plt.suptitle('T = {:.2f} s'.format(T))  # WATCH OUT: formatting
    plt.subplot(1, 2, 1)
    plt.title('phase [rad]')
    plt.plot(np.min(xs), np.min(ys), 'w.'); plt.plot(np.max(xs), np.max(ys), 'w.')
    sct = plt.scatter(xs, ys, marker='o', c=phases, edgecolors='none', s=size, vmin=-np.pi, vmax=np.pi, cmap='jet')
    plt.colorbar(sct); plt.xlabel(r'$x$ [m]'); plt.ylabel(r'$y$ [m]'); plt.axis('equal')
    plt.subplot(1, 2, 2)
    plt.title('amplitude [-]')
    plt.plot(np.min(xs), np.min(ys), 'w.'); plt.plot(np.max(xs), np.max(ys), 'w.')
    sct = plt.scatter(xs, ys, marker='o', c=amplitudes, edgecolors='none', vmin=0, vmax=0.10, s=size, cmap='jet')  # IMP*: from 0 to 0.10
    plt.colorbar(sct); plt.xlabel(r'$x$ [m]'); plt.ylabel(r'$y$ [m]'); plt.axis('equal')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pathFld = os.path.dirname(pathImg)
    if pathFld != '':
        os.makedirs(pathFld, exist_ok=True)
    plt.savefig(pathImg, dpi=dpi)
    plt.close(fig)
    return None
def GHBathyPlotWavenumbers(pathImg, xsM, ysM, T, phasesM, xsK, ysK, RKs, ztsK, ks, gammas, stdGs, max_depth, fw, fh, fontsize, dpi=100):  # ref; 2000-01-01; lm:2025-03-01; lr:2026-10-16
    if not isinstance(pathImg, str):
        raise RuntimeError("Unexpected condition: invalid pathImg '{}'".format(pathImg))
    xsM, ysM, phasesM, xsK, ysK, RKs, ztsK, ks, gammas, stdGs = [np.asarray(item, dtype=float) for item in [xsM, ysM, phasesM, xsK, ysK, RKs, ztsK, ks, gammas, stdGs]]
    if not (xsM.shape == ysM.shape == phasesM.shape and xsM.ndim == 1 and xsM.size >= 1):
        raise RuntimeError("Unexpected condition: xsM/ysM/phasesM must be 1D arrays of the same size >= 1")
    if not (xsK.shape == ysK.shape == ztsK.shape and xsK.ndim == 1 and xsK.size >= 1):
        raise RuntimeError("Unexpected condition: xsK/ysK/ztsK must be 1D arrays of the same size >= 1")
    if not (RKs.ndim == 1 and RKs.size >= 1):
        raise RuntimeError("Unexpected condition: RKs must be a 1D array of length >= 1")
    if not (ks.shape == gammas.shape == stdGs.shape == (xsK.size, RKs.size)):
        raise RuntimeError("Unexpected condition: invalid RKs/ks/gammas/stdGs")
    if not all(np.isfinite(item) and item > 0 for item in [T, max_depth, fw, fh]):
        raise RuntimeError("Unexpected condition: invalid T/max_depth/fw/fh")
    if not (isinstance(fontsize, int) and fontsize > 0 and isinstance(dpi, int) and dpi > 0):
        raise RuntimeError("Unexpected condition: invalid fontsize/dpi")
    if not all(np.all(np.isfinite(item)) for item in [xsM, ysM, phasesM, xsK, ysK, RKs]):
        raise RuntimeError("Unexpected condition: non-finite mesh coordinates, phases or RKs")
    if not np.any(np.isfinite(ztsK)):
        raise RuntimeError("Unexpected condition: no finite ztsK")
    if not np.all(RKs > 0):
        raise RuntimeError("Unexpected condition: invalid RKs")
    fw, fh = GHFwFh2FwFh(fw, fh, xsK, ysK)  # IMP*: mesh_K: in practice, mesh_K = mesh_M
    fontsize = min(fontsize + max(0, len(RKs) - 2), int(1.5 * fontsize))  # WATCH OUT: epsilon
    sizeM = EstimateScatterSize_2610(xsM, ysM, fw, fh, are_uniform=False, factor=1.2)  # mesh_M; WATCH OUT: epsilon
    sizeK = EstimateScatterSize_2610(xsK, ysK, fw, fh, are_uniform=False, factor=1.2)  # mesh_K; WATCH OUT: epsilon
    fig = plt.figure(figsize=(3*fw, len(RKs)*fh))
    plt.rcParams.update(LoadParamsC(fontsize=fontsize))
    plt.suptitle('T = {:.2f} s'.format(T))
    xMMean, yMMean, ztsKMean = np.mean(xsM), np.mean(ysM), np.nanmean(ztsK)
    for posRK in range(len(RKs)):
        plt.subplot(len(RKs), 3, 3*posRK+1)
        plt.title('phase [rad]')
        plt.plot(np.min(xsK), np.min(ysK), 'w.'); plt.plot(np.max(xsK), np.max(ysK), 'w.')
        sct = plt.scatter(xsM, ysM, marker='o', c=phasesM, vmin=-np.pi, vmax=np.pi, edgecolors='none', s=sizeM, cmap='jet')
        possTMP = np.where(np.hypot(xsM - xMMean, ysM - yMMean) <= RKs[posRK])[0]
        plt.plot(xsM[possTMP], ysM[possTMP], 'wo', markersize=np.sqrt(sizeM))  # WATCH OUT: epsilon, formatting
        plt.colorbar(sct)
        plt.xlabel(r'$x$ [m]'); plt.ylabel(r'$y$ [m]'); plt.axis('equal')
        plt.subplot(len(RKs), 3, 3*posRK+2)
        plt.title(r'$z_b$ [m]')
        plt.plot(np.min(xsK), np.min(ysK), 'w.'); plt.plot(np.max(xsK), np.max(ysK), 'w.')
        zbs = np.full(len(xsK), np.nan)
        mskK = np.isfinite(ks[:, posRK]) & (ks[:, posRK] > 0) & np.isfinite(gammas[:, posRK])
        zbs[mskK] = ztsKMean - np.arctanh(np.clip(gammas[mskK, posRK], 0, 1-1.e-6)) / ks[mskK, posRK]
        msk = np.isfinite(xsK) & np.isfinite(ysK) & np.isfinite(zbs)
        if np.count_nonzero(msk) > 0:
            sct = plt.scatter(xsK[msk], ysK[msk], marker='o', c=zbs[msk], vmin=-max_depth, vmax=0, edgecolors='none', s=sizeK, cmap='gist_earth')
            plt.colorbar(sct)
        plt.xlabel(r'$x$ [m]'); plt.ylabel(r'$y$ [m]'); plt.axis('equal')
        plt.subplot(len(RKs), 3, 3*posRK+3)
        plt.title(r'$\sigma_\gamma$ [-]')
        plt.plot(np.min(xsK), np.min(ysK), 'w.'); plt.plot(np.max(xsK), np.max(ysK), 'w.')
        stdG = stdGs[:, posRK]
        msk = np.isfinite(xsK) & np.isfinite(ysK) & np.isfinite(stdG)
        if np.count_nonzero(msk) > 0:
            sct = plt.scatter(xsK[msk], ysK[msk], marker='o', c=stdG[msk], vmin=0, vmax=0.2, edgecolors='none', s=sizeK, cmap='CMRmap_r')  # WATCH OUT: from 0 to 0.2, formatting
            plt.colorbar(sct)
        plt.xlabel(r'$x$ [m]'); plt.ylabel(r'$y$ [m]'); plt.axis('equal')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pathFld = os.path.dirname(pathImg)
    if pathFld != '':
        os.makedirs(pathFld, exist_ok=True)
    plt.savefig(pathImg, dpi=dpi)
    plt.close(fig)
    return None
def GHBathyPlwFnToSecond_2602(fn):  # ref; 2000-01-01; lm:2026-10-01; lr:2026-11-27
    slc = GHBathyPlwFnToSlice(fn)
    ms = fn[slc]
    if len(ms) != 12 or not ms.isdigit():
        raise RuntimeError("Unexpected condition: invalid timestamp in '{}'".format(fn))    
    second = int(ms) / 1000.
    return second
def GHBathyPlwFnToSlice(fn):  # ref; 2000-01-01; lm:2026-10-01; lr:2026-11-27
    if not isinstance(fn, str) or len(fn) < 16:
        raise RuntimeError("Unexpected condition: invalid input: '{}'".format(fn))
    fnWE = os.path.splitext(fn)[0]
    if fnWE.endswith(('plw', 'ppl')):  # IMP*
        slc = slice(len(fnWE) - 15, len(fnWE) - 3)
    else:
        slc = slice(len(fnWE) - 12, len(fnWE))
    if not (0 <= slc.start < slc.stop <= len(fnWE)):
        raise RuntimeError("Unexpected condition: failed to obtain slice from '{}'".format(fn))    
    return slc
def GHBathyVidToFrames_2601(pathFldMain, video, extsVids=None, fps=0., doRound=True, stamp='millisecond', extImg='png', overwrite=False):  # ref; 2000-01-01; lm:2026-10-01; lr:2026-10-20
    pathFldDVid = os.path.join(pathFldMain, 'data', 'videos', video)  # IMP*: nomenclature
    if not os.path.isdir(pathFldDVid):
        raise RuntimeError("Unexpected condition: no folder found for video '{}'".format(pathFldDVid))
    pathDVid = GHLookFor0Or1PathVideoOrFail_2601(pathFldDVid, extsVids=extsVids)  # can return None
    if pathDVid is None:  # check that frames already exist
        pathFldDFrames = os.path.join(pathFldDVid, 'frames')  # IMP*: nomenclature
        if not os.path.isdir(pathFldDFrames) or len(os.listdir(pathFldDFrames)) == 0:
            raise RuntimeError("Unexpected condition: neither video nor frames found for video '{}'".format(video))
        return None
    pathFldSVid = os.path.join(pathFldMain, 'scratch', 'videos', video)  # IMP*: nomenclature
    pathFldSFrames = os.path.join(pathFldSVid, 'frames')  # IMP*: nomenclature
    if not os.path.isdir(pathFldSFrames) or len(os.listdir(pathFldSFrames)) == 0 or overwrite:
        PathVidToFrames_2602(pathDVid, pathFldSFrames, fps=fps, doRound=doRound, stamp=stamp, extImg=extImg, overwrite=overwrite)
    if len([item for item in os.listdir(pathFldSVid) if item.endswith('.txt')]) == 0 or overwrite:  # IMP*: only if no txt files in scratch or overwrite
        for pathTxt in [item.path for item in os.scandir(pathFldSVid) if item.is_file() and item.name.endswith('.txt')]: 
            os.remove(pathTxt)
        for pathTxt in [item.path for item in os.scandir(pathFldDVid) if item.is_file() and item.name.endswith('.txt')]:
            path1 = os.path.join(pathFldSVid, os.path.basename(pathTxt))  # IMP*: nomenclature
            shutil.copy2(pathTxt, path1)
    return None
def GHBathyVidToPathFldFrames_2602(pathFldMain, video):  # ref; 2000-01-01; lm:2025-08-01; lr:2026-10-17
    pathFldFrames = os.path.join(pathFldMain, 'scratch', 'videos', video, 'frames')  # IMP*: scratch is the first choice
    if not os.path.isdir(pathFldFrames):
        pathFldFrames = os.path.join(pathFldMain, 'data', 'videos', video, 'frames')
    if not os.path.isdir(pathFldFrames):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldFrames))
    return pathFldFrames
def GHBathyVidToPathsTxts_2602(pathFldMain, video):  # ref; 2000-01-01; lm:2025-08-01; lr:2026-10-17
    pathFldFrames = GHBathyVidToPathFldFrames_2602(pathFldMain, video)  # IMP*: prioritizes scratch over data
    pathPCRXYZTxt, pathCalTxt, pathZsTxt = GHBathyPathFldFramesToPathsTxts_2602(pathFldFrames)  # IMP*: PCRXYZ xor (Cal & Zs)
    return pathPCRXYZTxt, pathCalTxt, pathZsTxt
def GHBathyVidToPlwFrames_2601(pathFldMain, video, ppm, rangeC='close', margin=0., overwrite=False):  # ref; 2000-01-01; lm:2026-12-14; lr:2026-12-14
    pathFldFrames = GHBathyVidToPathFldFrames_2602(pathFldMain, video)  # IMP*: prioritizes scratch over data
    pathPCRXYZTxt, pathCalTxt, pathZsTxt = GHBathyVidToPathsTxts_2602(pathFldMain, video)  # IMP*: prioritizes scratch over data; CRXYZ xor (Cal and Zs)
    if pathPCRXYZTxt is not None:  # and pathCalTxt and pathZsTxt are None:
        return None
    pathFldPlwFrames = os.path.join(pathFldMain, 'scratch', 'videos', video, 'frames')  # IMP*: can be the same as pathFldFrames, but not necessarily
    os.makedirs(pathFldPlwFrames, exist_ok=True)
    pathPCRXYZTxt = os.path.join(os.path.dirname(pathFldPlwFrames), 'crxyz.txt')  # IMP*: nomenclature
    if os.path.isfile(pathPCRXYZTxt) and not overwrite:
        return None
    dMCS = LoadDMCSFromCalTxt_2502(pathCalTxt, rangeC)
    xsBoun, ysBoun = GHBathyLoadBounTxt(pathFldMain)[:2]  # IMP*
    dPdf = CloudAndPpmToDPdf_2504(xsBoun, ysBoun, ppm, margin=margin)
    zs = float(np.loadtxt(pathZsTxt))
    dPlwPC = DPlwPC_2504({'aux': dMCS}, dPdf, zs)
    pathFldTmp = pathFldPlwFrames + '_tmp'  # IMP*: nomenclature
    if os.path.isdir(pathFldTmp):  # IMP*: leftover from an interrupted run
        shutil.rmtree(pathFldTmp)
    os.makedirs(pathFldTmp)
    for fn in sorted(os.listdir(pathFldFrames)):
        img = cv2.imread(os.path.join(pathFldFrames, fn))
        if img is None:
            raise RuntimeError("Unexpected condition: failed to read image '{}'".format(os.path.join(pathFldFrames, fn)))
        imgPlw = CreatePlw_2504(dPlwPC, {'aux': img})
        if not cv2.imwrite(os.path.join(pathFldTmp, fn), imgPlw):
            raise RuntimeError("Unexpected condition: failed to write image '{}'".format(os.path.join(pathFldTmp, fn)))
    if os.path.isdir(pathFldPlwFrames):
        shutil.rmtree(pathFldPlwFrames)
    os.rename(pathFldTmp, pathFldPlwFrames)
    WritePCRXYZTxt_2602(pathPCRXYZTxt, dPdf['csC'], dPdf['rsC'], dPdf['xsC'], dPdf['ysC'], zs*np.ones(4))
    for item in os.scandir(os.path.dirname(pathPCRXYZTxt)):
        if item.is_file() and any(item.name.endswith(item1) for item1 in ['cal.txt', 'zs.txt']):
            os.remove(item.path)
    return None
def GHBathyVidToResampledPlwFrames_2601(pathFldMain, video, fps):  # ref; 2000-01-01; lm:2026-10-01; lr:2026-10-20
    if fps is None:
        return None
    if not (isinstance(fps, (int, float, np.integer, np.floating)) and not isinstance(fps, (bool, np.bool_)) and np.isfinite(fps) and fps >= 0):
        raise RuntimeError("Unexpected condition: invalid fps")
    if fps == 0:
        return None
    pathFldFrames = GHBathyVidToPathFldFrames_2602(pathFldMain, video)  # IMP*: prioritizes scratch over data
    if not os.path.isdir(pathFldFrames):
        raise RuntimeError("Unexpected condition: frames folder does not exist: '{}'".format(pathFldFrames))
    fns = sorted(os.listdir(pathFldFrames))  # IMP*: sorted
    if len(fns) < 2:
        return None
    dt = GHBathyPlwFnToSecond_2602(fns[1]) - GHBathyPlwFnToSecond_2602(fns[0])
    if dt <= 0.:
        raise RuntimeError("Unexpected condition: non-positive frame time step")
    fpsH = 1. / dt  # IMP*: an approximation is enough
    if fps >= fpsH:
        return None
    jump = int(np.round(fpsH / fps))
    if jump < 2:
        return None
    fnsToKeep = fns[::jump]
    pathFldPlwFrames = os.path.join(pathFldMain, 'scratch', 'videos', video, 'frames')  # can be the same as pathFldFrames but not necessarily
    if os.path.normpath(pathFldPlwFrames) == os.path.normpath(pathFldFrames):
        fnsToKeepSet = set(fnsToKeep)
        for fn in fns:
            if fn not in fnsToKeepSet:
                os.remove(os.path.join(pathFldFrames, fn))
    else:  # os.path.normpath(pathFldPlwFrames) != os.path.normpath(pathFldFrames)
        os.makedirs(pathFldPlwFrames, exist_ok=True)
        for fn in fnsToKeep:
            shutil.copy2(os.path.join(pathFldFrames, fn), os.path.join(pathFldPlwFrames, fn))  # in scratch
        for pathTxt in GHBathyPathFldFramesToPathsTxts_2602(pathFldFrames):
            if pathTxt is not None:
                shutil.copy2(pathTxt, os.path.join(os.path.dirname(pathFldPlwFrames), os.path.basename(pathTxt)))
    return None
def GHBathyVidToResizedPlwFrames_2601(pathFldMain, video, ppm):  # ref; 2000-01-01; lm:2026-10-01; lr:2026-10-20
    if not (isinstance(ppm, (int, float, np.integer, np.floating)) and not isinstance(ppm, (bool, np.bool_)) and np.isfinite(ppm) and ppm > 0):  # IMP*: ppm is the goal ppm
        raise RuntimeError("Unexpected condition: ppm must be > 0")
    pathPCRXYZTxt = GHBathyVidToPathsTxts_2602(pathFldMain, video)[0]  # IMP*: prioritizes scratch over data; CRXYZ xor (Cal and Zs)
    if pathPCRXYZTxt is None:
        raise RuntimeError("Unexpected condition: video {} has no PCRXYZTxt (no planviews available)".format(video))
    csH, rsH, xsH, ysH, zsH = ReadPCRXYZTxt_2602(pathPCRXYZTxt)
    ACR2XYH = FindAffineA01_2504(csH, rsH, xsH, ysH)
    if ACR2XYH is None:
        raise RuntimeError("Unexpected condition: ACR2XYH is None")
    ppmH = PCRXYToPpm_2602(csH, rsH, xsH, ysH, doCheck=True)
    if ppmH <= 0:  # IMP*: PCRXYToPpm_2602 does not return None
        raise RuntimeError("Unexpected condition: ppmH must be > 0")
    if ppm / ppmH >= 1 - 1.e-3:  # WATCH OUT: epsilon
        return None
    scale, delta = ppmH / ppm, 0.5 * (ppmH / ppm - 1.0)
    A0, A1, A2, A3, A4, A5 = np.asarray(ACR2XYH, dtype=float)
    ACR2XY = np.asarray([A0 * scale, A1 * scale, A2 + (A0 + A1) * delta, A3 * scale, A4 * scale, A5 + (A3 + A4) * delta])
    pathFldFrames = os.path.join(os.path.dirname(pathPCRXYZTxt), 'frames')
    if not os.path.isdir(pathFldFrames):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldFrames))
    pathFldPlwFrames = os.path.join(pathFldMain, 'scratch', 'videos', video, 'frames')  # IMP*: can be the same as pathFldFrames, but not necessarily
    os.makedirs(pathFldPlwFrames, exist_ok=True)
    fnsH, nr, nc = sorted(os.listdir(pathFldFrames)), None, None
    for fnH in fnsH:
        imgH = cv2.imread(os.path.join(pathFldFrames, fnH))
        if imgH is None: 
            raise RuntimeError("Unexpected condition: failed to read image '{}'".format(os.path.join(pathFldFrames, fnH)))
        img = cv2.resize(imgH, dsize=None, fx=1/scale, fy=1/scale, interpolation=cv2.INTER_CUBIC)
        nr, nc = img.shape[:2] if nr is None else (nr, nc)
        if img.shape[:2] != (nr, nc):
            raise RuntimeError("Unexpected condition: inconsistent frame sizes after resizing")
        isOK = cv2.imwrite(os.path.join(pathFldPlwFrames, fnH), img)
        if not isOK:
            raise RuntimeError("Unexpected condition: failed to write '{}'".format(os.path.join(pathFldPlwFrames, fnH)))
    if nc is None or nr is None:  # IMP*: should not happen: no work done
        return None
    for item in os.scandir(os.path.dirname(pathFldPlwFrames)):
        if item.is_file() and 'crxyz' in item.name and item.name.endswith('.txt'):
            os.remove(item.path)
    cs, rs = np.asarray([0, nc - 1, nc - 1, 0]), np.asarray([0, 0, nr - 1, nr - 1])  # IMP*: nomenclature
    xs, ys = ApplyAffineA01_2504(ACR2XY, cs, rs)
    WritePCRXYZTxt_2602(os.path.join(os.path.dirname(pathFldPlwFrames), 'crxyz.txt'), cs, rs, xs, ys, zsH)
    return None
def GHFwFh2FwFh(fw, fh, xs, ys):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-10-13
    if not (np.isfinite(fw) and np.isfinite(fh) and fw > 0 and fh > 0):
        raise RuntimeError("Unexpected condition: fw and fh must be finite and positive")
    xs, ys = [np.asarray(item, dtype=float) for item in [xs, ys]]
    if not (xs.shape == ys.shape and np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise RuntimeError("Unexpected condition: invalid xs or ys: must be finite arrays of the same shape")
    if xs.size <= 1:
        return fw, fh
    dx, dy = np.ptp(xs), np.ptp(ys)
    if not (dx > 0 and dy > 0):
        return fw, fh
    fh = max(fh, fw * dy / dx)
    fw = fh * dx / dy
    return fw, fh
def GHInform_2506(UCode, pathFldMain, dPar, pos, margin=0, sB='*', nFill=10):  # ref; 2000-01-01; lm:2026-03-01; lr:2026-10-17
    if not (isinstance(UCode, str) and isinstance(pathFldMain, str) and isinstance(sB, str)):
        raise RuntimeError("Unexpected condition: 'UCode', 'pathFldMain' and 'sB' must be strings")
    if not os.path.isdir(pathFldMain):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldMain))
    if not isinstance(dPar, dict):
        raise RuntimeError("Unexpected condition: 'dPar' must be a dictionary")
    if not isinstance(pos, (int, np.integer)) or isinstance(pos, (bool, np.bool_)) or pos not in (0, 1):
        raise RuntimeError("Unexpected condition: 'pos' must be 0 or 1")
    if not all(isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)) and item >= 0 for item in [margin, nFill]):
        raise RuntimeError("Unexpected condition: 'margin' and 'nFill' must be non-negative integers")
    text0 = 'session started for'
    text1 = 'session finished successfully for'
    parts = os.path.normpath(pathFldMain).split(os.sep)
    if len(parts) >= 2:
        textC = os.sep.join(parts[-2:])
    else:
        textC = parts[0]    
    msg0 = '{} {} {}'.format(UCode, text0, textC)
    msg1 = '{} {} {}'.format(UCode, text1, textC)
    width = max(len(msg0), len(msg1)) + nFill
    msg = msg0 if pos == 0 else msg1
    print("\n{:s}\n".format(msg.center(width, '_')))
    if pos == 0:
        print("Parameters:")
        PrintDictionary_2506(dPar, margin=margin, sB=sB, doSort=True)
    return None
def GHLoadDGit():  # ref; 2000-01-01; lm:2026-04-01; lr:2026-11-27
    dGit = {}
    dGit |= {'ind': 2}
    dGit |= {'sOK': '\033[92m\u25CF\033[0m'}  # alternatives: '\033[92m\u25CF\033[0m' '\U0001F7E2' '\033[92m✔\033[0m'
    dGit |= {'sWO': '\033[93m\u25CF\033[0m'}  # alternatives: '\033[93m\u25CF\033[0m' '\U0001F7E0'
    dGit |= {'sKO': '\033[91m\u25CF\033[0m'}  # alternatives: '\033[91m\u25CF\033[0m' '\U0001F534' '\033[31m✘\033[0m'
    dGit |= {'sB1': '\u2022'}
    dGit |= {'sB2': '\u2023'}
    dGit |= {'sB3': '\u25E6'}
    dGit |= {'sB4': '\u2043'}
    dGit |= {'sB5': '\u2219'}
    dGit |= {'sB6': '\u25AA'}
    dGit |= {'sB7': '\u25AB'}
    dGit |= {'sB8': '\u25CF'}
    dGit |= {'sB9': '\u25CB'}
    dGit |= {'fontsize': 20}
    dGit |= {'fw': 8}
    dGit |= {'fh': 4}
    dGit |= {'fs': 8}
    dGit |= {'dpiLQ': 100}
    dGit |= {'dpiHQ': 200}
    return dGit
def GHLoadPar(pathFldMain):  # ref; for UBathy only; 2000-01-01; lm:2026-11-27; lr:2026-11-27
    if not os.path.isdir(pathFldMain):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFldMain))
    dPar = {}
    dPar['decomposition_rank'] = 6  # WATCH OUT: epsilon
    dPar['decomposition_variance'] = 0.01  # WATCH OUT: epsilon
    dPar['max_wstd_over_w'] = 0.2  # WATCH OUT: epsilon
    dPar['coeff_radius_K'] = 0.6  # WATCH OUT: epsilon
    dPar['coeff_radius_B'] = 0.2  # WATCH OUT: epsilon
    dPar['gamma_std_cutoff'] = 0.075  # WATCH OUT: epsilon
    dPar['zb_search_range'] = 5.0  # WATCH OUT: epsilon
    dPar['Kalman_memory_days'] = 10.0  # WATCH OUT: epsilon
    dPar['Kalman_ezbMax'] = np.inf  # WATCH OUT: epsilon
    pathJson = os.path.join(pathFldMain, 'data', 'parameters.json')  # IMP*: nomenclature
    try:
        with open(pathJson, 'r') as filein:
            dParUser = json.load(filein)
        if not isinstance(dParUser, dict):
            raise RuntimeError("Unexpected condition: invalid content in '{}': expected dictionary".format(pathJson))
        dPar.update(dParUser)  # IMP*: keys in dParUser overwrite existing ones and add new ones
    except (OSError, json.JSONDecodeError) as eTMP:
        raise RuntimeError("Unexpected condition: failed to read '{}': {}".format(pathJson, eTMP)) from eTMP
    if 'delta_MK' not in dPar or isinstance(dPar['delta_MK'], bool) or not isinstance(dPar['delta_MK'], (int, float)) or not np.isfinite(dPar['delta_MK']) or dPar['delta_MK'] <= 0:
        raise RuntimeError("Unexpected condition: invalid or missing 'delta_MK' in '{}'".format(pathJson))
    dPar['delta_M'] = dPar['delta_MK']
    dPar['delta_K'] = dPar['delta_MK']
    return dPar
def GHLookFor0Or1PathVideoOrFail_2601(pathFld, extsVids=None):  # ref; 2000-01-01; lm:2025-07-01; lr:2026-10-13
    if not os.path.isdir(pathFld):
        raise RuntimeError("Unexpected condition: folder not found: '{}'".format(pathFld))
    if extsVids is None:
        extsVids = ['mp4', 'avi', 'mov']  # IMP*: nomenclature
    if not (isinstance(extsVids, (list, tuple)) and len(extsVids) > 0 and all(isinstance(ext, str) and ext.lstrip('.') for ext in extsVids)):
        raise RuntimeError("Unexpected condition: invalid extsVids: must be a nonempty list of extension strings")
    extsVids = [ext.lower().lstrip('.') for ext in extsVids]  # lstrip('.') removes leading dot if present
    pathsVids = [item.path for item in os.scandir(pathFld) if item.is_file() and os.path.splitext(item.name)[1][1:].lower() in extsVids]
    if len(pathsVids) == 0:
        pathVid = None
    elif len(pathsVids) == 1:
        pathVid = pathsVids[0]
    else:
        raise RuntimeError("Unexpected condition: more than one video found at '{}'".format(pathFld))
    return pathVid
def IntersectionOfTwoLines_2506(line0, line1, eps=1.e-12):  # ref; 2000-01-01; lm:2024-03-01; lr:2026-10-12
    if not (all(key in line for line in [line0, line1] for key in ['lx', 'ly', 'lt']) and np.isfinite(eps) and eps > 0):
        raise RuntimeError("Unexpected condition: invalid input lines or eps")
    den = ClipWithSign(line0['lx'] * line1['ly'] - line1['lx'] * line0['ly'], eps, np.inf)  # WATCH OUT; epsilon
    xI = (line1['lt'] * line0['ly'] - line0['lt'] * line1['ly']) / den
    yI = (line0['lt'] * line1['lx'] - line1['lt'] * line0['lx']) / den
    return xI, yI
def Invert3x3_fast(A, doScale=False):  # ref; 2000-01-01; lm:2026-10-01; lr:2026-10-13
    A = np.asarray(A, dtype=float)
    if A.shape != (3, 3) or not np.all(np.isfinite(A)):
        raise RuntimeError("Unexpected condition: input A must be a finite (3, 3) matrix")
    if doScale:
        scale = np.max(np.abs(A))
        if scale == 0.:
            return None
        A = A / scale
    else:
        scale = 1
    A00, A01, A02 = A[0, 0], A[0, 1], A[0, 2]
    A10, A11, A12 = A[1, 0], A[1, 1], A[1, 2]
    A20, A21, A22 = A[2, 0], A[2, 1], A[2, 2]
    C00, C01, C02 = A11*A22 - A12*A21, A12*A20 - A10*A22, A10*A21 - A11*A20
    C10, C11, C12 = A02*A21 - A01*A22, A00*A22 - A02*A20, A01*A20 - A00*A21
    C20, C21, C22 = A01*A12 - A02*A11, A02*A10 - A00*A12, A00*A11 - A01*A10
    det = A00*C00 + A01*C01 + A02*C02
    if abs(det) < 1.e-12:  # WATCH OUT: epsilon
        return None
    AInv = np.array([[C00, C10, C20], [C01, C11, C21], [C02, C12, C22]], dtype=float) / det / scale
    return AInv
def IsFlModified_2506(pathFl, t0=None, margin=datetime.timedelta(seconds=5)):  # ref; 2000-01-01; lm:2025-02-01; lr:2026-10-14
    if not os.path.isfile(pathFl):
        return False
    if t0 is not None and not isinstance(t0, datetime.datetime):
        raise RuntimeError("Unexpected condition: invalid t0")
    if not isinstance(margin, datetime.timedelta) or margin.total_seconds() < 0:
        raise RuntimeError("Unexpected condition: invalid margin")
    if t0 is None:
        t0 = datetime.datetime.now()
    tM = datetime.datetime.fromtimestamp(os.path.getmtime(pathFl))
    tC = datetime.datetime.fromtimestamp(os.path.getctime(pathFl))
    isFlModified = tM > t0 - margin or tC > t0 - margin
    return isFlModified
def IsFldModified_2506(pathFld, t0=None, margin=datetime.timedelta(seconds=5), recursive=False):  # ref; 2000-01-01; lm:2025-02-01; lr:2026-10-14
    if not os.path.isdir(pathFld):
        return False
    if t0 is not None and not isinstance(t0, datetime.datetime):
        raise RuntimeError("Unexpected condition: invalid t0")
    if not isinstance(margin, datetime.timedelta) or margin.total_seconds() < 0:
        raise RuntimeError("Unexpected condition: invalid margin")
    if not isinstance(recursive, bool):
        raise RuntimeError("Unexpected condition: invalid recursive")
    if t0 is None:
        t0 = datetime.datetime.now()
    if recursive:
        for root, _, fns in os.walk(pathFld):
            for fn in fns:
                pathFl = os.path.join(root, fn)
                if IsFlModified_2506(pathFl, t0=t0, margin=margin):
                    return True
    else:
        for fn in os.listdir(pathFld):
            pathFl = os.path.join(pathFld, fn)
            if IsFlModified_2506(pathFl, t0=t0, margin=margin):
                return True
    return False
def KappaToMuOneStep_2602(kappa):  # ref; 2000-01-01; lm:2019-01-01; lr:2026-10-10
    kappa = np.asarray(kappa, dtype=float)
    if np.any(kappa <= 0):
        raise RuntimeError("Unexpected condition: 'kappa' must be positive")
    mu = kappa / np.sqrt(np.tanh(kappa)) * (1. + kappa ** 1.09 * np.exp(-(1.56 + 1.28 * kappa + 0.219 * kappa ** 2 + 0.00371 * kappa ** 3)))  # error = 0.047%
    return mu
def LoadDMCSFromCalTxt_2502(pathCalTxt, rangeC, incHor=True, zr=0.):  # ref; 2000-01-01; lm:2026-08-01; lr:2026-10-16
    allVar, nc, nr = ReadCalTxt_2410(pathCalTxt, rangeC)[:3]
    dMCS = AllVarToDMCS_2410(allVar, nc, nr, rangeC, incHor=incHor, zr=zr)
    return dMCS
def LoadDPdfFromPdfTxt_2601(pathFl=None, xUL=None, yUL=None, angle=None, xyLengthInC=None, xyLengthInR=None, ppm=None):  # ref; 2000-01-01; lm:2024-11-01; lr:2026-10-20
    if any(item is None for item in [xUL, yUL, angle, xyLengthInC, xyLengthInR, ppm]):
        if pathFl is None or not isinstance(pathFl, str) or not os.path.isfile(pathFl):
            raise RuntimeError("Unexpected condition: 'pathFl' must be an existing file: '{}'".format(pathFl))
        xUL, yUL, angle, xyLengthInC, xyLengthInR, ppm = ReadPdfTxt_2410(pathFl)
    else:
        values = [xUL, yUL, angle, xyLengthInC, xyLengthInR, ppm]
        if not all(isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(item, (bool, np.bool_)) and np.isfinite(item) for item in values):
            raise RuntimeError("Unexpected condition: invalid PDF parameters")
        if not (xyLengthInC > 0 and xyLengthInR > 0 and ppm > 0):
            raise RuntimeError("Unexpected condition: PDF lengths and ppm must be positive")
        xyLengthInC, xyLengthInR = [np.round(item * ppm) / ppm for item in [xyLengthInC, xyLengthInR]]  # IMP*: xyLengthInC and xyLengthInR multiples of 1/ppm
        if not (xyLengthInC > 0 and xyLengthInR > 0):
            raise RuntimeError("Unexpected condition: PDF dimensions become zero after rounding")
    dPdf = {'pathFl': pathFl, 'xUL': xUL, 'yUL': yUL, 'angle': angle, 'xyLengthInC': xyLengthInC, 'xyLengthInR': xyLengthInR, 'ppm': ppm}
    nc, nr = [int(np.round(dPdf[item] * dPdf['ppm'])) + 1 for item in ['xyLengthInC', 'xyLengthInR']]  # IMP*: xyLengthInC and xyLengthInR are already multiples of 1/ppm
    dPdf = dPdf | {'nc': nc, 'nr': nr, 'nOfPixels': nc * nr}
    csC, rsC, xsC, ysC = PdfAndZToPCRXYZ_2602(xUL, yUL, angle, xyLengthInC, xyLengthInR, ppm, 0)[:4]  # IMP*: z = 0, is irrelevant since we do not read it
    dPdf = dPdf | {'csC': csC, 'rsC': rsC, 'xsC': xsC, 'ysC': ysC}
    ACR2XY = FindAffineA01_2504(csC, rsC, xsC, ysC)
    AXY2CR = FindAffineA01_2504(xsC, ysC, csC, rsC)
    if ACR2XY is None or AXY2CR is None:
        raise RuntimeError("Unexpected condition: failed to compute affine transformations")
    if not np.isclose(ppm, AXY2CRToPpm_2602(AXY2CR), rtol=1.e-6):
        raise RuntimeError("Unexpected condition: inconsistent ppm in AXY2CR")
    dPdf = dPdf | {'ACR2XY': ACR2XY, 'AXY2CR': AXY2CR}
    csBasic, rsBasic = [np.arange(item).astype(int) for item in [nc, nr]]
    dPdf = dPdf | {'csBasic': csBasic, 'rsBasic': rsBasic}
    mcs, mrs = np.meshgrid(csBasic, rsBasic)
    cs, rs = [np.reshape(item, -1) for item in [mcs, mrs]]
    dPdf = dPdf | {'cs': cs, 'rs': rs}
    xs, ys = ApplyAffineA01_2504(ACR2XY, cs, rs)
    dPdf = dPdf | {'xs': xs, 'ys': ys}
    xsU, ysU = ApplyAffineA01_2504(ACR2XY, csBasic, rsBasic[+0] * np.ones(nc))  # up, rightward
    xsD, ysD = ApplyAffineA01_2504(ACR2XY, csBasic, rsBasic[-1] * np.ones(nc))  # down, rightward
    xsL, ysL = ApplyAffineA01_2504(ACR2XY, csBasic[+0] * np.ones(nr), rsBasic)  # left, downward
    xsR, ysR = ApplyAffineA01_2504(ACR2XY, csBasic[-1] * np.ones(nr), rsBasic)  # right, downward
    dPdf = dPdf | {'polylineU': {'xs': xsU, 'ys': ysU}, 'polylineD': {'xs': xsD, 'ys': ysD}}
    dPdf = dPdf | {'polylineL': {'xs': xsL, 'ys': ysL}, 'polylineR': {'xs': xsR, 'ys': ysR}}
    dPdf = dPdf | {'polyline0': {'xs': xsL, 'ys': ysL}, 'polyline1': {'xs': xsR, 'ys': ysR}}  # to delete
    return dPdf
def LoadParamsC(fontsize=24):  # ref; 2000-01-01; lm:2025-03-01; lr:2026-10-13
    if not (isinstance(fontsize, (int, float, np.integer, np.floating)) and not isinstance(fontsize, (bool, np.bool_)) and np.isfinite(fontsize) and fontsize > 0):
        raise RuntimeError("Unexpected condition: invalid fontsize: must be finite and positive")
    fontsize = int(np.ceil(fontsize))
    paramsC = {'font.size': fontsize, 'axes.titlesize': fontsize, 'axes.labelsize': fontsize, 'xtick.labelsize': fontsize, 'ytick.labelsize': fontsize, 'legend.fontsize': fontsize, 'figure.titlesize': fontsize}
    return paramsC
def MatrixK_2410(dCaSVar, rangeC, doCheck=False):  # ref; 2000-01-01; lm:2024-12-01; lr:2026-10-13
    if rangeC not in ['close', 'long']:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    if not isinstance(doCheck, (bool, np.bool_)):
        raise RuntimeError("Unexpected condition: invalid input doCheck: must be a boolean")
    if rangeC == 'close':  # K*
        scKey, srKey = 'sca', 'sra'
    else:
        scKey, srKey = 'sc', 'sr'
    if not all(item in dCaSVar and np.isfinite(dCaSVar[item]) for item in [scKey, srKey, 'oc', 'or']):
        raise RuntimeError("Unexpected condition: missing or non-finite values in dCaSVar")
    sc, sr = dCaSVar[scKey], dCaSVar[srKey]
    signC = -1 if sc < 0 else 1  # zero -> +1
    signR = -1 if sr < 0 else 1  # zero -> +1
    sc = signC * max(abs(sc), 1.e-12)  # WATCH OUT: epsilon; as in ClipWithSign
    sr = signR * max(abs(sr), 1.e-12)  # WATCH OUT: epsilon; as in ClipWithSign
    K = np.array([[1 / sc, 0, dCaSVar['oc']], [0, 1 / sr, dCaSVar['or']], [0, 0, 1]])
    if doCheck:
        if not (np.all(np.isfinite(K)) and K[0, 0] != 0 and K[1, 1] != 0):
            raise RuntimeError("Unexpected condition: invalid K")
    return K
def MatrixR_2502(dAngVar, doCheck=False):  # ref; 2000-01-01; lm:2024-12-01; lr:2026-10-10
    eu, ev, ef = UnitVectors_2502(dAngVar, doCheck=doCheck)
    R = np.asarray([eu, ev, ef])  # IMP*
    if doCheck:  # avoidable check for readability
        if not (np.allclose(eu, R[0, :]) and np.allclose(ev, R[1, :]) and np.allclose(ef, R[2, :])):
            raise RuntimeError("Unexpected condition: inconsistent R-matrix rows")
    return R
def MatrixRt_2410(dExtVar, rangeC, doCheck=False):  # ref; 2000-01-01; lm:2024-12-01; lr:2026-10-13
    if not isinstance(dExtVar, dict):
        raise RuntimeError("Unexpected condition: invalid input dExtVar: must be a dictionary")
    if not isinstance(doCheck, (bool, np.bool_)):
        raise RuntimeError("Unexpected condition: invalid input doCheck: must be a boolean")
    if rangeC not in ['close', 'long']:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    positionKeys = ['xc', 'yc', 'zc'] if rangeC == 'close' else ['x0', 'y0', 'z0']
    if not all(key in dExtVar for key in positionKeys):
        raise RuntimeError("Unexpected condition: missing position keys in dExtVar")
    pH = np.asarray([dExtVar[key] for key in positionKeys], dtype=float)
    if not np.all(np.isfinite(pH)):
        raise RuntimeError("Unexpected condition: invalid position in dExtVar: must contain finite values")
    xH, yH, zH = pH
    R = MatrixR_2502(dExtVar, doCheck=doCheck)  # dAngVar included in dExtVar
    t = - R @ pH  # the rows of R are eu, ev and ef
    if doCheck:  # avoidable check for readability
        eu, ev, ef = UnitVectors_2502(dExtVar)
        if not np.allclose(t, np.asarray([-xH*item[0]-yH*item[1]-zH*item[2] for item in [eu, ev, ef]])):
            raise RuntimeError("Unexpected condition: inconsistent t")
    Rt = np.zeros((3, 4))
    Rt[:, :3], Rt[:, 3] = R, t
    if doCheck:  # avoidable check for readability
        if not (Rt.shape == (3, 4) and np.allclose(Rt[:, :3], R) and np.allclose(Rt[:, 3], t)):
            raise RuntimeError("Unexpected condition: inconsistent Rt")
    return Rt
def ModesToWavenumbersGeneral_2604(phasesM, xsM, ysM, xsK, ysK, RK, errorC, nOfIterMax=500):  # ref; 2000-01-01; lm:2026-10-01; lr:2026-10-16
    phasesM, xsM, ysM, xsK, ysK = [np.asarray(item, dtype=float) for item in [phasesM, xsM, ysM, xsK, ysK]]
    if not all(item.ndim == 1 and np.all(np.isfinite(item)) for item in [phasesM, xsM, ysM, xsK, ysK]):
        raise RuntimeError("Unexpected condition: invalid input phasesM/xsM/ysM/xsK/ysK")
    if not (len(phasesM) == len(xsM) == len(ysM) >= 1 and len(xsK) == len(ysK)):
        raise RuntimeError("Unexpected condition: invalid input phasesM/xsM/ysM/xsK/ysK")
    if not np.isfinite(RK) or RK <= 0:
        raise RuntimeError("Unexpected condition: RK must be finite and positive")
    if not np.isfinite(errorC) or errorC <= 0:
        raise RuntimeError("Unexpected condition: errorC must be finite and positive")
    if not isinstance(nOfIterMax, (int, np.integer)) or isinstance(nOfIterMax, (bool, np.bool_)) or nOfIterMax < 1:
        raise RuntimeError("Unexpected condition: nOfIterMax must be a positive integer")
    kxs, kys = [np.full(len(xsK), np.nan) for _ in range(2)]  # IMP*: initialize with np.nan
    for posK in range(len(xsK)):
        xK, yK = xsK[posK], ysK[posK]
        dsToM = np.hypot(xsM - xK, ysM - yK)
        posM0 = np.argmin(dsToM)  # index of the point in mesh_M closest to posK
        xM0, yM0, phaseM0 = xsM[posM0], ysM[posM0], phasesM[posM0]
        poss = np.where(dsToM <= RK)[0]
        xsH, ysH, phasesH = [item[poss] for item in [xsM, ysM, phasesM]]
        if len(poss) < 6 or np.hypot(np.mean(xsH) - xK, np.mean(ysH) - yK) > RK / 4:  # WATCH OUT: epsilon ---same as Gloria---
            continue  # IMP*: kxs and kys remain np.nan
        xsD, ysD, phasesD = xsH - xM0, ysH - yM0, np.angle(np.exp(1j * (phasesH - phaseM0)))  # IMP*
        try:
            kx, ky, _, possG = RANSACPlane_2610(xsD, ysD, phasesD, errorC, pDesired=1-1.e-9, margin=0.2, max_iterations=nOfIterMax)  # WATCH OUT: epsilon
        except RuntimeError:
            continue  # IMP*: kxs and kys remain np.nan
        if len(possG) < 6:  # WATCH OUT: epsilon
            continue  # IMP*: kxs and kys remain np.nan
        kxs[posK], kys[posK] = kx, ky
    ks = np.hypot(kxs, kys)
    return kxs, kys, ks
def ModesToWavenumbersStencil_2601(phases, nc, nr, delta, R, errorC, nOfIterMax=500):  # ref; Sebas; 2000-01-01; lm:2026-10-01; lr:2026-10-16
    phases = np.asarray(phases, dtype=float)
    if not (isinstance(nc, (int, np.integer)) and not isinstance(nc, (bool, np.bool_)) and isinstance(nr, (int, np.integer)) and not isinstance(nr, (bool, np.bool_)) and nc > 0 and nr > 0):
        raise RuntimeError("Unexpected condition: invalid nc or nr")
    if not (phases.ndim == 1 and phases.size == nc * nr and np.all(np.isfinite(phases))):
        raise RuntimeError("Unexpected condition: invalid phases")
    if not all(np.isscalar(item) and np.isreal(item) and np.isfinite(item) and item > 0 for item in [delta, R, errorC]):
        raise RuntimeError("Unexpected condition: invalid delta, R or errorC")
    if not isinstance(nOfIterMax, (int, np.integer)) or isinstance(nOfIterMax, (bool, np.bool_)) or nOfIterMax < 1:
        raise RuntimeError("Unexpected condition: invalid nOfIterMax")
    kxsApp, kysApp, ksApp = [np.full(nc * nr, np.nan, dtype=float) for _ in range(3)]
    RStar = R / delta
    RI = int(RStar)
    dCsU, dRsU = np.arange(-RI, RI + 1), np.arange(-RI, RI + 1)
    dCs, dRs = np.meshgrid(dCsU, dRsU, indexing='xy')  # IMP*: reshape: stencil
    dCs, dRs = np.reshape(dCs, -1), np.reshape(dRs, -1)  # IMP*: reshape: stencil
    possA0 = np.where(np.hypot(dCs, dRs) <= RStar)[0]
    dCs, dRs = dCs[possA0], dRs[possA0]  # IMP: stencil; (nS,)
    nS = len(dCs)
    if nS < 6 or nc <= 2 * RI or nr <= 2 * RI:
        return kxsApp, kysApp, ksApp
    csU, rsU = np.arange(RI, nc - RI), np.arange(RI, nr - RI)
    csI, rsI = np.meshgrid(csU, rsU, indexing='xy')  # IMP*: reshape
    csI, rsI = np.reshape(csI, -1), np.reshape(rsI, -1)  # IMP*: reshape
    possI = rsI * nc + csI  # IMP: reshape; (nI,)
    pos0InPossA0 = np.where((dCs == 0) & (dRs == 0))[0]
    if len(pos0InPossA0) != 1:
        raise RuntimeError("Unexpected condition: ball center is not unique")
    pos0InPossA0 = pos0InPossA0[0]
    xsRB, ysRB = dCs.astype(float), dRs.astype(float)
    ARB = np.column_stack((xsRB, ysRB, np.ones(nS)))  # (nS, 3)
    poss3s, ARB3Invs = [], []
    area2Min = 0.01 * RStar ** 2
    for _ in range(nOfIterMax):
        poss3 = np.random.choice(nS, 3, replace=False)
        x3, y3 = xsRB[poss3], ysRB[poss3]
        area2 = abs((x3[1] - x3[0]) * (y3[2] - y3[0]) - (x3[2] - x3[0]) * (y3[1] - y3[0]))
        if area2 <= area2Min:
            continue
        ARB3Inv = Invert3x3_fast(ARB[poss3, :])
        if ARB3Inv is not None and np.all(np.isfinite(ARB3Inv)):
            poss3s.append(poss3)
            ARB3Invs.append(ARB3Inv)
    if len(poss3s) == 0:
        return kxsApp, kysApp, ksApp
    M = (ARB[:, :, None] * ARB[:, None, :]).reshape(nS, 9)
    phases2 = np.reshape(phases, (nr, nc))  # IMP*: reshape (nr, nc)
    batchSize, stencilBatchSize = 256, 256
    for i0 in range(0, len(possI), batchSize):
        i1 = min(i0 + batchSize, len(possI))
        csB, rsB, possB = csI[i0:i1], rsI[i0:i1], possI[i0:i1]
        nB = len(possB)
        phasesB = phases2[rsB[:, None] + dRs[None, :], csB[:, None] + dCs[None, :]]
        phasesB = np.angle(np.exp(1j * (phasesB - phasesB[:, pos0InPossA0][:, None])))  # (nB, nS)
        nsBest = np.zeros(nB, dtype=int)
        coeffsBest = np.zeros((nB, 3), dtype=float)
        for poss3, ARB3Inv in zip(poss3s, ARB3Invs):
            coeffs = phasesB[:, poss3] @ ARB3Inv.T  # (nB, 3)
            nsGood = np.zeros(nB, dtype=int)
            for j0 in range(0, nS, stencilBatchSize):
                j1 = min(j0 + stencilBatchSize, nS)
                phasesR = coeffs @ ARB[j0:j1, :].T
                nsGood += np.count_nonzero(np.abs(phasesR - phasesB[:, j0:j1]) <= errorC, axis=1)
            possBetter = nsGood > nsBest
            if np.any(possBetter):
                coeffsBest[possBetter, :] = coeffs[possBetter, :]
                nsBest[possBetter] = nsGood[possBetter]
        possG = np.where(nsBest >= 6)[0]
        if len(possG) == 0:
            continue
        phasesG = phasesB[possG, :]
        coeffsG = coeffsBest[possG, :].copy()
        residuals = phasesG - coeffsG @ ARB.T
        weights = (np.abs(residuals) <= errorC).astype(float)
        ATA = (weights @ M).reshape(-1, 3, 3)
        ATb = (weights * phasesG) @ ARB
        possSol = np.where(np.linalg.matrix_rank(ATA) == 3)[0]
        if len(possSol) > 0:
            coeffsNew = np.linalg.solve(ATA[possSol, :, :], ATb[possSol, :, None])[:, :, 0]
            coeffsG[possSol, :] = coeffsNew
        possAux = possB[possG]
        kxsApp[possAux] = coeffsG[:, 0] / delta
        kysApp[possAux] = coeffsG[:, 1] / delta
        ksApp[possAux] = np.hypot(coeffsG[:, 0], coeffsG[:, 1]) / delta
    return kxsApp, kysApp, ksApp
def NForRANSAC(pOutlier, pDesired, nOfPoints, eps=1.e-12):  # ref; 2000-01-01; lm:2026-06-01; lr:2026-10-12
    realNumberTypes = (int, float, np.integer, np.floating)
    if not all(isinstance(item, realNumberTypes) and not isinstance(item, (bool, np.bool_)) and np.isfinite(item) for item in [pOutlier, pDesired]):
        raise RuntimeError("Unexpected condition: invalid input pOutlier or pDesired: must be finite numbers")
    if not (0 < pOutlier < 1 and 0 < pDesired < 1):
        raise RuntimeError("Unexpected condition: invalid input pOutlier or pDesired: must be within (0, 1)")
    if not isinstance(nOfPoints, (int, np.integer)) or isinstance(nOfPoints, (bool, np.bool_)) or nOfPoints <= 0:
        raise RuntimeError("Unexpected condition: invalid input nOfPoints: must be a positive integer")
    if not isinstance(eps, realNumberTypes) or isinstance(eps, (bool, np.bool_)) or not np.isfinite(eps) or not 0 < eps < 1.e-3:
        raise RuntimeError("Unexpected condition: invalid input eps: must be a finite number within (0, 1.e-3)")
    num = np.log(np.clip(1 - pDesired, eps, 1 - eps))
    den = np.log(np.clip(1 - (1 - pOutlier) ** nOfPoints, eps, 1 - eps))
    N = int(np.ceil(num / den))
    return N
def OHorizon_2410():  # ref; 2000-01-01; lm:2024-12-01; lr:2026-10-10
    oHorizon = 5
    return oHorizon
def ObtainZb_2604(gammas, ws, zts, min_depth, max_depth, gamma_std_cutoff, grav=9.81, margin=5.):  # 2000-01-01; lm:2026-11-29; lr:2026-11-29
    def ObtainZbAuxiliar_2604(x, theArgs):
        gammas, ws, zts, grav, min_depth = [theArgs[key] for key in ['gammas', 'ws', 'zts', 'grav', 'min_depth']]
        hsR = np.clip(zts - x[0], min_depth, np.inf)  # WATCH OUT: epsilon
        ksR = WGHToKOneStep_2610(ws, grav, hsR)
        gammasR = ws ** 2 / (grav * ksR)
        error = RMSE1D_2506(gammasR, gammas)
        return error
    gammas, ws, zts = [np.asarray(item, dtype=float) for item in [gammas, ws, zts]]
    if not (gammas.ndim == ws.ndim == zts.ndim == 1 and len(gammas) == len(ws) == len(zts) > 0):
        raise RuntimeError("Unexpected condition: invalid input gammas/ws/zts")
    if not (np.all(np.isfinite(gammas)) and np.all(np.isfinite(ws)) and np.all(np.isfinite(zts))):
        raise RuntimeError("Unexpected condition: non-finite input gammas/ws/zts")
    if np.any(gammas <= 0) or np.any(ws <= 0) or not (0 < min_depth < max_depth and gamma_std_cutoff > 0 and grav > 0 and margin > 0):
        raise RuntimeError("Unexpected condition: invalid input parameters")
    mus = np.arctanh(np.clip(gammas, 1.e-6, 1.-1.e-6))  # gamma = tanh(mu); gamma = w**2/(g*k) and mu = k*h
    kappas = mus * np.tanh(mus)
    hs = kappas * grav / (ws ** 2)
    zbs = zts - hs
    zb0 = np.median(zbs)  # IMP*: median
    zb, possG = np.nan, np.asarray([], dtype=int)
    for zbH in np.arange(max(np.min(zts) - max_depth, zb0 - margin), min(np.max(zts) - min_depth, zb0 + margin) + 0.05, 0.05):  # WATCH OUT: epsilon
        hsH = np.clip(zts - zbH, min_depth, np.inf)  # IMP*: np.clip
        ksH = WGHToKOneStep_2610(ws, grav, hsH)
        gammasH = ws ** 2 / (grav * ksH)
        gammasH[hsH <= min_depth] = np.inf  # IMP*: we avoid these values in the following step
        possGH = np.where(np.abs(gammasH - gammas) < gamma_std_cutoff)[0]
        if len(possGH) > len(possG):
            zb, possG = zbH, possGH
    gammas, ws, zts = [item[possG] for item in [gammas, ws, zts]]
    if not (zb0 - margin < zb < zb0 + margin) or len(gammas) < 10:  # WATCH OUT: epsilon
        return np.nan
    theArgs = {'gammas': gammas, 'ws': ws, 'zts': zts, 'grav': grav, 'min_depth': min_depth}
    if True:
        zbMin = max(np.min(zts) - max_depth, zb0 - margin)
        zbMax = min(np.max(zts) - min_depth, zb0 + margin)
        if zbMin > zbMax:
            return np.nan
        result = optimize.minimize(ObtainZbAuxiliar_2604, np.asarray([zb]), args=(theArgs,), method='L-BFGS-B', bounds=[(zbMin, zbMax)])
        zb = float(result.x[0]) if result.success and np.isfinite(result.x[0]) else np.nan
    else:
        zb = optimize.minimize(ObtainZbAuxiliar_2604, np.asarray([zb]), args=(theArgs)).x[0]
    return zb
def OpenVideoOrFail_2504(pathVid):  # ref; 2000-01-01; lm:2026-02-01; lr:2026-10-12
    if not (isinstance(pathVid, str) and os.path.isfile(pathVid)):
        raise RuntimeError("Unexpected condition: file not found: '{}'".format(pathVid))
    vid = cv2.VideoCapture(pathVid)
    if not vid.isOpened():
        vid.release()
        raise RuntimeError("Unexpected condition: failed to open video: '{}'".format(pathVid))
    return vid
def PCRXYToAXY2CR_2602(cs, rs, xs, ys, doCheck=False):  # ref; 2000-01-01; lm:2025-10-01; lr:2026-10-10
    cs, rs, xs, ys = [np.asarray(item, dtype=float) for item in [cs, rs, xs, ys]]
    if not all(item.ndim == 1 and np.all(np.isfinite(item)) for item in [cs, rs, xs, ys]):
        raise RuntimeError("Unexpected condition: invalid input cs/rs/xs/ys")
    if not (len(cs) == len(rs) == len(xs) == len(ys) >= 3):
        raise RuntimeError("Unexpected condition: invalid input cs/rs/xs/ys")
    AXY2CR = FindAffineA01_2504(xs, ys, cs, rs)
    if AXY2CR is None:  # IMP*: not allowed for PCRXY
        raise RuntimeError("Unexpected condition: invalid cs/rs/xs/ys values")
    if doCheck:
        csR, rsR = ApplyAffineA01_2504(AXY2CR, xs, ys)
        if np.max(np.hypot(csR - cs, rsR - rs)) > 1.e-3:  # WATCH OUT: epsilon
            raise RuntimeError("Unexpected condition: invalid cs/rs/xs/ys values")
    return AXY2CR
def PCRXYToPpm_2602(cs, rs, xs, ys, doCheck=False):  # ref; 2000-01-01; lm:2025-10-01; lr:2026-10-10
    cs, rs, xs, ys = [np.asarray(item, dtype=float) for item in [cs, rs, xs, ys]]
    if not (cs.shape == rs.shape == xs.shape == ys.shape and cs.ndim == 1):
        raise RuntimeError("Unexpected condition: 'cs', 'rs', 'xs' and 'ys' have not equal 1D shape")
    AXY2CR = PCRXYToAXY2CR_2602(cs, rs, xs, ys, doCheck=doCheck)  # IMP*: not allowed to be None
    ppm = AXY2CRToPpm_2602(AXY2CR)
    if not np.isfinite(ppm) or ppm <= 0.:
        raise RuntimeError("Unexpected condition: invalid ppm")
    return ppm
def PathVidToAllFramesNoFfmpeg_2603(pathVid, pathFldFrames, stamp='millisecond', extImg='png', overwrite=False, fnVidWE=None, fun=None):  # ref; 2000-01-01; lm:2026-12-14; lr:2026-11-23
    if not isinstance(pathVid, str) or not os.path.isfile(pathVid):
        raise RuntimeError("Unexpected condition: invalid pathVid")
    if not isinstance(pathFldFrames, str) or not pathFldFrames:
        raise RuntimeError("Unexpected condition: invalid pathFldFrames")
    if stamp not in ['millisecond', 'counter']:
        raise RuntimeError("Unexpected condition: invalid stamp")
    if not isinstance(extImg, str) or not extImg or not extImg.isalnum():
        raise RuntimeError("Unexpected condition: invalid extImg")
    if not isinstance(overwrite, (bool, np.bool_)):
        raise RuntimeError("Unexpected condition: invalid overwrite")
    if fnVidWE is not None and (not isinstance(fnVidWE, str) or not fnVidWE or os.path.basename(fnVidWE) != fnVidWE):
        raise RuntimeError("Unexpected condition: invalid fnVidWE")
    if fun is not None and not callable(fun):
        raise RuntimeError("Unexpected condition: invalid fun")
    if os.path.isdir(pathFldFrames) and len(os.listdir(pathFldFrames)) > 0 and not overwrite:
        return None
    if stamp == 'millisecond':
        fpsVid = PathVidToFPS(pathVid)
        if not np.isfinite(fpsVid) or not (0 < fpsVid < 1000):  # IMP*
            raise RuntimeError("Unexpected condition: video FPS must be finite and between 0 and 1000")        
    cap = cv2.VideoCapture(pathVid)
    if not cap.isOpened():
        raise RuntimeError("Unexpected condition: failed to open '{}'".format(pathVid))
    try:
        os.makedirs(pathFldFrames, exist_ok=True)
        CleanAFld_2504(pathFldFrames)  # IMP*: overwrite
        if fnVidWE is None:
            fnVidWE = os.path.splitext(os.path.basename(pathVid))[0]  # IMP*: takes the name from the video file
        posFn, workDone = 0, True
        while workDone:
            ret, img = cap.read()
            if not ret:
                workDone = False
            else:
                if stamp == 'millisecond':
                    millisecond = int(posFn * 1000 / fpsVid)  # IMP*: int()
                    fn = '{}_{}.{}'.format(fnVidWE, str(millisecond).zfill(12), extImg)  # IMP*: nomenclature
                else:  # counter
                    fn = '{}_{}.{}'.format(fnVidWE, str(posFn).zfill(12), extImg)  # IMP*: nomenclature
                if fun is not None:
                    img = fun(img)  # IMP*
                pathImg = os.path.join(pathFldFrames, fn)
                try:
                    isOK = cv2.imwrite(pathImg, img)
                except cv2.error:
                    isOK = False
                if not isOK:
                    print("Unexpected condition: failed to write '{}' (WARNING)".format(pathImg))
                    CleanAFld_2504(pathFldFrames)  # IMP*: leave the folder empty on failure
                    return None
                posFn += 1
    finally:
        cap.release()
    return None
def PathVidToFPS(pathVid):  # ref; 2000-01-01; lm:2025-06-01; lr:2026-11-27
    vid = OpenVideoOrFail_2504(pathVid)
    try:
        fps = vid.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise RuntimeError("Unexpected condition: failed to obtain fps: '{}'".format(pathVid))
    finally:
        vid.release()
    return fps
def PathVidToFrames_2602(pathVid, pathFldFrames, fps=0., doRound=True, stamp='millisecond', extImg='png', overwrite=False, fun=None):  # ref; 2000-01-01; lm:2026-12-14; lr:2026-12-23
    if os.path.isdir(pathFldFrames) and len(os.listdir(pathFldFrames)) > 0 and not overwrite:
        return None
    if not isinstance(pathVid, str) or not os.path.isfile(pathVid):
        raise RuntimeError("Unexpected condition: invalid pathVid")
    if not isinstance(pathFldFrames, str) or not pathFldFrames:
        raise RuntimeError("Unexpected condition: invalid pathFldFrames")
    if not (isinstance(fps, (int, float, np.integer, np.floating)) and not isinstance(fps, (bool, np.bool_)) and np.isfinite(fps) and fps >= 0):
        raise RuntimeError("Unexpected condition: fps must be finite and non-negative")
    if not isinstance(doRound, (bool, np.bool_)):
        raise RuntimeError("Unexpected condition: invalid doRound")
    if stamp not in ['millisecond', 'counter']:
        raise RuntimeError("Unexpected condition: invalid stamp")
    if not isinstance(extImg, str) or not extImg or not extImg.isalnum():
        raise RuntimeError("Unexpected condition: invalid extImg")
    if not isinstance(overwrite, (bool, np.bool_)):
        raise RuntimeError("Unexpected condition: invalid overwrite")
    if fun is not None and not callable(fun):
        raise RuntimeError("Unexpected condition: invalid fun")
    pathFldVid, fnVid = os.path.split(pathVid)
    pathFldVid = '.' if pathFldVid == '' else pathFldVid
    fpsVid, lenVid = PathVidToFPS(pathVid), PathVidToLength(pathVid)
    fps = RecomputeFPS_2601(fps, fpsVid, doRound=doRound)  # returns fpsVid if fps == 0
    isFpsTheSame = np.isclose(fps, fpsVid, atol=1.e-6)
    if not isFpsTheSame:
        if lenVid * fps <= 2:  # WATCH OUT: epsilon
            raise RuntimeError("Unexpected condition: fps too low for video '{}'".format(fnVid))
    os.makedirs(pathFldFrames, exist_ok=True)
    CleanAFld_2504(pathFldFrames)  # IMP*: overwrite
    if not isFpsTheSame:
        fnVidTMP0 = '000_{}{}'.format(''.join(random.choices(string.ascii_letters, k=20)), os.path.splitext(fnVid)[1])
        fnVidTMP1 = '000_{}{}'.format(''.join(random.choices(string.ascii_letters, k=20)), os.path.splitext(fnVid)[1])
        pathVidTMP0 = os.path.join(pathFldVid, fnVidTMP0)
        pathVidTMP1 = os.path.join(pathFldVid, fnVidTMP1)
        if os.path.exists(pathVidTMP0):  # miracle
            os.remove(pathVidTMP0)
        if os.path.exists(pathVidTMP1):  # miracle
            os.remove(pathVidTMP1)
        try:
            shutil.copy2(pathVid, pathVidTMP0)  # IMP*: work on a copy of the original video
            VidToVidModified_2601(pathVidTMP0, pathVidTMP1, fps=fps, doRound=doRound, overwrite=True)
            PathVidToAllFramesNoFfmpeg_2603(pathVidTMP1, pathFldFrames, stamp=stamp, extImg=extImg, fnVidWE=os.path.splitext(fnVid)[0], fun=fun)
        finally:
            if os.path.isfile(pathVidTMP0):
                os.remove(pathVidTMP0)
            if os.path.isfile(pathVidTMP1):
                os.remove(pathVidTMP1)
    else:
        PathVidToAllFramesNoFfmpeg_2603(pathVid, pathFldFrames, stamp=stamp, extImg=extImg, fnVidWE=os.path.splitext(fnVid)[0], fun=fun)
    return None
def PathVidToLength(pathVid):  # ref; 2000-01-01; lm:2025-06-01; lr:2026-10-12
    length = (PathVidToNOfFrames(pathVid) - 1) / PathVidToFPS(pathVid)  # IMP*: between the first and last frame
    return length
def PathVidToNOfFrames(pathVid):  # ref; 2000-01-01; lm:2025-06-01; lr:2026-10-12
    vid = OpenVideoOrFail_2504(pathVid)
    try:
        nOfFrames = vid.get(cv2.CAP_PROP_FRAME_COUNT)
        if not np.isfinite(nOfFrames) or nOfFrames <= 0:
            nOfFrames = 0
            while vid.read()[0]:
                nOfFrames += 1
        nOfFrames = int(np.round(nOfFrames))
        if nOfFrames <= 0:
            raise RuntimeError("Unexpected condition: failed to obtain number of frames: '{}'".format(pathVid))
    finally:
        vid.release()
    return nOfFrames
def PathVidToNcNr(pathVid):  # ref; 2000-01-01; lm:2025-06-01; lr:2026-10-12
    vid = OpenVideoOrFail_2504(pathVid)
    try:
        nc, nr = vid.get(cv2.CAP_PROP_FRAME_WIDTH), vid.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not np.isfinite(nc) or not np.isfinite(nr) or nc <= 0 or nr <= 0:
            raise RuntimeError("Unexpected condition: failed to obtain frame shape: '{}'".format(pathVid))
        nc, nr = [int(np.round(item)) for item in [nc, nr]]
    finally:
        vid.release()
    return nc, nr
def PdfAndZToPCRXYZ_2602(xUL, yUL, angle, xyLengthInC, xyLengthInR, ppm, z):  # ref; 2000-01-01; lm:2025-08-01; lr:2026-10-21
    if not np.all(np.isfinite([xUL, yUL, angle, xyLengthInC, xyLengthInR, ppm, z])):
        raise RuntimeError("Unexpected condition: non-finite input")
    if not (xyLengthInC > 0 and xyLengthInR > 0 and ppm > 0):
        raise RuntimeError("Unexpected condition: invalid xy lengths or ppm")
    xyLengthInC, xyLengthInR = [np.round(item * ppm) / ppm for item in [xyLengthInC, xyLengthInR]]
    nc, nr = [int(np.round(item * ppm)) + 1 for item in [xyLengthInC, xyLengthInR]]  # IMP*
    if nc < 2 or nr < 2:
        raise RuntimeError("Unexpected condition: nc or nr is less than 2")
    cs, rs = np.asarray([0, nc-1, nc-1, 0]).astype(int), np.asarray([0, 0, nr-1, nr-1]).astype(int)
    xs, ys, zs = [np.zeros(4) for _ in range(3)]
    e01x, e01y = +np.cos(angle), +np.sin(angle)  # angle=0 -> rightward
    e12x, e12y = +np.sin(angle), -np.cos(angle)  # angle=0 -> downward
    xs[0], ys[0], zs[0] = xUL, yUL, z
    xs[1], ys[1], zs[1] = xs[0] + xyLengthInC * e01x, ys[0] + xyLengthInC * e01y, z
    xs[2], ys[2], zs[2] = xs[1] + xyLengthInR * e12x, ys[1] + xyLengthInR * e12y, z
    xs[3], ys[3], zs[3] = xs[2] - xyLengthInC * e01x, ys[2] - xyLengthInC * e01y, z
    aux = np.sum((np.roll(xs, -1) - xs) * (np.roll(ys, -1) + ys))
    if aux <= 0.:
        raise RuntimeError("Unexpected condition: rectangle is not clockwise")
    return cs, rs, xs, ys, zs
def PhaseToPhasor_2604(phases):  # ref; 2000-01-01; lm:2025-11-01; lr:2026-10-13
    zs = np.exp(1j * phases)
    return zs
def PolylineToInnerHexagonalMesh_2506(polyline, d, margin=0., eps_xy=1.e-9):  # ref; 2000-01-01; lm:2026-10-14; lr:2026-10-14
    realNumberTypes = (int, float, np.integer, np.floating)
    if not all(isinstance(item, realNumberTypes) and not isinstance(item, (bool, np.bool_)) and np.isfinite(item) for item in [d, margin, eps_xy]) or not (d > 0 and margin >= 0 and eps_xy > 0):
        raise RuntimeError("Unexpected condition: invalid d, margin or eps_xy")    
    if margin > 0.:
        xsE, ysE = EnlargeClosedPolygon_2604(polyline['xs'], polyline['ys'], margin, eps_xy=eps_xy)
        polyline = {'xs': xsE, 'ys': ysE}
    xsC, ysC = CloudOfPointsToRectangle_2602(polyline['xs'], polyline['ys'])[:2]
    v01, v12 = [np.asarray([xsC[pos+1] - xsC[pos], ysC[pos+1] - ysC[pos]]) for pos in [0, 1]]
    l01, l12 = [np.sqrt(np.sum(item ** 2)) for item in [v01, v12]]
    if l01 <= 0. or l12 <= 0.:
        raise RuntimeError("Unexpected condition: rectangle is degenerate")
    e01, e12 = v01 / l01, v12 / l12
    j01, j12 = d, 2 * d * np.cos(np.pi / 6)  # WATCH OUT; 2 * d * cos(30); jump between indented rows
    n01, n12 = int(np.ceil(l01 / j01)) + 1, int(np.ceil(l12 / j12)) + 1
    iN01, iN12 = [item.ravel() for item in np.meshgrid(np.arange(n01), np.arange(n12), indexing='ij')]
    shifts = np.asarray([0., 0.5])[:, None]  # (2, 1): not indented, indented
    a01 = (iN01[None, :] + shifts) * j01  # (2, n01 * n12)
    a12 = (iN12[None, :] + shifts) * j12  # (2, n01 * n12)
    xsM = (xsC[0] + a01 * e01[0] + a12 * e12[0]).ravel()
    ysM = (ysC[0] + a01 * e01[1] + a12 * e12[1]).ravel()
    xsM, ysM = [np.asarray(item) for item in [xsM, ysM]]
    possI = CloudOfPointsToPossInsidePolyline_2508(xsM, ysM, polyline, eps_xy=eps_xy)
    xsM, ysM = [item[possI] for item in [xsM, ysM]]
    return xsM, ysM
def PolylineToInnerSquaredMesh_2506(polyline, d, margin=0., eps_xy=1.e-9):  # ref; 2000-01-01; lm:2026-10-14; lr:2026-10-14
    realNumberTypes = (int, float, np.integer, np.floating)
    if not all(isinstance(item, realNumberTypes) and not isinstance(item, (bool, np.bool_)) and np.isfinite(item) for item in [d, margin, eps_xy]) or not (d > 0 and margin >= 0 and eps_xy > 0):
        raise RuntimeError("Unexpected condition: invalid d, margin or eps_xy")    
    if margin > 0.:
        xsE, ysE = EnlargeClosedPolygon_2604(polyline['xs'], polyline['ys'], margin, eps_xy=eps_xy)
        polyline = {'xs': xsE, 'ys': ysE}
    xsC, ysC = CloudOfPointsToRectangle_2602(polyline['xs'], polyline['ys'])[:2]
    v01, v12 = [np.asarray([xsC[pos+1] - xsC[pos], ysC[pos+1] - ysC[pos]]) for pos in [0, 1]]
    l01, l12 = [np.sqrt(np.sum(item ** 2)) for item in [v01, v12]]
    if l01 <= 0. or l12 <= 0.:
        raise RuntimeError("Unexpected condition: rectangle is degenerate")
    e01, e12 = v01 / l01, v12 / l12
    j01, j12 = d, d
    n01, n12 = int(np.ceil(l01 / j01)) + 1, int(np.ceil(l12 / j12)) + 1
    iN01, iN12 = np.meshgrid(np.arange(n01), np.arange(n12), indexing='ij')
    xsM = (xsC[0] + iN01 * j01 * e01[0] + iN12 * j12 * e12[0]).ravel()
    ysM = (ysC[0] + iN01 * j01 * e01[1] + iN12 * j12 * e12[1]).ravel()
    xsM, ysM = [np.asarray(item) for item in [xsM, ysM]]
    possI = CloudOfPointsToPossInsidePolyline_2508(xsM, ysM, polyline, eps_xy=eps_xy)
    xsM, ysM = [item[possI] for item in [xsM, ysM]]
    return xsM, ysM
def Poss0AndPoss1InFind2DTransform_2504(n):  # ref; 2000-01-01; lm:2026-09-01; lr:2026-10-12
    if not (isinstance(n, (int, float, np.integer, np.floating)) and not isinstance(n, (bool, np.bool_)) and np.isfinite(n) and np.isclose(n, round(n), rtol=0., atol=1.e-6)):  # WATCH OUT: epsilon
        raise RuntimeError("Unexpected condition: invalid input n: must be an integer")
    n = int(round(n))
    if n < 0:
        raise RuntimeError("Unexpected condition: invalid input n: must not be negative")
    aux = np.arange(n)  # aux is array([], dtype=int64) if n == 0
    poss0 = 2 * aux + 0
    poss1 = 2 * aux + 1
    return poss0, poss1
def PrintDictionary_2506(theDictionary, margin=0, sB='*', doSort=False):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-10-12
    if not theDictionary:
        print("{:{}}{} <empty dictionary>".format('', margin, sB))
        return None
    length = max(max(len(str(key)) for key in theDictionary.keys()) + 5, 30)  # WATCH OUT: epsilon
    keys = list(theDictionary.keys())
    if doSort:
        keys = sorted(keys, key=lambda x: str(x).lower())
    for key in keys:
        print("{:{}}{} __{:_<{}} {}".format('', margin, sB, str(key), length, theDictionary[key]))
    return None
def RANSACPlane_2610(xs, ys, zs, errorC, pDesired=1-1.e-9, margin=0.5, max_iterations=np.inf):  # ref; 2000-01-01; lm:2025-05-01; lr:2026-10-10
    minNOfPoints = 3
    xs, ys, zs = [np.asarray(item, dtype=float) for item in [xs, ys, zs]]
    if not all(item.ndim == 1 and np.all(np.isfinite(item)) for item in [xs, ys, zs]):
        raise RuntimeError("Unexpected condition: invalid input xs/ys/zs")
    if not (len(xs) == len(ys) == len(zs) >= minNOfPoints):
        raise RuntimeError("Unexpected condition: invalid input xs/ys/zs")
    if not np.isfinite(margin) or not 0 <= margin < 1:
        raise RuntimeError("Unexpected condition: margin must be finite and within [0, 1)")
    if not np.isfinite(errorC) or errorC <= 0:
        raise RuntimeError("Unexpected condition: errorC must be finite and positive")
    if not np.isfinite(pDesired) or not 0 < pDesired < 1:
        raise RuntimeError("Unexpected condition: pDesired must be finite and within (0, 1)")
    if np.isnan(max_iterations) or max_iterations < 1 or (np.isfinite(max_iterations) and not float(max_iterations).is_integer()):
        raise RuntimeError("Unexpected condition: max_iterations must be a positive integer or infinity")
    A, b = np.column_stack((xs, ys, np.ones(len(xs)))), zs
    iForRANSAC, nForRANSAC, possG = 0, max_iterations, []
    while iForRANSAC < nForRANSAC:
        possH = np.random.choice(range(len(xs)), size=3, replace=False)
        AH, bH = A[possH, :], b[possH]
        iForRANSAC += 1
        try:
            sol, _, rank, _ = np.linalg.lstsq(AH, bH, rcond=None)
            if rank < minNOfPoints:
                continue            
            errors = np.abs(A @ sol - b)
        except Exception:
            continue
        possGH = np.where(errors <= errorC)[0]
        if len(possGH) > len(possG):
            possG = possGH
            pOutlier = 1 - len(possG) / len(xs) + margin * len(possG) / len(xs)  # margin in [0, 1), the higher the safer
            nForRANSAC = min(max_iterations, NForRANSAC(pOutlier, pDesired, minNOfPoints))
        if len(possG) == len(xs):
            break
    if len(possG) < minNOfPoints:
        raise RuntimeError("Unexpected condition: failed to find enough inliers")   # IMP*: minNOfPoints = 3
    A, b = A[possG, :], b[possG]
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < minNOfPoints:
        raise RuntimeError("Unexpected condition: inliers do not define a unique plane")
    px, py, pl = sol
    return px, py, pl, possG
def REarth_2410():  # ref; 2000-01-01; lm:2024-12-01; lr:2026-10-10
    rEarth = 6.371e+6
    return rEarth
def RMSE1D_2506(xs, xsR):  # ref; 2000-01-01; lm:2025-04-01; lr:2026-10-10
    xs, xsR = [np.asarray(item, dtype=float) for item in [xs, xsR]]
    if xs.shape != xsR.shape:
        raise RuntimeError("Unexpected condition: xs and xsR must have the same shape")
    rmse = np.sqrt(np.mean((xs - xsR) ** 2))
    return float(rmse)
def ReadCalTxt_2410(pathCalTxt, rangeC):  # ref; GitHub; 2000-01-01; lm:2026-08-01; lr:2026-10-12
    if not (isinstance(pathCalTxt, str) and os.path.isfile(pathCalTxt)) or os.path.getsize(pathCalTxt) == 0:
        raise RuntimeError("Unexpected condition: file not found or empty: '{}'".format(pathCalTxt))
    if rangeC not in ['close', 'long']:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    lenAllVar = {'close': 14, 'long': 8}[rangeC]
    try:
        data = np.loadtxt(pathCalTxt, usecols=0, dtype=float, ndmin=1)
    except (OSError, TypeError, ValueError):
        raise RuntimeError("Unexpected condition: failed to read '{}'".format(pathCalTxt))
    if len(data) < lenAllVar + 3:
        raise RuntimeError("Unexpected condition: invalid input file: {}".format(pathCalTxt))
    if not np.all(np.isfinite(data[:lenAllVar+3])):
        raise RuntimeError("Unexpected condition: invalid input file: data must be finite")
    allVar, nc, nr, errorT = data[:lenAllVar], data[lenAllVar], data[lenAllVar+1], data[lenAllVar+2]
    if not all(np.isclose(item, round(item), rtol=0, atol=1.e-6) for item in [nc, nr]):  # WATCH OUT: epsilon
        raise RuntimeError("Unexpected condition: invalid nc and/or nr: must be integers")
    nc, nr = [int(round(item)) for item in [nc, nr]]
    if not (nc > 0 and nr > 0):
        raise RuntimeError("Unexpected condition: invalid nc and/or nr: must be positive")
    if errorT < 0:
        raise RuntimeError("Unexpected condition: invalid input file: errorT must not be negative")
    return allVar, nc, nr, errorT
def ReadPCRXYZTxt_2602(pathFl):  # ref; 2000-01-01; lm:2026-05-01; lr:2026-10-18
    if not os.path.isfile(pathFl):
        raise RuntimeError("Unexpected condition: file not found: '{}'".format(pathFl))
    try:
        dataTMP = np.loadtxt(pathFl, usecols=range(5), dtype=float, ndmin=2)
    except (OSError, ValueError) as eTMP:
        raise RuntimeError("Unexpected condition: failed to read '{}': {}".format(pathFl, eTMP))
    if not (np.all(np.isfinite(dataTMP)) and dataTMP.shape[0] == 4):
        raise RuntimeError("Unexpected condition: invalid number of points or non-finite values in '{}'".format(pathFl))
    cs, rs, xs, ys, zs = [dataTMP[:, item] for item in range(5)]  # (n=4,)
    if not (np.allclose(cs, np.round(cs), rtol=0., atol=1.e-6) and np.allclose(rs, np.round(rs), rtol=0., atol=1.e-6)):
        raise RuntimeError("Unexpected condition: invalid c/r values in '{}'".format(pathFl))
    cs, rs = [np.round(item).astype(int) for item in [cs, rs]]
    cs, rs, xs, ys, zs = SortPCRXYZ_2603(cs, rs, xs, ys, zs)
    CheckPCRXYZ_2604(cs, rs, xs, ys, zs)
    return cs, rs, xs, ys, zs
def ReadPdfTxt_2410(pathFl):  # ref; 2000-01-01; lm:2025-08-01; lr:2026-10-18
    if not isinstance(pathFl, str) or pathFl == '':
        raise RuntimeError("Unexpected condition: file not found: '{}'".format(pathFl))
    try:
        data = np.loadtxt(pathFl, usecols=0, dtype=float, ndmin=1)
    except (OSError, ValueError) as eTMP:
        raise RuntimeError("Unexpected condition: failed to read '{}': {}".format(pathFl, eTMP)) from eTMP
    if len(data) < 6 or not np.all(np.isfinite(data[:6])):
        raise RuntimeError("Unexpected condition: invalid or non-finite PDF parameters in '{}'".format(pathFl))
    xUL, yUL, angleInDegrees, xyLengthInC, xyLengthInR, ppm = data[:6]
    angle = angleInDegrees * np.pi / 180  # IMP*: angle in radians
    if xyLengthInC <= 0 or xyLengthInR <= 0 or ppm <= 0:
        raise RuntimeError("Unexpected condition: invalid xy lengths or ppm in '{}'".format(pathFl))
    xyLengthInC, xyLengthInR = [np.round(item * ppm) / ppm for item in [xyLengthInC, xyLengthInR]]  # IMP*: xyLengthInC and xyLengthInR are multiples of 1/ppm
    if not (xyLengthInC > 0 and xyLengthInR > 0):
        raise RuntimeError("Unexpected condition: PDF dimensions become zero after rounding in '{}'".format(pathFl))
    return xUL, yUL, angle, xyLengthInC, xyLengthInR, ppm
def RecomputeFPS_2601(fpsGoal, fpsAvailable, doRound=True):  # 2000-01-01; lm:2025-01-10; lr:2026-10-11
    if not np.isfinite(fpsGoal) or not np.isfinite(fpsAvailable) or fpsAvailable <= 0:
        raise RuntimeError("Unexpected condition: invalid input fps")
    if not (0 < fpsGoal < fpsAvailable):  # IMP*
        fps = fpsAvailable
    else:
        factor = fpsAvailable / fpsGoal  # IMP*: factor > 1.
        factor = int(np.round(factor)) if doRound else int(np.floor(factor))  # IMP*: integer
        fps = fpsAvailable / factor  # IMP*: float close to fpsGoal and so that fpsAvailable / fps = factor is integer
    return fps
def RmTreeSure_2604(pathFld, wait=0.01, nTries=20, waitMax=30.):  # 2000-01-01; lm:2026-12-23; lr:2026-12-23
    if not isinstance(pathFld, str):
        raise RuntimeError("Unexpected condition: invalid input pathFld: must be a string")
    realNumberTypes = (int, float, np.integer, np.floating)
    if not all(isinstance(item, realNumberTypes) and not isinstance(item, (bool, np.bool_)) and np.isfinite(item) and item > 0 for item in [wait, waitMax]):
        raise RuntimeError("Unexpected condition: invalid input wait or waitMax: must be positive finite numbers")
    if not (isinstance(nTries, (int, np.integer)) and not isinstance(nTries, (bool, np.bool_)) and nTries >= 1):
        raise RuntimeError("Unexpected condition: invalid input nTries: must be an integer >= 1")
    errnosRetry = (errno.ENOTEMPTY, errno.EEXIST, errno.EBUSY, errno.ESTALE)
    if not os.path.lexists(pathFld) or os.path.islink(pathFld) or not os.path.isdir(pathFld):
        return None
    for iTry in range(nTries):
        for root, flds, fns in os.walk(pathFld, topdown=False):
            for fn in fns:
                pathFn = os.path.join(root, fn)
                try:
                    os.remove(pathFn)
                except FileNotFoundError:
                    pass
                except OSError as eTMP:
                    if eTMP.errno not in errnosRetry:
                        raise RuntimeError("Unexpected condition: failed to remove '{}': {}".format(pathFn, eTMP))
            for fld in flds:
                pathFldH = os.path.join(root, fld)
                try:
                    if os.path.islink(pathFldH):
                        os.remove(pathFldH)
                    else:
                        os.rmdir(pathFldH)
                except FileNotFoundError:
                    pass
                except OSError as eTMP:
                    if eTMP.errno not in errnosRetry:
                        raise RuntimeError("Unexpected condition: failed to remove '{}': {}".format(pathFldH, eTMP))
        try:
            os.rmdir(pathFld)
            return None
        except FileNotFoundError:
            return None
        except OSError as eTMP:
            if eTMP.errno not in errnosRetry:
                raise RuntimeError("Unexpected condition: failed to remove '{}': {}".format(pathFld, eTMP))
        if iTry < nTries - 1:
            time.sleep(min(wait * 2 ** iTry, waitMax))
    leftovers = [os.path.relpath(os.path.join(root, fn), pathFld) for root, _, fns in os.walk(pathFld) for fn in fns]
    raise RuntimeError("Unexpected condition: failed to remove '{}' after {} tries; {} leftover files".format(pathFld, nTries, len(leftovers)))
    return None
def SmoothPhasesRectangleFourier_2602(phases, kmaxpxl):  # ref; 2000-01-01; lm:2025-11-01; lr:2026-10-13
    if not (isinstance(phases, np.ndarray) and phases.ndim == 2 and phases.size > 0 and np.issubdtype(phases.dtype, np.floating) and np.all(np.isfinite(phases))):
        raise RuntimeError("Unexpected condition: invalid phases: must be a nonempty finite 2D float-ndarray")
    if not (np.isfinite(kmaxpxl) and kmaxpxl > 0):
        raise RuntimeError("Unexpected condition: invalid kmaxpxl: must be finite and positive")
    nr, nc = phases.shape
    zs = PhaseToPhasor_2604(phases)
    kcs, krs = [np.fft.fftshift(np.fft.fftfreq(item, d=1.0)) * 2 * np.pi for item in [nc, nr]]
    mkcs, mkrs = np.meshgrid(kcs, krs)  # (nr, nc)-ndarrays so that mkcs[i, :] = kcs and mkrs[:, j] = krs
    FFTs_zs = np.fft.fftshift(np.fft.fft2(zs))
    mask = np.hypot(mkcs, mkrs) <= kmaxpxl
    FFTs_zsF = FFTs_zs * mask
    zsF = np.fft.ifft2(np.fft.ifftshift(FFTs_zsF))
    phasesF = np.angle(zsF)
    return phasesF
def SortPCRXYZ_2603(cs, rs, xs, ys, zs):  # ref; 2000-01-01; lm:2025-07-01; lr:2026-10-12
    cs, rs, xs, ys, zs = [np.asarray(item, dtype=float) for item in [cs, rs, xs, ys, zs]]
    if not (cs.shape == rs.shape == xs.shape == ys.shape == zs.shape and cs.ndim == 1 and cs.size == 4):
        raise RuntimeError("Unexpected condition: invalid cs/rs/xs/ys/zs values: shape must be (4,)")
    if not all(np.all(np.isfinite(item)) for item in [cs, rs, xs, ys, zs]):
        raise RuntimeError("Unexpected condition: invalid cs/rs/xs/ys/zs values: non-finite values detected")
    if not (np.allclose(cs, np.round(cs), rtol=0., atol=1.e-6) and np.allclose(rs, np.round(rs), rtol=0., atol=1.e-6)):
        raise RuntimeError("Unexpected condition: invalid cs/rs values: not close to integers")
    cs, rs = np.round(cs).astype(int), np.round(rs).astype(int)
    csS, rsS, xsS, ysS, zsS = [np.empty(4, dtype=float) for _ in range(5)]
    seen = np.zeros(4, dtype=bool)
    for pos0 in range(4):
        if cs[pos0] == 0 and rs[pos0] == 0:
            pos1 = 0
        elif cs[pos0] > 0 and rs[pos0] == 0:
            pos1 = 1
        elif cs[pos0] > 0 and rs[pos0] > 0:
            pos1 = 2
        elif cs[pos0] == 0 and rs[pos0] > 0:
            pos1 = 3
        else:
            raise RuntimeError("Unexpected condition: invalid cs/rs values: invalid corner detected")
        if seen[pos1]:
            raise RuntimeError("Unexpected condition: invalid cs/rs values: duplicated corner detected")
        csS[pos1], rsS[pos1], xsS[pos1], ysS[pos1], zsS[pos1] = cs[pos0], rs[pos0], xs[pos0], ys[pos0], zs[pos0]
        seen[pos1] = True
    cs, rs, xs, ys, zs = csS, rsS, xsS, ysS, zsS
    cs, rs = cs.astype(int), rs.astype(int)
    return cs, rs, xs, ys, zs
def THToLOneStep_2602(T, h, g):  # ref; 2000-01-01; lm:2022-07-01; lr:2026-10-10
    T, h, g = [np.asarray(item, dtype=float) for item in [T, h, g]]
    if not np.all(T > 0):
        raise RuntimeError("Unexpected condition: invalid T: must be > 0")
    if not np.all(h > 0):
        raise RuntimeError("Unexpected condition: invalid h: must be > 0")
    if not np.all(g > 0):
        raise RuntimeError("Unexpected condition: invalid g: must be > 0")
    w = 2 * np.pi / T
    kappa = w ** 2 * h / g
    mu = KappaToMuOneStep_2602(kappa)
    k = mu / h
    L = 2 * np.pi / k
    return L
def UDaVDaToUUaVUaAux_2410(uDas, vDas, uUas, vUas, dDtrVar, rangeC):  # ref; 2000-01-01; lm:2025-04-01; lr:2026-10-13
    uDasN, vDasN = UUaVUaToUDaVDa_2410(uUas, vUas, dDtrVar, rangeC)[:2]  # WATCH OUT: all positions; distorted from the current undistorted
    uerrors, verrors = uDas - uDasN, vDas - vDasN  # IMP*: direction
    errors = np.hypot(uerrors, verrors)
    aux1s = uUas ** 2 + vUas ** 2
    aux1suUa = 2 * uUas
    aux1svUa = 2 * vUas
    aux2s = 1 + dDtrVar['k1a'] * aux1s + dDtrVar['k2a'] * aux1s ** 2
    aux2suUa = dDtrVar['k1a'] * aux1suUa + dDtrVar['k2a'] * 2 * aux1s * aux1suUa
    aux2svUa = dDtrVar['k1a'] * aux1svUa + dDtrVar['k2a'] * 2 * aux1s * aux1svUa
    aux3suUa = 2 * vUas
    aux3svUa = 2 * uUas
    aux4suUa = aux1suUa + 4 * uUas
    aux4svUa = aux1svUa
    aux5suUa = aux1suUa
    aux5svUa = aux1svUa + 4 * vUas
    JuUauUas = aux2s + uUas * aux2suUa + dDtrVar['p2a'] * aux4suUa + dDtrVar['p1a'] * aux3suUa
    JuUavUas = uUas * aux2svUa + dDtrVar['p2a'] * aux4svUa + dDtrVar['p1a'] * aux3svUa
    JvUauUas = vUas * aux2suUa + dDtrVar['p1a'] * aux5suUa + dDtrVar['p2a'] * aux3suUa
    JvUavUas = aux2s + vUas * aux2svUa + dDtrVar['p1a'] * aux5svUa + dDtrVar['p2a'] * aux3svUa
    dens = JuUauUas * JvUavUas - JuUavUas * JvUauUas
    dens = ClipWithSign(dens, 1.e-12, np.inf)  # WATCH OUT: epsilon
    duUas = (+JvUavUas * uerrors - JuUavUas * verrors) / dens
    dvUas = (-JvUauUas * uerrors + JuUauUas * verrors) / dens
    return duUas, dvUas, errors
def UDaVDaToUUaVUaParabolicDistortion_2410(uDas, vDas, k1a, rtrnPossG=False):  # undistort; Cardano; 2000-01-01; lm:2025-03-01; lr:2026-10-10
    if not isinstance(rtrnPossG, bool):
        raise RuntimeError("Unexpected condition: invalid rtrnPossG '{}': must be a boolean".format(rtrnPossG))
    uDas, vDas = [np.asarray(item, dtype=float) for item in [uDas, vDas]]
    if uDas.shape != vDas.shape:
        raise RuntimeError("Unexpected condition: 'uDas' and 'vDas' must have the same shape")    
    if uDas.ndim != 1:
        raise RuntimeError("Unexpected condition: uDas and vDas must be 1D arrays")
    xiDs = k1a * (uDas ** 2 + vDas ** 2)
    xiUs, possG = XiDToXiUCubicEquation_2410(xiDs, rtrnPossG=rtrnPossG)
    den = ClipWithSign(1 + xiUs, 1.e-12, np.inf)  # WATCH OUT: epsilon
    uUas, vUas = [item / den for item in [uDas, vDas]]
    return uUas, vUas, possG
def UDaVDaToUUaVUa_2410(uDas, vDas, dDtrVar, rangeC, rtrnPossG=False):  # ref; undistort; potentially expensive; 2000-01-01; lm:2026-10-13; lr:2026-10-13
    uDas, vDas = [np.asarray(item, dtype=float) for item in [uDas, vDas]]
    if not (uDas.ndim == 1 and uDas.shape == vDas.shape and np.all(np.isfinite(uDas)) and np.all(np.isfinite(vDas))):  # WATCH OUT: here, finite
        raise RuntimeError("Unexpected condition: invalid uDas/vDas: must be finite 1D arrays of the same shape")
    if rangeC == 'long':
        possG = np.arange(uDas.size) if rtrnPossG else np.asarray([], dtype=int)
        return uDas.copy(), vDas.copy(), possG  # IMP*: copies, so the caller's arrays are never aliased
    elif rangeC == 'close':
        if uDas.size == 0:
            return uDas.copy(), vDas.copy(), np.asarray([], dtype=int)
        uUas, vUas, possG = UDaVDaToUUaVUaParabolicDistortion_2410(uDas, vDas, dDtrVar['k1a'], rtrnPossG=rtrnPossG)
        uUas, vUas = np.array(uUas, dtype=float, copy=True), np.array(vUas, dtype=float, copy=True)  # IMP*: own copies; they are modified in place below
        if np.allclose([dDtrVar['k2a'], dDtrVar['p1a'], dDtrVar['p2a']], 0, atol=1.e-9):  # WATCH OUT: epsilon
            return uUas, vUas, possG
        maxIters, tolConv, factDiv = 50, 1.e-9, 4.  # WATCH OUT: epsilon
        hasConverged, errorsPrev = np.zeros(uDas.size, dtype=bool), np.full(uDas.size, np.inf)
        possA = np.where(np.isfinite(uUas) & np.isfinite(vUas))[0]  # active points
        for counter in range(maxIters + 1):  # IMP*: the last pass only checks convergence, it does not step
            if possA.size == 0:
                break
            duA, dvA, errorsA = UDaVDaToUUaVUaAux_2410(uDas[possA], vDas[possA], uUas[possA], vUas[possA], dDtrVar, rangeC)
            isConvA = errorsA < tolConv  # NaN -> False
            hasConverged[possA[isConvA]] = True
            isBadA = ~isConvA & (~np.isfinite(duA) | ~np.isfinite(dvA) | ~np.isfinite(errorsA) | (errorsA > factDiv * errorsPrev[possA]))
            uUas[possA[isBadA]], vUas[possA[isBadA]] = np.nan, np.nan
            isKeepA = ~isConvA & ~isBadA
            possA, duA, dvA, errorsA = possA[isKeepA], duA[isKeepA], dvA[isKeepA], errorsA[isKeepA]
            if counter == maxIters or possA.size == 0:
                break
            uUas[possA], vUas[possA], errorsPrev[possA] = uUas[possA] + duA, vUas[possA] + dvA, errorsA
        uUas[~hasConverged], vUas[~hasConverged] = np.nan, np.nan
        if rtrnPossG:  # WATCH OUT: necessarily different than for parabolic: now it includes something like the solution xiU < -4/3; handles np.nan
            uDasR, vDasR = UUaVUaToUDaVDa_2410(uUas, vUas, dDtrVar, rangeC)[:2]  # WATCH OUT: all positions
            possG = np.where(np.hypot(uDasR - uDas, vDasR - vDas) < 1.e-6)[0]  # WATCH OUT: epsilon; this is also a check
        else:
            possG = np.asarray([], dtype=int)
    else:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    return uUas, vUas, possG
def UUaVUaToUDaVDaParabolicDistortion_2410(uUas, vUas, k1a, rtrnPossG=False, doCheck=False):  # distort; 2000-01-01; lm:2025-03-01; lr:2026-10-10
    if not isinstance(rtrnPossG, bool) or not isinstance(doCheck, bool):
        raise RuntimeError("Unexpected condition: invalid rtrnPossG '{}' or 'doCheck '{}': must be a boolean".format(rtrnPossG, doCheck))
    uUas, vUas = [np.asarray(item, dtype=float) for item in [uUas, vUas]]
    if uUas.shape != vUas.shape:
        raise RuntimeError("Unexpected condition: 'uUas' and 'vUas' must have the same shape")
    if uUas.ndim != 1:
        raise RuntimeError("Unexpected condition: uUas and vUas must be 1D arrays")
    xiUs = k1a * (uUas ** 2 + vUas ** 2)
    uDas, vDas = [item * (1 + xiUs) for item in [uUas, vUas]]
    xiDs, possG = XiUToXiDCubicEquation_2410(xiUs, rtrnPossG=rtrnPossG)
    if doCheck and not np.allclose(xiDs, k1a * (uDas ** 2 + vDas ** 2)):
        raise RuntimeError("Unexpected condition: parabolic distortion check failed for k1a '{}'".format(k1a))
    return uDas, vDas, possG
def UUaVUaToUDaVDa_2410(uUas, vUas, dDtrVar, rangeC, rtrnPossG=False):  # ref; distort; 2000-01-01; lm:2026-10-13; lr:2026-10-13
    uUas, vUas = [np.asarray(item, dtype=float) for item in [uUas, vUas]]
    if not (uUas.ndim == 1 and uUas.shape == vUas.shape):
        raise RuntimeError("Unexpected condition: invalid uUas/vUas: must be 1D arrays of the same shape")
    if rangeC == 'long':
        possG = np.arange(uUas.size) if rtrnPossG else np.asarray([], dtype=int)
        return uUas, vUas, possG
    elif rangeC == 'close':
        if np.allclose([dDtrVar['k2a'], dDtrVar['p1a'], dDtrVar['p2a']], 0, atol=1.e-9):  # WATCH OUT: epsilon
            uDas, vDas, possG = UUaVUaToUDaVDaParabolicDistortion_2410(uUas, vUas, dDtrVar['k1a'], rtrnPossG=rtrnPossG)
            return uDas, vDas, possG
        aux1s = uUas ** 2 + vUas ** 2  # = dUas**2 = d_{U*}**2
        aux2s = 1 + dDtrVar['k1a'] * aux1s + dDtrVar['k2a'] * aux1s ** 2
        aux3s = 2 * uUas * vUas
        aux4s = aux1s + 2 * uUas ** 2
        aux5s = aux1s + 2 * vUas ** 2
        uDas = uUas * aux2s + dDtrVar['p2a'] * aux4s + dDtrVar['p1a'] * aux3s
        vDas = vUas * aux2s + dDtrVar['p1a'] * aux5s + dDtrVar['p2a'] * aux3s
        if rtrnPossG:  # WATCH OUT: necessarily different than for parabolic: now it includes something like the solution xiU < -4/3
            possF = np.where(np.isfinite(uDas) & np.isfinite(vDas))[0]
            possG = np.asarray([], dtype=int)
            if possF.size > 0:
                uUasR, vUasR = UDaVDaToUUaVUa_2410(uDas[possF], vDas[possF], dDtrVar, rangeC)[:2]
                possG = possF[np.hypot(uUasR - uUas[possF], vUasR - vUas[possF]) < 1.e-6]
        else:
            possG = np.asarray([], dtype=int)
    else:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    return uDas, vDas, possG
def UaVaToCR_2410(uas, vas, dCaSVar, rangeC):  # ref; 2000-01-01; lm:2025-01-01; lr:2026-10-13
    uas, vas = [np.asarray(item, dtype=float) for item in [uas, vas]]
    if uas.shape != vas.shape:
        raise RuntimeError("Unexpected condition: invalid input uas or vas: must have the same shape")
    if rangeC == 'close':
        scaleC, scaleR = dCaSVar['sca'], dCaSVar['sra']
    elif rangeC == 'long':
        scaleC, scaleR = dCaSVar['sc'], dCaSVar['sr']
    else:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    signC = -1 if scaleC < 0 else 1  # zero -> +1
    signR = -1 if scaleR < 0 else 1  # zero -> +1
    scaleC = signC * max(abs(scaleC), 1.e-12)  # WATCH OUT: epsilon; as in ClipWithSign
    scaleR = signR * max(abs(scaleR), 1.e-12)  # WATCH OUT: epsilon; as in ClipWithSign
    cs = uas / scaleC + dCaSVar['oc']
    rs = vas / scaleR + dCaSVar['or']
    return cs, rs
def UnitVectors_2502(dAngVar, doCheck=False):  # ref; 2000-01-01; lm:2024-12-01; lr:2026-10-10
    if not isinstance(dAngVar, dict) or not all(key in dAngVar for key in ('ph', 'sg', 'ta')):
        raise RuntimeError("Unexpected condition: invalid input dAngVar: must be a dictionary containing ph, sg and ta")
    if not all(isinstance(dAngVar[key], (int, float, np.integer, np.floating)) and not isinstance(dAngVar[key], (bool, np.bool_)) and np.isfinite(dAngVar[key]) for key in ('ph', 'sg', 'ta')):
        raise RuntimeError("Unexpected condition: invalid input dAngVar: angles must be finite numbers")
    if not isinstance(doCheck, (bool, np.bool_)):
        raise RuntimeError("Unexpected condition: invalid input doCheck: must be a boolean")
    sph, cph = np.sin(dAngVar['ph']), np.cos(dAngVar['ph'])
    ssg, csg = np.sin(dAngVar['sg']), np.cos(dAngVar['sg'])
    sta, cta = np.sin(dAngVar['ta']), np.cos(dAngVar['ta'])
    eux = +csg * cph - ssg * sph * cta
    euy = -csg * sph - ssg * cph * cta
    euz = -ssg * sta
    eu = np.asarray([eux, euy, euz])
    evx = -ssg * cph - csg * sph * cta
    evy = +ssg * sph - csg * cph * cta
    evz = -csg * sta
    ev = np.asarray([evx, evy, evz])
    efx = +sph * sta
    efy = +cph * sta
    efz = -cta
    ef = np.asarray([efx, efy, efz])
    if doCheck:
        R = np.asarray([eu, ev, ef])
        if not (np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)):
            raise RuntimeError("Unexpected condition: unit vectors not orthonormal or not positively oriented")
    return eu, ev, ef
def VidToVidModified_2601(pathVid0, pathVid1, fps=0., doRound=True, scl=1., t0InSeconds=0., t1InSeconds=np.inf, overwrite=False):  # ref; 2000-01-01; lm:2025-10-01; lr:2026-10-21
    if not (np.isfinite(fps) and fps >= 0):
        raise RuntimeError("Unexpected condition: fps must be finite and non-negative")
    if not (np.isfinite(scl) and scl > 0):
        raise RuntimeError("Unexpected condition: scl must be finite and positive")
    scl = min(scl, 1.)
    if not (np.isfinite(t0InSeconds) and t0InSeconds >= 0 and not np.isnan(t1InSeconds) and t0InSeconds < t1InSeconds):
        raise RuntimeError("Unexpected condition: invalid time interval")
    if pathVid1 == pathVid0:
        raise RuntimeError("Unexpected condition: pathVid0 and pathVid1 must be different")
    pathFld0, fnVid0 = os.path.split(pathVid0)
    pathFld1, fnVid1 = os.path.split(pathVid1)
    os.makedirs(pathFld1, exist_ok=True)
    if os.path.exists(pathVid1) and not overwrite:
        return None
    (nc0, nr0), fps0, nOfFrames0 = PathVidToNcNr(pathVid0), PathVidToFPS(pathVid0), PathVidToNOfFrames(pathVid0)
    t0InSeconds0, t1InSeconds0 = 0, (nOfFrames0 - 1) / fps0  # IMP*: between the first and last frame
    fnVidTMP = '000_{}{}'.format(''.join(random.choices(string.ascii_letters, k=20)), os.path.splitext(fnVid1)[1])
    pathVidTMP = os.path.join(pathFld0, fnVidTMP)  # IMP*: we always run in pathFld0
    if os.path.exists(pathVidTMP):  # would be a miracle
        os.remove(pathVidTMP)
    fnAux = '{}_aux{}'.format(os.path.splitext(fnVidTMP)[0], os.path.splitext(fnVidTMP)[1])
    pathAux = os.path.join(pathFld0, fnAux)
    try:
        fps1 = RecomputeFPS_2601(fps, fps0, doRound=doRound)  # fps1 = fps0 if fps = 0
        if np.isclose(fps0, fps1):
            shutil.copy2(pathVid0, pathVidTMP)  # IMP*: initialize pathVidTMP
        else:
            cmd = ['ffmpeg', '-y', '-i', fnVid0, '-filter:v', 'fps=fps={:.8f}'.format(fps1), fnVidTMP]
            subprocess.run(cmd, cwd=pathFld0, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        if not os.path.exists(pathVidTMP):
            raise RuntimeError("Unexpected condition: failed to change fps: '{}'".format(pathVid0))
        t0InSeconds1, t1InSeconds1 = max(t0InSeconds, t0InSeconds0), min(t1InSeconds, t1InSeconds0)
        if not (np.isclose(t0InSeconds0, t0InSeconds1) and np.isclose(t1InSeconds0, t1InSeconds1)):
            lengthInSeconds = t1InSeconds1 - t0InSeconds1
            if lengthInSeconds <= 0:
                raise RuntimeError("Unexpected condition: failed to change time window: '{}'".format(pathVid0))
            cmd = ['ffmpeg', '-y', '-ss', '{:.6f}'.format(t0InSeconds1), '-i', fnVidTMP, '-t', '{:.6f}'.format(lengthInSeconds), fnAux]
            subprocess.run(cmd, cwd=pathFld0, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            os.remove(pathVidTMP)
            os.rename(pathAux, pathVidTMP)
        if not os.path.exists(pathVidTMP):
            raise RuntimeError("Unexpected condition: failed to change time window: '{}'".format(pathVid0))
        nc1, nr1 = int(np.round(scl * nc0)), int(np.round(scl * nr0))
        if not (np.isclose(nc0, nc1) and np.isclose(nr0, nr1)):
            nc1, nr1 = [max(2, 2 * int(item // 2)) for item in [nc1, nr1]]  # IMP*: nc1 and nr1 must be even
            cmd = ['ffmpeg', '-y', '-i', fnVidTMP, '-vf', 'scale={}:{}'.format(nc1, nr1), '-c:v', 'libx264', '-crf', '23', '-preset', 'veryfast', fnAux]
            subprocess.run(cmd, cwd=pathFld0, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            os.remove(pathVidTMP)
            os.rename(pathAux, pathVidTMP)
        if not os.path.exists(pathVidTMP):
            raise RuntimeError("Unexpected condition: failed to change resolution: '{}'".format(pathVid0))
        pathVidOutTMP = '{}.tmp{}'.format(pathVid1, os.path.splitext(pathVid1)[1])
        try:
            shutil.copy2(pathVidTMP, pathVidOutTMP)
            os.replace(pathVidOutTMP, pathVid1)
        finally:
            if os.path.exists(pathVidOutTMP):
                os.remove(pathVidOutTMP)
    finally:  # remove pathVidTMP and pathAux
        if os.path.exists(pathVidTMP):
            os.remove(pathVidTMP)
        if os.path.exists(pathAux):
            os.remove(pathAux)
    return None
def WGHToKOneStep_2610(w, g, h):  # ref; 2000-01-01; lm:2026-04-01; lr:2026-10-13
    kappa = WGHToKappa_2610(w, g, h)
    mu = KappaToMuOneStep_2602(kappa)
    k = mu / np.asarray(h, dtype=float)
    return k
def WGHToKappa_2610(w, g, h): # ref; 2000-01-01; lm:2023-11-01; lr:2026-10-13
    w, g, h = [np.asarray(item, dtype=float) for item in [w, g, h]]
    if not all(np.all(np.isfinite(item) & (item > 0)) for item in [w, g, h]):
        raise RuntimeError("Unexpected condition: w, g and h must be finite and positive")
    kappa = w ** 2 * h / g
    return kappa
def WritePCRXYZTxt_2602(pathFl, cs, rs, xs, ys, zs):  # ref; 2000-01-01; lm:2026-05-01; lr:2026-10-18
    if not all(np.all(np.isfinite(item)) for item in [cs, rs, xs, ys, zs]):
        raise RuntimeError("Unexpected condition: non-finite PCRXYZ values")
    if not (len(cs) == len(rs) == len(xs) == len(ys) == len(zs) == 4):
        raise RuntimeError("Unexpected condition: expected cs, rs, xs, ys and zs to have length 4")
    if not (np.allclose(cs, np.round(cs), rtol=0., atol=1.e-6) and np.allclose(rs, np.round(rs), rtol=0., atol=1.e-6)):
        raise RuntimeError("Unexpected condition: invalid c/r values")
    cs, rs = [np.round(item).astype(int) for item in [cs, rs]]
    cs, rs, xs, ys, zs = SortPCRXYZ_2603(cs, rs, xs, ys, zs)
    CheckPCRXYZ_2604(cs, rs, xs, ys, zs)
    pathFld = os.path.dirname(pathFl)
    if pathFld:
        os.makedirs(pathFld, exist_ok=True)
    with open(pathFl, 'w') as fileout:
        for pos in range(4):
            fileout.write('{:12d} {:12d} {:21.9f} {:21.9f} {:21.9f}\n'.format(cs[pos], rs[pos], xs[pos], ys[pos], zs[pos]))  # IMP*: formatting
    return None
def X2DMD_2601(X, rank, dt, Tmin, Tmax, varmin):  # ref; 2000-01-01; lm:2026-03-01; lr:2026-11-03
    if not (isinstance(X, np.ndarray) and X.ndim == 2 and min(X.shape) > 0 and X.shape[1] >= 2 and np.issubdtype(X.dtype, np.number) and np.all(np.isfinite(X))):
        raise RuntimeError("Unexpected condition: invalid X: must be a nonempty finite 2D numeric-ndarray with at least 2 time samples")
    if not (isinstance(rank, (int, np.integer)) and not isinstance(rank, (bool, np.bool_)) and rank > 0):
        raise RuntimeError("Unexpected condition: invalid rank: must be a positive integer")
    if not (np.isfinite(dt) and np.isfinite(Tmin) and np.isfinite(Tmax) and np.isfinite(varmin) and dt > 0 and Tmin >= 0 and Tmax > Tmin and varmin >= 0):
        raise RuntimeError("Unexpected condition: invalid dt, Tmin, Tmax or varmin")
    X = X - np.mean(X, axis=1, keepdims=True)  # IMP*: demean not "in-place"
    X_norm2 = np.linalg.norm(X, 'fro') ** 2
    if X_norm2 < 1.e-12:  # WATCH OUT: epsilon
        return np.asarray([]), [], [], np.asarray([])
    X0, X1 = X[:, :-1], X[:, 1:]
    try:
        U, S, VH = np.linalg.svd(X0, full_matrices=False)
    except np.linalg.LinAlgError:
        return np.asarray([]), [], [], np.asarray([])
    rank = min(rank, len([item for item in S if item > 1e-12]))
    if rank == 0:
        return np.asarray([]), [], [], np.asarray([])
    U, S, VH = U[:, :rank], S[:rank], VH[:rank, :]
    UH, V = [np.conj(np.transpose(item)) for item in [U, VH]]
    Sinv = np.diag(1 / S)  # IMP*: np.diag to obtain a 2d-nfloat-darray
    try:
        L, W = np.linalg.eig(UH @ X1 @ V @ Sinv)  # L are eigenvalues; W are eigenvectors
    except np.linalg.LinAlgError:
        return np.asarray([]), [], [], np.asarray([])
    if False:  # avoidable check for readability
        Atilde = UH @ X1 @ V @ Sinv
        if not (len(L) == W.shape[1] == rank) or Atilde.shape != (rank, rank) or not np.allclose(Atilde @ W, W @ np.diag(L)):
            raise RuntimeError("Unexpected condition: invalid eigen decomposition")
    if True:
        ws = np.clip(np.abs(np.angle(L) / dt), 1.e-12, np.inf)
    else:  # old way
        ws = np.clip(np.abs(np.imag(np.log(L)) / dt), 1.e-12, np.inf)  # WATCH OUT: epsilon; IMP*: np.abs
    Ts = 2 * np.pi / ws
    B = X1 @ V @ Sinv @ W  # called Z in my notes
    if not (B.shape[1] == rank == len(ws) == len(Ts)):  # avoidable check for readability
        raise RuntimeError("Unexpected condition: inconsistent mode dimensions")
    phasess, amplitudess = [[item(B[:, pos]) for pos in range(rank)] for item in [np.angle, np.abs]]
    try:
        Y = np.linalg.lstsq(B, X, rcond=None)[0]  # B * Y = X
    except np.linalg.LinAlgError:
        return np.asarray([]), [], [], np.asarray([])
    vars = np.asarray([np.linalg.norm(B[:, pos:pos+1] @ Y[pos:pos+1, :], 'fro') ** 2 / X_norm2 for pos in range(rank)])
    possG = np.where((Ts >= Tmin) & (Ts <= Tmax) & (vars >= varmin))[0]
    Ts, vars = [item[possG] for item in [Ts, vars]]
    phasess, amplitudess = [[item[pos] for pos in possG] for item in [phasess, amplitudess]]
    return Ts, phasess, amplitudess, vars
def X2EOFAuxiliar_2603(ts, fs, Rt):  # ref; 2000-01-01; lm:2026-03-01; lr:2026-11-03
    ts, fs = np.asarray(ts, dtype=float), np.asarray(fs, dtype=complex)
    if not (ts.ndim == fs.ndim == 1 and ts.shape == fs.shape and np.all(np.isfinite(ts)) and np.all(np.isfinite(fs))):
        raise RuntimeError("Unexpected condition: invalid ts or fs: must be finite 1D arrays of the same shape")
    if not (np.isfinite(Rt) and Rt > 0):  # WATCH OUT
        raise RuntimeError("Unexpected condition: invalid Rt: must be finite and positive")
    if len(ts) < 2 or Rt > np.ptp(ts) / 2.1:
        return -999., -999.
    if not np.all(np.diff(ts) > 0):
        raise RuntimeError("Unexpected condition: ts not strictly increasing")
    tsIn, wsIn = [[] for _ in range(2)]
    for posT, t in enumerate(ts):
        if not (ts[0]+Rt <= t <= ts[-1]-Rt):  # IMP*: the whole neighborhood within ts
            continue
        possA = np.where((ts >= t-Rt) & (ts <= t+Rt))[0]
        if len(possA) < 2:  # WATCH OUT: epsilon
            continue
        A = np.ones((len(possA), 2))  # IMP*: initialize with ones
        A[:, 1] = ts[possA] - ts[posT]  # sol[0] + sol[1] * t
        b = np.angle(fs[possA] * np.conj(fs[posT]))  # IMP*
        try:
            sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            continue
        if rank < 2:
            continue
        tsIn.append(t); wsIn.append(np.abs(sol[1]))  # IMP*: sol[1] is angular frequency
    tsIn, wsIn = [np.asarray(item, dtype=float) for item in [tsIn, wsIn]]
    if len(wsIn) == 0:
        return -999., -999.
    w, wStd = np.mean(wsIn), np.std(wsIn)  # IMP*: mean
    if not np.isfinite(w) or not np.isfinite(wStd) or w <= 0:
        return -999., -999.
    if False:  # avoidable check for readability
        import matplotlib.pyplot as plt
        plt.suptitle("T= {:8.4f}; error = {:8.4f}".format(2*np.pi/w, wStd/w))
        plt.subplot(2,1,1); plt.plot(ts, np.angle(fs), label='angle(fs)'); plt.legend()
        plt.subplot(2,1,2); plt.plot(tsIn, wsIn, label='wsIn'); plt.legend(); 
        plt.show()
    return w, wStd
def X2EOF_2603(X, dt, Tmin, Tmax, varmin, frmax=0.2, rankmax=6):  # ref; 2000-01-01; lm:2026-03-01; lr:2026-11-03
    if not (isinstance(X, np.ndarray) and X.ndim == 2 and min(X.shape) > 0 and X.shape[1] >= 2 and np.issubdtype(X.dtype, np.number) and np.all(np.isfinite(X))):
        raise RuntimeError("Unexpected condition: invalid X: must be a nonempty finite 2D numeric-ndarray with at least 2 time samples")
    if not (np.isfinite(dt) and np.isfinite(Tmin) and np.isfinite(Tmax) and np.isfinite(varmin) and np.isfinite(frmax) and dt > 0 and Tmin >= 0 and Tmax > Tmin and varmin >= 0 and frmax > 0):
        raise RuntimeError("Unexpected condition: invalid dt, Tmin, Tmax, varmin or frmax")
    if not (isinstance(rankmax, (int, np.integer)) and not isinstance(rankmax, (bool, np.bool_)) and rankmax > 0):
        raise RuntimeError("Unexpected condition: invalid rankmax: must be a positive integer")    
    nx, nt = X.shape
    nq = min(nx, nt)
    X = X - np.mean(X, axis=1, keepdims=True)  # IMP*: demean not "in-place"
    if not np.all(np.isfinite(X)) or np.linalg.norm(X, 'fro') ** 2 < 1.e-12:  # WATCH OUT: epsilon
        return np.asarray([]), [], [], np.asarray([])
    try:
        U, S, VH = np.linalg.svd(X, full_matrices=False)  # U is a (nx, nq)-ndarray: each column is a spatial EOF
    except np.linalg.LinAlgError:
        return np.asarray([]), [], [], np.asarray([])    
    SVH = np.diag(S) @ VH   # (nq, nt)-ndarray: each row is a time history
    S2norm = S ** 2 / np.clip(np.sum(S ** 2), 1.e-12, np.inf)  # (nq,)-float-ndarray
    Ts, phasess, amplitudess, vars = [[] for _ in range(4)]
    for posMode in range(nq):
        var = S2norm[posMode]
        if var < varmin:
            continue
        w, wStd = X2EOFAuxiliar_2603(dt*np.arange(nt), SVH[posMode, :], 3*dt)  # WATCH OUT: epsilon: 3*dtsMean as radius
        if w <= 0 or wStd > frmax * w:
            continue
        T = 2 * np.pi / w
        if not (Tmin <= T <= Tmax):
            continue
        phases, amplitudes = np.angle(U[:, posMode]), np.abs(U[:, posMode])
        Ts.append(T); phasess.append(phases); amplitudess.append(amplitudes); vars.append(var)
        if len(Ts) == rankmax:
            break
    Ts, vars = [np.asarray(item) for item in [Ts, vars]]
    return Ts, phasess, amplitudess, vars
def X2HDN_2601(X, dt, Tmin, Tmax, varmin, delta=0.01, rankmax=6):  # ref; 2000-01-01; lm:2026-03-01; lr:2026-11-03
    if not (isinstance(X, np.ndarray) and X.ndim == 2 and min(X.shape) > 0 and X.shape[1] >= 2 and np.issubdtype(X.dtype, np.number) and np.all(np.isfinite(X))):
        raise RuntimeError("Unexpected condition: invalid X: must be a nonempty finite 2D numeric-ndarray with at least 2 time samples")
    if not (np.isfinite(dt) and np.isfinite(Tmin) and np.isfinite(Tmax) and np.isfinite(varmin) and np.isfinite(delta) and dt > 0 and Tmin >= 0 and Tmax > Tmin and varmin > 0 and delta > 0):
        raise RuntimeError("Unexpected condition: invalid dt, Tmin, Tmax, varmin or delta")
    if not (isinstance(rankmax, (int, np.integer)) and not isinstance(rankmax, (bool, np.bool_)) and rankmax > 0):
        raise RuntimeError("Unexpected condition: invalid rankmax: must be a positive integer")    
    X = X - np.mean(X, axis=1, keepdims=True)  # IMP*: demean not "in-place"
    X_norm2 = np.linalg.norm(X, 'fro') ** 2
    if X_norm2 < 1.e-12:  # WATCH OUT: epsilon
        return np.asarray([]), [], [], np.asarray([])
    ts = dt * np.arange(X.shape[1])
    TsHDN = np.arange(max(Tmin-delta, delta), Tmax+2*delta, delta)  # WATCH OUT: epsilon; pirulilla de Dani
    Ts, phasess, amplitudess, vars = [], [], [], []
    while True:
        varO, TO, yO, bO = 0.0, None, None, None
        for THDN in TsHDN:
            y = np.exp(1j * (2 * np.pi / THDN) * ts).reshape(1, -1)  # IMP*: 1 x nt
            if False:  # avoidable checking for readability
                assert np.isclose(np.linalg.norm(y, 'fro') ** 2, X.shape[1])
            b = X @ np.transpose(np.conj(y)) / X.shape[1]  # IMP*: nx x 1
            var = np.linalg.norm(b) ** 2 * X.shape[1] / X_norm2
            if False:  # avoidable checking for readability
                assert np.isclose(np.linalg.norm(b @ y, 'fro') ** 2 / X_norm2, var)
            if var > varO:
                varO, TO, yO, bO = var, THDN, y, b
        if varO < varmin:
            break
        X = X - bO @ yO
        if Tmin <= TO <= Tmax:
            if True:
                Ts.append(TO); phasess.append(np.angle(bO[:, 0])); amplitudess.append(np.abs(bO[:, 0])); vars.append(varO)
            else:  # old way
                Ts.append(TO); phasess.append(np.angle(np.squeeze(bO))); amplitudess.append(np.abs(np.squeeze(bO))); vars.append(varO)
        if len(Ts) == rankmax:
            break
    Ts, vars = [np.asarray(item) for item in [Ts, vars]]
    return Ts, phasess, amplitudess, vars
def X2LSByRPCA_IALMFast_2604(X, max_iter=1000, tol=None, mu=None, lmbda=None, rank0=20, rank_step=20, rank_max=None):  # ref; 2000-01-01; lm:2026-10-01; lr:2026-10-18
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or min(X.shape) == 0 or not np.all(np.isfinite(X)):
        raise RuntimeError("Unexpected condition: X must be a non-empty finite 2D array")
    m, n = X.shape
    p = min(m, n)
    if not all(isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)) and item > 0 for item in [max_iter, rank0, rank_step]):
        raise RuntimeError("Unexpected condition: max_iter, rank0 and rank_step must be positive integers")
    if not all(item is None or (isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(item, (bool, np.bool_)) and np.isfinite(item) and item > 0) for item in [tol, mu, lmbda]):
        raise RuntimeError("Unexpected condition: tol, mu and lmbda must be finite and positive or None")
    if rank_max is not None and not (isinstance(rank_max, (int, np.integer)) and not isinstance(rank_max, (bool, np.bool_)) and rank_max > 0):
        raise RuntimeError("Unexpected condition: rank_max must be a positive integer or None")
    normX = np.linalg.norm(X, 'fro')
    if normX == 0:
        return np.zeros_like(X), np.zeros_like(X)
    if tol is None:
        tol = max(1e-7 * normX, 1e-12)  # WATCH OUT: epsilon
    if mu is None:
        mu = (m * n) / (4 * np.sum(np.abs(X) + 1e-8))  # WATCH OUT: epsilon
    if lmbda is None:
        lmbda = 1. / np.sqrt(max(m, n))
    rank_max = min(p, rank_max if rank_max is not None else p)
    rank = min(rank0, rank_max)
    rank_full = max(1, int(np.ceil(0.25 * p)))  # WATCH OUT: threshold for full SVD
    rank_growth = max(rank_step, int(np.ceil(0.05 * p)))  # WATCH OUT: rank increment
    mu_max = mu * 1.e7  # WATCH OUT: maximum penalty
    L, S, Y = [np.zeros_like(X) for _ in range(3)]
    v0 = np.ones(p, dtype=float) / np.sqrt(p)  # deterministic initial vector
    for _ in range(max_iter):
        mu_inv = 1. / mu
        M = X - S + mu_inv * Y
        while True:
            if rank >= rank_full:
                try:
                    U, s, VH = np.linalg.svd(M, full_matrices=False)
                except np.linalg.LinAlgError:
                    return None, None
                isFull = True
            else:
                try:
                    U, s, VH = svds(M, k=rank, v0=v0)
                    poss = np.argsort(s)[::-1]
                    s, U, VH = s[poss], U[:, poss], VH[poss, :]
                    isFull = False
                except (ArpackNoConvergence, ArpackError, np.linalg.LinAlgError):
                    try:
                        U, s, VH = np.linalg.svd(M, full_matrices=False)
                    except np.linalg.LinAlgError:
                        return None, None
                    isFull = True
            n_keep = min(rank_max, int(np.count_nonzero(s > mu_inv)))
            if not isFull and n_keep == len(s) and rank < rank_max:
                rank = min(rank + rank_growth, rank_max)
                continue
            if n_keep == 0:
                L.fill(0.)
            else:
                L = (U[:, :n_keep] * (s[:n_keep] - mu_inv)) @ VH[:n_keep, :]
            if not isFull:
                v0 = VH[0].copy() if m >= n else U[:, 0].copy()
            break
        D = X - L + mu_inv * Y
        S = np.sign(D) * np.maximum(np.abs(D) - mu_inv * lmbda, 0.)
        Z = X - L - S
        Y += mu * Z
        if np.linalg.norm(Z, 'fro') < tol:
            break
        mu = min(mu * 1.5, mu_max)  # WATCH OUT: penalty growth
        rank = min(rank_max, max(1, n_keep + 1))
    return L, S
def XYPolynomialRegression_2608(xs, ys, order):  # ref; 2000-01-01; lm:2026-08-01; lr:2026-10-10
    try:
        xs, ys = [np.asarray(item, dtype=float) for item in [xs, ys]]
    except (TypeError, ValueError):
        raise RuntimeError("Unexpected condition: invalid input xs or ys: must be numeric array-like objects")
    if not (xs.ndim == ys.ndim == 1 and len(xs) == len(ys) and np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise RuntimeError("Unexpected condition: invalid input xs or ys: must be finite 1D arrays of the same length")
    if not (isinstance(order, (int, float, np.integer, np.floating)) and not isinstance(order, (bool, np.bool_)) and np.isfinite(order) and np.isclose(order, round(order), rtol=0, atol=1.e-6) and order >= 0):
        raise RuntimeError("Unexpected condition: invalid input order: must be a non-negative integer")
    order = int(round(order))
    minNOfPoints = order + 1
    if not (len(xs) >= minNOfPoints and len(np.unique(xs)) >= minNOfPoints):
        raise RuntimeError("Unexpected condition: not enough points with distinct xs to fit the polynomial")
    coefficientsAux = np.polynomial.Polynomial.fit(xs, ys, order).convert().coef
    coefficients = np.zeros(order + 1)
    coefficients[:len(coefficientsAux)] = coefficientsAux  # IMP*: preserve zero-valued higher-order coefficients
    ysFitted = np.polynomial.polynomial.polyval(xs, coefficients)  # (n,)-float-ndarray
    rmse = np.sqrt(np.mean((ys - ysFitted) ** 2))  # non-negative float
    return coefficients, ysFitted, rmse
def XYZToCDRD_2410(xs, ys, zs, dMCS, rtrnPossG=False, margin=0):  # ref; explicit if not rtrnPossG; 2000-01-01; lm:2025-03-01; lr:2026-10-13
    xs, ys, zs = [np.asarray(item, dtype=float) for item in [xs, ys, zs]]
    if not (xs.shape == ys.shape == zs.shape and xs.ndim == 1 and all(np.all(np.isfinite(item)) for item in [xs, ys, zs])):    
        raise RuntimeError("Unexpected condition: invalid xs, ys or zs: must be finite 1D arrays of the same shape")
    Px, rangeC, dAllVar, ef, nc, nr = [dMCS[item] for item in ['Px', 'rangeC', 'dAllVar', 'ef', 'nc', 'nr']]
    cUs, rUs, possG0 = XYZToCURU_2410(xs, ys, zs, Px, rangeC, rtrnPossG=rtrnPossG, dCamVar=dAllVar, ef=ef, nc=nc, nr=nr)
    cDs, rDs, possG1 = CURUToCDRD_2410(cUs, rUs, dAllVar, dAllVar, rangeC, rtrnPossG=rtrnPossG, nc=nc, nr=nr, margin=margin)
    possG = np.intersect1d(possG0, possG1, assume_unique=True) if rtrnPossG else np.asarray([], dtype=int)
    if rtrnPossG and len(possG) > 0:
        xsG, ysG, zsG, cDsG, rDsG = [item[possG] for item in [xs, ys, zs, cDs, rDs]]
        xsGR, ysGR = CDRDZToXY_2410(cDsG, rDsG, zsG, dMCS)[:2]  # WATCH OUT: potentially expensive
        possGInPossG = np.where(np.hypot(xsG - xsGR, ysG - ysGR) < 1.e-6)[0]  # WATCH OUT: epsilon; could also be 1.e-3
        possG = possG[possGInPossG]
    return cDs, rDs, possG
def XYZToCURU_2410(xs, ys, zs, Px, rangeC, rtrnPossG=False, dCamVar=None, ef=None, nc=None, nr=None):  # ref; 2000-01-01; lm:2025-03-01; lr:2026-10-13
    xs, ys, zs, Px = [np.asarray(item, dtype=float) for item in [xs, ys, zs, Px]]
    if not (xs.shape == ys.shape == zs.shape and xs.ndim == 1 and all(np.all(np.isfinite(item)) for item in [xs, ys, zs])):
        raise RuntimeError("Unexpected condition: invalid xs, ys or zs: must be finite 1D arrays of the same shape")    
    if rangeC not in ['close', 'long']:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    if rangeC == 'close':
        if Px.shape != (11,) or not np.all(np.isfinite(Px)):
            raise RuntimeError("Unexpected condition: invalid Px: must be a finite (11,)-float-ndarray for 'close'")
        dens = Px[8] * xs + Px[9] * ys + Px[10] * zs + 1
        dens = ClipWithSign(dens, 1.e-12, np.inf)  # WATCH OUT: epsilon
        cUs = (Px[0] * xs + Px[1] * ys + Px[2] * zs + Px[3]) / dens
        rUs = (Px[4] * xs + Px[5] * ys + Px[6] * zs + Px[7]) / dens
    else:  # rangeC == 'long'
        if Px.shape != (8,) or not np.all(np.isfinite(Px)):
            raise RuntimeError("Unexpected condition: invalid Px: must be a finite (8,)-float-ndarray for 'long'")
        cUs = Px[0] * xs + Px[1] * ys + Px[2] * zs + Px[3]
        rUs = Px[4] * xs + Px[5] * ys + Px[6] * zs + Px[7]
    if rtrnPossG:
        possG = XYZToPossRightSideOfCamera_2410(xs, ys, zs, rangeC, dCamVar=dCamVar, ef=ef)
        if len(possG) > 0 and nc is not None and nr is not None:
            cUsG, rUsG = [item[possG] for item in [cUs, rUs]]
            possGInPossG = CRToPossWithinImage_2502(cUsG, rUsG, nc, nr, margin=-max(nc, nr), case='')  # WATCH OUT: undistorted, large negative margin to relax
            possG = possG[possGInPossG]
    else:
        possG = np.asarray([], dtype=int)  # IMP*
    return cUs, rUs, possG
def XYZToPossRightSideOfCamera_2410(xs, ys, zs, rangeC, dCamVar=None, ef=None):  # ref; 2000-01-01; lm:2025-01-01; lr:2026-10-15
    xs, ys, zs = [np.asarray(item, dtype=float) for item in [xs, ys, zs]]
    if not (xs.shape == ys.shape == zs.shape and xs.ndim == 1 and all(np.all(np.isfinite(item)) for item in [xs, ys, zs])):    
        raise RuntimeError("Unexpected condition: invalid xs/ys/zs: must have the same shape and be 1D arrays")
    if rangeC not in ['close', 'long']:
        raise RuntimeError("Unexpected condition: invalid input rangeC '{}': must be 'close' or 'long'".format(rangeC))
    if rangeC == 'close' and (dCamVar is None or not all(key in dCamVar for key in ('xc', 'yc', 'zc')) or ef is None or np.asarray(ef).shape != (3,)):
        raise RuntimeError("Unexpected condition: invalid 'dCamVar' and/or 'ef' for rangeC='close'")
    if rangeC == 'close':
        xas, yas, zas = xs - dCamVar['xc'], ys - dCamVar['yc'], zs - dCamVar['zc']
        possRightSideOfCamera = np.where(xas * ef[0] + yas * ef[1] + zas * ef[2] > 0)[0]
    else:  # 'long'
        possRightSideOfCamera = np.arange(len(xs))
    return possRightSideOfCamera
def XiDToXiUCubicEquation_2410(xiDs, rtrnPossG=False):  # undistort; Cardano; 2000-01-01; lm:2025-03-01; lr:2026-10-10
    xiDs = np.asarray(xiDs, dtype=float)
    if not xiDs.ndim == 1:
        raise RuntimeError("Unexpected condition: invalid xiDs: must be a 1d-ndarray")
    if not isinstance(rtrnPossG, bool):
        raise RuntimeError("Unexpected condition: invalid rtrnPossG: must be a boolean")
    p, qs = -1. / 3., -(xiDs + 2. / 27.)
    Deltas = (xiDs + 4. / 27.) * xiDs  # Deltas <= 0 -> -4/27 <= xiD <= 0 -> several solutions
    possN, possP = np.where(Deltas <= 0)[0], np.where(~(Deltas <= 0))[0]  # possN -> several solutions; possP -> unique solution
    auxsN = (qs[possN] + 1j * np.sqrt(np.abs(Deltas[possN]))) / 2.
    auxsP = (qs[possP] + np.sqrt(Deltas[possP])) / 2.
    ns = np.zeros(xiDs.shape) + 1j * np.zeros(xiDs.shape)
    ns[possN] = np.abs(auxsN) ** (1. / 3.) * np.exp(1j * (np.abs(np.angle(auxsN)) + 2. * np.pi * 1.) / 3.)  # + 2 * pi * j for j = 0, *1*, 2
    ns[possP] = np.sign(auxsP) * (np.abs(auxsP) ** (1. / 3.))
    xiUs = np.real(p / (3. * ns) - ns - 2. / 3.)  # WATCH OUT
    if rtrnPossG:
        possG = np.where(xiDs >= -4. / 27.)[0]  # works also if len(xiDs) = 0
    else:
        possG = np.asarray([], dtype=int)
    return xiUs, possG
def XiUToXiDCubicEquation_2410(xiUs, rtrnPossG=False):  # distort; 2000-01-01; lm:2025-03-01; lr:2026-10-10
    xiUs = np.asarray(xiUs, dtype=float)
    if not xiUs.ndim == 1:
        raise RuntimeError("Unexpected condition: invalid xiUs: must be a 1d-ndarray")
    if not isinstance(rtrnPossG, bool):
        raise RuntimeError("Unexpected condition: invalid rtrnPossG: must be a boolean")
    xiDs = xiUs ** 3 + 2 * xiUs ** 2 + xiUs
    if rtrnPossG:
        possG = np.where(xiUs >= -1 / 3)[0]  # works also if len(xiUs) = 0
    else:
        possG = np.asarray([], dtype=int)
    return xiDs, possG
