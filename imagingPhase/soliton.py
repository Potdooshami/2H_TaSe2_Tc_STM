"""CDW domain wall (DW) 의 soliton 모델과 line profile fit.

자유에너지 F = ∫ [ (κ/2)(dφ/dx)² − V cos(3φ) ] dx 의 변분 -> θ = 3φ 에 대한 sine-Gordon 방정식
θ'' = sin(θ)/ξ²,  ξ = sqrt(κ / 9V).  DW 하나 (kink) 의 해:

    θ(s) = 4 arctan(exp((s − s0)/ξ))
    φ(s) = φ0 + sgn · (4/3) · arctan(exp((s − s0)/ξ))

φ 는 s → −∞ 에서 φ0, s → +∞ 에서 φ0 + sgn·2π/3 (계단 높이는 2π/3 로 고정).

폭의 정의 (모두 ξ 에 비례, 논문에는 어떤 정의인지 밝힐 것):
    πξ              : 계단 높이 / 가운데 기울기 (Δθ / θ'max = 2π / (2/ξ))
    2·arccosh(2)·ξ  : dφ/ds (∝ sech) 의 반치폭 FWHM ≈ 2.634 ξ
    3.685 ξ         : 계단의 10 % -> 90 % 구간 (2ξ·ln(tan(0.45π)))

주의: lock-in 의 Gaussian 평활화 σ 는 이 모델에 들어 있지 않다. ξ ≲ σ 이면 측정 폭이 실제보다 넓게 나온다.
"""
import numpy as np
from scipy.optimize import curve_fit

STEP = 2*np.pi/3                                   # DW 하나의 φ 계단 높이
WIDTH_FACTORS = {                                  # 폭 = 계수 × ξ
    'pi_xi': np.pi,
    'fwhm': 2*np.arccosh(2.0),                     # ≈ 2.634
    '10_90': 2*np.log(np.tan(0.45*np.pi)),         # ≈ 3.685
}


def soliton_phi(s, phi0, s0, xi, sgn=1):
    """DW 하나의 φ(s) = φ0 + sgn·(4/3)·arctan(exp((s − s0)/ξ)). s, s0, ξ 는 같은 단위 (nm)."""
    u = np.clip((np.asarray(s, dtype=float) - s0)/xi, -50, 50)   # exp 넘침 방지 (±50 이면 이미 계단 끝)
    return phi0 + sgn*(4/3)*np.arctan(np.exp(u))


def fit_soliton(s_nm, prof, xi0=0.5, edge_frac=0.2):
    """line profile (s_nm, prof) 에 soliton 하나를 fit. 계단 높이는 ±2π/3 고정, φ0, s0, ξ 만 fit.

    sgn: profile 끝쪽 edge_frac 평균 − 앞쪽 edge_frac 평균의 부호로 fit 전에 정한다.
    초기값: s0 = |dφ/ds| 최대 위치, ξ = xi0 (nm), φ0 = 앞쪽 edge_frac 평균.
    범위: 0 < ξ < L, 0 ≤ s0 ≤ L  (L = 선분 길이).

    반환 dict:
        ok, phi0, s0, xi, phi0_err, s0_err, xi_err (√diag(pcov)), sgn, rms (잔차 RMS), fit (fit 곡선),
        widths (WIDTH_FACTORS 각 정의의 폭, nm).  실패하면 ok=False, msg=이유.
    """
    s = np.asarray(s_nm, dtype=float)
    y = np.asarray(prof, dtype=float)
    good = np.isfinite(y)
    s, y = s[good], y[good]
    if len(s) < 5:
        return {'ok': False, 'msg': '점이 너무 적다 (5 개 미만)'}
    L = s[-1] - s[0]
    k = max(int(len(y)*edge_frac), 1)
    sgn = 1 if y[-k:].mean() >= y[:k].mean() else -1
    s0_init = s[np.argmax(np.abs(np.gradient(y, s)))]
    p0 = [y[:k].mean(), s0_init, min(xi0, 0.5*L)]
    bounds = ([-np.inf, s[0], 1e-6], [np.inf, s[-1], L])

    def _model(ss, phi0, s0, xi):
        return soliton_phi(ss, phi0, s0, xi, sgn)

    try:
        popt, pcov = curve_fit(_model, s, y, p0=p0, bounds=bounds, maxfev=10000)
    except Exception as e:                                    # 수렴 실패 등
        return {'ok': False, 'msg': f'fit 실패: {e}'}
    perr = np.sqrt(np.diag(pcov))
    fit = _model(np.asarray(s_nm, dtype=float), *popt)
    rms = float(np.sqrt(np.mean((y - _model(s, *popt))**2)))
    return {
        'ok': True, 'sgn': sgn, 'rms': rms, 'fit': fit,
        'phi0': popt[0], 's0': popt[1], 'xi': popt[2],
        'phi0_err': perr[0], 's0_err': perr[1], 'xi_err': perr[2],
        'widths': {key: f*popt[2] for key, f in WIDTH_FACTORS.items()},
    }
