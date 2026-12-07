"""온도별 CDW 통계 (FFT 피크 진폭 A, incommensurability δ, phase locking R, l^{2π}).

I02_l_delta_relation_check.py 에서 옮겨 왔다. FFT line profile 은 중심 -> k_i*PROFILE_SCALE 방향으로
잘라서 index ATOM_IDX 가 atomic Bragg peak 에 오도록 만든다 (q 단위 = atomic peak 까지의 거리).
"""
import numpy as np

from . import ffts

ATOM_IDX = 1000                      # line profile 에서 atomic Bragg peak 의 index
PROFILE_SCALE = 1.2                  # Bragg peak 보다 20% 더 바깥까지 자른다
CDW_WINDOW = (300, 360)              # CDW 피크 (q ≈ 1/3) 를 찾는 index 범위
A0_NM = 0.3436                       # 2H-TaSe2 in-plane 격자상수
D_BRAGG_NM = np.sqrt(3)/2*A0_NM      # Bragg 면 간격 d = 2π/|G|


def get_fft_profiles(arr_cln, k123, scl=PROFILE_SCALE, atom_idx=ATOM_IDX):
    """FFT magnitude 의 중심 -> k_i*scl 방향 line profile 3개. index atom_idx 가 atomic Bragg peak."""
    len_interp = int(atom_idx*scl) + 1
    fft2abs = ffts.get_magnitude_spectrum(arr_cln)
    sz = arr_cln.shape
    p1 = np.array([sz[0]//2, sz[1]//2])
    return [ffts.get_line_profile(fft2abs, p1, k123[ik]*scl + p1, len_interp) for ik in range(3)]


def get_amp_shift(fft_pfl, window=CDW_WINDOW, atom_idx=ATOM_IDX):
    """(CDW 피크 / atomic 피크 진폭비, CDW 피크 위치 q (atomic peak = 1 단위))"""
    start, end = window
    peak_idx = start + np.argmax(fft_pfl[start:end])
    return fft_pfl[peak_idx]/fft_pfl[atom_idx], peak_idx/atom_idx


def circular_R(phi, n=3):
    """n·phi 의 circular mean 크기 R in [0, 1]. n=3 이면 commensurate 1/3 에 대한 phase locking."""
    return np.abs(np.exp(1j*n*np.asarray(phi)).mean())


def l2pi_from_phase(phase, nano, sz):
    """phase map 의 평균 gradient 크기 |v| (rad/pixel) -> 한 바퀴 (2π) 감기는 길이 l^{2π} (nm)."""
    grad0, grad1 = np.gradient(phase)
    v_amp = np.hypot(grad0.mean(), grad1.mean())
    return 2*np.pi*nano/(v_amp*sz)


def compute_stats(df):
    """df 각 행 (온도) × k 마다 통계량. 값은 모두 (nT, 3) 배열, clip 하지 않은 원래 값.

    필요한 df 열: 'arr_clns', 'k123', 'phase', 'nano', 'sz'.
    반환 dict 키:
        fft_pfls : (nT, 3, len) FFT line profile
        A        : CDW / atomic 피크 진폭비
        q        : CDW 피크 위치 (atomic peak = 1)
        delta    : δ = 1/3 - q
        R        : phase locking (circular_R, n=3)
        l        : l^{2π} (nm)
        dres     : δ 분해능 = FFT 1 pixel = 1/|k_atom|
    """
    nT = len(df)
    out = {key: np.zeros((nT, 3)) for key in ['A', 'q', 'R', 'l', 'dres']}
    fft_pfls = []
    for it in range(nT):
        row = df.iloc[it]
        pfls = get_fft_profiles(row['arr_clns'], row['k123'])
        fft_pfls.append(pfls)
        for ik in range(3):
            out['A'][it, ik], out['q'][it, ik] = get_amp_shift(pfls[ik])
            out['R'][it, ik] = circular_R(row['phase'][ik])
            out['l'][it, ik] = l2pi_from_phase(row['phase'][ik], row['nano'], row['sz'])
            out['dres'][it, ik] = 1/np.linalg.norm(row['k123'][ik])
    out['delta'] = 1/3 - out['q']
    out['fft_pfls'] = np.array(fft_pfls)
    return out
