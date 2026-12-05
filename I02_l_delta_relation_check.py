import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import imagingPhase.get_phimap as gpm
    import imagingPhase.ffts as imfft
    import loader
    from filemanager import FileManager

    return FileManager, gpm, imfft, loader, mo, np, patches, pd, plt


@app.cell
def _(mo):
    mo.md(r"""
    # I02 l–δ relation check

    H03_new_statitics.ipynb 의 marimo 이전판.
    온도별 CDW 통계: FFT 피크 진폭 $A$, incommensurability $\delta = 1/3 - q$,
    phase locking $R$ (circular mean 의 크기), phase gradient 로 구한 $l^{2\pi}$.
    """)
    return


@app.cell
def _(loader):
    # 데이터셋 불러 오기
    df = loader.load_H03()
    df
    return (df,)


@app.cell
def _(gpm, np, pd):
    # phase map 표시 방식 표 (monotonic / circular / circular(x3))
    _ua = np.array([-1, 1])*np.pi
    dfphase = pd.DataFrame({
        'arrfcn': [lambda x: x, gpm.wrap_phase, lambda x: gpm.wrap_phase(3*x)/3],
        'cmap': ['jet', 'twilight_shifted', 'RdBu'],
        'clim': [_ua*3, _ua*(1), _ua*(1/3)],
        'phaseStr': ['monotonic', 'circular', 'circular(x3)'],
        'ticks': [[-np.pi*3, -np.pi*(2/3), 0, np.pi*(2/3), np.pi*3],
                  [-np.pi, -np.pi*(2/3), 0, np.pi*(2/3), np.pi],
                  [-np.pi*(1/3), 0, np.pi*(1/3)]],
        'tick_labels': [[r"$-3\pi$", r"$-\frac{2}{3}\pi$", "", r"$\frac{2}{3}\pi$", r"$3\pi$"],
                        [r"$-\pi$", r"$-\frac{2}{3}\pi$", r"$0$", r"$\frac{2}{3}\pi$", r"$\pi$"],
                        [r"$-\frac{1}{3}\pi$", r"$0$", r"$\frac{1}{3}\pi$"]],
    })
    return (dfphase,)


@app.cell
def _(imfft, np):
    def get_fft_prfl(arr_cln, k123):
        """FFT magnitude 의 중심 -> k_i*scl 방향 line profile 3개. index 1000 이 atomic Bragg peak."""
        scl = 1.2
        atomPos = 1000
        len_interp = int(atomPos*scl) + 1  # 1201
        fft2abs = imfft.get_magnitude_spectrum(arr_cln)
        fft_pfls = []
        sz = arr_cln.shape
        p1 = np.array([sz[0]//2, sz[1]//2])
        for of3 in range(3):
            p2 = k123[of3]*scl + p1
            fft_pfl = imfft.get_line_profile(fft2abs, p1, p2, len_interp)
            fft_pfls.append(fft_pfl)
        return fft_pfls

    def get_amp_shift(fft_pfl):
        """(CDW 피크 / atomic 피크 진폭비, CDW 피크 위치 q (atomic peak = 1 단위))"""
        amp_atom = fft_pfl[1000]
        start, end = 300, 360
        peak_index_relative = np.argmax(fft_pfl[start:end])
        peak_index_global = start + peak_index_relative
        amp_cdw = fft_pfl[peak_index_global]
        amp = amp_cdw/amp_atom
        shift = peak_index_global/1000
        return amp, shift

    def circular_mean(phi):
        """각도 배열의 circular mean: (크기 R in [0, 1], 방향 THT)"""
        phi = phi.flatten()
        C = np.cos(phi).sum()
        S = np.sin(phi).sum()
        R = np.sqrt(C**2 + S**2)/len(phi)
        THT = np.arctan2(S, C)
        return R, THT

    return circular_mean, get_amp_shift, get_fft_prfl


@app.cell
def _(df):
    T = df['Ts'].to_list()
    print(T)
    return (T,)


@app.cell
def _(T, df, get_amp_shift, get_fft_prfl):
    fft_pflss = []
    amp_shifts = []
    for _idx in range(len(T)):
        _arr_cln = df['arr_clns'].iloc[_idx]
        _k123 = df['k123'].iloc[_idx]
        _fft_pfls = get_fft_prfl(_arr_cln, _k123)
        fft_pflss.append(_fft_pfls)
        amp_shifts.append(list(map(get_amp_shift, _fft_pfls)))
    return amp_shifts, fft_pflss


@app.cell
def _(FileManager, T, fft_pflss, plt):
    # 한 온도의 CDW 피크 근처 FFT profile (빨간선: commensurate 1/3 위치)
    _idt = 2
    _nsb = 3
    _fig, _axs = plt.subplots(1, _nsb, figsize=(4, 3))
    for _ik in range(_nsb):
        _ax = _axs[_ik]
        _ax.plot(fft_pflss[_idt][_ik])
        _ax.set_xlim([320, 340])
        _ax.axvline(333.333333, color='red')
        _ax.set_yticks([])
    _fig.suptitle(str(T[_idt]) + 'K')

    _fm = FileManager('assets', 'I02', '90_100K')
    _lbl = str(T[_idt]) + 'K' + 'short'
    # _fm.timestamp()
    # _fig.savefig(_fm.get_filepath(_lbl, 'png'))
    _fig
    return


@app.cell
def _(T, circular_mean, df, dfphase, np):
    # 각 온도, 각 k 에 대해 phase gradient 평균 v 와 phase locking R
    _dfphaseNow = dfphase.iloc[2]
    lockss = np.zeros((len(T), 3))
    vss = np.zeros((len(T), 3, 2))
    for _idx in range(len(T)):
        for _ik in range(3):
            _dt = df['phase'].iloc[_idx][_ik]
            _x_grad, _y_grad = np.gradient(_dt)
            _v = np.array([_x_grad.mean(), _y_grad.mean()])
            print(_v)
            vss[_idx][_ik] = _v
            _tht = _dfphaseNow['arrfcn'](_dt)*3
            _R, _THT = circular_mean(_tht)
            lockss[_idx][_ik] = _R
            print(_idx, _ik, _R)
    return lockss, vss


@app.cell
def _():
    T_COLORS = ["r", "orange", "m", "g", "b", "y"]   # 온도별 색 (df 행 순서)
    K_MARKERS = ['^', 's', 'p']                      # k1, k2, k3
    return K_MARKERS, T_COLORS


@app.cell
def _(mo):
    # 아웃라이어 처리 토글. on: δ 하한 0, l 상한 230 nm / off: 사실상 clip 없음 (-1000, 1000)
    clip_switch = mo.ui.switch(value=True, label='outlier clip (δ ≥ 0, l ≤ 230 nm)')
    clip_switch
    return (clip_switch,)


@app.cell
def _(clip_switch):
    # 토글 값 -> clip 경계. 4-panel 그림과 δ–l 그림이 같이 쓴다
    DELTA_MIN, L_MAX = (0, 230) if clip_switch.value else (-1000, 1000)
    return DELTA_MIN, L_MAX


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Fig-stats
    """)
    return


@app.cell
def _(
    DELTA_MIN,
    FileManager,
    K_MARKERS,
    L_MAX,
    T,
    T_COLORS,
    amp_shifts,
    df,
    lockss,
    np,
    plt,
    vss,
):
    # 온도별로 세 개의 CDW 방향(k1–k3)에 대한 통계량을 계산하고 4패널 그래프에 표시
    _fig, _axs = plt.subplots(4, 1, figsize=(2, 6), constrained_layout=True)

    # 각 패널의 세로축 이름 설정
    _nm_info = [r'$A$ (arb.)', r'$\delta$ (arb.)', r'$R$ (arb.)', r'$l^{2\pi}$ (nm)']
    for _ax, _nm in zip(_axs, _nm_info):
        _ax.set_ylabel(_nm)

    for _idx in range(len(T)):
        for _ik in range(3):
            # phase gradient의 크기 계산
            _v = vss[_idx, _ik, :]
            _v_amp = np.sqrt(_v[0]**2 + _v[1]**2)

            # phase locking R과 FFT 피크 세기/위치 가져오기
            _lock = lockss[_idx][_ik]
            _amp_shift = amp_shifts[_idx][_ik]

            # 위상그래디언트로 CDW wavelength l^{2π} 계산
            _l_measure = df['nano'].iloc[_idx]  # 실제 물리 길이
            _N_tot = df['sz'].iloc[_idx]        # phase map의 픽셀 크기
            _l_return = (2*np.pi*_l_measure)/(_v_amp*_N_tot)
            print(_l_return)

            # 온도에 따른 점 색상과 k 방향에 따른 마커 모양 설정
            _kw = dict(color=T_COLORS[_idx], marker=K_MARKERS[_ik], alpha=0.5)

            # (A) FFT에서 구한 CDW 피크 상대 진폭
            _axs[0].plot(T[_idx], _amp_shift[0], **_kw)

            # (δ) commensurate 위치와 실제 피크 위치의 차이
            # 음수는 물리적으로 잘못된 경우를 피하기 위해 0으로 제한 (clip_switch off 면 -1000)
            _axs[1].plot(T[_idx], max(1/3 - _amp_shift[1], DELTA_MIN), **_kw)

            # (R) 위상 고정 정도
            _axs[2].plot(T[_idx], _lock, **_kw)

            # (l^{2π}) 위상 그래디언트로 구한 주기
            # 그래프 가독성을 위해 230 nm 이상은 상한에서 클리핑 (clip_switch off 면 1000)
            _axs[3].plot(T[_idx], min(_l_return, L_MAX), **_kw)

    # 기준선 표시
    for _ax in _axs:
        _ax.axhline(y=0, color='k', linewidth=0.5)
    _axs[2].axhline(y=1, color='k', linewidth=0.5)  # 완전한 phase locking
    _axs[3].set_xlabel(r'$T $ [K]')

    # 각 패널의 세로축 범위 설정
    _axs[0].set_ylim(0, _axs[0].get_ylim()[1])
    _axs[2].set_ylim([0, 1])
    _axs[3].set_ylim(0, _axs[3].get_ylim()[1])

    # 주요 온도 지점에 수직 점선 표시
    for _ax in _axs:
        for _tc in [87, 107, 118]:
            _ax.axvline(_tc, linestyle='--', color='k', linewidth=.5)
    _fig.align_labels()

    # 그래프를 SVG로 저장
    _fm = FileManager('assets', 'I02', 'statitics_extended')
    _fm.timestamp()
    _fn = _fm.get_filepath('whole', 'svg')
    _fig.savefig(_fn)
    print(_fn)
    _fig
    return


@app.cell
def _(FileManager, T_COLORS, patches, plt):
    # 온도 색 팔레트 (일러스트레이터에서 벡터로 쓰기 위해 svg 저장)
    _fig, _ax = plt.subplots(figsize=(len(T_COLORS)*1.5, 2.2))
    for _i, _color in enumerate(T_COLORS):
        _ax.add_patch(patches.Rectangle((_i, 0), 1, 1, facecolor=_color, edgecolor='none'))
        _ax.text(_i + 0.5, -0.2, _color, ha='center', va='top', fontsize=12, fontweight='bold')
    _ax.set_xlim(0, len(T_COLORS))
    _ax.set_ylim(-0.4, 1.1)
    _ax.set_aspect('equal')
    _ax.axis('off')

    _fm = FileManager('assets', 'I02', 'palette')
    _fm.timestamp()
    _fn = _fm.get_filepath('whole', 'svg')
    _fig.savefig(_fn)
    print(_fn)
    _fig
    return


@app.cell
def _(lockss):
    lockss.mean(axis=1)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## δ 와 $l^{2\pi}$ 의 역수 관계

    reference 파수 $q_0 = G/3$ 에 대한 CDW phase 는 $\nabla\phi = \delta\,|G|$ 로 감긴다.
    따라서 $l^{2\pi} = 2\pi/|\nabla\phi| = d/\delta$, 즉 $\delta\cdot l^{2\pi} = d$.
    $d = 2\pi/|G| = (\sqrt{3}/2)\,a_0$ 는 Bragg 면 간격 ($a_0 = 0.3436$ nm → $d \approx 0.298$ nm).

    δ 는 FFT profile 의 argmax 로 구하므로 FFT 1 pixel ($1/|k_\mathrm{atom}|$, Bragg peak 까지의 pixel 거리의 역수) 이 분해능이다.
    에러바는 ±반 pixel.
    """)
    return


@app.cell
def _(T, amp_shifts, df, np, vss):
    # 점마다 (온도 idx, k) 의 δ, l^{2π}, δ 분해능. clip 하지 않은 원래 값 (clip 은 그림 셀에서 clip_switch 에 따라)
    A0_NM = 0.3436                         # 2H-TaSe2 in-plane 격자상수
    D_BRAGG_NM = np.sqrt(3)/2*A0_NM        # Bragg 면 간격 d = 2π/|G|
    delta_ss = np.array([[1/3 - amp_shifts[_i][_k][1] for _k in range(3)] for _i in range(len(T))])
    l_ss = np.array([[2*np.pi*df['nano'].iloc[_i]/(np.hypot(*vss[_i, _k])*df['sz'].iloc[_i]) for _k in range(3)]
                     for _i in range(len(T))])
    dres_ss = np.array([[1/np.linalg.norm(df['k123'].iloc[_i][_k]) for _k in range(3)] for _i in range(len(T))])
    return D_BRAGG_NM, delta_ss, dres_ss, l_ss


@app.cell
def _(mo):
    # Fig-δl 에러바 표시 토글 (에러바 = δ 의 FFT 반 pixel 분해능)
    errbar_switch = mo.ui.switch(value=True, label='error bar (±½ FFT pixel)')
    errbar_switch
    return (errbar_switch,)


@app.cell
def _(
    DELTA_MIN,
    D_BRAGG_NM,
    FileManager,
    K_MARKERS,
    L_MAX,
    T,
    T_COLORS,
    delta_ss,
    dres_ss,
    errbar_switch,
    l_ss,
    np,
    plt,
):
    _fig, (_ax0, _ax1) = plt.subplots(1, 2, figsize=(6.4, 2.8), constrained_layout=True)

    # 4-panel 그림과 같은 clip (clip_switch on: δ ≥ 0, l ≤ 230 nm)
    _delta = np.maximum(delta_ss, DELTA_MIN)
    _l = np.minimum(l_ss, L_MAX)

    # (a) δ vs 1/l : 역수 관계면 원점을 지나는 직선 (기울기 = d)
    _inv_l = 1/_l
    _xx = np.array([0, _inv_l.max()*1.1])
    _w = 1/dres_ss**2                                            # 분해능이 좋은 점에 큰 가중치
    _d_fit = (_w*_inv_l*_delta).sum()/(_w*_inv_l**2).sum()       # 원점 통과 가중 최소제곱
    _ax0.plot(_xx, D_BRAGG_NM*_xx, 'k-', lw=0.8, label=rf'$d$ = {D_BRAGG_NM:.3f} nm')
    # _ax0.plot(_xx, _d_fit*_xx, 'k--', lw=0.8, label=rf'fit: {_d_fit:.3f} nm')

    # (b) δ·l vs T : 역수 관계면 상수 d. 에러바 = 반 pixel 분해능 × l
    _show_err = errbar_switch.value                              # off 면 yerr=None -> 에러바 없이 점만
    for _i in range(len(T)):
        for _k in range(3):
            _kw = dict(color=T_COLORS[_i], marker=K_MARKERS[_k], alpha=0.6, ls='none', capsize=1.5, elinewidth=0.6)
            _err = dres_ss[_i, _k]/2
            _ax0.errorbar(_inv_l[_i, _k], _delta[_i, _k], yerr=_err if _show_err else None, **_kw)
            _ax1.errorbar(T[_i], _delta[_i, _k]*_l[_i, _k], yerr=_err*_l[_i, _k] if _show_err else None, **_kw)

    _ax0.axhline(0, color='k', lw=0.5)
    _ax0.set_xlim(0, _xx[1])
    _ax0.set_xlabel(r'$1/l^{2\pi}$ (nm$^{-1}$)')
    _ax0.set_ylabel(r'$\delta$ (r.l.u.)')
    _ax0.legend(frameon=False, fontsize=7, loc='upper left')

    _ax1.axhline(D_BRAGG_NM, color='k', lw=0.8)
    _ax1.axhline(0, color='k', lw=0.5)
    for _tc in [87, 107, 118]:
        _ax1.axvline(_tc, linestyle='--', color='k', linewidth=.5)
    _ax1.set_ylim(-1, 2)
    _ax1.set_xlabel(r'$T$ [K]')
    _ax1.set_ylabel(r'$\delta \cdot l^{2\pi}$ (nm)')

    _fm = FileManager('assets', 'I02', 'l_delta')
    _fm.timestamp()
    _fn = _fm.get_filepath('whole', 'svg')
    _fig.savefig(_fn)
    print(_fn)
    _fig
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
