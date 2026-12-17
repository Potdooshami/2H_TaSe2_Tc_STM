import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # InTaS2 raw
    """)


@app.cell
def _():
    import gwyfile
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patheffects import withStroke
    from imagingPhase.get_phimap import kdisplacementmap

    return LogNorm, gwyfile, kdisplacementmap, mo, np, plt, withStroke


@app.cell(hide_code=True)
def _(gwyfile, mo):
    # raw 데이터: Gwyddion 파일 안의 채널을 번호로 모두 읽는다 (제목은 겹칠 수 있어 번호를 쓴다)
    path_0113 = mo.notebook_dir() / "data" / "raw_files" / "In07TaS2_s1p1_0113.gwy"
    gwy_0113 = gwyfile.load(str(path_0113))
    ch_0113 = {
        int(_k.split("/")[1]): gwy_0113[_k]
        for _k in sorted(gwy_0113)
        if _k.count("/") == 2 and _k.endswith("/data")
    }
    meta_0113 = dict(gwy_0113["/0/meta"])

    mo.ui.table(
        [
            {
                "채널": _i,
                "제목": gwy_0113.get(f"/{_i}/data/title", ""),
                "픽셀 (y, x)": str(_d.data.shape),
                "크기 x": f"{_d.xreal:.4g} {_d['si_unit_xy'].unitstr}",
                "크기 y": f"{_d.yreal:.4g} {_d['si_unit_xy'].unitstr}",
                "최소": f"{_d.data.min():.4g}",
                "최대": f"{_d.data.max():.4g}",
                "값 단위": _d["si_unit_z"].unitstr,
            }
            for _i, _d in sorted(ch_0113.items())
        ],
        selection=None,
        page_size=20,
    )
    return (ch_0113,)


@app.cell(hide_code=True)
def _(ch_0113, plt):
    # Z (Forward): Gwyddion 에서 평면 보정(level)과 최솟값 0 맞춤(fix_zero)만 거쳐 저장된 값. 길이 nm, 높이 pm
    z_0113 = ch_0113[0].data  # (y, x), m
    L_0113 = ch_0113[0].xreal * 1e9  # nm

    _fig, _ax = plt.subplots(figsize=(6, 5))
    _im = _ax.imshow(
        (z_0113 - z_0113.mean()) * 1e12,
        cmap="afmhot",
        extent=[0, L_0113, ch_0113[0].yreal * 1e9, 0],
    )
    _ax.set(xlabel="x (nm)", ylabel="y (nm)", title="In07TaS2_s1p1_0113, Z (Forward), plane-leveled")
    _fig.colorbar(_im, ax=_ax, label="z - mean (pm)")
    _fig
    return L_0113, z_0113


@app.cell(hide_code=True)
def _(L_0113, LogNorm, np, plt, withStroke, z_0113):
    # Z (Forward) 전체 영역의 FFT 크기. Hann 창 적용, k = 1/길이 (2π 없음), 축 방향은 위 실공간 그림과 같음 (y 아래쪽이 +)
    _n = z_0113.shape[0]
    _w = np.outer(np.hanning(_n), np.hanning(_n))
    fft_0113 = np.fft.fftshift(np.fft.fft2((z_0113 - z_0113.mean()) * _w)) / _w.sum()  # m, 복소수
    k_0113 = np.fft.fftshift(np.fft.fftfreq(_n, d=L_0113 / _n))  # nm^-1

    # 2x2 피크: 대략 위치(_seed) 근처의 최댓값을 4배 zero-padding FFT 에서 찾고, q1 + q3 = q2 조건으로 최소제곱 맞춤
    _np = 4 * _n
    _F = np.abs(np.fft.fftshift(np.fft.fft2((z_0113 - z_0113.mean()) * _w, s=(_np, _np))))
    _kp = np.fft.fftshift(np.fft.fftfreq(_np, d=L_0113 / _n))
    _KX, _KY = np.meshgrid(_kp, _kp)
    _peak = []
    for _seed in [(1.77, -0.13), (0.77, -1.63), (-1.00, -1.47)]:
        _near = np.hypot(_KX - _seed[0], _KY - _seed[1]) < 0.15
        _j = np.argmax(np.where(_near, _F, 0))
        _peak.append([_KX.flat[_j], _KY.flat[_j]])
    _q1, _q3 = np.linalg.lstsq(np.array([[1, 0], [1, 1], [0, 1]]), np.array(_peak), rcond=None)[0]
    b1_0113, b2_0113 = 2 * _q1, 2 * _q3  # 1x1 역격자 벡터 (kx, ky), 사이각 120도, nm^-1

    # 기저: a1 위, a2 왼쪽 아래, a3 오른쪽 아래 (a1 + a2 + a3 = 0). 아래 배열은 행 순서가 i = 1, 2, 3
    # q (1x1), q'' (2x2) 는 a_i 에 수직. q' (r3xr3) 는 1x1 에서 30도 돌아가 있어 a_i 에 평행. 세 종류 모두 i 에 대한 합이 0
    # 1x1 과 r3 는 피크를 찾은 것이 아니라 2x2 피크에서 계산한 예상 위치
    q1x1_0113 = np.array([b1_0113, b2_0113, -b1_0113 - b2_0113])  # q_i
    qr3_0113 = (np.roll(q1x1_0113, -1, axis=0) - np.roll(q1x1_0113, -2, axis=0)) / 3  # q'_1 = (q_2 - q_3) / 3, 순환
    q2x2_0113 = q1x1_0113 / 2  # q''_i

    # 1x1 실공간 격자 벡터 (x, y), nm: a_i·q_i = 0, a_1·q_2 = a_2·q_3 = a_3·q_1 = 1
    _a1 = np.linalg.solve(q1x1_0113[[0, 1]], [0, 1])
    _a2 = np.linalg.solve(q1x1_0113[[1, 2]], [0, 1])
    a_0113 = np.array([_a1, _a2, -_a1 - _a2])
    a_colors = ["#ff0000", "#00a000", "#0040ff"]  # a1, a2, a3 = R, G, B (q_i, q'_i, q''_i 도 같은 색)

    _dk = k_0113[1] - k_0113[0]
    _e0, _e1 = k_0113[0] - _dk / 2, k_0113[-1] + _dk / 2
    _kmax = 5  # 표시 범위 (nm^-1)

    _fig, _ax = plt.subplots(figsize=(6, 5))
    _im = _ax.imshow(
        np.abs(fft_0113) * 1e12,
        cmap="gray_r",
        norm=LogNorm(vmin=0.01, vmax=3),
        extent=[_e0, _e1, _e1, _e0],
        interpolation="nearest",
    )
    _ax.set(
        xlim=(-_kmax, _kmax),
        ylim=(_kmax, -_kmax),
        xlabel="kx (1/nm)",
        ylabel="ky (1/nm)",
        title="In07TaS2_s1p1_0113, FFT of Z (Forward)",
    )
    # 색은 방향 i (R, G, B), 선 모양은 q 종류
    for _qs, _r, _ls, _sym, _lab in [
        (q1x1_0113, 0.2, "-", "q", "1x1 (atomic lattice)"),
        (q2x2_0113, 0.2, ":", "q''", "2x2"),
        (qr3_0113, 0.4, "--", "q'", "r3xr3 (expected)"),
    ]:
        _ax.plot([], [], color="black", ls=_ls, lw=1.5, label=f"${_sym}$: {_lab}")
        for _i, _q in enumerate(_qs):
            for _s in (1, -1):
                _ax.add_patch(plt.Circle(_s * _q, _r, fill=False, ec=a_colors[_i], ls=_ls, lw=1.5))
            # +q_i 쪽에만 이름
            _ax.annotate(f"${_sym}_{_i + 1}$", _q, xytext=_q * (1 + (_r + 0.3) / np.hypot(*_q)),
                         color=a_colors[_i], fontsize=9, ha="center", va="center",
                         path_effects=[withStroke(linewidth=2, foreground="white")])
    _ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7)
    _fig.colorbar(_im, ax=_ax, label="|FFT| (pm, log scale)", extend="both")
    _fig
    return a_0113, a_colors, q1x1_0113, q2x2_0113, qr3_0113


@app.cell(hide_code=True)
def _(mo):
    # 마스크: 각 피크 중심의 가우시안 exp(-|k - q|^2 / 2σ^2). 실공간 분해능(σ)은 1 / (2π σ_k)
    sigma_k = mo.ui.slider(
        0.05, 0.5, step=0.05, value=0.25, debounce=True, show_value=True, label="마스크 폭 σ_k (nm⁻¹)"
    )
    sigma_k
    return (sigma_k,)


@app.cell(hide_code=True)
def _(L_0113, np, q1x1_0113, q2x2_0113, qr3_0113, sigma_k, z_0113):
    # 피크 하나(±q)만 남기고 역변환. 창 함수를 곱하지 않은 FFT 를 쓴다 (Hann 을 곱하면 결과 세기가 가장자리로 갈수록 줄어듦)
    # psi: +q 쪽만 남긴 복소수 이미지 (m). ±q 를 모두 남긴 실수 이미지는 2 Re(psi)
    def masked_ifft(z, L, q, sigma):
        _k = np.fft.fftfreq(z.shape[0], d=L / z.shape[0])
        _kx, _ky = np.meshgrid(_k, _k)
        _mask = np.exp(-((_kx - q[0]) ** 2 + (_ky - q[1]) ** 2) / (2 * sigma**2))
        return np.fft.ifft2(np.fft.fft2(z - z.mean()) * _mask)

    qs_0113 = {"q": q1x1_0113, "q'": qr3_0113, "q''": q2x2_0113}
    psi_0113 = {
        _name: np.array([masked_ifft(z_0113, L_0113, _q, sigma_k.value) for _q in _qs])
        for _name, _qs in qs_0113.items()
    }  # 각각 (i, y, x)
    return psi_0113, qs_0113


@app.cell(hide_code=True)
def _(mo):
    # 아래 그림에 보일 q 종류와 방향 i (여러 개 선택 가능)
    sel_q = mo.ui.multiselect(
        options={"q (1×1)": "q", "q′ (√3×√3)": "q'", "q″ (2×2)": "q''"},
        value=["q (1×1)", "q′ (√3×√3)", "q″ (2×2)"],
        label="q 종류",
    )
    sel_i = mo.ui.multiselect(options={"1": 0, "2": 1, "3": 2}, value=["1", "2", "3"], label="i")
    mo.hstack([sel_q, sel_i], justify="start", gap=2)
    return sel_i, sel_q


@app.cell(hide_code=True)
def _(
    L_0113,
    a_0113,
    a_colors,
    mo,
    np,
    plt,
    psi_0113,
    qs_0113,
    sel_i,
    sel_q,
    withStroke,
):
    # 역변환 이미지 2 Re(psi). 행: q 종류 / 열: i. 화살표는 a_i 방향 (a1, a2, a3 = R, G, B)
    # 색 범위는 q 종류마다 i = 1, 2, 3 전체로 정해서, 선택을 바꿔도 변하지 않는다
    _names = [_name for _name in qs_0113 if _name in sel_q.value]
    _is = sorted(sel_i.value)
    mo.stop(not _names or not _is, mo.md("q 종류와 i 를 하나 이상 선택하세요."))

    # 칸 하나의 크기 (inch). 칸이 많으면 줄여서 전체 그림이 marimo 출력 한도를 넘지 않게 한다
    _size = min(7, 9 / np.sqrt(len(_names) * len(_is)))
    _fig, _axs = plt.subplots(
        len(_names), len(_is), figsize=(_size * len(_is) + 1, _size * len(_names) + 0.5),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )
    _struct = {"q": "1x1", "q'": "r3xr3", "q''": "2x2"}
    _edge = [withStroke(linewidth=4, foreground="white")]
    for _row, _name in zip(_axs, _names):
        _imgs = 2 * psi_0113[_name].real * 1e12  # pm
        _v = np.percentile(np.abs(_imgs), 99.5)
        for _ax, _i in zip(_row, _is):
            _im = _ax.imshow(
                _imgs[_i], cmap="afmhot", vmin=-_v, vmax=_v, extent=[0, L_0113, L_0113, 0], interpolation="antialiased"
            )
            _q = qs_0113[_name][_i]
            _ax.set_title(f"${_name}_{_i + 1}$ ({_struct[_name]}), |k| = {np.hypot(*_q):.2f} 1/nm", fontsize=10)
            _d = a_0113[_i] / np.hypot(*a_0113[_i]) * 4
            _p = np.array([4, 26]) - _d / 2
            _arrow = _ax.annotate(
                "", xy=_p + _d, xytext=_p, arrowprops=dict(arrowstyle="->", color=a_colors[_i], lw=2.5)
            )
            _arrow.arrow_patch.set_path_effects([withStroke(linewidth=5, foreground="white")])
            _ax.text(7, 26, f"$a_{_i + 1}$", color=a_colors[_i], fontsize=14, va="center", path_effects=_edge)
        _fig.colorbar(_im, ax=_row, label="filtered z (pm)", shrink=0.9, extend="both")
    for _ax in _axs[-1]:
        _ax.set_xlabel("x (nm)")
    for _ax in _axs[:, 0]:
        _ax.set_ylabel("y (nm)")
    _fig


@app.cell(hide_code=True)
def _(L_0113, kdisplacementmap, np, qr3_0113, sigma_k, z_0113):
    # r3xr3 spatial lock-in (피에조 왜곡 보정 없음): z = Σ A_i cos(2π q'_i·r + φ'_i) 에서 A_i(r), φ'_i(r) 을 구한다
    # kdisplacementmap: 기준파를 곱하고 가우시안으로 평균. k 는 (ky, kx) 를 픽셀 단위로 받고, 결과가 (A/2) exp(-iφ) 라서 켤레를 취해 2 를 곱한다
    # 평균 폭은 위 슬라이더의 σ_k 와 같은 분해능: σ_r = 1 / (2π σ_k). 위상의 원점은 이미지 왼쪽 위 (x = y = 0)
    lockin_sig_px = 1 / (2 * np.pi * sigma_k.value) * z_0113.shape[0] / L_0113
    lockin_r3 = np.array(
        [2 * np.conj(kdisplacementmap(z_0113 - z_0113.mean(), _q[::-1] * L_0113, lockin_sig_px)) for _q in qr3_0113]
    )
    amp_r3 = np.abs(lockin_r3)  # (i, y, x), m
    phi_r3 = np.angle(lockin_r3)  # (i, y, x), -π ~ π
    return amp_r3, lockin_sig_px, phi_r3


@app.cell(hide_code=True)
def _(L_0113, a_colors, amp_r3, np, phi_r3, plt):
    # 위: 위상 φ'_i (위상만 표시) / 아래: 진폭 A_i. 열은 i = 1, 2, 3
    _size = 3.6
    _fig, _axs = plt.subplots(
        2, 3, figsize=(_size * 3 + 1, _size * 2 + 0.5),
        sharex=True, sharey=True, layout="constrained",
    )
    _ext = [0, L_0113, L_0113, 0]
    _vmax = np.percentile(amp_r3, 99.5) * 1e12
    for _ax_p, _ax_a, _i in zip(_axs[0], _axs[1], range(3)):
        _ax_p.imshow(phi_r3[_i], cmap="hsv", vmin=-np.pi, vmax=np.pi, extent=_ext, interpolation="nearest")
        _im_a = _ax_a.imshow(amp_r3[_i] * 1e12, cmap="gray", vmin=0, vmax=_vmax, extent=_ext)
        _ax_p.set_title(f"$\\phi'_{_i + 1}$ (r3xr3)", color=a_colors[_i])
        _ax_a.set_title(f"$A_{_i + 1}$", color=a_colors[_i])
    _cb = _fig.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(-np.pi, np.pi), cmap="hsv"), ax=_axs[0], label="phase (rad)", shrink=0.9
    )
    _cb.set_ticks(np.arange(-3, 4) * np.pi / 3, labels=["-π", "-2π/3", "-π/3", "0", "π/3", "2π/3", "π"])
    _fig.colorbar(_im_a, ax=_axs[1], label="amplitude (pm)", shrink=0.9, extend="max")
    for _ax in _axs[-1]:
        _ax.set_xlabel("x (nm)")
    for _ax in _axs[:, 0]:
        _ax.set_ylabel("y (nm)")
    _fig


@app.cell(hide_code=True)
def _(L_0113, kdisplacementmap, lockin_sig_px, np, q1x1_0113, z_0113):
    # 1x1 spatial lock-in: z = Σ A_i cos(2π q_i·r + φ_i) 에서 A_i(r), φ_i(r). 방법과 평균 폭은 위 r3xr3 lock-in 과 같다
    lockin_1x1 = np.array(
        [2 * np.conj(kdisplacementmap(z_0113 - z_0113.mean(), _q[::-1] * L_0113, lockin_sig_px)) for _q in q1x1_0113]
    )
    amp_1x1 = np.abs(lockin_1x1)  # (i, y, x), m
    phi_1x1 = np.angle(lockin_1x1)  # (i, y, x), -π ~ π
    return (phi_1x1,)


@app.cell(hide_code=True)
def _(L_0113, a_colors, np, phi_1x1, plt):
    # 1x1 위상 φ_i (위상만 표시)
    _size = 3.6
    _fig, _axs = plt.subplots(1, 3, figsize=(_size * 3 + 1, _size), sharex=True, sharey=True, layout="constrained")
    for _i, _ax in enumerate(_axs):
        _im = _ax.imshow(
            phi_1x1[_i], cmap="hsv", vmin=-np.pi, vmax=np.pi, extent=[0, L_0113, L_0113, 0], interpolation="nearest"
        )
        _ax.set_title(f"$\\phi_{_i + 1}$ (1x1)", color=a_colors[_i])
        _ax.set_xlabel("x (nm)")
    _axs[0].set_ylabel("y (nm)")
    _cb = _fig.colorbar(_im, ax=_axs, label="phase (rad)", shrink=0.9)
    _cb.set_ticks(np.arange(-3, 4) * np.pi / 3, labels=["-π", "-2π/3", "-π/3", "0", "π/3", "2π/3", "π"])
    _fig


@app.cell(hide_code=True)
def _(L_0113, kdisplacementmap, np, q1x1_0113, unwrap_phase, z_0113):
    # 변위 맵 u(r): 왜곡된 이미지를 z(r) = z0(r - u(r)) 로 보면 φ_i = -2π q_i·u + 상수 → q_1, q_2 두 식으로 u 가 정해진다
    # 평균 폭 1.5 nm: 위상 소용돌이가 이미지 전체에서 하나도 없는 가장 좁은 폭 (소용돌이가 있으면 u 에 격자 벡터만큼 가짜 도약이 생김)
    sig_u_nm = 1.5
    _n = z_0113.shape[0]
    _phi = np.array([
        unwrap_phase(np.angle(np.conj(
            kdisplacementmap(z_0113 - z_0113.mean(), _q[::-1] * L_0113, sig_u_nm * _n / L_0113)
        )))
        for _q in q1x1_0113[:2]
    ])
    u_0113 = -np.einsum("ij,jyx->iyx", np.linalg.inv(q1x1_0113[:2]), _phi) / (2 * np.pi)  # (x, y 성분), nm. y 는 아래쪽이 +
    u_0113 = u_0113 - u_0113.mean(axis=(1, 2), keepdims=True)  # 상수(전체 평행이동)는 정할 수 없어 평균을 0 으로
    return (u_0113,)


@app.cell(hide_code=True)
def _(L_0113, np, plt, u_0113, z_0113):
    # 변위 맵. 왼쪽부터 u_x (오른쪽 +), u_y (아래쪽 +), 변위 방향과 크기 (화살표는 실제 길이의 10배)
    _size = 3.8
    _fig, _axs = plt.subplots(1, 3, figsize=(_size * 3 + 1.5, _size), sharex=True, sharey=True, layout="constrained")
    _ext = [0, L_0113, L_0113, 0]
    _v = np.abs(u_0113).max() * 1e3  # pm
    for _ax, _u, _name in zip(_axs, u_0113, ["u_x", "u_y"]):
        _im = _ax.imshow(_u * 1e3, cmap="RdBu_r", vmin=-_v, vmax=_v, extent=_ext)
        _ax.set_title(f"${_name}$")
    _fig.colorbar(_im, ax=_axs[:2], label="displacement (pm)", shrink=0.9)

    _axs[2].imshow(z_0113, cmap="gray", extent=_ext, alpha=0.6)
    _step = 32
    _c = (np.arange(_step // 2, z_0113.shape[0], _step) + 0.5) * L_0113 / z_0113.shape[0]
    _ux, _uy = u_0113[:, _step // 2 :: _step, _step // 2 :: _step]
    _axs[2].quiver(
        *np.meshgrid(_c, _c), _ux, _uy, color="tab:red", angles="xy", scale_units="xy", scale=0.1, width=0.006
    )
    _axs[2].set_title("u (arrows x10)")
    _axs[2].set(xlim=(0, L_0113), ylim=(L_0113, 0))
    for _ax in _axs:
        _ax.set_xlabel("x (nm)")
    _axs[0].set_ylabel("y (nm)")
    _fig


@app.cell(hide_code=True)
def _(L_0113, kdisplacementmap, lockin_sig_px, np, qr3_0113, u_0113, z_0113):
    # 변위 맵으로 되돌린 이미지 z(r + u) 에서 r3xr3 lock-in 을 다시 한다 (방법과 평균 폭은 보정 전과 같음)
    from scipy.ndimage import map_coordinates

    _n = z_0113.shape[0]
    z_undist = map_coordinates(
        z_0113, np.indices((_n, _n)) + u_0113[::-1] * _n / L_0113, order=3, mode="nearest"
    )  # (y, x), m
    lockin_r3_undist = np.array(
        [2 * np.conj(kdisplacementmap(z_undist - z_undist.mean(), _q[::-1] * L_0113, lockin_sig_px)) for _q in qr3_0113]
    )
    # 위상 원점 선택: 같은 도메인에서 φ'_1 = φ'_2 = φ'_3 이 되는 위치로 옮긴다
    # 뺀 상수의 합이 0 이므로 원점의 평행이동과 같고, 도메인 사이의 위상 차이는 변하지 않는다
    _off = np.array([np.angle((lockin_r3_undist[_i] * np.conj(lockin_r3_undist[0])).sum()) for _i in range(3)])
    lockin_r3_undist = lockin_r3_undist * np.exp(-1j * (_off - _off.mean()))[:, None, None]
    phi_r3_undist = np.angle(lockin_r3_undist)  # (i, y, x), -π ~ π
    return phi_r3_undist, z_undist


@app.cell(hide_code=True)
def _(L_0113, a_colors, np, phi_r3_undist, plt):
    # 변위 보정 후 r3xr3 위상 φ'_i (위상만 표시). 같은 도메인은 세 그림에서 같은 색
    _size = 3.6
    _fig, _axs = plt.subplots(1, 3, figsize=(_size * 3 + 1, _size), sharex=True, sharey=True, layout="constrained")
    for _i, _ax in enumerate(_axs):
        _im = _ax.imshow(
            phi_r3_undist[_i], cmap="hsv", vmin=-np.pi, vmax=np.pi, extent=[0, L_0113, L_0113, 0], interpolation="nearest"
        )
        _ax.set_title(f"$\\phi'_{_i + 1}$ (r3xr3), undistorted", color=a_colors[_i])
        _ax.set_xlabel("x (nm)")
    _axs[0].set_ylabel("y (nm)")
    _cb = _fig.colorbar(_im, ax=_axs, label="phase (rad)", shrink=0.9)
    _cb.set_ticks(np.arange(-3, 4) * np.pi / 3, labels=["-π", "-2π/3", "-π/3", "0", "π/3", "2π/3", "π"])
    _fig


@app.cell(hide_code=True)
def _(L_0113, amp_r3, kdisplacementmap, np, phi_r3, q1x1_0113, z_0113):
    # 피에조 왜곡 보정: 원자 격자(1x1)는 원래 완전한 주기라고 보고, 1x1 위상의 변화를 왜곡으로 여겨 뺀다
    # q'_1 = (q_2 - q_3) / 3 이므로 φ'_1(보정) = φ'_1 - (φ_2 - φ_3) / 3, 나머지는 순환 (imagingPhase 의 phi2Hrecover 와 같은 원리)
    # q_3 피크는 오른쪽 영역에서 너무 약해 위상이 불안정하므로, 강한 q_1, q_2 만 재고 φ_3 = -φ_1 - φ_2 로 둔다
    from skimage.restoration import unwrap_phase

    sig_latt_nm = 2.0  # 1x1 lock-in 의 평균 폭 (실공간 σ). 신호가 약해 r3xr3 보다 넓게 잡음
    _n = z_0113.shape[0]
    _phi = [
        unwrap_phase(np.angle(np.conj(
            kdisplacementmap(z_0113 - z_0113.mean(), _q[::-1] * L_0113, sig_latt_nm * _n / L_0113)
        )))
        for _q in q1x1_0113[:2]
    ]
    phi_latt = np.array([_phi[0], _phi[1], -_phi[0] - _phi[1]])  # φ_1, φ_2, φ_3

    # 비교용 영역: 오른쪽 r3xr3 영역 (가장자리 제외) 에서 세 진폭의 기하평균이 큰 절반
    _yy, _xx = np.indices((_n, _n)) * L_0113 / _n
    _amp = amp_r3.prod(axis=0) ** (1 / 3)
    _right = (_xx > 17) & (_xx < 29) & (_yy > 1) & (_yy < 29)
    mask_r3 = _right & (_amp > np.median(_amp[_right]))

    distort_r3 = (np.roll(phi_latt, -1, axis=0) - np.roll(phi_latt, -2, axis=0)) / 3
    # 위상의 상수항은 임의라서, 비교 영역의 평균 보정량이 0 이 되게 한다 (보정 전 그림과 색을 비교하기 위함)
    distort_r3 = distort_r3 - distort_r3[:, mask_r3].mean(axis=1)[:, None, None]
    phi_r3_corr = np.angle(np.exp(1j * (phi_r3 - distort_r3)))  # (i, y, x), -π ~ π
    return mask_r3, phi_r3_corr, unwrap_phase


@app.cell(hide_code=True)
def _(L_0113, a_colors, mask_r3, np, phi_r3, phi_r3_corr, plt):
    # 피에조 보정 후. 위: 위상 φ'_i (위상만 표시) / 아래: 오른쪽 r3xr3 영역의 위상 분포, 보정 전(회색)과 후(색)
    _size = 3.6
    _fig, _axs = plt.subplots(
        2, 3, figsize=(_size * 3 + 1, _size * 1.75), height_ratios=[1, 0.6], layout="constrained"
    )
    _bins = np.linspace(-np.pi, np.pi, 49)
    _ticks = np.arange(-3, 4) * np.pi / 3
    _labels = ["-π", "-2π/3", "-π/3", "0", "π/3", "2π/3", "π"]
    for _i in range(3):
        _ax_p, _ax_h = _axs[:, _i]
        _ax_p.imshow(
            phi_r3_corr[_i], cmap="hsv", vmin=-np.pi, vmax=np.pi,
            extent=[0, L_0113, L_0113, 0], interpolation="nearest",
        )
        _ax_p.set_title(f"$\\phi'_{_i + 1}$ (r3xr3), corrected", color=a_colors[_i])
        _ax_p.set_xlabel("x (nm)")
        _ax_h.hist(phi_r3[_i][mask_r3], bins=_bins, density=True, color="0.75", label="before")
        _ax_h.hist(
            phi_r3_corr[_i][mask_r3], bins=_bins, density=True, histtype="step", color=a_colors[_i], lw=1.8, label="after"
        )
        _ax_h.set_xticks(_ticks, _labels)
        _ax_h.set_xlim(-np.pi, np.pi)
        _ax_h.set_xlabel("phase (rad)")
        _ax_h.legend(fontsize=8)
    _axs[0, 0].set_ylabel("y (nm)")
    _axs[1, 0].set_ylabel("probability density")
    _cb = _fig.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(-np.pi, np.pi), cmap="hsv"), ax=_axs[0], label="phase (rad)", shrink=0.9
    )
    _cb.set_ticks(_ticks, labels=_labels)
    _fig


@app.cell(hide_code=True)
def _(L_0113, kdisplacementmap, np, q2x2_0113, qr3_0113, z_undist):
    # 오른쪽 r3xr3 영역을 세 위상 상태로 세그멘테이션
    # 세 상태는 서로 격자 벡터만큼 평행이동한 것이라 φ'_1, φ'_2, φ'_3 이 함께 ±2π/3 씩 다르다
    # → 원점을 맞춘 세 lock-in 을 더한 S(r) 하나로 상태가 정해진다: arg S = 0, 2π/3, 4π/3 중 가장 가까운 것
    from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter
    from skimage.measure import label

    sig_seg_nm = 0.3  # r3xr3 lock-in 의 평균 폭. 세 방향을 더하면 잡음이 줄어 위의 위상 맵(0.64 nm)보다 좁게 잡을 수 있다
    sig_region_nm = 0.45  # 2x2 진폭의 평균 폭
    _px = L_0113 / z_undist.shape[0]
    _z = z_undist - gaussian_filter(z_undist, 1 / _px)  # 완만한 높낮이 제거


    def _lockin(q, sig_nm):
        return 2 * np.conj(kdisplacementmap(_z, q[::-1] * L_0113, sig_nm / _px))


    # 1) r3xr3 영역: 2x2 진폭이 왼쪽 영역 값의 절반보다 큰 가장 큰 덩어리를 2x2 로 보고, 그 나머지
    _amp_2x2 = np.mean([np.abs(_lockin(_q, sig_region_nm)) for _q in q2x2_0113], axis=0)
    _lab = label(_amp_2x2 > np.median(_amp_2x2[:, : int(12 / _px)]) / 2, connectivity=1)
    region_r3 = ~binary_fill_holes(_lab == np.bincount(_lab.ravel())[1:].argmax() + 1)  # (y, x)

    # 2) 세 방향의 위상 원점을 맞춰 더하고, 세 상태가 arg S = 0, ±2π/3 에 오도록 전체 위상을 돌린다
    _psi = np.array([_lockin(_q, sig_seg_nm) for _q in qr3_0113])
    _off = np.array([np.angle((_psi[_i] * np.conj(_psi[0]))[region_r3].sum()) for _i in range(3)])
    S_r3 = (_psi * np.exp(-1j * _off)[:, None, None]).mean(axis=0)
    S_r3 = S_r3 * np.exp(-1j * np.angle((S_r3[region_r3] ** 3).sum()) / 3)

    # 3) 픽셀마다 가장 가까운 상태 (0, 1, 2 = A, B, C). 이름은 임의이고 상태 사이의 차이만 의미가 있다
    _state = np.array([(S_r3 * np.exp(-2j * np.pi * _k / 3)).real for _k in range(3)]).argmax(axis=0)

    # 4) r3xr3 단위 세포 하나보다 작은 조각은 잡음으로 보고 가장 가까운 이웃 도메인에 합친다
    _cell_px = 1 / np.abs(np.linalg.det(qr3_0113[:2])) / _px**2
    _small = np.zeros_like(region_r3)
    for _k in range(3):
        _lab = label((_state == _k) & region_r3, connectivity=1)
        _tiny = np.bincount(_lab.ravel()) < _cell_px
        _tiny[0] = False
        _small |= _tiny[_lab]
    _near = distance_transform_edt(_small | ~region_r3, return_distances=False, return_indices=True)
    seg_r3 = np.where(region_r3, _state[tuple(_near)], -1)  # (y, x). -1: 2x2 영역
    return gaussian_filter, seg_r3


@app.cell(hide_code=True)
def _(L_0113, np, plt, seg_r3, z_undist):
    # 세그멘테이션 결과. 왼쪽: 토포그래피 위에 도메인 경계 / 오른쪽: 세 상태 A, B, C (색은 a1, a2, a3 의 RGB 와 무관)
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    seg_colors = ["#e69f00", "#00a8a8", "#a050c8"]
    _fig, _axs = plt.subplots(1, 2, figsize=(13, 6.6), sharex=True, sharey=True, layout="constrained")
    _ext = [0, L_0113, L_0113, 0]
    _c = (np.arange(seg_r3.shape[0]) + 0.5) * L_0113 / seg_r3.shape[0]
    for _ax in _axs:
        _ax.imshow(
            z_undist, cmap="gray", extent=_ext, vmin=np.percentile(z_undist, 1), vmax=np.percentile(z_undist, 99.5)
        )
        _ax.set_xlabel("x (nm)")
    for _k in range(3):
        _axs[0].contour(_c, _c, seg_r3 == _k, levels=[0.5], colors="cyan", linewidths=0.8)
    _axs[1].imshow(
        np.ma.masked_less(seg_r3, 0), cmap=ListedColormap(seg_colors), vmin=-0.5, vmax=2.5,
        extent=_ext, alpha=0.55, interpolation="nearest",
    )
    _frac = [(seg_r3 == _k).sum() / (seg_r3 >= 0).sum() for _k in range(3)]
    _axs[1].legend(
        handles=[
            Patch(color=seg_colors[_k], label=f"{'ABC'[_k]}: {['0', '+2π/3', '-2π/3'][_k]}  ({_frac[_k]:.0%})")
            for _k in range(3)
        ],
        loc="upper left", title="r3xr3 phase state (area)",
    )
    _axs[0].set_title("domain boundaries")
    _axs[1].set_title("three r3xr3 phase states")
    _axs[0].set_ylabel("y (nm)")
    _axs[0].set(xlim=(0, L_0113), ylim=(L_0113, 0))
    _fig
    return (seg_colors,)


@app.cell(hide_code=True)
def _(L_0113, gaussian_filter, np, q1x1_0113, seg_r3, u_0113, z_undist):
    # 인듐 원자 라벨링: 밝은 점 하나를 In 원자 하나로 보고 모두 찾아 번호, 격자 좌표 (m, n), 구조를 붙인다
    import pandas as pd
    from scipy.ndimage import median_filter
    from skimage.feature import peak_local_max

    _N = z_undist.shape[0]
    _px = L_0113 / _N

    # 1) 원자 크기의 밝은 점만 남긴 이미지 (가우시안 0.08 nm - 0.25 nm) 의 극대점. 높이 문턱은 0 이라 약한 점도 버리지 않는다
    _h = gaussian_filter(z_undist, 0.08 / _px) - gaussian_filter(z_undist, 0.25 / _px)
    _pk = peak_local_max(_h, min_distance=3, threshold_abs=0, exclude_border=False)
    _pk = _pk[np.lexsort((_pk[:, 1], _pk[:, 0]))]  # 번호 순서: 위에서 아래로, 같은 줄은 왼쪽부터

    # 2) 극대점 주변 3x3 픽셀에 이차 곡면을 맞춰 픽셀보다 정밀한 위치를 구한다
    _hp = np.pad(_h, 1, mode="edge")
    _pos = []
    for _y, _x in _pk:
        _w = _hp[_y : _y + 3, _x : _x + 3]
        _hxy = (_w[2, 2] + _w[0, 0] - _w[2, 0] - _w[0, 2]) / 4
        _hess = [[_w[2, 1] + _w[0, 1] - 2 * _w[1, 1], _hxy], [_hxy, _w[1, 2] + _w[1, 0] - 2 * _w[1, 1]]]
        _grad = [(_w[2, 1] - _w[0, 1]) / 2, (_w[1, 2] - _w[1, 0]) / 2]
        _dy, _dx = np.clip(-np.linalg.solve(_hess, _grad), -0.5, 0.5)
        _pos.append([_x + _dx + 0.5, _y + _dy + 0.5])
    _pos = np.array(_pos) * _px  # (x, y), nm, 왜곡을 편 좌표
    _iy, _ix = _pk.T
    _edge = ((_pk <= 1) | (_pk >= _N - 2)).any(axis=1)  # 이미지 가장자리에서 잘린 점

    # 3) 가장 가까운 1x1 격자점 (m, n): q_1·r = m + 상수, q_2·r = n + 상수
    _f = _pos @ q1x1_0113[:2].T
    _o = np.angle(np.exp(2j * np.pi * _f[~_edge]).mean(axis=0)) / (2 * np.pi)
    _mn = np.round(_f - _o).astype(int)
    _res = np.linalg.norm((_f - _o - _mn) @ np.linalg.inv(q1x1_0113[:2]).T, axis=1)  # 격자점에서 벗어난 거리, nm

    # 4) 구조: 2x2 또는 √3 상태 A, B, C. √3 격자의 세 부격자는 (m + 2n) mod 3 으로 구분된다 (q'_1 = (q_1 + 2 q_2) / 3)
    _seg = seg_r3[_iy, _ix]
    _sub = (_mn[:, 0] + 2 * _mn[:, 1]) % 3
    _par = (_mn[:, 0] % 2) * 2 + _mn[:, 1] % 2
    _ok = np.zeros(len(_pos), bool)  # 자기 구조의 부격자 위에 있는가
    for _k in range(-1, 3):
        _s = _par if _k < 0 else _sub
        _in = _seg == _k
        _ok |= _in & (_s == np.bincount(_s[_in & ~_edge]).argmax())

    # 5) 의심스러운 점 표시: 흡착물 (주변보다 60 pm 넘게 높음) / 부격자가 안 맞음 / 격자점에서 0.1 nm 넘게 벗어남 / 이미지 가장자리
    _high = (z_undist - median_filter(z_undist, int(3 / _px)))[_iy, _ix] > 60e-12
    atoms_In = pd.DataFrame({
        "id": np.arange(1, len(_pos) + 1),
        "structure": np.array(["A", "B", "C", "2x2"])[_seg],
        "m": _mn[:, 0],
        "n": _mn[:, 1],
        "x_nm": _pos[:, 0].round(3),
        "y_nm": _pos[:, 1].round(3),
        "x_raw_nm": (_pos[:, 0] + u_0113[0][_iy, _ix]).round(3),  # 원본 이미지에서의 위치: r + u(r)
        "y_raw_nm": (_pos[:, 1] + u_0113[1][_iy, _ix]).round(3),
        "z_pm": (gaussian_filter(z_undist, 1)[_iy, _ix] * 1e12).round(1),
        "offset_pm": (_res * 1e3).round(0),
        "flag": np.select(
            [_edge, _high, ~_ok, _res > 0.1], ["edge", "adsorbate", "wrong sublattice", "off site"], default=""
        ),
    })
    return (atoms_In,)


@app.cell(hide_code=True)
def _(L_0113, atoms_In, mo, np, seg_colors, z_undist):
    # 라벨링 결과. 휠로 확대하고 점 위에 마우스를 올리면 번호, 격자 좌표, 구조가 보인다. 범례를 누르면 구조별로 켜고 끌 수 있다
    # 원 = In 원자, 빨간 테두리 = 의심스러운 점 (flag 가 있는 점 중 가장자리 제외), 흐린 점 = 이미지 가장자리
    import plotly.graph_objects as go
    from PIL import Image

    _lo, _hi = np.percentile(z_undist, [0.5, 99.7])
    _img = Image.fromarray((np.clip((z_undist - _lo) / (_hi - _lo), 0, 1) * 255).astype(np.uint8)).resize(
        (1024, 1024), Image.Resampling.BICUBIC
    )
    _fig = go.Figure()
    _fig.add_layout_image(
        source=_img, xref="x", yref="y", x=0, y=0, sizex=L_0113, sizey=L_0113, sizing="stretch", layer="below"
    )
    for _name, _color in zip(["2x2", "A", "B", "C"], ["#7ed957", *seg_colors]):
        _d = atoms_In[atoms_In["structure"] == _name]
        _bad = ~_d["flag"].isin(["", "edge"])
        _fig.add_trace(go.Scattergl(
            x=_d["x_nm"], y=_d["y_nm"], mode="markers", name=f"{_name} ({len(_d)})",
            marker=dict(
                size=6, color=_color, opacity=np.where(_d["flag"] == "edge", 0.4, 1.0),
                line=dict(color=np.where(_bad, "red", "black"), width=np.where(_bad, 2, 0.5)),
            ),
            customdata=_d[["id", "structure", "m", "n", "z_pm", "flag"]],
            hovertemplate="<b>In #%{customdata[0]}</b>  %{customdata[1]}<br>(m, n) = (%{customdata[2]}, %{customdata[3]})"
            "<br>x = %{x:.2f}, y = %{y:.2f} nm<br>z = %{customdata[4]} pm  %{customdata[5]}<extra></extra>",
        ))
    _fig.update_xaxes(range=[0, L_0113], title="x (nm)", showgrid=False, zeroline=False, constrain="domain")
    _fig.update_yaxes(range=[L_0113, 0], title="y (nm)", showgrid=False, zeroline=False, scaleanchor="x", constrain="domain")
    _fig.update_layout(
        width=850, height=850, title=f"In atoms: {len(atoms_In)}", dragmode="pan", template="plotly_white",
        legend=dict(orientation="h", y=1.04, x=0, itemsizing="constant"), margin=dict(l=50, r=20, t=90, b=50),
    )
    mo.vstack([mo.ui.plotly(_fig, config={"scrollZoom": True}), mo.ui.table(atoms_In, page_size=10, selection=None)])
    return Image, go


@app.cell(hide_code=True)
def _(atoms_In, np):
    # 모든 In 원자를 두 가지로 각각 분류한다 (어느 영역에 있든 두 라벨을 모두 붙인다)
    # 원자 위치를 r = i a1 + j a2 + 원점 으로 쓰면 (q_1·a2 = -1, q_2·a1 = +1 이므로 i = n, j = -m)
    #   1) 2x2 (Z2 x Z2): (i mod 2, j mod 2) π. a1 이동 → 첫째 성분, a2 이동 → 둘째 성분, a3 = -a1 - a2 이동 → 둘 다 바뀐다
    #   2) √3x√3 (Z3): (i + j) mod 3 · 2π/3. a1, a2, a3 어느 쪽으로 이동해도 +2π/3
    # 원점은 임의로 고를 수 있다. 왼쪽 2x2 도메인이 (0, 0), 세그멘테이션의 A 도메인이 0 이 되는 격자점으로 잡는다
    _i, _j = atoms_In["n"].to_numpy(), -atoms_In["m"].to_numpy()
    _good = (atoms_In["flag"] == "").to_numpy()
    _left = _good & (atoms_In["structure"] == "2x2").to_numpy()
    _A = _good & (atoms_In["structure"] == "A").to_numpy()
    _i0, _j0 = max(
        np.ndindex(6, 6),
        key=lambda _s: (((_i - _s[0]) % 2 == 0) & ((_j - _s[1]) % 2 == 0))[_left].mean()
        + ((_i + _j - _s[0] - _s[1]) % 3 == 0)[_A].mean(),
    )
    _i, _j = _i - _i0, _j - _j0

    names_z2z2 = ["(0,0)", "(π,0)", "(0,π)", "(π,π)"]
    names_z3 = ["0", "2π/3", "4π/3"]
    atoms_class = atoms_In[["id", "x_nm", "y_nm", "structure", "flag"]].assign(
        i=_i, j=_j, z2z2=np.array(names_z2z2)[_i % 2 + 2 * (_j % 2)], z3=np.array(names_z3)[(_i + _j) % 3]
    )
    return atoms_class, names_z2z2, names_z3


@app.cell(hide_code=True)
def _(
    Image,
    L_0113,
    atoms_class,
    go,
    mo,
    names_z2z2,
    names_z3,
    np,
    seg_colors,
    z_undist,
):
    # 두 분류의 결과. 왼쪽: 2x2 의 네 상태 / 오른쪽: √3x√3 의 세 상태. 확대와 이동은 두 그림이 함께 움직인다
    # 한 도메인 안에서는 그 구조에 맞는 분류의 색이 한 가지로 나오고, 맞지 않는 분류에서는 여러 색이 번갈아 나온다
    # 검은 x: flag 가 있는 원자 (가장자리, 흡착물, 부격자 불일치, 격자점에서 벗어남). 범례의 상태별 개수에는 넣지 않는다
    from plotly.subplots import make_subplots

    _lo, _hi = np.percentile(z_undist, [0.5, 99.7])
    _img = Image.fromarray((np.clip((z_undist - _lo) / (_hi - _lo), 0, 1) * 255).astype(np.uint8)).resize(
        (1024, 1024), Image.Resampling.BICUBIC
    )
    _fig = make_subplots(
        1, 2, shared_xaxes="all", shared_yaxes="all", horizontal_spacing=0.03,
        subplot_titles=["2×2 : Z2 × Z2 (4 states)", "√3×√3 : Z3 (3 states)"],
    )
    _schemes = [
        ("z2z2", names_z2z2, ["#f0e442", "#ff7f0e", "#17becf", "#e377c2"]),
        ("z3", names_z3, seg_colors),
    ]
    for _c, (_col, _states, _colors) in enumerate(_schemes, start=1):
        _fig.add_layout_image(
            source=_img, x=0, y=0, sizex=L_0113, sizey=L_0113, sizing="stretch", layer="below", row=1, col=_c
        )
        _flagged = atoms_class["flag"] != ""
        for _s, _color in zip([*_states, "flagged"], [*_colors, "black"]):
            _x = _s == "flagged"
            _d = atoms_class[_flagged if _x else (atoms_class[_col] == _s) & ~_flagged]
            _fig.add_trace(go.Scattergl(
                x=_d["x_nm"], y=_d["y_nm"], mode="markers", name=f"{_s}  [{len(_d)}]",
                legend="legend" if _c == 1 else "legend2",
                legendgroup="flagged" if _x else f"{_col} {_s}", showlegend=not (_x and _c == 1),  # x 는 범례 하나로 두 그림을 함께 켜고 끈다
                marker=dict(
                    size=7 if _x else 5, color=_color, symbol="x" if _x else "circle",
                    line=dict(color="white" if _x else "black", width=0.6 if _x else 0.4),  # 어두운 벽 위에서도 x 가 보이도록 얇은 흰 테두리
                ),
                customdata=_d[["id", "i", "j", "z2z2", "z3", "structure", "flag"]],
                hovertemplate="<b>In #%{customdata[0]}</b>  i = %{customdata[1]}, j = %{customdata[2]}"
                "<br>2×2: %{customdata[3]}<br>√3×√3: %{customdata[4]}"
                "<br>domain: %{customdata[5]}  %{customdata[6]}<extra></extra>",
            ), row=1, col=_c)
    _fig.update_xaxes(range=[0, L_0113], title="x (nm)", showgrid=False, zeroline=False, constrain="domain")
    _fig.update_yaxes(range=[L_0113, 0], showgrid=False, zeroline=False, constrain="domain")
    _fig.update_yaxes(scaleanchor="x", col=1)
    _fig.update_yaxes(scaleanchor="x2", col=2)
    _fig.update_yaxes(title="y (nm)", col=1)
    _leg = dict(orientation="h", yanchor="top", y=-0.1, itemsizing="constant")
    _fig.update_layout(
        width=1040, height=700, dragmode="pan", template="plotly_white", margin=dict(l=50, r=10, t=40, b=90),
        legend=dict(x=0, **_leg), legend2=dict(x=0.515, **_leg),
    )
    mo.vstack([mo.ui.plotly(_fig, config={"scrollZoom": True}), mo.ui.table(atoms_class, page_size=10, selection=None)])


if __name__ == "__main__":
    app.run()
