import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # U-Net on 78K topography

    78K에서 찍은 2H-TaSe₂ 토포그래피 3장으로 U-Net을 학습·평가한다.
    한 장은 학습 데이터, 나머지 두 장은 테스트 데이터로 쓴다.
    """)


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    return mo, np, plt


@app.cell(hide_code=True)
def _():
    import gwyfile
    import pandas as pd

    return gwyfile, pd


@app.cell(hide_code=True)
def _(mo, pd):
    # 78K 토포그래피 후보 (phaseAnalysis 폴더의 .gwy). 크기와 픽셀 수는 파일 안의 값
    files_78K = pd.DataFrame(
        [
            ("2HTaSe2_ah035", 40, 1024),
            ("2HTaSe2_bad_78K097", 160, 2048),
            ("2HTaSe2_bad_78K100", 320, 4096),
        ],
        columns=["name", "size_nm", "pixels"],
    )
    files_78K["nm_per_px"] = files_78K["size_nm"] / files_78K["pixels"]
    mo.vstack([mo.md("**78K 토포그래피 후보**"), files_78K])
    return (files_78K,)


@app.cell(hide_code=True)
def _(files_78K, gwyfile):
    # 각 파일의 Z (Forward) 채널을 그대로 읽는다 (단위: m, 배경 제거 없음)
    def load_z(name):
        _obj = gwyfile.load(f"phaseAnalysis/{name}.gwy")
        return gwyfile.util.get_datafields(_obj)["Z (Forward)"].data

    topos = {_n: load_z(_n) for _n in files_78K["name"]}
    return (topos,)


@app.cell
def _(files_78K, mo):
    raw_pick = mo.ui.radio(
        options=list(files_78K["name"]),
        value="2HTaSe2_ah035",
        label="원본 토포그래피",
        inline=True,
    )
    raw_bg = mo.ui.radio(
        options=["평면", "2차 다항식", "고역통과 (5 nm)"],
        value="평면",
        label="배경 제거",
        inline=True,
    )
    mo.vstack([raw_pick, raw_bg])
    return raw_bg, raw_pick


@app.cell(hide_code=True)
def _(files_78K, go, mo, np, raw_bg, raw_pick, topos, webp_src):
    # 원본 Z 인터랙티브 보기: 끌어서 이동, 휠로 줌, 더블클릭으로 전체 보기. 축 단위 nm
    # 색: 배경 제거 → 행 중앙값 빼기 (스캔 줄 높이 맞춤) 후 afmhot, 색 범위는 1~99 % 백분위
    # 4096 px 는 2×2 평균으로 2048 px 로 줄여 표시 (무손실 WebP 가 marimo 출력 한도 10 MB 를 넘지 않게)
    from matplotlib import colormaps as _cmaps

    _r = files_78K.set_index("name").loc[raw_pick.value]
    _z = np.asarray(topos[raw_pick.value], float)
    _bin = max(1, _z.shape[0] // 2048)
    if _bin > 1:
        _n0 = _z.shape[0] // _bin
        _z = _z[: _n0 * _bin, : _n0 * _bin].reshape(_n0, _bin, _n0, _bin).mean(axis=(1, 3))
    _L = float(_r["size_nm"])
    _d = _L / _z.shape[0]
    # 배경 제거: 평면 / 2 차 다항식 / 고역통과 (5 nm 가우시안 평균을 뺌: 수십 nm 높이 굴곡을 없애고 원자 격자 대비를 살림)
    _yy, _xx = np.mgrid[: _z.shape[0], : _z.shape[1]] / _z.shape[0]
    if raw_bg.value == "고역통과 (5 nm)":
        from scipy.ndimage import gaussian_filter as _gauss
        _z = _z - _gauss(_z, 5 / _d)
    else:
        _cols = [_xx, _yy, np.ones_like(_xx)]
        if raw_bg.value == "2차 다항식":
            _cols += [_xx**2, _xx * _yy, _yy**2]
        _A = np.stack([_c.ravel() for _c in _cols], 1)
        _coef, *_ = np.linalg.lstsq(_A, _z.ravel(), rcond=None)
        _z = _z - (_A @ _coef).reshape(_z.shape)
    _z = _z - np.median(_z, axis=1, keepdims=True)
    _lo, _hi = np.percentile(_z, [1, 99])
    _rgb = (_cmaps["afmhot"](np.clip((_z - _lo) / (_hi - _lo), 0, 1))[..., :3] * 255).astype(np.uint8)

    _fig = go.Figure(go.Image(source=webp_src(_rgb), x0=_d / 2, dx=_d, y0=_d / 2, dy=_d, hoverinfo="x+y"))
    _fig.update_layout(
        # 그림 안 글자는 영어만 (한글이 섞이면 marimo 가 출력 크기를 2 배로 셈)
        title=f"{raw_pick.value.replace('2HTaSe2_', '')}: {_L:.0f} nm, {int(_r['pixels'])} px"
        + (f" ({_bin}x{_bin} binned)" if _bin > 1 else "")
        + f", range {(_hi - _lo) * 1e12:.0f} pm",
        dragmode="pan",
        height=720,
        width=720,
        margin=dict(l=50, r=20, t=60, b=40),
    )
    _fig.update_xaxes(title="nm", range=[0, _L], constrain="domain")
    _fig.update_yaxes(title="nm", range=[_L, 0], scaleanchor="x", constrain="domain")
    mo.ui.plotly(_fig, config={"scrollZoom": True, "displaylogo": False, "doubleClick": "reset"})


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 학습 데이터 라벨: 78K097 룰베이스 DW

    기존 코드(`imagingPhase/visPhase.py`)의 정의를 그대로 쓴다.

    1. 입력 토포그래피: `loader.df` 0번 행 `arr_clns` (배경 제거된 78K097, 2048², `2HTaSe2_bad_78K097_cln.npy` 와 동일)
    2. 위상: `loader.pa[0][0]` (Lawler–Fujita 로 구한 φ₁, φ₂, φ₃, loader 의 게이지 보정 포함)
    3. `vp.phiPrinter(phase).Info` → `vectorized_phaseInfo(φ₁, −φ₂)` 로 BaryHHH, BaryHAC, Z3z3, Z6
    4. `vp.DWallColoring(Info, phase, dwThick).dw_rgb`: BaryHAC 의 H 성분 < dwThick 인 픽셀을 벽으로 보고, Z6 와 is_close10 으로 세 종류(채널 0, 1, 2)로 나눔
    5. 이진 라벨 = 세 채널 중 하나라도 참인 픽셀
    """)


@app.cell(hide_code=True)
def _(np):
    # 78K097 토포그래피와 위상 (loader 캐시, 0번 행)
    import loader
    from imagingPhase import visPhase as vp

    row097 = loader.df.iloc[0]
    assert row097["fns"] == "2HTaSe2_bad_78K097"
    topo097 = np.asarray(row097["arr_clns"])  # (2048, 2048), 단위 m
    phase097 = loader.pa[0][0]  # [φ1, φ2, φ3], 각각 (2048, 2048)
    info097 = vp.phiPrinter(phase097).Info
    return info097, phase097, topo097, vp


@app.cell
def _(mo):
    dw_thick = mo.ui.slider(0.05, 0.4, step=0.01, value=0.2, label="dwThick (BaryHAC H 성분 문턱값)", show_value=True)
    dw_thick
    return (dw_thick,)


@app.cell(hide_code=True)
def _(dw_thick, info097, mo, phase097, vp):
    # 룰베이스 DW 라벨. dw_rgb: (H, W, 3) bool, 채널 = 벽 종류 3가지
    dw_rgb097 = vp.DWallColoring(info097, phase097, dwThick=dw_thick.value).dw_rgb
    dw_mask097 = dw_rgb097.any(axis=-1)
    mo.md(
        f"벽 픽셀 비율 **{dw_mask097.mean()*100:.2f} %** "
        f"(종류별 {', '.join(f'{v*100:.2f} %' for v in dw_rgb097.mean(axis=(0, 1)))})"
    )
    return dw_mask097, dw_rgb097


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 도메인 분할 (domain by segmentation), 78K097 전체

    룰베이스 벽은 BaryHAC 문턱값이라 점결함 주변과 팁 스크래치 줄에서 가짜 벽이 생긴다.
    벽을 직접 찾는 대신 **도메인을 먼저 나누고, 도메인 사이 경계를 벽으로 본다.**

    1. 도메인 클래스: `vp.DomainColoring._get_z3z3hex(Info)` → (hex1, hex2) ∈ Z₃×Z₃, 9 가지. `클래스 = 3·hex1 + hex2`
    2. 클래스마다 연결 성분(8-이웃)으로 나눔
    3. 면적이 `최소 도메인 면적`보다 작은 성분(점결함 얼룩, 스크래치 줄 조각)을 지움 (면적 opening)
    4. 지운 자리는 가장 가까운 큰 도메인으로 채움 (`topological_encoding/segmentation.py` 의 `fill_gaps_nearest` 와 같은 방식)
    5. 도메인 경계 = 서로 다른 도메인이 맞닿는 픽셀
    """)


@app.cell
def _(mo):
    min_dom_area = mo.ui.slider(
        steps=[100, 300, 1000, 3000, 10000, 30000, 100000],
        value=10000,
        label="최소 도메인 면적 (px)",
        show_value=True,
    )
    min_dom_area
    return (min_dom_area,)


@app.cell(hide_code=True)
def _(dw_mask097, info097, min_dom_area, mo, np, vp):
    # 도메인 분할: 9 클래스 지도 → 클래스별 연결 성분 → 작은 성분 제거 → 가까운 큰 도메인으로 채움
    from skimage.measure import label as _label
    from skimage.segmentation import find_boundaries as _find_boundaries
    from scipy.ndimage import distance_transform_edt as _edt

    _hex = vp.DomainColoring._get_z3z3hex(info097).astype(int)
    dom_cls097 = _hex[..., 0] * 3 + _hex[..., 1]  # (H, W), 0..8

    # 클래스별 연결 성분에 전체에서 겹치지 않는 번호를 붙임
    _lab = np.zeros(dom_cls097.shape, np.int32)
    _cls_of = [0]  # 성분 번호 → 클래스
    for _c in range(9):
        _l, _k = _label(dom_cls097 == _c, connectivity=2, return_num=True)
        _lab[_l > 0] = _l[_l > 0] + len(_cls_of) - 1
        _cls_of += [_c] * _k
    _cls_of = np.array(_cls_of)
    _sizes = np.bincount(_lab.ravel(), minlength=len(_cls_of))
    _sizes[0] = 0

    # 큰 성분만 남기고 1..N 으로 다시 번호, 나머지는 가장 가까운 큰 도메인으로 채움
    _keep_ids = np.nonzero(_sizes >= min_dom_area.value)[0]
    _remap = np.zeros(len(_cls_of), np.int32)
    _remap[_keep_ids] = np.arange(1, len(_keep_ids) + 1)
    _big = _remap[_lab]
    _, _idx = _edt(_big == 0, return_indices=True)
    seg097 = _big[tuple(_idx)]  # (H, W), 도메인 번호 1..N
    seg_cls097 = np.concatenate([[-1], _cls_of[_keep_ids]])  # 도메인 번호 → 클래스
    seg_bnd097 = _find_boundaries(seg097, mode="inner")  # 도메인 경계 픽셀

    _area = np.bincount(seg097.ravel())[1:] / seg097.size * 100
    _srt = np.sort(_sizes[1:])[::-1]
    mo.md(
        f"연결 성분 {len(_cls_of) - 1} 개 중 면적 ≥ {min_dom_area.value} px 인 **{len(_keep_ids)} 개를 도메인으로 남김** "
        f"(지워진 픽셀 {(_big == 0).mean() * 100:.2f} %, 다시 채워짐). "
        f"성분 크기 큰 순서 앞 15 개: {', '.join(str(_s) for _s in _srt[:15])}\n\n"
        + "| 도메인 | 클래스 (hex1, hex2) | 면적 % |\n|---|---|---|\n"
        + "\n".join(
            f"| {_i} | {seg_cls097[_i]} ({seg_cls097[_i] // 3}, {seg_cls097[_i] % 3}) | {_a:.1f} |"
            for _i, _a in enumerate(_area, start=1)
        )
        + f"\n\n도메인 경계 픽셀 비율 {seg_bnd097.mean() * 100:.2f} % (룰베이스 벽 {dw_mask097.mean() * 100:.2f} %)"
    )
    return seg097, seg_bnd097, seg_cls097


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 클래스 라벨: rdw, gdw, bdw, else

    룰베이스 벽(`dw_rgb097`, 종류 3가지)에서 **도메인 경계 근처에 있는 벽만 남긴다.**
    도메인 안쪽에 있는 벽 픽셀(점결함 얼룩, 팁 스크래치 줄)은 어느 두 도메인 사이에도 있지 않으므로 지운다.

    - 거리: 각 픽셀에서 가장 가까운 도메인 경계(`seg_bnd097`)까지 거리 (px)
    - 남기는 조건: 룰베이스 벽 **이고** 거리 ≤ `경계 띠 폭`
    - 라벨 값: 0 = else, 1 = rdw, 2 = gdw, 3 = bdw (`dw_rgb097` 채널 0, 1, 2. 겹치는 픽셀은 없음)

    78K097 에서 벽 픽셀의 거리 분포는 0~8 px 에 몰려 있고, 그 바깥은 거리와 무관하게 고르게 퍼진 꼬리 (도메인 안쪽 잡음) 이다.
    """)


@app.cell
def _(mo):
    dw_band = mo.ui.slider(2, 30, step=1, value=8, label="경계 띠 폭 (px)", show_value=True)
    dw_band
    return (dw_band,)


@app.cell(hide_code=True)
def _(dw_band, dw_mask097, dw_rgb097, mo, np, seg_bnd097):
    # 4 클래스 라벨: 도메인 경계 띠 안의 룰베이스 벽만 남김
    from scipy.ndimage import distance_transform_edt as _edt4

    _dist = _edt4(~seg_bnd097)  # 가장 가까운 도메인 경계까지 거리 (px)
    _keep = dw_mask097 & (_dist <= dw_band.value)
    lab4_097 = np.zeros(dw_mask097.shape, np.uint8)  # 0 else, 1 rdw, 2 gdw, 3 bdw
    lab4_097[_keep] = dw_rgb097[_keep].argmax(axis=-1) + 1

    _n_wall = dw_mask097.sum()
    _frac = np.bincount(lab4_097.ravel(), minlength=4) / lab4_097.size * 100
    _bnd_cov = (_dist <= dw_band.value)[seg_bnd097] & (_edt4(lab4_097 == 0) <= 3)[seg_bnd097]
    mo.md(
        f"룰베이스 벽 픽셀 {_n_wall} 개 중 **{_keep.sum() / _n_wall * 100:.1f} % 남김**, "
        f"{(1 - _keep.sum() / _n_wall) * 100:.1f} % 지움 (도메인 안쪽).\n\n"
        f"| 클래스 | else | rdw | gdw | bdw |\n|---|---|---|---|---|\n"
        f"| 면적 % | {_frac[0]:.2f} | {_frac[1]:.2f} | {_frac[2]:.2f} | {_frac[3]:.2f} |\n\n"
        f"도메인 경계 픽셀 중 3 px 안에 벽 라벨이 있는 비율: {_bnd_cov.mean() * 100:.1f} % "
        f"(나머지는 룰베이스 벽이 끊긴 곳)"
    )
    return (lab4_097,)


@app.cell(hide_code=True)
def _(mo):
    view_cmap = mo.ui.radio(options=["afmhot", "gray"], value="afmhot", label="토포그래피 색", inline=True)
    view_cmap
    return (view_cmap,)


@app.cell(hide_code=True)
def _():
    # 뷰어 공용: 이미지 → 무손실 WebP data URI
    # quality=0, method=0: 무손실 WebP 에서 quality 는 압축 노력. 0 이면 2048² 토포가 0.26 s (기본값은 4.8 s), 크기는 같음
    import base64 as _b64
    import io as _io
    import plotly.graph_objects as go
    from PIL import Image as _PILImage

    def webp_src(arr):
        _buf = _io.BytesIO()
        _PILImage.fromarray(arr).save(_buf, "WEBP", lossless=True, quality=0, method=0)
        return "data:image/webp;base64," + _b64.b64encode(_buf.getvalue()).decode()

    return go, webp_src


@app.cell(hide_code=True)
def _(np, topo097, view_cmap, webp_src):
    # 뷰어 토포그래피 레이어: 토포그래피 색이 바뀔 때만 다시 만듦
    from matplotlib import colormaps as _cmaps

    _lo, _hi = np.percentile(topo097, [1, 99])
    _t = np.clip((topo097 - _lo) / (_hi - _lo), 0, 1)
    viewer_topo_src = webp_src((_cmaps[view_cmap.value](_t)[..., :3] * 255).astype(np.uint8))
    return (viewer_topo_src,)


@app.cell(hide_code=True)
def _(
    dw_mask097,
    dw_rgb097,
    lab4_097,
    np,
    seg097,
    seg_bnd097,
    seg_cls097,
    vp,
    webp_src,
):
    # 뷰어 라벨 레이어들: 슬라이더(dwThick, 최소 도메인 면적, 경계 띠 폭)가 바뀔 때만 다시 만듦
    from scipy.ndimage import binary_dilation as _dilate

    # DW 라벨: 벽 종류별 r, g, b (DWallColoring.show 와 같은 색)
    _wall = (dw_rgb097 * 230).astype(np.uint8)
    _label = np.full(dw_rgb097.shape, 255, np.uint8)  # 흰 바탕
    _label[dw_mask097] = _wall[dw_mask097]
    _over = np.zeros(dw_rgb097.shape[:2] + (4,), np.uint8)  # 투명 바탕 (오버레이용, 불투명도 0.6)
    _over[..., :3] = _wall
    _over[..., 3] = dw_mask097 * 153

    # 도메인: 클래스별 색 (DomainColoring 기본 색), 경계는 검정 3 px
    _bnd = _dilate(seg_bnd097)
    _clr = (vp.DomainColoring._set_defualt_clrset().reshape(9, 3) * 255).astype(np.uint8)
    _dom = _clr[seg_cls097[seg097]]
    _dom[_bnd] = 0
    _dbnd = np.zeros(seg097.shape + (4,), np.uint8)  # 투명 바탕 도메인 경계 (토포 위, 청록)
    _dbnd[..., 1:3] = 255
    _dbnd[..., 3] = _bnd * 230

    # 4 클래스 라벨 (else 흰색, rdw/gdw/bdw 는 DW 라벨과 같은 색)
    _c4 = np.array([[255, 255, 255], [230, 0, 0], [0, 230, 0], [0, 0, 230]], np.uint8)
    _lab4 = _c4[lab4_097]
    _over4 = np.zeros(lab4_097.shape + (4,), np.uint8)
    _over4[..., :3] = _lab4
    _over4[..., 3] = (lab4_097 > 0) * 153

    viewer_layer_srcs = {
        "DW label": webp_src(_label),
        "DW overlay": webp_src(_over),
        "domains": webp_src(_dom),
        "domain bnd": webp_src(_dbnd),
        "4-class": webp_src(_lab4),
        "4-class ovl": webp_src(_over4),
    }
    return (viewer_layer_srcs,)


@app.cell(hide_code=True)
def _(
    dw_band,
    dw_thick,
    go,
    min_dom_area,
    mo,
    topo097,
    viewer_layer_srcs,
    viewer_topo_src,
):
    # 인터랙티브 보기: 끌어서 이동, 휠로 줌, 더블클릭으로 전체 보기.
    # 보기들을 한 그림의 레이어로 넣고 그림 위 버튼으로 켜고 끔 → 보기를 바꿔도 줌/위치가 유지됨.
    # 이미지 압축은 위 두 셀에서 하고, 이 셀은 그림만 조립함. 축 단위 nm (160 nm, 2048 px)
    _L = 160
    _d = _L / topo097.shape[0]
    _kw = dict(x0=_d / 2, dx=_d, y0=_d / 2, dy=_d, hoverinfo="x+y")
    # 그림 안 글자는 영어만: 한글이 섞이면 marimo 가 출력 크기를 2 배로 셈 (sys.getsizeof, UCS-2)
    # 레이어 순서: topography, DW label, DW overlay, domains, domain bnd, 4-class, 4-class ovl
    _modes = {
        "Topography": [True, False, False, False, False, False, False],
        "DW label": [False, True, False, False, False, False, False],
        "Overlay": [True, False, True, False, False, False, False],
        "Domains": [False, False, False, True, False, False, False],
        "Domain bnd": [True, False, False, False, True, False, False],
        "4-class": [False, False, False, False, False, True, False],
        "4-class ovl": [True, False, False, False, False, False, True],
    }
    _start = "4-class"  # 처음 켜 둘 보기
    _srcs = [viewer_topo_src] + list(viewer_layer_srcs.values())
    _names = ["topography"] + list(viewer_layer_srcs)
    _fig = go.Figure([
        go.Image(source=_s, name=_n, visible=_v, **_kw)
        for _s, _n, _v in zip(_srcs, _names, _modes[_start])
    ])
    _fig.update_layout(
        title=f"78K097 (dwThick = {dw_thick.value:.2f}, min area = {min_dom_area.value} px, band = {dw_band.value} px)",
        dragmode="pan",
        height=720,
        width=720,
        margin=dict(l=50, r=20, t=60, b=40),
        updatemenus=[dict(
            type="buttons",
            direction="right",
            x=1, xanchor="right", y=1.01, yanchor="bottom",
            active=list(_modes).index(_start),
            buttons=[dict(label=_k, method="restyle", args=[{"visible": _v}]) for _k, _v in _modes.items()],
        )],
    )
    # 범위 고정 + constrain="domain": 가로세로 비를 맞출 때 축 범위를 늘리지 않고 그림 틀을 줄임 (빈 영역 없음)
    # 더블클릭하면 항상 이 범위로 돌아감 (doubleClick="reset"; 기본값은 두 번째 더블클릭에서 자동 범위로 바뀌어 여백이 생김)
    _fig.update_xaxes(title="nm", range=[0, _L], constrain="domain")
    _fig.update_yaxes(title="nm", range=[_L, 0], scaleanchor="x", constrain="domain")
    mo.ui.plotly(_fig, config={"scrollZoom": True, "displaylogo": False, "doubleClick": "reset"})


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 학습 데이터셋: 078K097 → 학습/검증, ah035 → 테스트

    - **입력 정규화** (두 이미지에 똑같이): 평면 빼기 → 행마다 중앙값 빼기 (스캔 줄 높이 맞춤) → 중앙값 0, 표준편차 1 (MAD 기반) → ±5 로 자름
    - **축척 맞추기**: 097 은 0.078 nm/px (160 nm, 2048 px). ah035 는 0.039 nm/px (40 nm, 1024 px) 이라 2×2 평균으로 512 px (0.078 nm/px) 로 줄임. 격자 주기 (a = 0.343 nm) 가 두 이미지에서 모두 약 4.4 px 가 됨
    - **정답**: `lab4_097` (0 else, 1 rdw, 2 gdw, 3 bdw)
    - **검증 영역**: 097 의 왼쪽 512 열 (x 0~40 nm). 세 벽 종류가 고르게 들어 있음. 나머지 1536 열이 학습 영역
    - **테스트**: ah035 는 위상 지도가 없어 정답 라벨이 없음 → 예측을 눈으로 보는 정성 평가
    - 학습 패치는 학습 스크립트에서 학습 영역 안에서 무작위로 자름
    """)


@app.cell(hide_code=True)
def _(dw_band, dw_thick, lab4_097, min_dom_area, mo, np, topo097, topos):
    # 입력 정규화와 데이터셋 배열
    def level_norm(z):
        # 평면 빼기 → 행 중앙값 빼기 → 중앙값 0 / MAD 표준편차 1 → ±5 로 자름
        z = np.asarray(z, float)
        _yy, _xx = np.mgrid[: z.shape[0], : z.shape[1]]
        _A = np.c_[_xx.ravel(), _yy.ravel(), np.ones(z.size)]
        _coef, *_ = np.linalg.lstsq(_A, z.ravel(), rcond=None)
        z = z - (_A @ _coef).reshape(z.shape)
        z = z - np.median(z, axis=1, keepdims=True)
        _med = np.median(z)
        _sd = 1.4826 * np.median(np.abs(z - _med))
        return np.clip((z - _med) / _sd, -5, 5).astype(np.float32)

    ds_val_cols = 512  # 097 왼쪽 512 열 = 검증
    ds_x097 = level_norm(topo097)
    ds_y097 = lab4_097.copy()
    _z035 = np.asarray(topos["2HTaSe2_ah035"], float)
    _z035 = _z035.reshape(512, 2, 512, 2).mean(axis=(1, 3))  # 0.039 → 0.078 nm/px
    ds_x035 = level_norm(_z035)

    def _fr(a):
        return " / ".join(f"{v:.2f}" for v in np.bincount(a.ravel(), minlength=4) / a.size * 100)

    mo.md(
        f"097 입력 {ds_x097.shape}, 035 입력 {ds_x035.shape} (2×2 평균 후)\n\n"
        f"| 영역 | 크기 | else / rdw / gdw / bdw (%) |\n|---|---|---|\n"
        f"| 학습 | {ds_y097[:, ds_val_cols:].shape} | {_fr(ds_y097[:, ds_val_cols:])} |\n"
        f"| 검증 | {ds_y097[:, :ds_val_cols].shape} | {_fr(ds_y097[:, :ds_val_cols])} |\n\n"
        f"정답은 지금 `경계 띠 폭` = {dw_band.value} px, dwThick = {dw_thick.value:.2f}, 최소 도메인 면적 = {min_dom_area.value} px 로 만든 것"
    )
    return ds_val_cols, ds_x035, ds_x097, ds_y097


@app.cell(hide_code=True)
def _(ds_x035, ds_x097, np, plt):
    # 정규화한 두 입력을 같은 축척 (20 nm × 20 nm = 256 px) 으로 나란히: 원자 격자 크기와 대비가 비슷해야 함
    _fig, _axs = plt.subplots(1, 3, figsize=(15, 5))
    _crop = np.s_[1000:1256, 1000:1256]
    _axs[0].imshow(ds_x097[_crop], cmap="afmhot", vmin=-3, vmax=3, extent=[0, 20, 20, 0])
    _axs[0].set_title("097 normalized (20 nm crop)")
    _axs[1].imshow(ds_x035[128:384, 128:384], cmap="afmhot", vmin=-3, vmax=3, extent=[0, 20, 20, 0])
    _axs[1].set_title("035 normalized, 2x2 binned (20 nm crop)")
    _axs[2].hist(ds_x097.ravel(), bins=200, range=(-5, 5), histtype="step", density=True, label="097")
    _axs[2].hist(ds_x035.ravel(), bins=200, range=(-5, 5), histtype="step", density=True, label="035")
    _axs[2].set_title("value histogram")
    _axs[2].legend()
    _axs[0].set_xlabel("nm")
    _axs[1].set_xlabel("nm")
    _fig.tight_layout()
    _fig


@app.cell
def _(mo):
    ds_save = mo.ui.run_button(label="데이터셋 저장 (unet_data/i06_dataset.npz)")
    ds_save
    return (ds_save,)


@app.cell(hide_code=True)
def _(
    ds_save,
    ds_val_cols,
    ds_x035,
    ds_x097,
    ds_y097,
    dw_band,
    dw_thick,
    min_dom_area,
    mo,
    np,
):
    # 버튼을 눌렀을 때만 저장 (학습 스크립트 I06_train.py 가 이 파일을 읽음)
    import os as _os
    mo.stop(not ds_save.value, mo.md("버튼을 누르면 저장"))
    _os.makedirs("unet_data", exist_ok=True)
    np.savez_compressed(
        "unet_data/i06_dataset.npz",
        x097=ds_x097, y097=ds_y097, val_cols=ds_val_cols, x035=ds_x035,
        dw_thick=dw_thick.value, dw_band=dw_band.value, min_dom_area=min_dom_area.value,
    )
    mo.md(f"저장함: `unet_data/i06_dataset.npz` ({_os.path.getsize('unet_data/i06_dataset.npz') / 1e6:.1f} MB)")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 학습 결과: ResNet34 인코더 U-Net (`I06_train.py`)

    - 모델: torchvision ResNet34 (ImageNet 사전학습) 인코더 + U-Net 디코더, 입력 1 채널, 출력 4 클래스
    - 학습: 097 오른쪽 1536 열에서 256² 무작위 패치, 배치 8, 4000 회, AdamW + OneCycle (최대 lr 3e-4)
    - 손실: 가중 교차엔트로피 (빈도^-½) + 벽 3 클래스 soft Dice
    - 증강: 밝기만 (대비, 오프셋, 잡음). 회전/뒤집기는 벽 종류가 어떻게 바뀌는지 정하기 전까지 안 함
    - 평가 (검증 = 097 왼쪽 512 열): 클래스별 IoU 와, 2 px 위치 허용오차 F1
    - 가장 좋은 검증 F1 평균의 가중치로 097 전체와 035 를 예측
    """)


@app.cell
def _(mo):
    res_reload = mo.ui.run_button(label="학습 결과 다시 읽기")
    res_reload
    return (res_reload,)


@app.cell(hide_code=True)
def _(mo, np, pd, res_reload):
    # 학습 기록과 예측 읽기 (unet_data/)
    import os as _os
    res_reload
    mo.stop(not _os.path.exists("unet_data/i06_pred.npz"), mo.md("아직 학습 결과가 없음 (`I06_train.py` 실행 후 다시 읽기)"))
    res_log = pd.read_csv("unet_data/i06_train_log.csv")
    _p = np.load("unet_data/i06_pred.npz")
    res_p097 = _p["p097"].astype(np.float32)  # (4, 2048, 2048) 클래스 확률
    res_p035 = _p["p035"].astype(np.float32)  # (4, 512, 512)
    res_pred097 = res_p097.argmax(0).astype(np.uint8)
    res_pred035 = res_p035.argmax(0).astype(np.uint8)
    _best = res_log.loc[res_log["f1_mean"].idxmax()]
    mo.md(
        f"가장 좋은 검증: iter {int(_best['iter'])}, "
        f"F1 (r, g, b) = {_best['f1_r']:.3f}, {_best['f1_g']:.3f}, {_best['f1_b']:.3f} (평균 **{_best['f1_mean']:.3f}**), "
        f"IoU (r, g, b) = {_best['iou_r']:.3f}, {_best['iou_g']:.3f}, {_best['iou_b']:.3f}. "
        f"학습 시간 {res_log['sec'].iloc[-1] / 60:.1f} 분"
    )
    return res_log, res_pred035, res_pred097


@app.cell(hide_code=True)
def _(plt, res_log):
    # 학습 곡선
    _fig, _axs = plt.subplots(1, 2, figsize=(12, 4))
    _axs[0].plot(res_log["iter"], res_log["train_loss"], label="train loss (CE + Dice)")
    _axs[0].plot(res_log["iter"], res_log["val_ce"], label="val weighted CE")
    _axs[0].set_xlabel("iter")
    _axs[0].legend()
    for _c, _col in zip("rgb", ["red", "green", "blue"]):
        _axs[1].plot(res_log["iter"], res_log[f"f1_{_c}"], color=_col, label=f"F1 {_c}dw (2 px tol)")
        _axs[1].plot(res_log["iter"], res_log[f"iou_{_c}"], color=_col, ls=":", label=f"IoU {_c}dw")
    _axs[1].set_xlabel("iter")
    _axs[1].set_ylim(0, 1)
    _axs[1].legend(fontsize=8)
    _fig.tight_layout()
    _fig


@app.cell(hide_code=True)
def _(
    ds_val_cols,
    ds_x035,
    ds_x097,
    ds_y097,
    np,
    plt,
    res_pred035,
    res_pred097,
):
    # 검증 영역 (097 왼쪽 40 nm): 입력 | 정답 | 예측,  그리고 035 테스트: 입력 | 예측 | 겹쳐 보기
    _c4 = np.array([[1, 1, 1], [0.9, 0, 0], [0, 0.9, 0], [0, 0, 0.9]])
    _fig, _axs = plt.subplots(2, 3, figsize=(15, 12))
    _v = np.s_[:, :ds_val_cols]
    _axs[0, 0].imshow(ds_x097[_v], cmap="afmhot", vmin=-3, vmax=3, extent=[0, 40, 160, 0])
    _axs[0, 0].set_title("097 validation input")
    _axs[0, 1].imshow(_c4[ds_y097[_v]], extent=[0, 40, 160, 0])
    _axs[0, 1].set_title("label (rule + domain)")
    _axs[0, 2].imshow(_c4[res_pred097[_v]], extent=[0, 40, 160, 0])
    _axs[0, 2].set_title("U-Net prediction")
    _axs[1, 0].imshow(ds_x035, cmap="afmhot", vmin=-3, vmax=3, extent=[0, 40, 40, 0])
    _axs[1, 0].set_title("035 test input (2x2 binned)")
    _axs[1, 1].imshow(_c4[res_pred035], extent=[0, 40, 40, 0])
    _axs[1, 1].set_title("035 prediction")
    _axs[1, 2].imshow(ds_x035, cmap="gray", vmin=-3, vmax=3, extent=[0, 40, 40, 0])
    _m = res_pred035 > 0
    _ov = np.zeros(res_pred035.shape + (4,))
    _ov[..., :3] = _c4[res_pred035]
    _ov[..., 3] = _m * 0.6
    _axs[1, 2].imshow(_ov, extent=[0, 40, 40, 0])
    _axs[1, 2].set_title("035 overlay")
    for _a in _axs.ravel():
        _a.set_xlabel("nm")
    _fig.tight_layout()
    _fig


if __name__ == "__main__":
    app.run()
