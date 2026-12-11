import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    layout_file="layouts/I03_dw_width.grid.json",
    auto_download=["ipynb"],
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 데이터 불러오기

    온도별 CDW domain wall (DW) 폭 분석.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import imagingPhase.cdw_stats as cs
    import imagingPhase.ffts as imfft
    import imagingPhase.soliton as sol
    import loader
    from filemanager import FileManager

    return FileManager, cs, imfft, loader, mo, np, pd, plt, sol


@app.cell(hide_code=True)
def _(loader):
    # 데이터셋 불러 오기 (I02 와 같은 데이터셋)
    df = loader.load_H03()
    T = df['Ts'].to_list()
    return T, df


@app.cell
def _(df, mo, np):
    # df 요약 (markdown): 열 설명 + 행 (데이터셋) 요약 + 자동 데이터 점검. 큰 배열은 모양만 표시
    def _md_table(header, rows):
        _lines = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join([':--']*len(header)) + ' |']
        _lines += ['| ' + ' | '.join(str(_c) for _c in _r) + ' |' for _r in rows]
        return '\n'.join(_lines)

    _col_tbl = _md_table(['열', '형태', '의미'], [
        ('`fns`, `nms`, `colors`', 'str', '데이터셋 이름, 표시 라벨, 예전 노트북에서 쓰던 색'),
        ('`Ts`', 'int', '온도 (K)'),
        ('`nano`, `sz`, `pxl20nm`', 'int', '이미지 한 변의 길이 (nm), 한 변의 pixel 수, 20 nm 에 해당하는 pixel 수'),
        ('`arr_clns`', '(H, W) 배열', '배경을 제거한 topography'),
        ('`k123`', '(3, 2) 배열', 'atomic Bragg peak 3개의 FFT 좌표 (중심 기준, pixel)'),
        ('`phase`', '(H, W) 배열 3개', 'k1–k3 CDW phase map (rad, k1/k2 순서 바꾼 것)'),
    ])

    _row_tbl = _md_table(['df index', 'T (K)', 'fns', 'nms', '크기', 'nm/px', '배열 모양', '‖k_atom‖ (px)'], [
        (_i, _r['Ts'], f"`{_r['fns']}`", _r['nms'], f"{_r['nano']} nm, {_r['sz']} px",
         f"{_r['nano']/_r['sz']:.4f}", str(np.shape(_r['arr_clns'])),
         ', '.join(f'{_x:.1f}' for _x in np.linalg.norm(_r['k123'], axis=1)))
        for _i, _r in df.iterrows()
    ])

    # 자동 점검: (1) 배열 모양이 sz × sz 가 아닌 행 (l^{2π} 계산이 정사각형을 가정) (2) 라벨 nms 의 온도가 Ts 와 다른 행
    _issues = []
    for _i, _r in df.iterrows():
        _shape = np.shape(_r['phase'][0])
        if _shape != (_r['sz'], _r['sz']):
            _issues.append(f"- **{_r['Ts']} K** (index {_i}): 배열 모양 {_shape} 인데 `sz` = {_r['sz']}. "
                           f"l^{{2π}} 계산은 `sz × sz` 정사각형을 가정하므로 값 확인 필요")
        if not str(_r['nms']).startswith(f"{_r['Ts']}K"):
            _issues.append(f"- **{_r['Ts']} K** (index {_i}): 라벨 `nms` = '{_r['nms']}' 가 `Ts` = {_r['Ts']} 와 다름")
    _issue_md = '\n'.join(_issues) if _issues else '- 이상 없음'

    # 들여쓰기 없이 이어 붙인다 (f-string 안에 여러 줄 표를 넣으면 들여쓰기가 섞여 code block 으로 보일 수 있음)
    mo.md('\n\n'.join([
        f"**df**: `loader.load_H03()` 결과. 데이터셋 {len(df)} 개 (행 하나 = 온도 하나), 열 {len(df.columns)} 개",
        '**열 설명**', _col_tbl,
        '**행 요약**', _row_tbl,
        '**데이터 점검**', _issue_md,
    ]))
    return


@app.cell(hide_code=True)
def _(FileManager):
    T_COLORS = ["r", "orange", "m", "g", "b", "y"]   # 온도별 색 (df 행 순서)
    K_MARKERS = ['^', 's', 'p']                      # k1, k2, k3
    TC_LINES = [87, 107, 118]                        # 그림에 점선으로 표시할 전이 온도 (K)
    # phase map 을 만들 때 쓴 lock-in Gaussian σ (pixel). nm 로는 × nano/sz
    LOCKIN_SIGMA_PX = {
        78: 5,     # B01_getPhasemap.ipynb cell 29
        90: 20,    # H01_new_90K.ipynb cell 21
        100: 20,   # H02_new_100K.ipynb cell 20
        110: 10,   # C02_processing_110K_40nm.ipynb cell 26
        115: 10,   # B01_getPhasemap.ipynb cell 29
        118: 5,    # B01_getPhasemap.ipynb cell 29
    }

    def _git_info():
        """재현용 git 정보: 현재 commit, 커밋 안 된 수정 (추적 파일) 이 있는지, 이 노트북 파일의 git 상태"""
        import subprocess

        def _git(*args):
            try:
                return subprocess.run(['git', *args], capture_output=True, text=True, check=True).stdout.strip()
            except Exception:
                return None

        _status = _git('status', '--porcelain', '--untracked-files=no')
        _nb = _git('status', '--porcelain', '--', 'I03_dw_width.py')
        return {
            'git_commit': _git('rev-parse', '--short', 'HEAD'),
            'git_dirty': None if _status is None else bool(_status),          # 추적 파일 중 커밋 안 된 수정이 있으면 True
            'notebook_git_status': None if _nb is None else (_nb[:2].strip() or 'clean'),  # '??' = 미추적, 'M' = 수정됨
        }

    def save_fig(fig, block, params=None, name='whole', stamp=None):
        """assets/I03/<block>/<timestamp>/ 에 svg 로 저장하고 경로를 출력, 반환.

        params (dict) 를 주면 같은 이름의 .json 에 설정값 + git 정보 + 저장 시각을 같이 저장한다 (나중에 재현용).
        name: 파일 이름의 그림 구분 ('whole', 'crop' 등).
        stamp: 이미 만든 timestamp 폴더에 같이 넣을 때 그 timestamp (None 이면 새로 만든다). 반환한 경로의 폴더 이름이 timestamp.
        """
        import json
        from datetime import datetime

        fm = FileManager('assets', 'I03', block)
        if stamp is None:
            fm.timestamp()
        else:
            fm.id_tmp = stamp
        fn = fm.get_filepath(name, 'svg')
        fig.savefig(fn)
        print(fn)
        if params is not None:
            _meta = {**params, **_git_info(), 'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'figure': str(fn)}
            with open(fm.get_filepath(name, 'json'), 'w', encoding='utf-8') as _f:
                json.dump(_meta, _f, ensure_ascii=False, indent=2, default=float)   # numpy 숫자는 float 로
        return fn

    return K_MARKERS, LOCKIN_SIGMA_PX, TC_LINES, T_COLORS, save_fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 격자 왜곡 점검: 데이터별 $|a_i|$

    ③ 모드 case 2 와 같은 정의 (`get_a_dir`) 로 구한 원자 격자벡터 $a_1, a_2, a_3$ 의 길이를 온도별로 비교한다.
    $a_i \cdot b_i = 1,\ a_i \cdot b_{i+1} = 0$ (쌍대 벡터). 왜곡이 없으면 세 값이 모두 격자상수 $a_0 = 0.3436$ nm 와 같다.
    세 값끼리의 차이는 이미지의 비등방 왜곡 (드리프트, 크리프 등), $a_0$ 와의 공통된 차이는 스캔 크기 (`nano`) 보정 차이를 뜻한다.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    # 세로축 단위: 꺼짐 = nm, 켜짐 = |a_i| / a0 (정규화)
    a_norm_switch = mo.ui.switch(value=False, label='세로축 정규화 (|a_i| / a0)')
    # 같은 온도의 a1, a2, a3 를 가로로 벌릴지: 켜짐 = -0.8, 0, +0.8 K 씩 벌림 (겹침 방지) / 꺼짐 = 정확한 온도 위치
    a_spread_switch = mo.ui.switch(value=True, label='같은 온도의 점 가로로 벌리기 (±0.8 K)')
    mo.hstack([a_norm_switch, a_spread_switch], justify='start', gap=2)
    return a_norm_switch, a_spread_switch


@app.cell(hide_code=True)
def _(
    K_MARKERS,
    T,
    TC_LINES,
    T_COLORS,
    a_norm_switch,
    a_spread_switch,
    cs,
    get_a_dir,
    mo,
    np,
    pd,
    plt,
):
    # 온도 (가로) × |a_i| (세로). 색 = 온도 (I02 와 같은 팔레트), 마커 = a1 ▲ / a2 ■ / a3 ⬟
    a_len = np.array([[get_a_dir(_it, _k)[1] for _k in range(3)] for _it in range(len(T))])   # (nT, 3) nm
    _norm = a_norm_switch.value
    _y = a_len/cs.A0_NM if _norm else a_len
    _ref = 1.0 if _norm else cs.A0_NM

    _fig, _ax = plt.subplots(figsize=(4.2, 3.2), constrained_layout=True)
    _ax.axhline(_ref, color='k', lw=0.8)
    for _tc in TC_LINES:
        _ax.axvline(_tc, ls='--', color='k', lw=0.5)
    for _it, _t in enumerate(T):
        for _k in range(3):
            # a_spread_switch 가 켜져 있으면 같은 온도의 세 점이 겹치지 않게 가로로 조금씩 벌린다 (-0.8, 0, +0.8 K)
            _dx = (_k - 1)*0.8 if a_spread_switch.value else 0.0
            _ax.plot(_t + _dx, _y[_it, _k], ls='none', marker=K_MARKERS[_k], color=T_COLORS[_it],
                     mec='k', mew=0.4, ms=7, alpha=0.85)
    # 마커 범례 (색과 무관)
    for _k in range(3):
        _ax.plot([], [], ls='none', marker=K_MARKERS[_k], color='0.6', mec='k', mew=0.4, label=f'$a_{_k + 1}$')
    _ax.legend(frameon=False, fontsize=8, loc='best')
    _ax.set_xlabel('$T$ (K)')
    _ax.set_ylabel(r'$|a_i| / a_0$' if _norm else r'$|a_i|$ (nm)')
    _ax.set_title(r'lattice vector length ($a_0$ = ' + f'{cs.A0_NM} nm)', fontsize=9)

    # 숫자 표: |a_i| (nm), 평균/a0 (스캔 크기 보정), (최대-최소)/평균 (비등방 왜곡)
    _tbl = pd.DataFrame({
        'T (K)': T,
        '|a1| (nm)': a_len[:, 0], '|a2| (nm)': a_len[:, 1], '|a3| (nm)': a_len[:, 2],
        '평균 / a0': a_len.mean(axis=1)/cs.A0_NM,
        '(최대-최소) / 평균': np.ptp(a_len, axis=1)/a_len.mean(axis=1),
    }).round(4)
    mo.vstack([_fig, mo.ui.table(_tbl, selection=None)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # line profile
    """)
    return


@app.cell
def _(T, mo):
    # selector 1: 온도, selector 2: φ1–φ3 (k1–k3) 또는 topography, selector 3: 선분 선택 방식
    t_select = mo.ui.dropdown(options={f'{_t}K': _i for _i, _t in enumerate(T)}, value=f'{T[0]}K', label='온도')
    k_select = mo.ui.dropdown(options={'φ1': 0, 'φ2': 1, 'φ3': 2, 'topography': 'topo'}, value='φ3', label='이미지')
    mode_select = mo.ui.dropdown(options={'① p1, p2 (slider)': 'pts', '② 드래그 (Shift)': 'drag',
                                          '③ p1 + l (FFT peak 방향)': 'kdir'},
                                 value='③ p1 + l (FFT peak 방향)', label='선분 선택')
    mo.hstack([t_select, k_select, mode_select], justify='start', gap=2)
    return k_select, mode_select, t_select


@app.cell(hide_code=True)
def _(cs, df, np):
    # φ_i 에 대응하는 FFT peak = k123 의 몇 번째 행인가.
    # 원래 phase i 는 k123[i] 로 계산했다 (B01, C02, H01, H02 모두 kdisplacementmap(arr, k123[i]/3, σ)).
    # loader.load_H03 가 phase 의 k1/k2 순서만 바꾸고 k123 은 그대로 두므로 φ1 <-> k123[1], φ2 <-> k123[0], φ3 <-> k123[2].
    # (78, 110, 115, 118 K 에서 φ_i 의 평균 gradient 방향이 이 k 와 평행함을 확인: |cos| ≥ 0.97)
    PHI_TO_K = (1, 0, 2)

    def get_k_dir(it, key):
        """φ_key (key = 0–2) 에 대응하는 FFT peak 의 실공간 단위 방향 (x, y) (pixel 좌표) 와 k123 행 번호.

        k123 은 FFT 중심 기준 (ky, kx) pixel 좌표. 실공간 파수는 (ky/H, kx/W) cycle/px 이므로
        (generate_sine_wave_from_k 와 같은 규약) 정사각형이 아닌 이미지 (100 K, 322×1024) 에서도 방향이 맞다.
        """
        _d, _ik = _b_vec(it, key)
        return _d/np.linalg.norm(_d), _ik

    def _b_vec(it, key):    
        """φ_key 의 FFT peak 를 실공간 파수 벡터 b = (kx/W, ky/H) (cycle/px, (x, y) 순서) 로. (b, k123 행 번호)"""
        _ik = PHI_TO_K[key]
        _ky, _kx = np.asarray(df['k123'].iloc[it][_ik], dtype=float)
        _H, _W = df['phase'].iloc[it][0].shape
        return np.array([_kx/_W, _ky/_H]), _ik

    def get_a_dir(it, key):
        """φ_key (key = 0–2) 에 대응하는 원자 격자벡터 a_i 의 단위 방향 (x, y) 와 길이 (nm).

        a_i 는 b_i 의 쌍대 벡터: a_i · b_i = 1, a_i · b_{i+1} = 0 (i+1 은 φ1 -> φ2 -> φ3 -> φ1 순환).
        즉 a_i 의 방향은 b_{i+1} 에 수직 (φ_{i+1} peak 를 만드는 원자 줄을 따라가는 방향) 이고,
        이상적인 삼각 격자면 b_i 에서 30° 돌아간 방향, 길이 = 격자상수 a0 (0.3436 nm).
        이미지가 찌그러져 있으면 (드리프트 등) 찌그러진 실제 격자를 그대로 따라간다.
        """
        _a = _a_px(it, key)
        _len_nm = np.linalg.norm(_a)*df['nano'].iloc[it]/df['sz'].iloc[it]
        return _a/np.linalg.norm(_a), _len_nm

    def _a_px(it, key):
        """φ_key 의 원자 격자벡터 a_i (pixel, (x, y)). a_i · b_i = 1, a_i · b_{i+1} = 0 (b 는 cycle/px)"""
        _bi, _ = _b_vec(it, key)
        _bj, _ = _b_vec(it, (key + 1) % 3)
        return np.linalg.solve(np.array([_bi, _bj]), [1.0, 0.0])

    def get_lattice_metric(it):
        """격자 보정 metric g (nm²/px², 2×2 대칭): pixel 벡터 v 의 실제 길이를 |v| = sqrt(vᵀ g v) (nm) 로 준다.

        조건: 세 원자 격자벡터 a1, a2, a3 (pixel) 의 실제 길이가 모두 a0 (= cs.A0_NM).
        aᵢᵀ g aᵢ = a0² (i = 1–3) 는 미지수 g11, g12, g22 의 연립 1차 방정식 3 개라 g 가 하나로 정해진다.
        (이상적인 삼각 격자는 a1, a2, a3 의 길이가 같고 서로 120° 라서, 이 세 조건이 각도까지 맞춘다)
        왜곡이 없으면 g = (nano/sz)² · I (방향과 무관한 공칭 nm/px). a_i 방향으로의 보정 계수는 정확히 a0 / |a_i|.
        """
        _rows = []
        for _k in range(3):
            _ax, _ay = _a_px(it, _k)
            _rows.append([_ax**2, 2*_ax*_ay, _ay**2])
        _g11, _g12, _g22 = np.linalg.solve(np.array(_rows), np.full(3, cs.A0_NM**2))
        return np.array([[_g11, _g12], [_g12, _g22]])

    def get_image(it, key):
        """df 행 it 의 이미지와 표시 정보 (이미지, 이름, 값 라벨, colormap). key = 0–2 (φ1–φ3) 또는 'topo'"""
        if key == 'topo':
            # 배경 제거한 topography. 값이 1e-11 m 정도라 m 단위로 보고 pm 으로 바꿔 표시 (gwy 는 SI 단위로 저장)
            return df['arr_clns'].iloc[it]*1e12, 'topography', 'z (pm)', 'gray'
        return df['phase'].iloc[it][key], f'φ{key + 1}', r'$\phi$ (rad)', 'jet'  # 저장된 unwrapped φ

    return get_a_dir, get_image, get_k_dir, get_lattice_metric


@app.cell(hide_code=True)
def _(df, mo, t_select):
    # ① 선분 좌표 p1 = (x1, y1), p2 = (x2, y2) (pixel) 를 state 로 둔다. slider 와 숫자 칸이 같은 값을 공유하게 하기 위함
    # 기본값: 이미지 가운데를 지나는 가로선. 온도를 바꾸면 기본값으로 돌아간다
    img_H, img_W = df['phase'].iloc[t_select.value][0].shape
    get_x1, set_x1 = mo.state(img_W//4)
    get_y1, set_y1 = mo.state(img_H//2)
    get_x2, set_x2 = mo.state(3*img_W//4)
    get_y2, set_y2 = mo.state(img_H//2)
    return (
        get_x1,
        get_x2,
        get_y1,
        get_y2,
        img_H,
        img_W,
        set_x1,
        set_x2,
        set_y1,
        set_y2,
    )


@app.cell(hide_code=True)
def _(
    get_x1,
    get_x2,
    get_y1,
    get_y2,
    img_H,
    img_W,
    mo,
    set_x1,
    set_x2,
    set_y1,
    set_y2,
):
    # slider (대략 이동). 값을 바꾸면 state 를 고치고 -> 아래 숫자 칸 셀이 다시 돌아 숫자 칸이 따라온다
    # slider 와 숫자 칸을 다른 셀에 두는 이유: state setter 를 부른 셀은 다시 실행되지 않으므로 (marimo 기본 동작),
    # 같은 셀에 두면 한쪽을 바꿔도 다른 쪽이 새 값으로 다시 만들어지지 않는다
    # 여기서는 만들기만 하고 보여 주지 않는다 (보여 주기는 아래 셀)
    x1 = mo.ui.slider(0, img_W - 1, value=get_x1(), label='x1', on_change=set_x1)
    y1 = mo.ui.slider(0, img_H - 1, value=get_y1(), label='y1', on_change=set_y1)
    x2 = mo.ui.slider(0, img_W - 1, value=get_x2(), label='x2', on_change=set_x2)
    y2 = mo.ui.slider(0, img_H - 1, value=get_y2(), label='y2', on_change=set_y2)
    return x1, x2, y1, y2


@app.cell(hide_code=True)
def _(
    get_x1,
    get_x2,
    get_y1,
    get_y2,
    img_H,
    img_W,
    mo,
    set_x1,
    set_x2,
    set_y1,
    set_y2,
):
    # 숫자 칸 (pixel 단위로 직접 입력). 값을 바꾸면 state 를 고치고 -> 위 slider 셀이 다시 돌아 slider 가 따라온다
    x1_num = mo.ui.number(start=0, stop=img_W - 1, step=1, value=get_x1(), on_change=set_x1)
    y1_num = mo.ui.number(start=0, stop=img_H - 1, step=1, value=get_y1(), on_change=set_y1)
    x2_num = mo.ui.number(start=0, stop=img_W - 1, step=1, value=get_x2(), on_change=set_x2)
    y2_num = mo.ui.number(start=0, stop=img_H - 1, step=1, value=get_y2(), on_change=set_y2)
    return x1_num, x2_num, y1_num, y2_num


@app.cell(hide_code=True)
def _(mo):
    # ③ 선분 길이 l (nm). p2 = p1 + l × (FFT peak 방향 단위 벡터)
    l_nm = mo.ui.number(start=0.1, step=0.1, value=30, label='l (nm)')
    # ③ 방향 기준 토글 (pill switch). 꺼짐 = case 1: φ_i 의 FFT peak b_i 방향 / 켜짐 = case 2: 원자 격자벡터 a_i 방향
    dir_switch = mo.ui.switch(value=True)
    # 거리 축척 토글 (①②③ 공통). 꺼짐 = 공칭 (모든 방향 nano/sz) / 켜짐 = 격자 보정 (a1, a2, a3 길이가 모두 a0 가 되는 metric,
    # get_lattice_metric). 켜면 ③ 의 l 환산, profile 의 s 축 (→ ξ, 폭), 길이, 평균 폭, 크롭 축이 모두 보정된 축척을 쓴다
    lat_corr_switch = mo.ui.switch(value=True)
    return dir_switch, l_nm, lat_corr_switch


@app.cell(hide_code=True)
def _(get_image, get_x1, get_y1, k_select, mo, plt, t_select):
    # p1 클릭용 그림: 이미지를 (드래그 없이) 클릭하면 그 위치가 크기 0 인 박스 선택으로 넘어온다 -> 아래 셀이 p1 state 에 넣는다
    # 현재 p1 을 마커 (●) 로 표시한다. p1 이 바뀌면 (클릭, slider, 숫자 칸 무엇이든) 이 셀이 다시 돌아 마커가 옮겨진다
    # 다시 그리면 클릭 위젯도 새로 만들어져 선택이 비워지는데, 아래 셀은 빈 선택이면 아무것도 하지 않으므로 반복 실행되지 않는다
    # 여기서는 만들기만 하고 보여 주지 않는다 (보여 주기는 선택 방식 셀)
    _img, _, _, _cmap = get_image(t_select.value, k_select.value)
    _fig, _ax = plt.subplots(figsize=(4, 4*_img.shape[0]/_img.shape[1] + 0.3), constrained_layout=True)
    _ax.imshow(_img, cmap=_cmap)
    _ax.plot(get_x1(), get_y1(), 'wo', ms=8, mec='k', mew=1.2)     # 현재 p1
    _ax.set_xlim(-0.5, _img.shape[1] - 0.5)                        # 마커 때문에 축 범위가 바뀌지 않게 이미지 범위로 고정
    _ax.set_ylim(_img.shape[0] - 0.5, -0.5)
    _ax.set_xlabel('x (px)')
    _ax.set_ylabel('y (px)')
    p1_click_ax = mo.ui.matplotlib(_ax, debounce=True)
    return (p1_click_ax,)


@app.cell(hide_code=True)
def _(img_H, img_W, np, p1_click_ax, set_x1, set_y1):
    # 클릭 -> p1. 박스 선택이면 그 중심을 p1 으로 (그냥 클릭이면 크기 0 박스라 클릭한 점, 손이 살짝 움직여 작은 박스가 돼도 중심)
    # state 를 고치면 p1 의 slider 와 숫자 칸 셀이 다시 돌아 따라온다. 이 셀은 getter 를 읽지 않으므로 여기서 고리가 생기지 않는다
    _v = p1_click_ax.value
    if hasattr(_v, 'x_min'):
        set_x1(int(np.clip(round((_v.x_min + _v.x_max)/2), 0, img_W - 1)))
        set_y1(int(np.clip(round((_v.y_min + _v.y_max)/2), 0, img_H - 1)))
    return


@app.cell(hide_code=True)
def _(get_image, k_select, mo, plt, t_select):
    # ② 드래그용 그림: 축 하나짜리 φ 이미지를 mo.ui.matplotlib 로 감싼다 (선택 좌표 = 이 축의 data 좌표 = pixel)
    _img, _, _, _cmap = get_image(t_select.value, k_select.value)
    _fig, _ax = plt.subplots(figsize=(4.5, 4.5*_img.shape[0]/_img.shape[1] + 0.3), constrained_layout=True)
    _ax.imshow(_img, cmap=_cmap)
    _ax.set_xlabel('x (px)')
    _ax.set_ylabel('y (px)')
    drag_ax = mo.ui.matplotlib(_ax, debounce=True)   # debounce: 마우스를 뗄 때만 Python 으로 전달
    # 만들기만 하고 보여 주지 않는다 (보여 주기는 아래 셀). 온도나 이미지를 바꾸면 드래그 선택은 지워진다
    return (drag_ax,)


@app.cell(hide_code=True)
def _(
    dir_switch,
    drag_ax,
    img_H,
    img_W,
    l_nm,
    lat_corr_switch,
    mo,
    mode_select,
    p1_click_ax,
    x1,
    x1_num,
    x2,
    x2_num,
    y1,
    y1_num,
    y2,
    y2_num,
):
    # 선택 방식에 맞는 입력만 보여 준다. ① slider + 숫자 칸 / ② Shift + 드래그 (lasso: 경로 점들이 그린 순서대로 넘어온다)
    # ③ p1 (① 과 같은 x1, y1 을 같이 쓴다) + 길이 l (nm)
    # ①, ③ 의 p1 은 slider / 숫자 칸 / 이미지 클릭 세 가지로 정할 수 있다 (셋 다 같은 state 를 고친다)
    _click_ui = mo.vstack([mo.md('**p1 클릭**: 아래 이미지를 클릭하면 그 점이 p1 이 된다 (드래그 없이 클릭)'), p1_click_ax])
    # 거리 축척 (세 방식 공통)
    _scale_ui = mo.hstack([mo.md('**거리 축척**: 공칭 (nano/sz)'), lat_corr_switch,
                           mo.md('격자 보정 (|a1| = |a2| = |a3| = a0)')], justify='start', gap=0.5)
    if mode_select.value == 'pts':
        _ui = mo.vstack([
            mo.md(f'선분 (이미지 {img_H}×{img_W} px). 숫자 칸에 pixel 값을 직접 넣을 수 있다'),
            mo.hstack([mo.md('**p1**'), x1, x1_num, y1, y1_num], justify='start', gap=1),
            mo.hstack([mo.md('**p2**'), x2, x2_num, y2, y2_num], justify='start', gap=1),
            _scale_ui,
            _click_ui,
        ])
    elif mode_select.value == 'kdir':
        _ui = mo.vstack([
            mo.md(f'p2 = p1 + l × (선택한 φ 의 FFT peak 방향). 이미지 {img_H}×{img_W} px'),
            mo.hstack([mo.md('**p1**'), x1, x1_num, y1, y1_num], justify='start', gap=1),
            mo.hstack([mo.md('**방향**: case 1 φ_i (FFT peak b_i)'), dir_switch, mo.md('case 2 a_i (원자 unit cell)')],
                      justify='start', gap=0.5),
            mo.hstack([l_nm], justify='start'),
            _scale_ui,
            _click_ui,
        ])
    else:
        _ui = mo.vstack([mo.md('그림 위에서 **Shift 를 누른 채 드래그**: 시작점 = p1, 끝점 = p2'), _scale_ui, drag_ax])
    _ui
    return


@app.cell(hide_code=True)
def _(mo):
    # snap 버튼: 누르면 아래 셀이 지금 보이는 그림 (profile + 이미지 + topography 크롭) 을 assets/I03/line_profile/ 에 저장
    snap_btn = mo.ui.run_button(label='snap')
    # topography 크롭 직사각형 폭 w (nm). 선분을 중심으로 양쪽에 w/2 씩
    crop_w_nm = mo.ui.number(start=0.1, step=0.1, value=5, label='크롭 폭 w (nm)')
    # is_average: 켜면 line profile 을 선분에 수직 방향으로 폭 avg_w_nm 만큼 평균한다 (꺼지면 선분 위 값 그대로)
    is_average = mo.ui.checkbox(value=False, label='is_average')
    avg_w_nm = mo.ui.number(start=0.1, step=0.1, value=1.0, label='평균 폭 (nm)')
    # soliton fit: 켜면 그려진 profile (평균 켜면 평균한 것) 에 DW 하나짜리 soliton 을 fit (φ 이미지에서만)
    soliton_fit = mo.ui.checkbox(value=False, label='soliton fit')
    # profile 그림에 s0 ± w/2 로 칠할 폭의 정의 (imagingPhase/soliton.py 의 WIDTH_FACTORS 키)
    width_def = mo.ui.dropdown(options={'πξ': 'pi_xi', 'FWHM (dφ/ds)': 'fwhm', '10–90 %': '10_90'},
                               value='πξ', label='폭 정의')
    return avg_w_nm, crop_w_nm, is_average, snap_btn, soliton_fit, width_def


@app.cell(hide_code=True)
def _(
    LOCKIN_SIGMA_PX,
    T,
    avg_w_nm,
    crop_w_nm,
    df,
    dir_switch,
    drag_ax,
    get_a_dir,
    get_image,
    get_k_dir,
    get_lattice_metric,
    imfft,
    is_average,
    k_select,
    l_nm,
    lat_corr_switch,
    mo,
    mode_select,
    np,
    plt,
    save_fig,
    snap_btn,
    sol,
    soliton_fit,
    t_select,
    width_def,
    x1,
    x2,
    y1,
    y2,
):
    # 선분 (p1, p2) 정하기 -> 그림 한 장: line profile | 이미지 + 선분 / topography 크롭 | topography + 크롭 영역
    # (x, y) 순서. ② 에서 아직 드래그하지 않았으면 ① slider 선분을 그대로 보여 준다
    from scipy.ndimage import map_coordinates as _mapc
    _it, _key = t_select.value, k_select.value
    _img, _name, _vlabel, _cmap = get_image(_it, _key)
    _H, _W = _img.shape
    _nm_per_px = df['nano'].iloc[_it]/df['sz'].iloc[_it]          # 공칭 축척 (모든 방향 같음)
    _xy1, _xy2 = (x1.value, y1.value), (x2.value, y2.value)
    _note, _err = None, None
    # 거리 축척. 격자 보정이면 metric g (a_iᵀ g a_i = a0², nm²/px²) 로 방향 v (pixel 단위벡터) 의 1 px 길이 = sqrt(vᵀ g v) nm.
    # 공칭이면 g = (nano/sz)² I 와 같다 (모든 방향 nano/sz)
    # 격자 보정 metric 은 토글과 상관없이 늘 계산해 둔다 (그림 축은 토글을 따르고, 수치는 공칭·보정 둘 다 출력하기 위함)
    _g_nom = (_nm_per_px**2)*np.eye(2)
    _g_lat = get_lattice_metric(_it)
    if np.any(np.linalg.eigvalsh(_g_lat) <= 0):
        _g_lat = None                                              # 양의 정부호가 아니면 보정값은 못 낸다
        if lat_corr_switch.value:
            _err = '**격자 보정 metric 이 양의 정부호가 아니다** (a1–a3 추정이 이상함). 거리 축척을 공칭으로 바꾸세요.'
    _g = _g_lat if (lat_corr_switch.value and _g_lat is not None) else _g_nom

    def _scale(v):
        # 방향 v (x, y) 로 1 px 의 실제 길이 (nm/px)
        v = np.asarray(v, dtype=float)
        return float(np.sqrt(v @ _g @ v))
    if mode_select.value == 'drag':
        if hasattr(drag_ax.value, 'vertices'):                    # lasso 선택: 첫 점 = 드래그 시작, 마지막 점 = 끝
            _xy1, _xy2 = drag_ax.value.vertices[0], drag_ax.value.vertices[-1]
        else:
            _note = mo.md('_드래그 선택 없음: ① slider 선분을 표시 중. Shift 를 누른 채 드래그하면 바뀐다 '
                          '(Shift 없이 드래그하면 박스 선택이라 쓰지 않는다)_')
    elif mode_select.value == 'kdir':
        if _key == 'topo':
            # topography 는 특정 FFT peak 하나에 대응하지 않으므로 방향을 정할 수 없다
            _err = ('**③ 모드는 φ1, φ2, φ3 에서만 쓸 수 있다.** topography 는 특정 FFT peak 하나에 대응하지 않아 '
                    '선분 방향을 정할 수 없다. 이미지를 φ1–φ3 중 하나로 바꾸거나 다른 선분 선택 방식을 쓰세요.')
        else:
            _ub, _ik = get_k_dir(_it, _key)                       # case 1: FFT peak b_i 단위 방향 (x, y)
            if dir_switch.value:                                  # case 2: 원자 격자벡터 a_i 단위 방향
                _u, _alen = get_a_dir(_it, _key)
                _ab = np.degrees(np.arccos(np.clip(_u @ _ub, -1, 1)))
                _dir_txt = (f'case 2: a{_key + 1} (a·b{_key + 1} = 1, a ⊥ b{(_key + 1) % 3 + 1}), |a{_key + 1}| = {_alen:.4f} nm '
                            f'(a0 = 0.3436), ∠(a{_key + 1}, b{_key + 1}) = {_ab:.1f}°')
            else:
                _u = _ub
                _dir_txt = f'case 1: b{_key + 1} = {_name} 의 FFT peak (k123[{_ik}])'
            # l 의 nm -> pixel 환산: 방향 u 의 축척으로 (거리 축척 토글에 따라 공칭 또는 격자 보정)
            _l_px = l_nm.value/_scale(_u)
            _xy2 = (_xy1[0] + _l_px*_u[0], _xy1[1] + _l_px*_u[1])
            _ang = np.degrees(np.arctan2(-_u[1], _u[0]))           # 화면 기준 각도 (x 축에서 반시계, y 축이 아래로 증가하므로 부호 반전)
            _note = mo.md(f'_{_dir_txt}. 방향 (x, y) = ({_u[0]:.3f}, {_u[1]:.3f}), 화면 각도 {_ang:.1f}°, '
                          f'l = {l_nm.value:g} nm = {_l_px:.1f} px_')
            if _err is None and not (0 <= _xy2[0] <= _W - 1 and 0 <= _xy2[1] <= _H - 1):
                _err = (f'**p2 가 이미지 밖이다**: p2 = (x {_xy2[0]:.1f}, y {_xy2[1]:.1f}), 이미지 범위 x 0–{_W - 1}, y 0–{_H - 1}. '
                        f'p1 을 옮기거나 l 을 줄이세요.')

    # 아래 크롭 셀에서 쓰도록 선분을 내보낸다 ((x, y) pixel). 에러가 있으면 None
    line_xy = None if _err is not None else ((float(_xy1[0]), float(_xy1[1])), (float(_xy2[0]), float(_xy2[1])))

    if _err is not None:
        _out = mo.vstack([_note, mo.callout(mo.md(_err), kind='danger')])
    else:
        _p1 = np.array([_xy1[1], _xy1[0]])                        # get_line_profile 은 (y, x) 순서
        _p2 = np.array([_xy2[1], _xy2[0]])
        _len_px = np.linalg.norm(_p2 - _p1)
        _n = int(np.ceil(_len_px)) + 1
        _prof = imfft.get_line_profile(_img, _p1, _p2, _n)
        # 선분 방향 u, 법선 n (pixel 좌표에서 u 를 +90° 돌린 것) 의 축척. 아래의 모든 nm <-> px 환산은 이 둘로 한다
        #   선분 방향 (s 축, 길이, ξ·폭, lock-in σ): _f_u / 법선 방향 (평균 폭, 크롭 폭, 크롭 t 축): _f_n
        _uL = (np.array(_xy2, dtype=float) - np.array(_xy1, dtype=float))/_len_px if _len_px > 0 else np.array([1.0, 0.0])
        _nL = np.array([-_uL[1], _uL[0]])
        _f_u, _f_n = _scale(_uL), _scale(_nL)
        # 격자 보정에서는 pixel 에서 직교인 u, n 이 실제 공간에서는 정확히 직교가 아닐 수 있다 (metric 의 비대각 성분)
        _un_ang = float(np.degrees(np.arccos(np.clip((_uL @ _g @ _nL)/(_f_u*_f_n), -1, 1))))
        if lat_corr_switch.value:
            _scale_txt = (f'거리 축척 **격자 보정**: 선분 방향 {_f_u:.4f} nm/px (공칭 {_nm_per_px:.4f} 의 ×{_f_u/_nm_per_px:.4f}), '
                          f'법선 방향 {_f_n:.4f} nm/px (×{_f_n/_nm_per_px:.4f}), 실제 공간에서 u–n 각도 {_un_ang:.1f}°'
                          + (' (90° 와 1° 넘게 차이: 크롭 직사각형이 실제로는 평행사변형)' if abs(_un_ang - 90) > 1 else ''))
        else:
            _scale_txt = f'거리 축척 **공칭**: 모든 방향 {_nm_per_px:.4f} nm/px (nano/sz)'
        _scale_note = mo.md(f'_{_scale_txt}_')
        _s_nm = np.linspace(0, _len_px, _n)*_f_u
        # 공칭·보정 둘 다 출력용. 선분 방향 거리는 pixel 길이 × 축척이므로, 그림 축 (현재 축척) 의 값에 비를 곱하면 다른 축척의 값이 된다
        _fu_lat = float(np.sqrt(_uL @ _g_lat @ _uL)) if _g_lat is not None else float('nan')
        _to_nom, _to_lat = _nm_per_px/_f_u, _fu_lat/_f_u

        def _nl(v, d=3):
            # 그림 축 값 v -> (공칭, 보정) 문자열
            return (f'{v*_to_nom:.{d}f}', f'{v*_to_lat:.{d}f}' if np.isfinite(_to_lat) else '—')

        # is_average: 선분에 수직 방향 (t) 으로 폭 w 안을 약 1 px 간격, t = 0 을 포함하는 대칭 sampling 으로 읽어 t 방향 평균
        # (아래 크롭 셀과 같은 방식. 이미지 밖은 NaN 으로 두고 평균에서 뺀다)
        _band, _avg_note = None, None
        if is_average.value and _len_px > 0:
            _u = (np.array(_xy2) - np.array(_xy1))/_len_px            # 선분 방향 (x, y)
            _nv = np.array([-_u[1], _u[0]])                           # 법선 (x, y)
            _w_px = avg_w_nm.value/_f_n                               # 법선 방향 축척
            _m = max(int(np.ceil(_w_px/2)), 1)
            _t = np.arange(-_m, _m + 1)*(_w_px/2/_m)                  # 폭 방향 sampling (px)
            _S, _Tt = np.meshgrid(np.linspace(0, _len_px, _n), _t)    # (len(t), n)
            _X = _xy1[0] + _S*_u[0] + _Tt*_nv[0]
            _Y = _xy1[1] + _S*_u[1] + _Tt*_nv[1]
            _strip = _mapc(_img, [_Y, _X], order=1, mode='constant', cval=np.nan)
            _prof = np.nanmean(_strip, axis=0)
            _band = np.array([np.array(_xy1) - _nv*_w_px/2, np.array(_xy2) - _nv*_w_px/2,
                              np.array(_xy2) + _nv*_w_px/2, np.array(_xy1) + _nv*_w_px/2, np.array(_xy1) - _nv*_w_px/2])
            _n_nan = int(np.isnan(_strip).sum())
            _avg_note = mo.md(f'_평균: 선분에 수직으로 폭 {avg_w_nm.value:g} nm ({_w_px:.1f} px) 안의 {len(_t)} 줄을 평균_'
                              + (f' — **이미지 밖 {_n_nan} 개 점은 평균에서 뺐다**' if _n_nan else ''))

        # soliton fit: 그려진 profile (평균 켜면 평균한 것) 에 DW 하나 φ = φ0 + sgn·(4/3)·arctan(exp((s − s0)/ξ)) 를 fit.
        # 계단 높이 2π/3 고정, lock-in σ 평활화는 모델에 넣지 않음 (ξ ≲ σ 이면 경고). 식과 폭 정의는 imagingPhase/soliton.py
        _sfit, _fit_note = None, None
        if soliton_fit.value:
            if _key == 'topo':
                _fit_note = mo.callout(mo.md('soliton fit 은 φ1–φ3 에서만 한다 (topography 는 건너뜀).'), kind='warn')
            else:
                _sfit = sol.fit_soliton(_s_nm, _prof)
                _sig_nm = LOCKIN_SIGMA_PX[int(T[_it])]*_f_u          # lock-in σ (px) 를 선분 방향 nm 로
                if not _sfit['ok']:
                    _fit_note = mo.callout(mo.md(f'soliton fit 실패: {_sfit["msg"]}'), kind='warn')
                    _sfit = None
                else:
                    _wd = _sfit['widths']
                    # 길이 단위 값은 공칭·격자 보정 두 열로. 그림 축이 어느 쪽인지 표에 적는다
                    _rows = [('ξ', _sfit['xi'], _sfit['xi_err'], 3), ('s0', _sfit['s0'], _sfit['s0_err'], 2),
                             ('πξ', _wd['pi_xi'], None, 3), ('FWHM (dφ/ds)', _wd['fwhm'], None, 3),
                             ('10–90 %', _wd['10_90'], None, 3), ('lock-in σ', _sig_nm, None, 2)]
                    _tbl = ['| (nm) | 공칭 (nano/sz) | 격자 보정 |', '|---|---|---|']
                    for _lab, _v, _e, _d in _rows:
                        _a, _b = _nl(_v, _d)
                        if _e is not None:
                            _ea, _eb = _nl(_e, _d)
                            _a, _b = f'{_a} ± {_ea}', (f'{_b} ± {_eb}' if _b != '—' else _b)
                        _tbl.append(f'| {_lab} | {_a} | {_b} |')
                    _txt = (f'**soliton fit** (계단 {"+" if _sfit["sgn"] > 0 else "−"}2π/3 고정), 잔차 RMS = {_sfit["rms"]:.3f} rad. '
                            f'그림 축은 **{"격자 보정" if lat_corr_switch.value else "공칭"}** 기준\n\n' + '\n'.join(_tbl))
                    _fit_note = mo.md(_txt)
                    if _sfit['xi'] <= _sig_nm:
                        _fit_note = mo.vstack([_fit_note, mo.callout(mo.md(
                            f'ξ ({_sfit["xi"]:.3f} nm) 가 lock-in 평활화 σ ({_sig_nm:.2f} nm) 이하다. '
                            '측정 폭이 평활화로 넓어졌을 수 있어 실제 ξ 는 이보다 작을 수 있다.'), kind='warn')])

        # topography 크롭: 선분 p1 -> p2 를 긴 변, 폭 w 를 짧은 변으로 하는 (기울어진) 직사각형.
        # 점 r = p1 + s·u + t·n (s ∈ [0, L], t ∈ [-w/2, w/2]) 을 1 px 간격으로 1차 보간 sampling. 가로 = s (profile 과 같은 점), 세로 = t
        _topo, _, _zlabel, _ = get_image(_it, 'topo')                 # 크롭은 φ 를 골라도 항상 topography (pm)
        _uc = (np.array(_xy2) - np.array(_xy1))/_len_px if _len_px > 0 else np.array([1.0, 0.0])   # 선분 방향 (x, y)
        _nc = np.array([-_uc[1], _uc[0]])                             # 법선 (x, y)
        _wc_px = crop_w_nm.value/_f_n                                 # 법선 방향 축척
        _mc = max(int(np.ceil(_wc_px/2)), 1)
        _tc = np.arange(-_mc, _mc + 1)*(_wc_px/2/_mc)                 # 폭 방향 sampling (px). 대칭이라 t = 0 (선분 위) 줄이 꼭 있다
        _Sc, _Tc = np.meshgrid(np.linspace(0, _len_px, _n), _tc)      # (len(t), n)
        _crop = _mapc(_topo, [_xy1[1] + _Sc*_uc[1] + _Tc*_nc[1], _xy1[0] + _Sc*_uc[0] + _Tc*_nc[0]],
                      order=1, mode='constant', cval=np.nan)          # 이미지 밖은 NaN. (행, 열) = (y, x) 순서
        _n_out = int(np.isnan(_crop).sum())
        _xy1a, _xy2a = np.array(_xy1, dtype=float), np.array(_xy2, dtype=float)
        _corners = np.array([_xy1a - _nc*_wc_px/2, _xy2a - _nc*_wc_px/2, _xy2a + _nc*_wc_px/2,
                             _xy1a + _nc*_wc_px/2, _xy1a - _nc*_wc_px/2])
        _zlim = np.percentile(_topo, [1, 99])                         # 튀는 점 때문에 어두워지지 않게 1–99 % 로 색 범위 (크롭과 원본 공통)
        _crop_note = (mo.callout(mo.md(f'크롭 직사각형 일부가 이미지 밖이라 {_n_out} 개 점이 NaN (빈칸) 이다. '
                                       '선분을 안쪽으로 옮기거나 크롭 폭을 줄이세요.'), kind='warn') if _n_out else None)

        # 그림 한 장 (snap 도 이 한 장). 왼쪽 열 = profile 위, 크롭 아래 (가로축 s (nm) 공유) / 오른쪽 열 = 이미지 + 선분, topography + 크롭 영역
        # 크롭 칸 높이는 크롭의 세로/가로 비 (w / L) 에 맞춰 빈칸이 생기지 않게 한다
        # (왼쪽 열 폭 ≈ 5.4 in, 쓸 수 있는 높이 ≈ 5.6 in 로 어림. 크롭이 아주 굵으면 위쪽 한도에서 자른다)
        _fig = plt.figure(figsize=(10, 6.6), constrained_layout=True)
        _gs = _fig.add_gridspec(1, 2, width_ratios=[1.6, 1])
        _crop_h_in = 5.4*crop_w_nm.value/max(_s_nm[-1], 1e-9)
        _r = float(np.clip(_crop_h_in/max(5.6 - _crop_h_in, 0.5), 0.03, 1.5))
        _gl = _gs[0, 0].subgridspec(2, 1, height_ratios=[1, _r])
        _gr = _gs[0, 1].subgridspec(2, 1)
        _ax0 = _fig.add_subplot(_gl[0])
        _ax2 = _fig.add_subplot(_gl[1], sharex=_ax0)
        _ax1 = _fig.add_subplot(_gr[0])
        _ax3 = _fig.add_subplot(_gr[1])

        _ax0.plot(_s_nm, _prof, 'k-', lw=1)
        if _sfit is not None:                                         # fit 곡선 (빨간 점선) + DW 중심 s0
            # 범례에도 공칭 / 격자 보정 두 값을 같이 적는다 (그림 축은 토글 기준이라 헷갈리지 않게)
            _xa, _xb = _nl(_sfit['xi'])
            _ax0.plot(_s_nm, _sfit['fit'], 'r--', lw=1.2,
                      label=rf'soliton fit, $\xi$ = {_xa} nm (nominal) / {_xb} nm (lattice)')
            _ax0.axvline(_sfit['s0'], color='r', ls=':', lw=0.8)
            # 고른 정의의 폭 w 를 s0 ± w/2 띠로 칠한다
            _wsel = _sfit['widths'][width_def.value]
            _wlab = {'pi_xi': r'$\pi\xi$', 'fwhm': 'FWHM', '10_90': '10–90 %'}[width_def.value]
            _wa, _wb = _nl(_wsel)
            _ax0.axvspan(_sfit['s0'] - _wsel/2, _sfit['s0'] + _wsel/2, color='r', alpha=0.15, lw=0,
                         label=f'width ({_wlab}) = {_wa} nm (nominal) / {_wb} nm (lattice)')
            _ax0.legend(frameon=False, fontsize=7)
        _ax0.set_xlim(0, _s_nm[-1])                                  # 폭 띠가 선분보다 길어도 축은 선분 범위 (크롭도 sharex 로 같이)
        _ax0.set_xlabel(f'distance from p1 (nm, {"lattice-corrected" if lat_corr_switch.value else "nominal"} scale)')
        _ax0.set_ylabel(_vlabel)
        _ax0.set_title(f'{T[_it]}K, {_name} line profile' + (f' (avg. w = {avg_w_nm.value:g} nm)' if _band is not None else ''))

        _im = _ax1.imshow(_img, cmap=_cmap)
        _fig.colorbar(_im, ax=_ax1, label=_vlabel)
        _ax1.plot([_p1[1], _p2[1]], [_p1[0], _p2[0]], 'w-', lw=1.5)
        if _band is not None:                                         # 평균한 띠 영역
            _ax1.plot(_band[:, 0], _band[:, 1], 'w--', lw=0.8)
        _ax1.plot(_p1[1], _p1[0], 'wo', ms=6, mec='k')
        _ax1.plot(_p2[1], _p2[0], 'wx', ms=8, mew=2)
        _ax1.set_title(f'{T[_it]}K, {_name}  ({_nm_per_px:.3f} nm/px)')
        _ax1.set_xlabel('x (px)')
        _ax1.set_ylabel('y (px)')

        # 왼쪽 아래: 크롭. 가로 = p1 에서 선분 방향 거리 s (nm), 세로 = 선분에서 법선 방향 거리 t (nm), 위쪽이 +t.
        # aspect='equal' (nm 비율 그대로) + adjustable='datalim': 축 상자 폭은 그대로 두고 (= 위 profile 과 x 정렬 유지)
        # 등축척은 y 범위를 늘려서 맞춘다. 칸이 낮아 크롭이 잘리는 경우는 아래 (그림 다 그린 뒤) 에서 처리
        _ax2.imshow(_crop, cmap='gray', origin='lower', aspect='equal', vmin=_zlim[0], vmax=_zlim[1],
                    extent=(0, _s_nm[-1], _tc[0]*_f_n, _tc[-1]*_f_n))
        _ax2.set_adjustable('datalim')
        _ax2.axhline(0, color='w', ls='--', lw=0.6)                   # 선분 위치 (t = 0)
        if _sfit is not None:                                         # profile 의 DW 중심 s0 와 폭 띠 경계를 크롭에도 표시
            _ax2.axvline(_sfit['s0'], color='r', ls=':', lw=0.9)
            for _e in (_sfit['s0'] - _wsel/2, _sfit['s0'] + _wsel/2):
                _ax2.axvline(_e, color='r', ls='-', lw=0.6, alpha=0.7)
        _ax2.set_xlabel(f's (nm, {"lattice-corrected" if lat_corr_switch.value else "nominal"} scale)')
        _ax2.set_ylabel('t (nm)')
        _ax2.set_title(f'topography crop {_s_nm[-1]:.2f} nm × {crop_w_nm.value:g} nm', fontsize=9)

        # 오른쪽 아래: topography 원본 + 크롭 직사각형 (크롭과 같은 색 범위라 colorbar 하나로 둘 다 읽는다)
        _imt = _ax3.imshow(_topo, cmap='gray', vmin=_zlim[0], vmax=_zlim[1])
        _fig.colorbar(_imt, ax=_ax3, label=_zlabel + ' (shared with crop)')
        _ax3.plot(_corners[:, 0], _corners[:, 1], 'y-', lw=1.2)
        _ax3.plot([_xy1a[0], _xy2a[0]], [_xy1a[1], _xy2a[1]], 'w--', lw=0.8)
        _ax3.plot(*_xy1a, 'wo', ms=5, mec='k')
        _ax3.plot(*_xy2a, 'wx', ms=7, mew=2)
        _ax3.set_title(f'{T[_it]}K topography, crop region', fontsize=9)
        _ax3.set_xlabel('x (px)')
        _ax3.set_ylabel('y (px)')

        # 위의 칸 높이 비 _r 은 어림이라, 한 번 그려서 실제 축 크기를 잰 뒤 등축척에 필요한 높이로 다시 맞춘다
        _t_lo, _t_hi = _tc[0]*_f_n, _tc[-1]*_f_n
        _fig.canvas.draw()                                            # constrained layout 을 실제로 적용
        _e0, _e2 = _ax0.get_window_extent(), _ax2.get_window_extent()
        _need = _e2.width*(_t_hi - _t_lo)/max(_s_nm[-1], 1e-9)       # 등축척일 때 크롭 축 높이 (px)
        _tot = _e0.height + _e2.height
        _gl.set_height_ratios([1, float(np.clip(_need/max(_tot - _need, 1e-9), 0.03, 1.5)) if _need < _tot else 1.5])
        _fig.canvas.draw()
        # 그래도 크롭이 선분에 비해 굵으면 (w/L 큼) 등축척으로는 칸에 다 안 들어가 위아래가 잘린다.
        # 그때는 x 정렬을 지키고 세로 (t) 축만 압축해서 크롭 전체를 보이고, 제목에 압축 배율을 적는다
        _yl = _ax2.get_ylim()
        if _yl[0] > _t_lo + 1e-9 or _yl[1] < _t_hi - 1e-9:
            _ax2.set_aspect('auto')
            _ax2.set_ylim(_t_lo, _t_hi)
            _sq = (_yl[1] - _yl[0])/(_t_hi - _t_lo)                   # 세로 nm 당 길이 / 가로 nm 당 길이
            _ax2.set_title(_ax2.get_title() + f'  (t axis compressed ×{_sq:.2f})', fontsize=9)

        # snap 을 누른 실행에서만 저장 (run_button 값은 누른 직후 한 번만 True)
        _saved = None
        if snap_btn.value:
            # 재현용 설정값. p1, p2 는 어느 선택 방식이든 실제로 쓴 좌표를 남긴다 (③ 의 l, 방향 기준은 참고용으로 같이)
            _params = {
                'T_K': int(T[_it]), 'dataset_fns': str(df['fns'].iloc[_it]), 'df_row': int(_it),
                'image': _name, 'mode': mode_select.value,
                'p1_xy_px': [float(_xy1[0]), float(_xy1[1])], 'p2_xy_px': [float(_xy2[0]), float(_xy2[1])],
                'length_nm': float(_len_px*_f_u), 'length_nm_nominal': float(_len_px*_nm_per_px), 'length_nm_lattice': float(_len_px*_fu_lat), 'nm_per_px': float(_nm_per_px), 'image_shape_HW': [int(_H), int(_W)],
                'l_nm': float(l_nm.value) if mode_select.value == 'kdir' else None,
                'dir_case': ('a_i' if dir_switch.value else 'b_i') if mode_select.value == 'kdir' else None,
                # 거리 축척: 격자 보정 여부, 실제로 쓴 선분/법선 방향 nm/px, 실제 공간 u–n 각도. length_nm, s, ξ, 폭은 이 축척 기준
                'lattice_corrected': bool(lat_corr_switch.value),
                'nm_per_px_line': _f_u, 'nm_per_px_normal': _f_n, 'un_angle_deg': _un_ang,
                'crop_w_nm': float(crop_w_nm.value), 'crop_n_nan': _n_out,
                'is_average': bool(is_average.value),
                'avg_w_nm': float(avg_w_nm.value) if is_average.value else None,
                'soliton_fit': bool(soliton_fit.value),
                **({'xi_nm': float(_sfit['xi']), 'xi_err_nm': float(_sfit['xi_err']), 's0_nm': float(_sfit['s0']),
                    'sgn': int(_sfit['sgn']), 'rms': float(_sfit['rms']),
                    'width_def': width_def.value, 'width_nm': float(_sfit['widths'][width_def.value]),
                    # 위의 xi_nm, s0_nm, width_nm 은 그림 축 (lattice_corrected) 기준. _nominal / _lattice 는 두 축척 각각의 값
                    'xi_nm_nominal': float(_sfit['xi']*_to_nom), 'xi_nm_lattice': float(_sfit['xi']*_to_lat),
                    'xi_err_nm_nominal': float(_sfit['xi_err']*_to_nom), 'xi_err_nm_lattice': float(_sfit['xi_err']*_to_lat),
                    'width_nm_nominal': float(_sfit['widths'][width_def.value]*_to_nom),
                    'width_nm_lattice': float(_sfit['widths'][width_def.value]*_to_lat)}
                   if _sfit is not None else {}),
            }
            _saved = mo.md(f'저장됨: `{save_fig(_fig, "line_profile", _params)}` (+ 같은 이름의 .json 에 설정값)')
        _out = mo.vstack([
            mo.hstack([
                mo.md(f'p1 = (x {_xy1[0]:.0f}, y {_xy1[1]:.0f}), p2 = (x {_xy2[0]:.0f}, y {_xy2[1]:.0f}), '
                      f'길이 {_len_px*_nm_per_px:.2f} nm (공칭) / '
                      + (f'{_len_px*_fu_lat:.2f} nm (격자 보정)' if np.isfinite(_fu_lat) else '— (격자 보정)')),
                mo.hstack([is_average, avg_w_nm] if is_average.value else [is_average], gap=1),
                mo.hstack([soliton_fit, width_def] if soliton_fit.value else [soliton_fit], gap=1),
                crop_w_nm,
                snap_btn,
            ], justify='space-between'),
            _note,
            _scale_note,
            _avg_note,
            _fit_note,
            _crop_note,
            _saved,
            _fig,
        ])
    _out
    return


@app.cell
def _(mo):
    # 장난감 모델 조절: 시스템 크기 L (nm), 위상이 2π 감기는 길이 l^{2π} (nm), soliton 폭 ξ (nm)
    # DW (soliton) 간격 d = l^{2π}/3 (DW 하나가 φ 를 2π/3 올림. cdw_stats.l2pi_from_phase 의 l^{2π} 와 같은 정의)
    toy_L = mo.ui.number(start=0.1, stop=5000, value=40, label=r'$L$ (nm)')
    toy_l2pi = mo.ui.number(start=0.1, stop=5000, value=30, label=r'$l^{2\pi}$ (nm)')
    toy_xi = mo.ui.number(start=0.01, stop=500, value=1.3, label=r'$\xi$ (nm)')
    mo.hstack([toy_L, toy_l2pi, toy_xi], justify='start', gap=2)
    return toy_L, toy_l2pi, toy_xi


@app.cell
def _(mo, np, plt, sol, toy_L, toy_l2pi, toy_xi):
    # 길이 L 인 창 [0, L) 로 본 무한 soliton 격자. 같은 부호 soliton 이 간격 d = l^{2π}/3 로 늘어서고 중심 c_j = d/2 + j·d
    # 창 안의 soliton 개수 N (c_j < L 인 것) 은 L 과 l^{2π} 로 자동으로 정해진다. 창 밖 soliton 의 꼬리도 더하므로 가장자리 왜곡이 없다
    # 단일 kink (imagingPhase/soliton.py 의 soliton_phi) 를 그냥 더한 것. ξ ≪ d 이면 다중 kink 해와 거의 같고, ξ ~ d 이면 근사
    _L, _l, _xi = toy_L.value, toy_l2pi.value, toy_xi.value
    mo.stop(None in (_L, _l, _xi), mo.callout(mo.md('L, l^{2π}, ξ 를 모두 입력할 것'), kind='warn'))   # 입력칸을 비우면 None
    _d = _l/3
    # 계산량 제한: 점 수 × 더하는 kink 수 (≈ 30ξ/d) 가 커지지 않게. ξ/d > 20 이면 φ 는 사실상 직선 (R ≈ 0), L/d > 20000 이면 soliton 이 너무 많다
    mo.stop(_xi/_d > 20 or _L/_d > 20000,
            mo.callout(mo.md(f'**계산 생략**: ξ/d = {_xi/_d:.3g} (한계 20), L/d = {_L/_d:.3g} (한계 20000). '
                             f'd = l^{{2π}}/3 = {_d:.3g} nm. ξ 를 줄이거나 l^{{2π}} 를 늘리거나 L 을 줄일 것'), kind='warn'))
    _centers = np.arange(_d/2, _L, _d)                             # 창 안의 soliton 중심
    _N = len(_centers)
    _nb = int(np.ceil(15*_xi/_d)) + 1                              # |s − c| > 15ξ 인 kink 는 0 또는 2π/3 로 끝난 것으로 취급

    def _phi_dphi(s):
        """φ(s), dφ/ds. s 바로 왼쪽 중심 c_m 의 번호 m 과 거리 r 로 나눠 가까운 kink (±_nb 개) 만 더한다. φ(0) ≈ 0"""
        _m = np.floor((s - _d/2)/_d)
        _r = (s - (_d/2 + _m*_d))[None, :] + _d*np.arange(-_nb, _nb + 1)[:, None]
        _phi = _m*sol.STEP + sol.soliton_phi(_r, 0.0, 0.0, _xi).sum(axis=0) - _nb*sol.STEP
        _dphi = (2/(3*_xi)/np.cosh(np.clip(_r/_xi, -50, 50))).sum(axis=0)   # dφ/ds = Σ (2/3ξ) sech((s − c_j)/ξ)
        return _phi, _dphi

    _s = np.linspace(0, _L, int(np.clip(20*_L/_xi, 2000, 50000)))
    _phi, _dphi = _phi_dphi(_s)

    # phase histogram: 창 [0, L) 를 균일하게 샘플한 φ 를 commensurate 값 (0, 2π/3, 4π/3) 기준으로 접은 분포, φ mod 2π/3 ∈ [−π/3, π/3)
    # mod 2π 로 접으면 N 이 3 의 배수가 아닐 때 φ 가 덜 감긴 구간이 덜 채워져 (예: N = 8 이면 0–4π/3 은 3 번, 4π/3–2π 는 2 번)
    # 계단 모양이 생긴다. lock-in (R) 은 3φ 만 보므로 세 commensurate 값이 같고, mod 2π/3 로 접어야 R 과 같은 것을 본다
    # 0 = commensurate (평탄 구간), ±π/3 = DW 중심. L 이 d 의 정수배가 아니면 DW 일부만 들어가 R 이 흔들린다 (실제 STM 시야와 같은 효과)
    # 균일 분포 3/2π 는 완전 incommensurate (φ 직선) 극한
    _phi_h = np.mod(_phi_dphi(np.linspace(0, _L, 100000, endpoint=False))[0] + sol.STEP/2, sol.STEP) - sol.STEP/2
    _R = np.abs(np.exp(3j*_phi_h).mean())                         # lock-in degree (cdw_stats.circular_R 와 같은 정의)

    _fig = plt.figure(figsize=(8, 4.5), constrained_layout=True)
    _gs = _fig.add_gridspec(2, 2, width_ratios=[3, 1])
    _a0 = _fig.add_subplot(_gs[0, 0])
    _a1 = _fig.add_subplot(_gs[1, 0], sharex=_a0)
    _a2 = _fig.add_subplot(_gs[0, 1])
    _a0.tick_params(labelbottom=False)
    _a0.plot(_s, _phi, 'k-', lw=1.2)
    _kmax = int(np.ceil(_phi.max()/sol.STEP - 1e-9))
    # 눈금 간격: 9 개를 넘지 않는 가장 작은 '좋은' 값. 3 이상이면 3 의 배수라 2π 의 정수배로 표시
    _kstep = next(_q for _q in (1, 3, 6, 15, 30, 60, 150, 300, 600, 1500, 3000) if (_kmax + 1)/_q <= 9)
    _ks = np.arange(0, _kmax + 1, _kstep)
    for _k in _ks:                                                 # 계단 단계 k·2π/3
        _a0.axhline(_k*sol.STEP, color='0.7', lw=0.6, ls=':')
    _a0.set_yticks(_ks*sol.STEP, ['0' if _k == 0 else
                                  (rf'${_k}\cdot 2\pi/3$' if _kstep == 1 else rf'${_k//3}\cdot 2\pi$') for _k in _ks])
    if _N <= 60:                                                   # 너무 많으면 표시 생략
        for _c in _centers:                                        # soliton 중심과 πξ 폭 (c_j ± πξ/2)
            for _a in (_a0, _a1):
                _a.axvline(_c, color='r', lw=0.6, ls='--')
                _a.axvspan(_c - np.pi*_xi/2, _c + np.pi*_xi/2, color='r', alpha=0.1, lw=0)
    _a0.set_xlim(0, _L)
    _a0.set_ylabel(r'$\phi$ (rad)')
    _a0.set_title(rf'$L$ = {_L:g} nm, $l^{{2\pi}}$ = {_l:g} nm (DW spacing $d = l^{{2\pi}}/3$ = {_d:.3g} nm), '
                  rf'$\xi$ = {_xi:g} nm' '\n'
                  rf'$N$ = {_N} solitons in $L$, $\xi / d$ = {_xi/_d:.3f}', fontsize=9)
    _a1.plot(_s, _dphi, 'k-', lw=1.2)
    _a1.set_ylim(bottom=0)                                         # 아래는 0 고정 (ξ ~ d 일 때 출렁임이 과장돼 보이지 않게)
    _a1.set_ylabel(r'$d\phi/ds$ (rad/nm)')
    _a1.set_xlabel('s (nm)')

    _hd, _, _ = _a2.hist(_phi_h, bins=60, range=(-sol.STEP/2, sol.STEP/2), density=True, orientation='horizontal',
             color='0.4', edgecolor='none')
    _a2.axvline(3/(2*np.pi), color='b', lw=0.8, ls='--', label=r'uniform $3/2\pi$')
    _a2.axhline(0, color='0.7', lw=0.6, ls=':')
    _a2.set_ylim(-sol.STEP/2, sol.STEP/2)
    _a2.set_yticks([-sol.STEP/2, 0, sol.STEP/2], [r'$-\pi/3$', '0 (C)', r'$\pi/3$'])
    _a2.yaxis.tick_right()
    _a2.set_xscale('log')                                          # 평탄 구간 피크와 벽 구간 바닥을 같이 보이게
    # 가로 범위는 최소 균일값의 1/3–3 배. 자동 범위면 거의 균일 (몇 % 차이) 한 분포도 크게 출렁여 보인다
    _u = 3/(2*np.pi)
    _hpos = _hd[_hd > 0]
    _a2.set_xlim(min(_hpos.min() if _hpos.size else _u, _u/3)*0.8, max(_hd.max(), 3*_u)*1.25)
    _a2.xaxis.set_minor_formatter(plt.NullFormatter())             # 범위가 좁을 때 minor 눈금 글자 겹침 방지
    _a2.set_xlabel('density (1/rad)')
    _a2.set_title('phase histogram ($\\phi$ mod $2\\pi/3$)\n' rf'$R = |\langle e^{{3i\phi}}\rangle|$ = {_R:.3f}', fontsize=9)
    _a2.legend(fontsize=7, loc='lower right')
    _fig
    return


@app.cell
def _():
    return


@app.cell
def _(TC_LINES, T_COLORS, mo, np, pd, plt):
    # DW 폭 vs 온도: snap json (assets/I03/line_profile/<시각>/*.json) 에 저장된 soliton fit 결과를 모은다
    # 폭 = πξ (모든 snap 의 width_def 가 pi_xi). ξ 는 격자 보정값 (xi_nm_lattice), 없는 옛 snap 은 공칭값 (네모 표시)
    # 같은 선분 (T, p1, p2, 길이 같음) 을 두 번 snap 한 것은 하나만. rms > DWT_RMS_MAX 인 fit 은 회색 × 로 그리고 평균에서 뺀다
    import json as _json
    DWT_RMS_MAX = 0.3                                              # rad. fit 잔차 RMS 가 이보다 크면 fit 실패로 본다

    _rows, _seen = [], set()
    for _f in sorted((mo.notebook_dir()/'assets'/'I03'/'line_profile').glob('*/*.json')):
        _d = _json.loads(_f.read_text(encoding='utf-8'))
        if not _d.get('soliton_fit') or _d.get('xi_nm') is None:
            continue
        _key = (_d['T_K'], tuple(_d['p1_xy_px']), tuple(_d['p2_xy_px']), round(_d['length_nm'], 6))
        if _key in _seen:
            continue
        _seen.add(_key)
        _lat = _d.get('xi_nm_lattice') is not None
        _xi = _d['xi_nm_lattice'] if _lat else _d['xi_nm']
        _xe = _d['xi_err_nm_lattice'] if _lat else _d['xi_err_nm']
        _rows.append({'snap': _f.parent.name, 'T (K)': _d['T_K'], 'df_row': _d['df_row'],
                      'πξ (nm)': np.pi*_xi, 'err (nm)': np.pi*_xe, 'ξ (nm)': _xi,
                      'rms (rad)': _d['rms'], 'L line (nm)': _d['length_nm'],
                      'scale': 'lattice' if _lat else 'nominal', 'used': _d['rms'] <= DWT_RMS_MAX})
    dwt = pd.DataFrame(_rows)

    _g = dwt[dwt['used']].groupby('T (K)')['πξ (nm)']
    _sum = pd.DataFrame({'n': _g.size(), 'mean πξ (nm)': _g.mean(), 'std (nm)': _g.std(ddof=1)}).reset_index()

    _fig, _ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for _tc in TC_LINES:
        _ax.axvline(_tc, color='0.7', lw=0.8, ls='--')
    for _T, _grp in dwt.groupby('T (K)'):                          # 같은 온도 점들은 옆으로 조금씩 벌려 그린다
        _dx = (np.arange(len(_grp)) - (len(_grp) - 1)/2)*0.6
        for _x, (_, _r) in zip(_T + _dx, _grp.iterrows()):
            if not _r['used']:
                _ax.plot(_x, _r['πξ (nm)'], 'x', color='0.5', ms=6)
                continue
            _ax.errorbar(_x, _r['πξ (nm)'], yerr=_r['err (nm)'], fmt='o' if _r['scale'] == 'lattice' else 's',
                         color=T_COLORS[_r['df_row']], ms=5, mfc='none', capsize=2, lw=0.8)
    _ax.errorbar(_sum['T (K)'], _sum['mean πξ (nm)'], yerr=_sum['std (nm)'].fillna(0), fmt='D-', color='k',
                 ms=6, capsize=4, lw=1.2, zorder=5, label='mean ± std')
    _ax.plot([], [], 'o', color='0.3', mfc='none', label='each snap (lattice-corrected)')
    _ax.plot([], [], 's', color='0.3', mfc='none', label='each snap (nominal scale only)')
    _ax.plot([], [], 'x', color='0.5', label=f'excluded (rms > {DWT_RMS_MAX} rad)')
    _ax.set_xlabel('T (K)')
    _ax.set_ylabel(r'DW width $\pi\xi$ (nm)')
    _ax.set_ylim(bottom=0)
    _ax.set_title(r'DW width from single-soliton fit (width = $\pi\xi$, error bar = $\pi\,\sigma_\xi$ of fit)', fontsize=9)
    _ax.legend(fontsize=7, loc='upper left')

    mo.vstack([
        mo.md(f'**DW 폭 vs 온도** — snap {len(dwt)} 개 (중복 제외), 평균에 쓴 것 {int(dwt["used"].sum())} 개'),
        mo.ui.table(_sum.round(3), selection=None),
        _fig,
        mo.accordion({'snap 별 값': mo.ui.table(dwt.round(4), selection=None)}),
    ])
    return DWT_RMS_MAX, dwt


if __name__ == "__main__":
    app.run()
