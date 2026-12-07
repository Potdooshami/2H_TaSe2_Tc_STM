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
    import imagingPhase.cdw_stats as cs
    import loader
    from filemanager import FileManager

    return FileManager, cs, loader, mo, np, patches, pd, plt


@app.cell
def _(mo):
    mo.md(r"""
    # I02 l–δ relation check

    H03_new_statitics.ipynb 의 marimo 이전판.
    온도별 CDW 통계: FFT 피크 진폭 $A$, incommensurability $\delta = 1/3 - q$,
    phase locking $R$ (circular mean 의 크기), phase gradient 로 구한 $l^{2\pi}$.
    통계 계산 함수는 `imagingPhase/cdw_stats.py`.
    """)
    return


@app.cell
def _(loader):
    # 데이터셋 불러 오기
    df = loader.load_H03()
    T = df['Ts'].to_list()
    df
    return T, df


@app.cell
def _(FileManager):
    T_COLORS = ["r", "orange", "m", "g", "b", "y"]   # 온도별 색 (df 행 순서)
    K_MARKERS = ['^', 's', 'p']                      # k1, k2, k3
    TC_LINES = [87, 107, 118]                        # 그림에 점선으로 표시할 전이 온도 (K)

    def save_fig(fig, block):
        """assets/I02/<block>/<timestamp>/ 에 svg 로 저장하고 경로 출력"""
        fm = FileManager('assets', 'I02', block)
        fm.timestamp()
        fn = fm.get_filepath('whole', 'svg')
        fig.savefig(fn)
        print(fn)

    return K_MARKERS, TC_LINES, T_COLORS, save_fig


@app.cell
def _(cs, df):
    # 점마다 (온도 idx, k) 의 A, q, δ, R, l^{2π}, δ 분해능. clip 하지 않은 원래 값 (clip 은 그림 셀에서 clip_switch 에 따라)
    stats = cs.compute_stats(df)
    return (stats,)


@app.cell
def _(T, mo, pd, stats):
    # 온도별 k1–k3 평균 요약
    mo.ui.table(pd.DataFrame({
        'T (K)': T,
        **{_key: stats[_key].mean(axis=1) for _key in ['A', 'delta', 'R', 'l']},
    }).round(4), selection=None)
    return


@app.cell
def _(T, cs, plt, stats):
    # 한 온도의 CDW 피크 근처 FFT profile (빨간선: commensurate 1/3 위치)
    _idt = 2
    _fig, _axs = plt.subplots(1, 3, figsize=(4, 3))
    for _ik, _ax in enumerate(_axs):
        _ax.plot(stats['fft_pfls'][_idt][_ik])
        _ax.set_xlim([320, 340])
        _ax.axvline(cs.ATOM_IDX/3, color='red')
        _ax.set_yticks([])
    _fig.suptitle(str(T[_idt]) + 'K')
    _fig
    return


@app.cell
def _(mo):
    # 아웃라이어 처리 토글. on: δ 하한 0, l 상한 230 nm / off: 사실상 clip 없음 (-1000, 1000)
    clip_switch = mo.ui.switch(value=True, label='outlier clip (δ ≥ 0, l ≤ 230 nm)')
    clip_switch
    return (clip_switch,)


@app.cell
def _(clip_switch, np, stats):
    # 토글 값 -> clip 한 δ, l. 4-panel 그림과 δ–l 그림이 같이 쓴다
    DELTA_MIN, L_MAX = (0, 230) if clip_switch.value else (-1000, 1000)
    delta_clip = np.maximum(stats['delta'], DELTA_MIN)
    l_clip = np.minimum(stats['l'], L_MAX)
    return delta_clip, l_clip


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Fig-stats
    """)
    return


@app.cell
def _(
    K_MARKERS,
    TC_LINES,
    T,
    T_COLORS,
    delta_clip,
    l_clip,
    plt,
    save_fig,
    stats,
):
    # 온도별로 세 개의 CDW 방향(k1–k3)에 대한 통계량을 4패널 그래프에 표시
    # (A) FFT 피크 상대 진폭, (δ) commensurate 로부터의 차이, (R) 위상 고정 정도, (l^{2π}) 위상 그래디언트로 구한 주기
    _fig, _axs = plt.subplots(4, 1, figsize=(2, 6), constrained_layout=True)
    _panels = [
        (stats['A'], r'$A$ (arb.)'),
        (delta_clip, r'$\delta$ (arb.)'),
        (stats['R'], r'$R$ (arb.)'),
        (l_clip, r'$l^{2\pi}$ (nm)'),
    ]
    for _ax, (_val, _nm) in zip(_axs, _panels):
        _ax.set_ylabel(_nm)
        for _i in range(len(T)):
            for _k in range(3):
                # 온도 -> 색, k 방향 -> 마커
                _ax.plot(T[_i], _val[_i, _k], color=T_COLORS[_i], marker=K_MARKERS[_k], alpha=0.5)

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
        for _tc in TC_LINES:
            _ax.axvline(_tc, linestyle='--', color='k', linewidth=.5)
    _fig.align_labels()

    save_fig(_fig, 'statitics_extended')
    _fig
    return


@app.cell
def _(T_COLORS, patches, plt, save_fig):
    # 온도 색 팔레트 (일러스트레이터에서 벡터로 쓰기 위해 svg 저장)
    _fig, _ax = plt.subplots(figsize=(len(T_COLORS)*1.5, 2.2))
    for _i, _color in enumerate(T_COLORS):
        _ax.add_patch(patches.Rectangle((_i, 0), 1, 1, facecolor=_color, edgecolor='none'))
        _ax.text(_i + 0.5, -0.2, _color, ha='center', va='top', fontsize=12, fontweight='bold')
    _ax.set_xlim(0, len(T_COLORS))
    _ax.set_ylim(-0.4, 1.1)
    _ax.set_aspect('equal')
    _ax.axis('off')

    save_fig(_fig, 'palette')
    _fig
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
def _(mo):
    # Fig-δl 에러바 표시 토글 (에러바 = δ 의 FFT 반 pixel 분해능)
    errbar_switch = mo.ui.switch(value=True, label='error bar (±½ FFT pixel)')
    errbar_switch
    return (errbar_switch,)


@app.cell
def _(
    K_MARKERS,
    TC_LINES,
    T,
    T_COLORS,
    cs,
    delta_clip,
    errbar_switch,
    l_clip,
    np,
    plt,
    save_fig,
    stats,
):
    _fig, (_ax0, _ax1) = plt.subplots(1, 2, figsize=(6.4, 2.8), constrained_layout=True)

    # (a) δ vs 1/l : 역수 관계면 원점을 지나는 직선 (기울기 = d)
    _inv_l = 1/l_clip
    _xx = np.array([0, _inv_l.max()*1.1])
    _ax0.plot(_xx, cs.D_BRAGG_NM*_xx, 'k-', lw=0.8, label=rf'$d$ = {cs.D_BRAGG_NM:.3f} nm')

    # (b) δ·l vs T : 역수 관계면 상수 d. 에러바 = 반 pixel 분해능 × l
    _show_err = errbar_switch.value                              # off 면 yerr=None -> 에러바 없이 점만
    for _i in range(len(T)):
        for _k in range(3):
            _kw = dict(color=T_COLORS[_i], marker=K_MARKERS[_k], alpha=0.6, ls='none', capsize=1.5, elinewidth=0.6)
            _err = stats['dres'][_i, _k]/2
            _l = l_clip[_i, _k]
            _ax0.errorbar(_inv_l[_i, _k], delta_clip[_i, _k], yerr=_err if _show_err else None, **_kw)
            _ax1.errorbar(T[_i], delta_clip[_i, _k]*_l, yerr=_err*_l if _show_err else None, **_kw)

    _ax0.axhline(0, color='k', lw=0.5)
    _ax0.set_xlim(0, _xx[1])
    _ax0.set_xlabel(r'$1/l^{2\pi}$ (nm$^{-1}$)')
    _ax0.set_ylabel(r'$\delta$ (r.l.u.)')
    _ax0.legend(frameon=False, fontsize=7, loc='upper left')

    _ax1.axhline(cs.D_BRAGG_NM, color='k', lw=0.8)
    _ax1.axhline(0, color='k', lw=0.5)
    for _tc in TC_LINES:
        _ax1.axvline(_tc, linestyle='--', color='k', linewidth=.5)
    _ax1.set_ylim(-1, 2)
    _ax1.set_xlabel(r'$T$ [K]')
    _ax1.set_ylabel(r'$\delta \cdot l^{2\pi}$ (nm)')

    save_fig(_fig, 'l_delta')
    _fig
    return


if __name__ == "__main__":
    app.run()
