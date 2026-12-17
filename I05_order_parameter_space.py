import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Order parameter space

    In 흡착 √3×√3 도메인 구조의 질서변수 공간(OP 공간)을 정의하고,
    도메인(2-셀) · 도메인 벽(1-셀) · 킹크/볼텍스(0-셀)를 그 위의 사상으로 다룬다.
    격자와 벽 계산은 `I04_In_adsorbtion.py`의 함수를 가져와 쓴다.
    """)


@app.cell
def _():
    import marimo as mo
    import numpy as np

    return (mo,)


@app.cell(hide_code=True)
def _():
    import pandas as pd
    from cellcomplex import CellComplex, Chain

    return CellComplex, pd


@app.cell(hide_code=True)
def _(CellComplex, mo, pd):
    # 예제: 정삼각형 하나 (꼭짓점 3, 모서리 3, 면 1)
    tri = CellComplex()
    for _v in "ABC":
        tri.add_cell(f"꼭짓점 {_v}", 0)
    tri.add_cell("모서리 AB", 1, {"꼭짓점 B": 1, "꼭짓점 A": -1}, description="A에서 B로")
    tri.add_cell("모서리 BC", 1, {"꼭짓점 C": 1, "꼭짓점 B": -1}, description="B에서 C로")
    tri.add_cell("모서리 CA", 1, {"꼭짓점 A": 1, "꼭짓점 C": -1}, description="C에서 A로")
    tri.add_cell("면 ABC", 2, {"모서리 AB": 1, "모서리 BC": 1, "모서리 CA": 1}, description="반시계 방향")

    _f = tri.cell("면 ABC")
    _c = 2 * tri.cell("모서리 AB") - tri.cell("모서리 CA")

    def _table(cc, n):
        return pd.DataFrame(cc.boundary_matrix(n), index=cc.cells[n - 1], columns=cc.cells[n])

    mo.vstack([
        mo.md(f"""
    **{tri}**

    - ∂[면 ABC] = `{_f.boundary()}`
    - ∂∂[면 ABC] = `{_f.boundary().boundary()}`
    - c = `{_c}`, ∂c = `{_c.boundary()}`
    - validate() = `{tri.validate()}`, χ = V − E + F = `{tri.euler_characteristic()}`
    """),
        mo.hstack([
            mo.vstack([mo.md("**∂₁** (행: 0-셀, 열: 1-셀)"), _table(tri, 1)]),
            mo.vstack([mo.md("**∂₂** (행: 1-셀, 열: 2-셀)"), _table(tri, 2)]),
        ], justify="start", gap=2),
    ])


@app.cell
def _(CellComplex, mo, pd):
    # In 흡착 √3×√3 질서변수 공간의 셀 복합체
    nm_dom = "abc"  # 0-셀: 도메인
    nm_dw = "RGB"   # 1-셀의 색: 도메인 벽 종류
    cops = CellComplex()

    # 0-셀 3개
    for _v in nm_dom:
        cops.add_cell(_v, 0)

    # 1-셀 9개: ∂(색 uv) = v − u,  uv = ab, bc, ca
    for _c in nm_dw:
        for _i in range(3):
            _u, _v = nm_dom[_i], nm_dom[(_i + 1) % 3]
            cops.add_cell(f"{_c}{_u}{_v}", 1, {_v: 1, _u: -1}, description=f"{_c} 벽, {_u}에서 {_v}로")

    # 2-셀 (웨지) 9개: 고른 색과 고른 도메인을 뺀 나머지.  예) ∂(웨지 Ra) = Gbc − Bbc
    for _i in range(3):
        _c1, _c2 = nm_dw[(_i + 1) % 3], nm_dw[(_i + 2) % 3]
        for _j in range(3):
            _e = nm_dom[(_j + 1) % 3] + nm_dom[(_j + 2) % 3]
            cops.add_cell(
                f"웨지 {nm_dw[_i]}{nm_dom[_j]}", 2, {_c1 + _e: 1, _c2 + _e: -1},
                description=f"{_c1}{_e} − {_c2}{_e}",
            )

    # 2-셀 (볼텍스) 6개: 시작 도메인에서 한 바퀴 돌며 R, G, B 벽을 차례로 지난다
    #   +: a→b→c→a (순방향),  -: a→c→b→a (역방향, 모서리를 거꾸로 지나므로 계수 −1)
    for _j in range(3):
        for _name, _s in (("+", 1), ("-", -1)):
            _path = [nm_dom[(_j + _s * _k) % 3] for _k in range(4)]
            _bd = {}
            for _c, _u, _v in zip(nm_dw, _path, _path[1:]):
                _bd[_c + (_u + _v if _s == 1 else _v + _u)] = _s
            cops.add_cell(f"볼텍스 {_name}{nm_dom[_j]}", 2, _bd, description="→".join(_path) + ", 벽 순서 R, G, B")

    mo.vstack([
        mo.md(f"**{cops}**, validate() = `{cops.validate()}`, χ = `{cops.euler_characteristic()}`"),
        pd.DataFrame(
            [(_n, _l, str(cops.cell(_l).boundary()), cops.description(_l)) for _n in (1, 2) for _l in cops.cells[_n]],
            columns=["차원", "셀", "경계 ∂", "설명"],
        ),
    ])


@app.cell
def _():
    foo ='abc'
    print(foo[2])
    print(foo[-3])


if __name__ == "__main__":
    app.run()
