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


if __name__ == "__main__":
    app.run()
