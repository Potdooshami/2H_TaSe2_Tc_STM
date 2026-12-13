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
    return


@app.cell
def _():
    import marimo as mo
    import numpy as np

    return mo, np


if __name__ == "__main__":
    app.run()
