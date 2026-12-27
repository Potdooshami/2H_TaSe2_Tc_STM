import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # J01: DWN 2nd round review
    """)


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    return mo, plt


@app.cell
def _():
    from crypy_examples.cdw_collection import (
        cry_vortex_triangle,
        cry_sup_wigner,
        pv_sup,
        get_subtracted_patch,
    )
    from rgb_boundary import RgbBoundary
    from heisenberg_mat import heisenberg_product, check_cZ, check_nCA

    return (
        RgbBoundary,
        check_cZ,
        check_nCA,
        cry_sup_wigner,
        cry_vortex_triangle,
        get_subtracted_patch,
        heisenberg_product,
        pv_sup,
    )


@app.cell
def _():
    import base64
    import io

    import anywidget
    import traitlets


    class CopyButton(anywidget.AnyWidget):
        """Button that copies text, or a PNG given as base64, to the browser clipboard."""

        _esm = """
        export default {
          render({ model, el }) {
            const btn = document.createElement("button");
            const label = () => model.get("label");
            btn.textContent = label();
            btn.style.cssText = "padding:2px 10px;border:1px solid #999;border-radius:4px;background:#f7f7f7;cursor:pointer;font-size:12px";
            btn.onclick = async () => {
              try {
                const png = model.get("png_b64");
                if (png) {
                  const blob = await (await fetch("data:image/png;base64," + png)).blob();
                  await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
                } else {
                  await navigator.clipboard.writeText(model.get("text"));
                }
                btn.textContent = "Copied!";
              } catch (err) {
                btn.textContent = "Copy failed: " + err.name;
              }
              setTimeout(() => { btn.textContent = label(); }, 1200);
            };
            el.appendChild(btn);
          }
        };
        """
        label = traitlets.Unicode("Copy").tag(sync=True)
        text = traitlets.Unicode("").tag(sync=True)
        png_b64 = traitlets.Unicode("").tag(sync=True)


    def fig_to_png_b64(fig, dpi=300):
        """Render a matplotlib figure to a base64 PNG string."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    return CopyButton, base64, fig_to_png_b64, io


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Boundary word → arrow trajectory (migrated from E06)

    Type a word: `r`, `g`, `b` are the generators, an inverse is `r^-1`, `r'` or the capital letter `R`.
    Integer form also works: `1 -2 3`.
    """)


@app.cell
def _(mo):
    word_text = mo.ui.text(value="rgb", label="boundary word")
    word_text
    return (word_text,)


@app.cell
def _(mo):
    scale_slider = mo.ui.slider(
        1.0, 2.5, step=0.1, value=1.5, show_value=True,
        label="element scale (text, dots, line widths)",
    )
    scale_slider
    return (scale_slider,)


@app.cell
def _(word_text):
    import re

    def parse_word(text):
        """Parse a boundary word string into the integer list used by RgbBoundary.

        r, g, b -> 1, 2, 3; inverse via ^-1, ^{-1}, ' or a capital letter.
        Integer tokens (e.g. "1 -2 3") are also accepted.
        """
        gen = {"r": 1, "g": 2, "b": 3}
        token = re.compile(r"\s*(?:(-?[123])|([rgbRGB])(\^\{?-1\}?|')?)")
        word, pos, text = [], 0, text.strip()
        while pos < len(text):
            m = token.match(text, pos)
            if m is None or m.end() == pos:
                raise ValueError(f"cannot parse {text[pos:]!r}")
            if m.group(1):
                word.append(int(m.group(1)))
            else:
                letter = m.group(2)
                sign = -1 if (letter.isupper() or m.group(3)) else 1
                word.append(sign * gen[letter.lower()])
            pos = m.end()
        if not word:
            raise ValueError("empty word")
        return word

    word = parse_word(word_text.value)
    word
    return (word,)


@app.cell
def _(
    CopyButton,
    RgbBoundary,
    base64,
    check_cZ,
    check_nCA,
    cry_sup_wigner,
    cry_vortex_triangle,
    fig_to_png_b64,
    get_subtracted_patch,
    heisenberg_product,
    io,
    mo,
    plt,
    pv_sup,
    scale_slider,
    word,
):
    import contextlib

    # Point-sized elements (text, markers, line widths) grow relative to the lattice
    # when the canvas shrinks; dpi is raised by the same factor so the pixel size stays fixed.
    SCALE = scale_slider.value
    FIG_SIZE = 3 / SCALE  # inch; both panels are square
    COPY_DPI = 300 * SCALE  # copied PNG stays 900 px
    TEX_DPI = 300  # the word image does not follow the element scale


    def _square_axes():
        """Square figure whose axes fill the whole canvas."""
        fig = plt.figure(figsize=(FIG_SIZE, FIG_SIZE))
        ax = fig.add_axes([0, 0, 1, 1])
        plt.sca(ax)
        return fig, ax


    def plot_extended(word):
        """Extended scheme: trajectory on the vortex-triangle lattice with Wigner-Seitz cells."""
        fig, ax = _square_axes()
        cry_vortex_triangle.plot_crystal()
        cry_sup_wigner.plot_crystal()
        RgbBoundary(word).draw_arrow_trajectory(
            index_points=False, show_origin=True, index_arrows=False
        )
        ax.set_xlim(-3.5, 1.5)
        ax.set_ylim(-1.25, 3.75)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        return fig


    def plot_folded(word):
        """Folded scheme: the trajectory repeated by superlattice vectors, cropped to one hexagon."""
        fig, ax = _square_axes()
        cry_vortex_triangle.plot_crystal()
        for a1s in [0, 1, -1]:
            for a2s in [0, 1, -1]:
                xy_origin = a1s * pv_sup.a1 + a2s * pv_sup.a2
                RgbBoundary(word).draw_arrow_trajectory(
                    index_points=False, show_origin=True, index_arrows=True,
                    xy_origin=xy_origin,
                )
        ax.add_patch(get_subtracted_patch())
        for a1s in [0, 1, -1]:
            for a2s in [0, 1, -1]:
                xy = a1s * pv_sup.a1 / 3 + a2s * pv_sup.a2 / 3
                ax.plot(xy[0], xy[1], "mo", zorder=1000000, ms=5)
        crop = 1.8
        ax.set_xlim(-crop, crop)
        ax.set_ylim(-crop, crop)
        for spine in ax.spines.values():
            spine.set_edgecolor("white")
            spine.set_linewidth(3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        return fig


    def plot_word_tex(tex, fontsize=24):
        """Render the boundary word as a tight, transparent mathtext figure."""
        with plt.rc_context({"mathtext.fontset": "cm"}):
            fig = plt.figure(figsize=(0.01, 0.01))
            fig.text(0, 0, f"${tex}$", fontsize=fontsize)
        return fig


    def tex_to_png(tex, dpi):
        """PNG (base64) of the rendered word, cropped to the text with a small pad."""
        fig = plot_word_tex(tex)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.03, transparent=True)
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("ascii")


    # RgbBoundary prints its exponent sum on every construction; silence it here
    with contextlib.redirect_stdout(io.StringIO()):
        word_tex = RgbBoundary(word).gen_boundary_word_tex()
        fig_extended = plot_extended(word)
        fig_folded = plot_folded(word)

    # Render once at high dpi; the same PNG is shown on screen (fixed width) and copied
    png_extended = fig_to_png_b64(fig_extended, dpi=COPY_DPI)
    png_folded = fig_to_png_b64(fig_folded, dpi=COPY_DPI)
    plt.close(fig_extended)
    plt.close(fig_folded)

    png_tex = tex_to_png(word_tex, dpi=TEX_DPI)

    def charge_tex(word):
        """Total charge q_C^{n_C} q_A^{n_A} from the Heisenberg-group product (heisenberg_mat).

        Returns None when the product is not central (the boundary does not close)."""
        q = heisenberg_product(word)
        if check_cZ(q) is False:
            return None
        n_C, n_A = (int(round(float(n))) for n in check_nCA(q))
        def _factor(name, n):
            if n == 0:
                return ""
            return name if n == 1 else f"{name}^{{{n}}}"
        body = " ".join(f for f in (_factor("q_C", n_C), _factor("q_A", n_A)) if f) or "1"
        return f"Q = {body}"


    q_tex = charge_tex(word)
    png_q = tex_to_png(q_tex, dpi=TEX_DPI) if q_tex is not None else None
    copy_tex = mo.ui.anywidget(CopyButton(label="Copy image", png_b64=png_tex))
    copy_q = mo.ui.anywidget(CopyButton(label="Copy image", png_b64=png_q)) if png_q else None
    copy_extended = mo.ui.anywidget(CopyButton(label="Copy image", png_b64=png_extended))
    copy_folded = mo.ui.anywidget(CopyButton(label="Copy image", png_b64=png_folded))

    SHOW_PX = 300


    def _png_width(png_b64):
        """Pixel width read from the PNG header."""
        return int.from_bytes(base64.b64decode(png_b64)[16:20], "big")

    mo.vstack([
        # show the word PNG at its natural size (TEX_DPI px per inch -> 100 px per inch on screen)
        mo.hstack([
            mo.hstack([mo.image(base64.b64decode(png_tex), width=_png_width(png_tex) * 100 / TEX_DPI), copy_tex],
                      align="center"),
            (mo.hstack([mo.image(base64.b64decode(png_q), width=_png_width(png_q) * 100 / TEX_DPI), copy_q],
                       align="center")
             if png_q else mo.md("*total charge: not central (the boundary does not close)*")),
        ], justify="center", align="center", gap=3),
        mo.hstack([
            mo.vstack([mo.image(base64.b64decode(png_extended), width=SHOW_PX), copy_extended], align="center"),
            mo.vstack([mo.image(base64.b64decode(png_folded), width=SHOW_PX), copy_folded], align="center"),
        ], justify="start", gap=2),
    ])


if __name__ == "__main__":
    app.run()
