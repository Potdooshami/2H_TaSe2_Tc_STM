import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # J02: Vortex map
    """)


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    return mo, np


@app.cell(hide_code=True)
def _():
    # Same as CLR_NODE (vp.DVertexColoring, E04)
    COLOR_BLUE = "#007FFE"
    COLOR_ORANGE = "#FEA400"
    COLOR_WHITE = "#FFFFFF"
    return COLOR_BLUE, COLOR_ORANGE, COLOR_WHITE


@app.cell(hide_code=True)
def _(np):
    def hex_to_rgb(color):
        """'#RRGGBB' -> float array [R, G, B] (0-255)."""
        return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)


    def rgb_triangle_svg(color_a, color_b, color_c, width=400, n=64):
        """SVG of an equilateral triangle whose interior mixes three colors.

        A point with barycentric weights (wa, wb, wc) is painted wa*a + wb*b + wc*c in RGB.
        Placement: a = bottom left, b = bottom right, c = top. width = side length,
        n = subdivisions per side (n**2 flat-colored small triangles).
        """
        rgb = np.array([hex_to_rgb(c) for c in (color_a, color_b, color_c)])

        # 2D vertices; the SVG y axis points down
        w, h = width, width * np.sqrt(3) / 2
        xy = np.array([[0, h], [w, h], [w / 2, 0]])

        def cell(*ijs):
            # (i, j) -> barycentric weights of (a, b, c)
            weights = np.array([[n - i - j, i, j] for i, j in ijs]) / n
            points = " ".join(f"{x:.3f},{y:.3f}" for x, y in weights @ xy)
            r, g, b = np.rint(weights.mean(axis=0) @ rgb).astype(int)
            fill = f"#{r:02X}{g:02X}{b:02X}"
            # A stroke in the same color hides hairline gaps between neighbors
            return f'<polygon points="{points}" fill="{fill}" stroke="{fill}"/>'

        cells = []
        for i in range(n):
            for j in range(n - i):
                cells.append(cell((i, j), (i + 1, j), (i, j + 1)))
                if i + j < n - 1:
                    cells.append(cell((i + 1, j), (i + 1, j + 1), (i, j + 1)))

        outline = " ".join(f"{x:.3f},{y:.3f}" for x, y in xy)
        return "\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.3f}" height="{h:.3f}" viewBox="0 0 {w:.3f} {h:.3f}">',
            f'<defs><clipPath id="rgb-triangle"><polygon points="{outline}"/></clipPath></defs>',
            '<g clip-path="url(#rgb-triangle)" stroke-width="0.5" stroke-linejoin="round">',
            *cells,
            "</g>",
            "</svg>",
        ])

    return (rgb_triangle_svg,)


@app.cell(hide_code=True)
def _(COLOR_BLUE, COLOR_ORANGE, COLOR_WHITE, mo, rgb_triangle_svg):
    triangle_svg = rgb_triangle_svg(COLOR_BLUE, COLOR_ORANGE, COLOR_WHITE)

    triangle_path = mo.notebook_dir() / "assets" / "J02" / "rgb_triangle.svg"
    triangle_path.parent.mkdir(parents=True, exist_ok=True)
    triangle_path.write_text(triangle_svg, encoding="utf-8")

    mo.Html(triangle_svg)


if __name__ == "__main__":
    app.run()
