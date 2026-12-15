import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # In TaSe2

    기저 $\mathbf{a}_1 = (1, 0)$, $\mathbf{a}_2 = (-\tfrac12, \tfrac{\sqrt3}{2})$ (|a1| = |a2| = 1, 사이각 120°).
    격자점 $\mathbf{r} = n\,\mathbf{a}_1 + m\,\mathbf{a}_2$ 중 `xRng`, `yRng` 안에 들어가는 것을 모두 그린다.
    점을 클릭하면 불이 켜지고, 다시 클릭하면 꺼진다.
    """)


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import anywidget
    import traitlets

    return anywidget, mo, np, traitlets


@app.cell(hide_code=True)
def _(mo):
    # UI 묶음 상자: 성격이 가까운 컨트롤을 제목 붙은 상자 하나로 묶음. 제목을 누르면 접고 펼침 (<details>)
    # (상자를 만드는 셀이 다시 실행되면 펼친 상태로 돌아감)
    PANEL_STYLE = ("border:1px solid #e5e7eb;border-radius:10px;padding:8px 14px 10px;"
                   "margin:4px 0;background:#fcfcfd")
    _SUMMARY_STYLE = "cursor:pointer;font-size:12px;font-weight:600;color:#6b7280;letter-spacing:.02em;user-select:none"


    def panel(title, body, open=True):
        """제목 + 내용을 접을 수 있는 테두리 상자로 묶어 반환."""
        return mo.Html(
            f"<details {'open' if open else ''} style='{PANEL_STYLE}'>"
            f"<summary style='{_SUMMARY_STYLE}'>{title}</summary>"
            f"<div style='margin-top:6px'>{mo.as_html(body).text}</div></details>"
        )

    return (panel,)


@app.cell(hide_code=True)
def _(mo, panel):
    # UI 설계 원칙: 이 노트북의 UI 를 고칠 때 따르는 규칙 (사람, Claude 공통). 기본은 접힌 상태
    panel("UI 설계 원칙", mo.md(r"""
    1. **배치 = 의존 순서**. 위의 선택이 아래를 결정하도록 위에서 아래로 놓는다.
       캔버스 범위 → 렌더링 옵션 → 인듐 흡착 옵션 → 시각화 보조도구 → 그림.
    2. **묶음 상자**. 성격이 같은 컨트롤은 `panel(제목, 내용)` 상자 하나로 묶고, 상자는 제목을 눌러 접을 수 있게 한다.
       위젯 안 컨트롤은 위젯 CSS `.lg-panel` 로 같은 모양을 만든다.
    3. **점진적 공개 (progressive disclosure)**. 세부 핸들은 상위 항목이 켜져 있을 때만 보인다.
       예: r 슬라이더 ← 점 모양, 기저 두께·a₃ ← 기저, WSC 두께 ← WSC 하나 이상, 반복 ← 해당 WSC, offset/모양 ← 켜기 방식, min/max 칸 · xywh 칸 (기준점 9앵커, 직교/격자 좌표, w, h) ← 캔버스 범위의 입력 방식.
    4. **한 줄 = 한 묶음**. 상위 체크박스와 그 세부 핸들은 같은 줄에 둔다 (비슷한 성질끼리 한 줄).
       예: 두께 줄 `WSC 두께 · 기저 두께`, `☑ WSC 1×1 · ☐ 반복 · ☑ 기저 a₁ · ☑ a₂ · ☐ a₃` (같은 줄 안에서는 이름을 반복하지 않음). 같은 구조의 줄이 여러 개면 표처럼 열을 맞춤 (숨긴 칸도 자리는 유지). 여러 묶음에 공통인 핸들(WSC 두께)은 따로 한 줄.
    5. **참/거짓 UI 는 체크박스**. 스위치·알약 토글은 쓰지 않는다. 동작(모두 끄기, 클립보드 복사)만 버튼.
    6. **크기·두께는 격자상수 단위**. 원자 반지름, 결합·기저·WSC 두께는 xRng, yRng 에 무관하게 격자에 대한 비율이 같다.
    7. **켜기 방식과 시각화 보조도구는 독립**. 켜기 방식은 In 배치만 정하고, WSC 등 보조도구는 위젯 체크박스로 따로 켠다.
    8. **그리기 순서 (아래 → 위)**: 결합선 < Se, Ta < In < 도메인 벽(DW) < WSC < 초격자 기저 (aᵢ′ < aᵢ″) < 1×1 기저 aᵢ < 사용자 화살표.
    9. **색**: Se `#fea400`, Ta `#00b0f0`, In `#a67573` · WSC 노랑, 기저 색 = 인덱스 (1 빨강, 2 초록, 3 파랑). 톤 = 초격자: 1×1 원색, √3×√3 딥톤, 2×2 파스텔톤. 실제 색은 **컬러 팔레트** 상자 (12색) 에서 바꿈 · WSC 1×1 초록, √3×√3 보라, 2×2 분홍.
       도메인 벽(DW) 은 그 벽에 수직인 기저의 색 (a₁ ⊥ 빨강, a₂ ⊥ 초록, a₃ ⊥ 파랑), 평행 5줄 (가운데 굵게). 킹크 = 육각형 (닿지 않는 벽의 색) + 흰 화살촉 (정육면체 아이콘), 중심 = 두 DW 교점. 볼텍스 = 같은 크기 정육각형 + 정삼각형 (볼텍스: 회색 육각형 + 검정 삼각형, 안티볼텍스: 검정 육각형 + 회색 삼각형), 중심 = 세 DW 교점, 부호 = 삼각형 방향 (◀ +1 / ▶ −1, 못 정하면 흐리게).
    10. **선택값 보존**. 코드를 고칠 때 UI 의 현재 선택값을 새 기본값(`value=`)으로 넣고,
       위젯을 새로 만들게 되면 위젯 상태(켜진 In, 체크박스, 두께, 접힘)를 저장했다가 복원한다.
       위젯 안 설정은 `LatticeGrid._STICKY_KEYS` 로 위젯을 새로 만들어도 유지된다.
    11. **확장 지점**. 켜기 방식 추가 = `LIT_MODES` 에 한 항목 (`offsets` 의 값이 `fn` 의 `off` 로 전달, `opt_label` 로 선택기 이름, `size=True` 면 크기 L 입력, `walls(off)` 를 주면 "DW 표시" 가 그 선분을 그림).
        점 모양 추가 = `SHAPE_OPTS` + 위젯 JS `SHAPES`.
        화살표 추가 = 시각화 보조도구의 "화살표" 줄 (n₁, n₂, 종류) 또는 `grid.widget.add_arrow((n1, n2), "a2'")`. 시작점 n₁a₁ + n₂a₂, 종류 aᵢ / aᵢ′ / aᵢ″, 색 = 컬러 팔레트.
    """), open=False)


@app.cell(hide_code=True)
def _(anywidget, mo, panel, traitlets):
    # 컬러 팔레트: (1×1, √3×√3, 2×2) × (WSC, a₁, a₂, a₃) = 12색. 바꾸면 격자 위젯 색이 바로 바뀜
    PALETTE_ROWS = [("host", "1×1"), ("r3", "√3×√3"), ("r2", "2×2")]
    PALETTE_COLS = [("wsc", "WSC"), ("a1", "a₁"), ("a2", "a₂"), ("a3", "a₃")]
    PALETTE_DEFAULT = {  # 색 = (WSC 노랑, a₁ 빨강, a₂ 초록, a₃ 파랑) × 톤 (1×1 원색, √3×√3 딥톤, 2×2 파스텔톤)
        "host_wsc": "#ffcc00", "host_a1": "#ff0000", "host_a2": "#00a650", "host_a3": "#0047ff",
        "r3_wsc": "#b8860b", "r3_a1": "#991b1b", "r3_a2": "#166534", "r3_a3": "#1e3a8a",
        "r2_wsc": "#fde68a", "r2_a1": "#fca5a5", "r2_a2": "#86efac", "r2_a3": "#93c5fd",
    }


    class Palette(anywidget.AnyWidget):
        """색 선택 표 (행 = 초격자, 열 = WSC / 기저). colors = {"host_wsc": "#rrggbb", ...}"""

        _esm = """
    function render({ model, el }) {
      const rows = model.get("rows"), cols = model.get("cols");
      const t = document.createElement("div");
      Object.assign(t.style, { display: "grid", gridTemplateColumns: `auto repeat(${cols.length}, auto)`,
        justifyContent: "start", alignItems: "center", columnGap: "14px", rowGap: "4px", fontSize: "13px" });
      const cell = (txt, bold) => { const s = document.createElement("span"); s.textContent = txt;
        if (bold) s.style.color = "#6b7280"; t.append(s); };
      cell("", true);
      for (const [, lab] of cols) cell(lab, true);
      const inputs = {};
      for (const [rk, rlab] of rows) {
        cell(rlab, true);
        for (const [ck] of cols) {
          const k = rk + "_" + ck, inp = document.createElement("input");
          inp.type = "color";
          Object.assign(inp.style, { width: "34px", height: "22px", padding: "0", border: "1px solid #e5e7eb",
            borderRadius: "4px", background: "none", cursor: "pointer" });
          inp.addEventListener("input", () => { model.set("colors", { ...model.get("colors"), [k]: inp.value }); model.save_changes(); });
          inputs[k] = inp; t.append(inp);
        }
      }
      const sync = () => { const c = model.get("colors"); for (const k in inputs) inputs[k].value = c[k] || "#000000"; };
      sync();
      model.on("change:colors", sync);
      el.append(t);
      return () => model.off("change:colors", sync);
    }
    export default { render };
    """
        colors = traitlets.Dict().tag(sync=True)
        rows = traitlets.List().tag(sync=True)
        cols = traitlets.List().tag(sync=True)


    palette = mo.ui.anywidget(Palette(colors=dict(PALETTE_DEFAULT), rows=PALETTE_ROWS, cols=PALETTE_COLS))
    panel("컬러 팔레트", palette)
    return (palette,)


@app.cell
def _(mo):
    # 캔버스 범위 입력 (직교 좌표, 격자상수 단위). 입력 방식 2가지:
    #   min/max : xRng, yRng 의 양 끝을 직접 입력
    #   xywh    : 기준점 + 너비 w, 높이 h. 기준점이 프레임의 9개 앵커 (모서리 4, 변 가운데 4, 중심) 중 어디인지 고름.
    #             기준점 좌표는 직교 (x, y) 또는 격자 계수 (n₁, n₂) -> n₁a₁ + n₂a₂ (화면에 보이는 격자점, 90° 회전 반영)
    # (입력 상자는 아래 xRng, yRng 계산 셀이 그림: 방식에 따라 필요한 칸만 보임)
    range_mode_ui = mo.ui.dropdown(options=["min/max", "xywh"], value="min/max", label="입력 방식")
    xMin_ui = mo.ui.number(value=-5.0, step=0.5, label="min")
    xMax_ui = mo.ui.number(value=5.0, step=0.5, label="max")
    yMin_ui = mo.ui.number(value=-16.5, step=0.5, label="min")
    yMax_ui = mo.ui.number(value=-1.0, step=0.5, label="max")
    ANCHORS = {  # 앵커 이름 -> (fx, fy): 기준점이 프레임의 가로 왼쪽 0 ~ 오른쪽 1, 세로 아래 0 ~ 위 1 중 어디인가
        "↖ 왼쪽 위": (0.0, 1.0), "↑ 위 가운데": (0.5, 1.0), "↗ 오른쪽 위": (1.0, 1.0),
        "← 왼쪽 가운데": (0.0, 0.5), "· 중심": (0.5, 0.5), "→ 오른쪽 가운데": (1.0, 0.5),
        "↙ 왼쪽 아래": (0.0, 0.0), "↓ 아래 가운데": (0.5, 0.0), "↘ 오른쪽 아래": (1.0, 0.0),
    }
    anchor_ui = mo.ui.dropdown(options=list(ANCHORS), value="· 중심", label="기준점")
    anchor_basis_ui = mo.ui.dropdown(options=["직교 (x, y)", "격자 n₁a₁ + n₂a₂"], value="직교 (x, y)", label="좌표")
    ax_ui = mo.ui.number(value=0.0, step=0.5)  # 기준점 x (직교) 또는 n₁ (격자)
    ay_ui = mo.ui.number(value=-8.75, step=0.5)  # 기준점 y (직교) 또는 n₂ (격자)
    w_ui = mo.ui.number(value=10.0, start=0.5, step=0.5)
    h_ui = mo.ui.number(value=15.5, start=0.5, step=0.5)
    return (
        ANCHORS,
        anchor_basis_ui,
        anchor_ui,
        ax_ui,
        ay_ui,
        h_ui,
        range_mode_ui,
        w_ui,
        xMax_ui,
        xMin_ui,
        yMax_ui,
        yMin_ui,
    )


@app.cell(hide_code=True)
def _(
    ANCHORS,
    anchor_basis_ui,
    anchor_ui,
    ax_ui,
    ay_ui,
    h_ui,
    mo,
    np,
    panel,
    range_mode_ui,
    rot_ui,
    w_ui,
    xMax_ui,
    xMin_ui,
    yMax_ui,
    yMin_ui,
):
    # xRng, yRng 계산 + 캔버스 범위 입력 상자 (방식에 맞는 칸만 보임)
    _lat = anchor_basis_ui.value.startswith("격자")
    _note = ""
    if range_mode_ui.value == "xywh":
        _a, _b = ax_ui.value, ay_ui.value
        if _lat:  # 격자 계수 -> 직교: n₁a₁ + n₂a₂ = (n₁ − n₂/2, n₂√3/2)
            _x, _y = _a - _b / 2, _b * np.sqrt(3) / 2
            if rot_ui.value:  # 90° 회전 (내용만 반시계로 돌림): 화면에 보이는 그 격자점 위치 (x, y) -> (−y, x)
                _x, _y = -_y, _x
                _note = " (90° 회전 반영)"
        else:
            _x, _y = _a, _b
        _w, _h = abs(w_ui.value), abs(h_ui.value)
        _fx, _fy = ANCHORS[anchor_ui.value]
        _x0, _y0 = _x - _fx * _w, _y - _fy * _h  # 앵커가 (fx, fy) 인 프레임의 왼쪽 아래
        xRng = (round(float(_x0), 9) + 0.0, round(float(_x0 + _w), 9) + 0.0)  # + 0.0: −0.0 표시 방지
        yRng = (round(float(_y0), 9) + 0.0, round(float(_y0 + _h), 9) + 0.0)
    else:
        xRng = tuple(sorted((xMin_ui.value, xMax_ui.value)))  # min > max 로 넣어도 순서 정리
        yRng = tuple(sorted((yMin_ui.value, yMax_ui.value)))

    if range_mode_ui.value == "xywh":
        _body = mo.vstack([
            range_mode_ui,
            mo.hstack([anchor_ui, anchor_basis_ui], justify="start", gap=1),
            mo.hstack([mo.md("**n₁**" if _lat else "**x**"), ax_ui, mo.md("**n₂**" if _lat else "**y**"), ay_ui], justify="start", gap=1),
            mo.hstack([mo.md("**w**"), w_ui, mo.md("**h**"), h_ui], justify="start", gap=1),
            mo.md(f"<span style='color:#6b7280;font-size:13px'>→ xRng = ({xRng[0]:g}, {xRng[1]:g}), yRng = ({yRng[0]:g}, {yRng[1]:g}){_note}</span>"),
        ])
    else:
        _body = mo.vstack([
            range_mode_ui,
            mo.hstack([mo.md("**xRng**"), xMin_ui, xMax_ui], justify="start", gap=1),
            mo.hstack([mo.md("**yRng**"), yMin_ui, yMax_ui], justify="start", gap=1),
        ])
    panel("캔버스 범위", _body)
    return xRng, yRng


@app.cell(hide_code=True)
def _(mo):
    # ── 표시 옵션: 점 모양 / 원자 반지름 / 3D ────────────────────────────
    # SHAPE_OPTS: 표시 이름 -> (위젯 JS SHAPES 의 키, 원자 종 목록). 종마다 r 슬라이더가 보임
    # 이 옵션들은 위젯을 새로 만들지 않고 기존 grid 에 적용됨 (켜진 점 유지, 켜기 방식을 바꿔도 설정 유지)
    SHAPE_OPTS = {
        "원": ("circle", ["pt"]),
        "별": ("star", ["pt"]),
        "사탕": ("candy", ["pt"]),
        "벌집 · 격자점 = Se": ("hc_Se", ["Se", "Ta"]),
        "벌집 · 격자점 = Ta": ("hc_Ta", ["Se", "Ta"]),
        "벌집 · 격자점 = 육각형 중심": ("hc_H", ["Se", "Ta"]),
    }
    shape_ui = mo.ui.dropdown(options=list(SHAPE_OPTS), value="벌집 · 격자점 = 육각형 중심", label="점 모양")
    r_ui = mo.ui.dictionary({
        "pt": mo.ui.slider(0.02, 0.5, step=0.01, value=0.09, label="점 r", show_value=True),
        "Se": mo.ui.slider(0.02, 0.5, step=0.01, value=0.16, label="r(Se)", show_value=True),
        "Ta": mo.ui.slider(0.02, 0.5, step=0.01, value=0.2, label="r(Ta)", show_value=True),
        "In": mo.ui.slider(0.02, 0.5, step=0.01, value=0.5, label="r(In)", show_value=True),  # 흡착 In (켜진 점)
    })
    bond_ui = mo.ui.slider(0.005, 0.25, step=0.005, value=0.1, label="결합 두께", show_value=True)  # 격자상수 단위
    atom_ui = mo.ui.dropdown(  # 원자 렌더링 방식
        options={"단색": "flat", "3D": "3d", "글래스": "glass"}, value="글래스", label="원자 렌더링",
    )
    rot_ui = mo.ui.checkbox(value=True, label="90° 회전")  # 내용 전체를 반시계 90° 회전
    hollow_ui = mo.ui.checkbox(value=False, label="hollow 점선")  # 격자점 = 육각형 중심일 때만 보임

    return SHAPE_OPTS, atom_ui, bond_ui, hollow_ui, r_ui, rot_ui, shape_ui


@app.cell(hide_code=True)
def _(
    SHAPE_OPTS,
    atom_ui,
    bond_ui,
    hollow_ui,
    mo,
    panel,
    r_ui,
    rot_ui,
    shape_ui,
):
    # 표시 옵션 한 줄: 현재 모양의 원자 종에 해당하는 r 슬라이더만 보임
    _species = SHAPE_OPTS[shape_ui.value][1]
    _items = [shape_ui, *[r_ui[s] for s in _species + ["In"]], bond_ui, atom_ui, rot_ui]
    if SHAPE_OPTS[shape_ui.value][0] == "hc_H":
        _items.append(hollow_ui)
    panel("렌더링 옵션", mo.hstack([x.style({"white-space": "nowrap"}) for x in _items], justify="start", align="center", gap=1.5, wrap=True))


@app.cell
def _(mo, np):
    # ── 점 켜기 방식 (lit mode) ─────────────────────────────────────────
    # 규칙: 방식 하나 = LIT_MODES 항목 하나 (dict).
    #   fn(pts, off) : 처음에 켤 점 [[n, m], ...]   (pts 열 = (n, m, x, y), off = (dn, dm) 평행이동)
    #   offsets      : 고를 수 있는 옵션 {표시 이름: 값} -> fn 의 off 로 전달 (1개뿐이면 선택기 숨김)
    #   opt_label    : 옵션 선택기 이름 (없으면 "offset")
    #   size         : True 면 크기 L (= 3n−1) 입력을 보이고, off 끝에 L 을 붙여 전달
    #   walls(off, pts): 도메인 벽 선분 [((n1, m1), (n2, m2)), ...] (격자 좌표, 실수 가능) -> "DW 표시" 에 사용
    # 추가: LIT_MODES 에 "표시 이름": dict(...) 로 등록 -> 드롭다운에 자동 반영


    def lit_manual(pts, off=(0, 0)):
        """수동: 아무것도 켜지 않고 시작 (클릭으로 켜고 끔)."""
        return []


    def lit_all(pts, off=(0, 0)):
        """전부 켜기."""
        return [[int(n), int(m)] for n, m, _x, _y in pts]


    def superlattice(member):
        """초격자 켜기 함수 생성: member(n, m) 이 참인 점들을 off 만큼 평행이동해서 켬."""
        def lit(pts, off=(0, 0)):
            dn, dm = off
            return [[int(n), int(m)] for n, m, _x, _y in pts if member(int(n) - dn, int(m) - dm)]
        return lit


    def in_triangle(n, m, V):
        """(n, m) 이 꼭짓점 V = [(n, m), ...] 3개 삼각형 안 (경계 포함) 인지. 격자 좌표 -> 직교 좌표는 선형이라 (n, m) 에서 바로 판정."""
        s = []
        for (n1, m1), (n2, m2) in zip(V, V[1:] + V[:1]):
            s.append((n2 - n1) * (m - m1) - (m2 - m1) * (n - n1))
        return all(x >= 0 for x in s) or all(x <= 0 for x in s)


    def tri_vertices(kind, L):
        """삼각 도메인 꼭짓점 (n, m). L = 3n − 1 (n ≥ 1) = 2, 5, 8, 11, ...
        정삼각형 "up"  : L a₁, L a₂, L a₃       (a₃ = −a₁−a₂)
        역삼각형 "down": −L a₁, −L a₂, −L a₃"""
        if kind == "up":
            return [(L, 0), (0, L), (-L, -L)]
        return [(-L, 0), (0, -L), (L, L)]


    def r3_triangle(pts, off):
        """삼각 도메인: √3×√3 도메인 두 개. off = (kind, off_in, off_out, L)
        삼각형 tri_vertices(kind, L) 안 (경계 포함) 은 off_in, 밖은 off_out 으로 평행이동한 √3 초격자."""
        kind, off_in, off_out, L = off
        V = tri_vertices(kind, L)
        r3 = lambda n, m, d: (n - d[0] + m - d[1]) % 3 == 0
        out = []
        for n, m, _x, _y in pts:
            n, m = int(n), int(m)
            if r3(n, m, off_in if in_triangle(n, m, V) else off_out):
                out.append([n, m])
        return out


    def tri_walls(off, pts=None):
        """삼각 도메인의 벽 = 삼각형 세 변."""
        V = tri_vertices(off[0], off[-1])
        return list(zip(V, V[1:] + V[:1]))


    # 육각 도메인: 정삼각형과 역삼각형의 교집합 = |n+m| ≤ L, |2n−m| ≤ L, |n−2m| ≤ L
    #   꼭짓점 = (L/3)·(2,1), (1,2), (−1,1), (−2,−1), (−1,−2), (1,−1)  (√3 방향, 직교 좌표 각도 30° + 60°k)
    #   각 꼭짓점에서 바깥으로 반직선 벽 6개 -> 바깥 부채꼴 6개. 부채꼴 k = 각도 [30° + 60°k, 90° + 60°k)
    #   안 = off_in, 바깥 부채꼴 = off_out[k % 2] 교대 -> 꼭짓점마다 세 도메인 (0, a₁, 2a₁) 이 만남
    HEX_DIRS = [(2, 1), (1, 2), (-1, 1), (-2, -1), (-1, -2), (1, -1)]
    HEX_RAY = 200  # 반직선 길이 (격자상수 단위, 화면 밖까지)


    def in_hexagon(n, m, L):
        return abs(n + m) <= L and abs(2 * n - m) <= L and abs(n - 2 * m) <= L


    def hex_sector(n, m):
        """바깥 부채꼴 번호 0..5 (직교 좌표 각도 기준)."""
        ang = np.degrees(np.arctan2(m * np.sqrt(3) / 2, n - m / 2))
        return int(((ang - 30) % 360) // 60)


    def r3_hexagon(pts, off):
        """육각 도메인: off = (kind, off_in, (off_out0, off_out1), L)."""
        _kind, off_in, outs, L = off
        r3 = lambda n, m, d: (n - d[0] + m - d[1]) % 3 == 0
        out = []
        for n, m, _x, _y in pts:
            n, m = int(n), int(m)
            d = off_in if in_hexagon(n, m, L) else outs[hex_sector(n, m) % 2]
            if r3(n, m, d):
                out.append([n, m])
        return out


    def hex_walls(off, pts=None):
        """육각 도메인의 벽 = 육각형 여섯 변 + 꼭짓점에서 나가는 반직선 여섯 개."""
        L = off[-1]
        V = [(L / 3 * a, L / 3 * b) for a, b in HEX_DIRS]
        sides = list(zip(V, V[1:] + V[:1]))
        rays = [(v, (HEX_RAY * a, HEX_RAY * b)) for v, (a, b) in zip(V, HEX_DIRS)]
        return sides + rays


    # 허니컴 도메인: 육각 도메인의 육각형을 초격자 L a₁, L a₂ 로 반복 (육각형 = 이 초격자의 Wigner–Seitz 셀)
    #   중심 (iL, jL) 의 육각형 색 c = (i + j) mod 3 -> 이웃 셋 (꼭짓점) 이 항상 서로 다른 도메인 (3색 벌집)
    #   색 -> √3 offset: c=0 -> 0, c=1 -> 2a₁, c=2 -> a₁  (가운데 육각형 기준 이웃 배치가 육각 도메인과 같음)
    HONEY_OFF = {0: (0, 0), 1: (2, 0), 2: (1, 0)}


    def honey_cell(n, m, L):
        """(n, m) 이 속한 육각형 중심 번호 (i, j). 가까운 후보 중 in_hexagon 인 것."""
        i0, j0 = int(np.floor(n / L)), int(np.floor(m / L))
        for i in (i0, i0 + 1, i0 - 1, i0 + 2):
            for j in (j0, j0 + 1, j0 - 1, j0 + 2):
                if in_hexagon(n - i * L, m - j * L, L):
                    return i, j
        return i0, j0


    def r3_honeycomb(pts, off):
        """허니컴 도메인: off = (kind, L)."""
        L = off[-1]
        out = []
        for n, m, _x, _y in pts:
            n, m = int(n), int(m)
            i, j = honey_cell(n, m, L)
            d = HONEY_OFF[(i + j) % 3]
            if (n - d[0] + m - d[1]) % 3 == 0:
                out.append([n, m])
        return out


    def honey_walls(off, pts=None):
        """허니컴 도메인의 벽 = 화면 근처 모든 육각형의 변 (겹치는 변은 한 번만)."""
        L = off[-1]
        nm = np.asarray(pts)[:, :2] if pts is not None else np.array([[-20, -20], [20, 20]])
        lo, hi = nm.min(0) / L - 2, nm.max(0) / L + 2
        V = [(L / 3 * a, L / 3 * b) for a, b in HEX_DIRS]
        seen, segs = set(), []
        for i in range(int(np.floor(lo.min())), int(np.ceil(hi.max())) + 1):
            for j in range(int(np.floor(lo.min())), int(np.ceil(hi.max())) + 1):
                P = [(i * L + a, j * L + b) for a, b in V]
                for p, q in zip(P, P[1:] + P[:1]):
                    key = tuple(sorted((tuple(np.round(p, 6)), tuple(np.round(q, 6)))))
                    if key not in seen:
                        seen.add(key)
                        segs.append((p, q))
        return segs


    NO_OFFSET = {"0": (0, 0)}
    LIT_MODES = {
        "수동 (클릭)": dict(fn=lit_manual, offsets=NO_OFFSET),
        "전부 켜기": dict(fn=lit_all, offsets=NO_OFFSET),
        # 2×2: n, m 모두 짝수. 기저 2a1, 2a2. 도메인(offset) 4개
        "2×2 초격자": dict(
            fn=superlattice(lambda n, m: n % 2 == 0 and m % 2 == 0),
            offsets={"0": (0, 0), "a₁": (1, 0), "a₂": (0, 1), "a₁+a₂": (1, 1)},
        ),
        # √3×√3 R30°: n + m 이 3의 배수. 기저 a1 - a2, 2a1 + a2 (길이 √3, 30° 회전). 도메인 3개
        "√3×√3 초격자": dict(
            fn=superlattice(lambda n, m: (n + m) % 3 == 0),
            offsets={"0": (0, 0), "a₁": (1, 0), "2a₁": (2, 0)},
        ),
        # 삼각 도메인: 삼각형 안 = √3 offset 0, 밖 = 다른 offset 의 √3. 옵션 = (모양, 안 offset, 밖 offset)
        # 크기 L 은 별도 입력 (size=True -> L = 3n − 1, n ≥ 1), fn 에는 (모양, 안, 밖, L) 로 전달
        #   정삼각형: L a₁, L a₂, L a₃, 밖 offset a₁
        #   역삼각형: −L a₁, −L a₂, −L a₃, 밖 offset 2a₁
        #   (주의: √3 초격자에서 a₂ 평행이동은 a₁ 과 같은 도메인 (a₁ − a₂ 가 초격자 벡터). 세 도메인 = 0, a₁, 2a₁)
        "삼각 도메인": dict(
            fn=r3_triangle,
            offsets={
                "정삼각형 (La₁, La₂, La₃) · 안 0 / 밖 a₁": ("up", (0, 0), (1, 0)),
                "역삼각형 (−La₁, −La₂, −La₃) · 안 0 / 밖 2a₁": ("down", (0, 0), (2, 0)),
            },
            opt_label="모양",
            size=True,
            walls=tri_walls,
        ),
        # 육각 도메인: 가운데 육각형 = √3 offset 0, 바깥 부채꼴 6개 = a₁ / 2a₁ 교대 (꼭짓점 = Z₃ 소용돌이)
        "육각 도메인": dict(
            fn=r3_hexagon,
            offsets={
                "안 0 / 밖 a₁, 2a₁ 교대": ("hex", (0, 0), ((1, 0), (2, 0))),
            },
            opt_label="배치",
            size=True,
            walls=hex_walls,
        ),
        # 허니컴 도메인: 육각 도메인의 육각형이 초격자 L a₁, L a₂ 로 반복. 꼭짓점마다 0, a₁, 2a₁ 이 만남
        "허니컴 도메인": dict(
            fn=r3_honeycomb,
            offsets={"육각형 0 · 이웃 a₁ / 2a₁ (3색 벌집)": ("honey",)},
            size=True,
            walls=honey_walls,
        ),
    }

    lit_mode_ui = mo.ui.dropdown(
        options=list(LIT_MODES), value="육각 도메인", label="켜기 방식",
    )
    return LIT_MODES, lit_mode_ui


@app.cell(hide_code=True)
def _(LIT_MODES, lit_mode_ui, mo, panel):
    # 방식별 옵션: offset / 삼각 도메인 모양 (2개 이상일 때만), 삼각형 크기 L (size 가 있는 방식만)
    _m = LIT_MODES[lit_mode_ui.value]
    _offs = _m["offsets"]
    offset_ui = mo.ui.dropdown(options=_offs, value=next(iter(_offs)), label=_m.get("opt_label", "offset"))
    # 삼각형 크기 L = 3n − 1 (n ≥ 1): 2, 5, 8, 11, ... (화살표는 3씩, 다른 값을 넣으면 가장 가까운 3n−1 로 맞춤)
    tri_L_ui = mo.ui.number(start=2, stop=59, step=3, value=5, label="L (= 3n−1)")
    dw_ui = mo.ui.checkbox(value=True, label="DW 표시")  # 삼각형 변 = 도메인 벽, 색 = 수직인 기저 색
    kink_ui = mo.ui.checkbox(value=True, label="킹크")  # 벽 두 개가 꺾여 만나는 점 (육각형 + 흰 화살촉). 색 = 닿지 않는 벽의 색
    vortex_ui = mo.ui.checkbox(value=True, label="볼텍스")  # 벽 세 개가 만나는 점 (◀ +1 회색 육각형 + 검정 삼각형 / ▶ −1 검정 육각형 + 회색 삼각형)
    _items = [lit_mode_ui] + ([offset_ui] if len(_offs) > 1 else []) + ([tri_L_ui, dw_ui, kink_ui, vortex_ui] if _m.get("size") else [])
    panel("인듐 흡착 옵션", mo.hstack([x.style({"white-space": "nowrap"}) for x in _items], justify="start", align="center", gap=1.5, wrap=True))
    return dw_ui, kink_ui, offset_ui, tri_L_ui, vortex_ui


@app.cell(hide_code=True)
def _(np):
    A1 = np.array([1.0, 0.0])
    A2 = np.array([-0.5, np.sqrt(3) / 2])  # a1 과 120°


    def lattice_points(xRng, yRng, eps=1e-9):
        """xRng, yRng 안의 모든 격자점 (n, m, x, y) 반환.

        r = n a1 + m a2  ->  x = n - m/2,  y = m √3/2
        y 범위로 m 을 정하고, 각 m 마다 x 범위로 n 을 정한다 (경계 포함).
        """
        h = A2[1]
        m_lo = int(np.ceil(yRng[0] / h - eps))
        m_hi = int(np.floor(yRng[1] / h + eps))
        pts = []
        for m in range(m_lo, m_hi + 1):
            n_lo = int(np.ceil(xRng[0] - m * A2[0] - eps))
            n_hi = int(np.floor(xRng[1] - m * A2[0] + eps))
            for n in range(n_lo, n_hi + 1):
                x, y = n * A1 + m * A2
                pts.append((n, m, x, y))
        return np.array(pts, dtype=float).reshape(-1, 4)


    def wigner_seitz(b1, b2, center=(0.0, 0.0), nmax=2):
        """기저 b1, b2 격자의 Wigner–Seitz cell 꼭짓점 ((K, 2) 배열, 반시계).

        큰 사각형에서 시작해, 이웃 격자점 g 마다 수직이등분선 안쪽 반평면 (p·g <= |g|²/2) 으로 잘라냄.
        """
        b1, b2 = np.asarray(b1, float), np.asarray(b2, float)
        L = 4 * (np.linalg.norm(b1) + np.linalg.norm(b2))
        poly = [np.array(p, float) for p in [(-L, -L), (L, -L), (L, L), (-L, L)]]
        for i in range(-nmax, nmax + 1):
            for j in range(-nmax, nmax + 1):
                if i == 0 and j == 0:
                    continue
                g = i * b1 + j * b2
                c = g @ g / 2
                new = []
                for k in range(len(poly)):
                    p, q = poly[k], poly[(k + 1) % len(poly)]
                    fp, fq = p @ g - c, q @ g - c
                    if fp <= 1e-12:
                        new.append(p)
                    if fp * fq < 0:
                        new.append(p + (q - p) * fp / (fp - fq))
                poly = new
        return np.array(poly) + np.asarray(center, float)

    return A1, A2, lattice_points, wigner_seitz


@app.cell(hide_code=True)
def _(lattice_points, xRng, yRng):
    # 선택 가능한 격자점: 프레임 (xRng, yRng) 보다 SEL_MARGIN 만큼 넓게.
    # 프레임 경계에 걸려 잘리지만 원자가 안쪽으로 들어오는 자리도 클릭/켜기 대상이 됨
    SEL_MARGIN = 0.5  # 격자상수 단위
    pts = lattice_points((xRng[0] - SEL_MARGIN, xRng[1] + SEL_MARGIN), (yRng[0] - SEL_MARGIN, yRng[1] + SEL_MARGIN))
    print(f"격자점 {len(pts)} 개 (프레임 ± {SEL_MARGIN})")
    return SEL_MARGIN, pts


@app.cell(hide_code=True)
def _(A1, A2, anywidget, lattice_points, np, traitlets):
    _ESM = r"""
    const NS = "http://www.w3.org/2000/svg";
    let UID = 0;

    // ── 격자점 모양: 키 하나 = 모양 하나.  draw(mk, g, R): g 안에 R(점 반지름) 기준으로 그림.
    // 새 모양은 여기에 항목을 추가하면 위젯의 "점 모양" 선택기에 자동으로 나타남.
    const SHAPES = {
      circle: { label: "원", draw: (mk, g, R) => mk("circle", { r: R }, g) },
      star: { label: "별", draw: (mk, g, R) => {
        const pts = [];
        for (let i = 0; i < 10; i++) {
          const a = -Math.PI / 2 + i * Math.PI / 5, rr = (i % 2 ? 0.5 : 1.25) * R;
          pts.push(`${rr * Math.cos(a)},${rr * Math.sin(a)}`);
        }
        mk("polygon", { points: pts.join(" ") }, g);
      } },
      candy: { label: "사탕", draw: (mk, g, R) => {
        const w = (s) => `${s * 0.6 * R},0 ${s * 1.6 * R},${-0.6 * R} ${s * 1.6 * R},${0.6 * R}`;
        mk("polygon", { points: w(-1) }, g);   // 왼쪽 포장
        mk("polygon", { points: w(1) }, g);    // 오른쪽 포장
        mk("circle", { r: 0.8 * R }, g);       // 사탕 몸통
        for (const [x1, y1, x2, y2] of [[-0.5, -0.45, 0.1, 0.65], [-0.1, -0.65, 0.5, 0.45]])
          mk("line", { class: "lg-stripe", x1: x1 * R, y1: y1 * R, x2: x2 * R, y2: y2 * R }, g);
      } },
      // 벌집 (Se/Ta): basis 3가지 (격자점에 무엇이 오는가). δ = (a1 + 2 a2)/3, |δ| = 1/√3, 3δ 는 격자벡터
      hc_Se: makeHC("벌집 · 격자점 = Se", 0, 1, "Se"),          // Se = 0,  Ta = δ
      hc_Ta: makeHC("벌집 · 격자점 = Ta", -1, 0, "Ta"),         // Se = -δ, Ta = 0
      hc_H: makeHC("벌집 · 격자점 = 육각형 중심", 1, -1, "H"),   // Se = δ,  Ta = -δ (≡ 2δ)
    };
    // 옵션 규칙: label(표시 이름), draw(mk, g, R, C) 필수 / bonds(P, C, mk, parent): 결합선 교체, legend: 범례 HTML
    //   species: ["Se", "Ta"] 처럼 원자 종을 선언하면 종마다 r 슬라이더가 생기고 R = {Se: .., Ta: ..} 로 전달
    //            (없으면 슬라이더 "점 r" 하나, R = 숫자)
    // 벌집 모양 생성: Se, Ta 위치 = kSe·δ, kTa·δ (격자점 기준). pt = 격자점에 있는 것 ("Se" | "Ta" | "H"=육각형 중심)
    // 켜진 격자점에는 In 원자가 얹힘 (.lg-In). 육각형 중심이면 그 자리에 빈 표식(.lg-H)을 그려 자리 표시
    function makeHC(label, kSe, kTa, pt) {
      const name = { Se: "Se", Ta: "Ta", H: "육각형 중심" }[pt];
      return { label, species: ["Se", "Ta"],
        legend: `<span class="lg-dot lg-Se"></span>Se<span class="lg-dot lg-Ta"></span>Ta<span class="lg-note">격자점 = ${name}</span>`,
        draw: (mk, g, R, C) => {
          const d = hbnDelta(C);
          const Se = mk("circle", { class: "lg-Se", cx: kSe * d[0], cy: -kSe * d[1], r: R.Se }, g);
          const Ta = mk("circle", { class: "lg-Ta", cx: kTa * d[0], cy: -kTa * d[1], r: R.Ta }, g);
          if (pt === "H") mk("circle", { class: "lg-H lg-pt", r: 0.6 * Math.max(R.Se, R.Ta) }, g);
          else { const e = pt === "Se" ? Se : Ta; e.classList.add("lg-pt"); g.appendChild(e); }  // 격자점 원자를 위로
        },
        bonds: (P, C, mk, parent) => {  // 각 Se 에서 Ta 로 3개 (벌집)
          const d = hbnDelta(C), a1 = C.a1, a2 = C.a2;
          const nb = [d, [d[0] - a2[0], d[1] - a2[1]], [d[0] - a1[0] - a2[0], d[1] - a1[1] - a2[1]]];
          for (const p of P) {
            const sx = p.x + kSe * d[0], sy = p.y + kSe * d[1];
            for (const v of nb) mk("line", { x1: sx, y1: -sy, x2: sx + v[0], y2: -(sy + v[1]) }, parent);
          }
        } };
    }
    function hbnDelta(C) { return [(C.a1[0] + 2 * C.a2[0]) / 3, (C.a1[1] + 2 * C.a2[1]) / 3]; }

    function render({ model, el }) {
      const uid = "lg" + (UID++);
      const root = document.createElement("div");
      root.className = "lg-root";
      const bar = document.createElement("div");
      bar.className = "lg-bar";
      const cnt = document.createElement("span");
      const clr = document.createElement("button");
      clr.textContent = "모두 끄기";
      const hov = document.createElement("span");
      hov.className = "lg-hover";
      // 보이기/숨기기 체크박스 (불리안 UI 는 모두 체크박스로 통일). 반환값.box = <input type=checkbox>
      function mkPill(label, trait) {
        const l = document.createElement("label");
        l.className = "lg-chk";
        const b = document.createElement("input");
        b.type = "checkbox";
        b.addEventListener("change", () => { model.set(trait, b.checked); model.save_changes(); });
        l.append(b, document.createTextNode(label));
        l.box = b;
        return l;
      }
      // 기저 벡터는 하나씩 따로 체크 (a₁ = show_basis, a₂ = show_a2, a₃ = show_a3; √3: a₁′ = show_basis_r3, a₂′ = show_a2p, a₃′ = show_a3p)
      const pill = mkPill("기저 a₁", "show_basis");
      const a2pill = mkPill("a₂", "show_a2");
      a2pill.className = "lg-rng";
      const bpill = mkPill("격자선", "show_bonds");  // 최근접 결합선
      const whpill = mkPill("WSC 1×1", "show_wsc_host");
      const w3pill = mkPill("WSC √3×√3", "show_wsc_r3");  // 켜기 방식과 무관하게 항상 선택 가능
      const r3bpill = mkPill("기저 a₁′ = a₂−a₃", "show_basis_r3");  // √3×√3 초격자 기저 (색 = 인덱스: 1 빨강, 2 초록, 3 파랑)
      const a2pPill = mkPill("a₂′ = a₃−a₁", "show_a2p");
      a2pPill.className = "lg-rng";
      const a3pPill = mkPill("a₃′ = −a₁′−a₂′", "show_a3p");
      // 2×2 기저 a″ᵢ = 2aᵢ (색 = 인덱스: 1 빨강, 2 초록, 3 파랑)
      const ppPills = [["기저 a₁″ = 2a₁", "show_a1pp"], ["a₂″ = 2a₂", "show_a2pp"], ["a₃″ = 2a₃", "show_a3pp"]].map(([lab, t], i) => {
        const p = mkPill(lab, t);
        if (i) p.className = "lg-rng";
        return p;
      });
      a3pPill.className = "lg-rng";
      const w2pill = mkPill("WSC 2×2", "show_wsc_r2");
      bar.append(cnt, clr, pill, bpill, whpill, w3pill, w2pill);
      // 호버 정보 전용 줄: 높이 고정 + 비었을 때 플레이스홀더 -> 호버해도 아래 그림이 밀리지 않음
      const hovLine = document.createElement("div");
      hovLine.className = "lg-hovline";
      hovLine.append(hov);
      // 토글 바로 아래 줄: 시각화 요소별 세부 핸들. 해당 토글이 켜져 있을 때만 보임 (점진적 공개)
      const bar3 = document.createElement("div");
      bar3.className = "lg-bar lg-sub";
      function mkRange(label, trait, lim = [0.002, 0.1, 0.001], fmt = 3) {  // lim = [min, max, step], fmt = 표시 소수 자리
        const wrap = document.createElement("span");
        wrap.className = "lg-rng";
        const lab = document.createElement("span");
        lab.textContent = label;
        const inp = document.createElement("input");
        Object.assign(inp, { type: "range", min: lim[0], max: lim[1], step: lim[2] });
        inp.className = "lg-range";
        const val = document.createElement("span");
        val.className = "lg-hover";
        inp.addEventListener("input", () => { model.set(trait, +inp.value); model.save_changes(); });
        wrap.append(lab, inp, val);
        return { wrap, sync: () => { const v = +model.get(trait); inp.value = v; val.textContent = v.toFixed(fmt); } };
      }
      const rBasis = mkRange("기저 두께", "basis_w");  // 기저 토글에 종속
      const rWsc = mkRange("WSC 두께", "wsc_w");      // WSC 1×1 / 초격자 토글에 종속
      const rLab = mkRange("라벨 크기", "label_fs", [0.08, 0.8, 0.01], 2);  // 기저·화살표 라벨 글자 크기 (격자상수 단위)
      // a₃ 표시 체크박스: 기저 체크박스 옆 (기저가 켜져 있을 때만 보임)
      const a3Lab = document.createElement("label");
      a3Lab.className = "lg-rng";
      const a3Box = document.createElement("input");
      a3Box.type = "checkbox";
      a3Box.addEventListener("change", () => { model.set("show_a3", a3Box.checked); model.save_changes(); });
      a3Lab.append(a3Box, document.createTextNode("a₃ = −a₁−a₂"));
      // WSC 반복 체크박스: 해당 WSC 가 켜져 있을 때만 보임
      const repBox = {};
      for (const [k, lab] of [["host", "반복"], ["r3", "반복"], ["r2", "반복"]]) {  // 같은 줄 WSC 이름과 중복 -> "반복" 만
        const l = document.createElement("label");
        l.className = "lg-rng";
        const b = document.createElement("input");
        b.type = "checkbox";
        b.addEventListener("change", () => { model.set("rep_" + k, b.checked); model.save_changes(); });
        l.append(b, document.createTextNode(lab));
        rWsc.wrap.append(l);
        repBox[k] = { l, b };
      }
      // 줄 단위 묶음: 상위 체크박스와 그 세부 핸들을 같은 줄에 (비슷한 성질끼리 한 줄)
      bar.replaceChildren(cnt, clr, bpill);  // 1줄: In 개수 · 모두 끄기 · 격자선
      const row = (...els) => { const r = document.createElement("div"); r.className = "lg-bar"; r.append(...els); return r; };
      const rowWt = row(rWsc.wrap, rBasis.wrap, rLab.wrap);  // 두께 줄: WSC 두께 (WSC 켜짐) · 기저 두께 (기저 켜짐)
      bar3.className = "lg-rows";
      // WSC 3줄 = 표 (열 정렬): WSC · 반복 · 기저 1 · 기저 2 · 기저 3
      const wscGrid = document.createElement("div");
      Object.assign(wscGrid.style, { display: "grid", gridTemplateColumns: "repeat(5, auto)", justifyContent: "start",
        alignItems: "center", columnGap: "10px", rowGap: "2px" });
      wscGrid.append(
        whpill, repBox.host.l, pill, a2pill, a3Lab,           // WSC 1×1 · 반복 · 기저 a₁ · a₂ · a₃
        w3pill, repBox.r3.l, r3bpill, a2pPill, a3pPill,       // WSC √3×√3 · 반복 · a₁′ · a₂′ · a₃′
        w2pill, repBox.r2.l, ...ppPills,                      // WSC 2×2 · 반복 · a₁″ · a₂″ · a₃″
      );
      // 사용자 화살표: 시작점 (n₁, n₂) = n₁a₁ + n₂a₂ 와 종류 (aᵢ, aᵢ′, aᵢ″) 를 골라 추가. 목록의 × 로 삭제
      const ARROW_KINDS = [["a1", "a₁"], ["a2", "a₂"], ["a3", "a₃"], ["a1p", "a₁′"], ["a2p", "a₂′"], ["a3p", "a₃′"],
                           ["a1pp", "a₁″"], ["a2pp", "a₂″"], ["a3pp", "a₃″"]];
      const ARROW_LAB = Object.fromEntries(ARROW_KINDS);
      const AR_MAX = 400;  // 한 번에 추가할 수 있는 화살표 수 상한 (실수로 큰 범위를 넣는 것 방지)
      function parseInts(s) {  // "-3, 0, 2" / "-3:2" / "0:10:2" / "[1 2 3]" -> 정수 배열, 잘못된 입력이면 null
        const toks = String(s).replace(/[\[\]()]/g, " ").replace(/[−–]/g, "-").split(/[\s,;]+/).filter(Boolean);
        if (!toks.length) return null;
        const out = [];
        for (const tk of toks) {
          const p = tk.split(/:|\.\./);
          if (p.length > 3 || !p.every(v => /^[+-]?\d+$/.test(v))) return null;
          if (p.length === 1) { out.push(+p[0]); continue; }
          const a = +p[0], b = +p[1], st = p.length === 3 ? Math.abs(+p[2]) : 1;
          if (!st) return null;
          const dir = b >= a ? 1 : -1;
          for (let v = a; dir * (b - v) >= 0; v += dir * st) { out.push(v); if (out.length > AR_MAX) return out; }
        }
        return [...new Set(out)];
      }
      const arInfo = document.createElement("span");  // 몇 개가 추가될지 미리 보기
      arInfo.className = "lg-arinfo";
      function arCount() {
        if (typeof arN2 === "undefined") return;
        const L1 = parseInts(arN1.inp.value), L2 = parseInts(arN2.inp.value);
        arN1.inp.classList.toggle("bad", !L1);
        arN2.inp.classList.toggle("bad", !L2);
        const k = L1 && L2 ? L1.length * L2.length : 0;
        arInfo.textContent = !L1 || !L2 ? "입력 확인" : k > AR_MAX ? `${k}개 (최대 ${AR_MAX})` : k > 1 ? `${k}개` : "";
        arInfo.classList.toggle("bad", !k || k > AR_MAX);
        if (typeof arAdd !== "undefined") arAdd.disabled = !k || k > AR_MAX;
      }
      const mkNum = (lab) => {
        const w = document.createElement("label");
        w.className = "lg-chk";
        const i = document.createElement("input");
        // 정수 하나, 또는 리스트/범위: "-3, 0, 2" · "-3:2" (양 끝 포함) · "0:10:2" (간격) · "[-3, -1]" 도 됨
        Object.assign(i, { type: "text", value: "0", placeholder: "-3:2, 5", title: "정수, 리스트 (-3, 0, 2), 범위 (-3:2 = -3 ~ 2, 0:10:2 = 2 간격)" });
        i.className = "lg-num";
        i.addEventListener("input", arCount);
        w.append(document.createTextNode(lab), i);
        w.inp = i;
        return w;
      };
      const arTitle = document.createElement("span");
      arTitle.className = "lg-chk";
      arTitle.textContent = "화살표";
      const arN1 = mkNum("n₁"), arN2 = mkNum("n₂");
      const arSel = document.createElement("select");
      arSel.className = "lg-sel";
      for (const [v, lab] of ARROW_KINDS) { const o = document.createElement("option"); o.value = v; o.textContent = lab; arSel.append(o); }
      const arAdd = document.createElement("button");
      arAdd.className = "lg-btn";
      arAdd.textContent = "추가";
      arAdd.addEventListener("click", () => {
        // n₁ 목록 × n₂ 목록의 모든 조합마다 화살표 하나 (한쪽이 값 하나면 그 값으로 고정)
        const L1 = parseInts(arN1.inp.value), L2 = parseInts(arN2.inp.value);
        if (!L1 || !L2 || L1.length * L2.length > AR_MAX) return;
        const A = model.get("arrows") || [];
        const row = A.length ? Math.max(...A.map(a => a.row || 0)) + 1 : 0, t = arSign.value + arSel.value;  // 추가할 때마다 새 줄(그룹)
        const add = [];
        for (const n of L1) for (const m of L2) add.push({ n, m, t, on: true, row });
        model.set("arrows", [...A, ...add]);
        model.save_changes();
      });
      const arList = document.createElement("div");  // 줄(row) 들을 세로로 쌓음 (화살표 입력 줄 아래 한 줄 전체)
      arList.className = "lg-arlist";
      const arSign = document.createElement("select");  // 부호: + (그대로) / − (반대 방향)
      arSign.className = "lg-sel";
      for (const [v, lab] of [["", "+"], ["-", "−"]]) { const o = document.createElement("option"); o.value = v; o.textContent = lab; arSign.append(o); }
      const arLab = (t) => { const neg = t.startsWith("-"), b = neg ? t.slice(1) : t; return (neg ? "−" : "") + (ARROW_LAB[b] || b); };
      // 캔버스 클릭으로 시작점 찍기: 켜면 새 그룹 하나를 열고, 격자점을 누를 때마다 지금 고른 부호·종류의 화살표를 그 그룹에 추가.
      // 같은 점·같은 종류를 다시 누르면 그 화살표를 뺌. 찍는 동안 클릭은 In 켜기 대신 화살표 찍기. 버튼을 다시 누르거나 Esc 로 끝.
      let arPick = null;  // null = 끔, 아니면 이번에 찍는 그룹의 row 번호
      const arPickBtn = document.createElement("button");
      arPickBtn.className = "lg-btn";
      const setPick = (on) => {
        const A = model.get("arrows") || [];
        arPick = on ? (A.length ? Math.max(...A.map(a => a.row || 0)) + 1 : 0) : null;
        arPickBtn.textContent = on ? "찍는 중 · 끝내기" : "클릭으로 찍기";
        arPickBtn.classList.toggle("lg-picking-btn", on);
        el.classList.toggle("lg-picking", on);
      };
      setPick(false);
      arPickBtn.title = "켜면 그림의 격자점을 눌러 화살표 시작점을 찍음 (In 켜기 대신). 다시 누르거나 Esc 로 끝";
      arPickBtn.addEventListener("click", () => setPick(arPick === null));
      el.addEventListener("keydown", (e) => { if (e.key === "Escape" && arPick !== null) setPick(false); });
      document.addEventListener("keydown", (e) => { if (e.key === "Escape" && arPick !== null && el.isConnected) setPick(false); });
      function pickArrow(n, m) {
        const A = model.get("arrows") || [], t = arSign.value + arSel.value;
        const j = A.findIndex(a => (a.row || 0) === arPick && a.n === n && a.m === m && a.t === t);
        arN1.inp.value = String(n);
        arN2.inp.value = String(m);
        arCount();
        model.set("arrows", j >= 0 ? A.filter((_, i) => i !== j) : [...A, { n, m, t, on: true, row: arPick }]);
        model.save_changes();
      }
      const arrowRow = row(arTitle, arN1, arN2, arSign, arSel, arAdd, arPickBtn, arInfo, arList);
      arN1.inp.addEventListener("keydown", (e) => { if (e.key === "Enter") arAdd.click(); });
      arN2.inp.addEventListener("keydown", (e) => { if (e.key === "Enter") arAdd.click(); });
      // 화살표 목록 = 줄(row) 여러 개. 칩을 끌어다 놓아 순서를 바꾸거나 다른 줄로 옮김 (노션 블록처럼).
      // 끄는 동안 줄 사이와 맨 아래에 점선 칸이 생기고, 거기에 놓으면 새 줄. 빈 줄은 자동으로 사라짐.
      // 데이터: arrows[i].row (0, 1, 2, ...) = 줄 번호, 같은 줄 안의 순서 = arrows 목록 순서
      let dragIdx = null;
      const rowOf = (a) => a.row || 0;
      function moveArrow(from, row, ref, after) {  // from 번째 화살표를 row 줄의 ref 칩 앞/뒤 (ref 없으면 그 줄 끝) 로
        const A = [...(model.get("arrows") || [])];
        if (from == null || from < 0 || from >= A.length) return;
        const it = { ...A[from], row };
        A.splice(from, 1);
        let pos;
        if (ref == null) {
          let last = -1;
          A.forEach((a, k) => { if (rowOf(a) === row) last = k; });
          pos = last >= 0 ? last + 1 : A.length;
        } else {
          const r = ref - (ref > from ? 1 : 0);
          pos = after ? r + 1 : r;
        }
        A.splice(pos, 0, it);
        const rs = [...new Set(A.map(rowOf))].sort((p, q) => p - q);  // 줄 번호를 0, 1, 2, ... 로 다시 매김
        const map = new Map(rs.map((v, k) => [v, k]));
        model.set("arrows", A.map(a => ({ ...a, row: map.get(rowOf(a)) })));
        model.save_changes();
      }
      // 그룹 합치기: (1) 그룹 번호를 눌러 여러 개 선택 -> 목록 위 "합치기" (가장 앞 그룹으로, 번호 순서대로 이어 붙임)
      //             (2) 그룹 번호를 끌어 다른 그룹 위에 놓기 -> 놓은 그룹 뒤에 이어 붙임
      let dragGrp = null;
      const arSelRows = new Set();  // 선택한 그룹의 row 값 (화면 상태, 저장 안 함)
      function commitArrows(A) {  // row 를 0, 1, 2, ... 로 다시 매기고 저장
        const rs = [...new Set(A.map(rowOf))].sort((p, q) => p - q);
        const map = new Map(rs.map((v, k) => [v, k]));
        model.set("arrows", A.map(a => ({ ...a, row: map.get(rowOf(a)) })));
        model.save_changes();
      }
      function mergeRows(order) {  // order[0] 그룹에 order[1..] 그룹을 차례로 이어 붙임
        const target = order[0], rank = new Map(order.map((v, k) => [v, k]));
        const T = (model.get("arrows") || []).map((a, i) => {
          const r = rowOf(a), inM = rank.has(r);
          return { a: inM ? { ...a, row: target } : a, nr: inM ? target : r, rk: inM ? rank.get(r) : 0, i };
        });
        T.sort((p, q) => p.nr - q.nr || p.rk - q.rk || p.i - q.i);
        arSelRows.clear();
        commitArrows(T.map(t => t.a));
      }
      const dragEnd = () => { dragIdx = null; dragGrp = null; arList.classList.remove("lg-dragging", "lg-dragging-grp"); };
      function moveGroup(g, pos) {  // 그룹 g 를 pos (그룹 사이 칸의 row 값, 예: 2.5) 자리로 옮김
        commitArrows((model.get("arrows") || []).map(a => rowOf(a) === g ? { ...a, row: pos } : a));
      }
      function mkGap(rowVal) {  // 줄 사이 / 맨 아래의 새 줄 칸 (끄는 동안만 보임)
        const z = document.createElement("div");
        z.className = "lg-gap";
        z.addEventListener("dragover", (e) => { e.preventDefault(); z.classList.add("hot"); });
        z.addEventListener("dragleave", () => z.classList.remove("hot"));
        z.addEventListener("drop", (e) => {
          e.preventDefault();
          e.stopPropagation();
          const f = dragIdx, g = dragGrp;
          dragEnd();
          if (g !== null) moveGroup(g, rowVal);  // 그룹 번호를 끌어 그룹 사이 칸에 놓음 = 그룹 순서 바꾸기
          else moveArrow(f, rowVal);             // 칩을 놓음 = 그 자리에 새 그룹
        });
        return z;
      }
      function syncArrows() {  // 추가한 화살표 목록: 줄마다 "[☑] (n₁, n₂) 종류 ×" 칩
        dragEnd();
        arList.replaceChildren();
        const A = model.get("arrows") || [];
        const rows = [...new Set(A.map(rowOf))].sort((p, q) => p - q);
        for (const v of [...arSelRows]) if (!rows.includes(v)) arSelRows.delete(v);
        if (arSelRows.size) {  // 선택한 그룹이 있으면 맨 위에 합치기 막대
          const bar = document.createElement("div");
          bar.className = "lg-arbar";
          const sel = rows.filter(v => arSelRows.has(v));
          const lab = document.createElement("span");
          lab.textContent = `그룹 ${sel.map(v => rows.indexOf(v) + 1).join(", ")} 선택`;
          const mg = document.createElement("button");
          mg.className = "lg-btn";
          mg.textContent = `합치기 → 그룹 ${rows.indexOf(sel[0]) + 1}`;
          mg.disabled = sel.length < 2;
          mg.title = "선택한 그룹들을 가장 앞 그룹 하나로 (번호 순서대로 이어 붙임)";
          mg.addEventListener("click", () => mergeRows(sel));
          const cl = document.createElement("button");
          cl.className = "lg-btn";
          cl.textContent = "선택 해제";
          cl.addEventListener("click", () => { arSelRows.clear(); syncArrows(); });
          const all = document.createElement("button");
          all.className = "lg-btn";
          all.textContent = "모두 선택";
          all.addEventListener("click", () => { rows.forEach(v => arSelRows.add(v)); syncArrows(); });
          bar.append(lab, mg, all, cl);
          arList.append(bar);
        }
        if (rows.length) arList.append(mkGap(rows[0] - 0.5));
        for (const r of rows) {
          const line = document.createElement("div");
          line.className = "lg-arline";
          const no = document.createElement("span");  // 줄 번호 (자동 줄바꿈과 진짜 줄을 구별)
          no.className = "lg-arno";
          no.textContent = String(rows.indexOf(r) + 1);
          no.classList.toggle("sel", arSelRows.has(r));
          no.title = "눌러서 선택 (합치기용) / 끌어서 다른 그룹 위에 놓으면 그 그룹에 합침";
          no.addEventListener("click", () => { if (arSelRows.has(r)) arSelRows.delete(r); else arSelRows.add(r); syncArrows(); });
          no.draggable = true;
          no.addEventListener("dragstart", (e) => {
            dragGrp = r;
            e.dataTransfer.effectAllowed = "move";
            e.dataTransfer.setData("text/plain", "g" + r);
            line.classList.add("lg-grp-drag");
            requestAnimationFrame(() => arList.classList.add("lg-dragging", "lg-dragging-grp"));
          });
          no.addEventListener("dragend", () => { line.classList.remove("lg-grp-drag"); dragEnd(); });
          // 그룹 전체: 표시 체크박스 (모두 켜짐 = 체크, 일부만 = 중간 상태) 와 삭제 버튼
          const grp = A.filter(a => rowOf(a) === r), nOn = grp.filter(a => a.on !== false).length;
          const gcb = document.createElement("input");
          gcb.type = "checkbox";
          gcb.className = "lg-gcb";
          gcb.checked = nOn === grp.length;
          gcb.indeterminate = nOn > 0 && nOn < grp.length;
          gcb.title = "그룹 전체 표시";
          gcb.addEventListener("change", () => {
            const on = gcb.checked;
            model.set("arrows", (model.get("arrows") || []).map(a => rowOf(a) === r ? { ...a, on } : a));
            model.save_changes();
          });
          const gx = document.createElement("button");
          gx.className = "lg-chip-x lg-gx";
          gx.textContent = "×";
          gx.title = "그룹 전체 삭제";
          // 화살표 2개 이상: 첫 클릭에 버튼이 "삭제 K개?" 로 바뀌고, 3초 안에 한 번 더 누르면 삭제 (confirm 창은 쓰지 않음: 일부 브라우저 창에서 자동 취소됨)
          gx.addEventListener("click", () => {
            if (grp.length > 1 && !gx.classList.contains("arm")) {
              gx.classList.add("arm");
              gx.textContent = `삭제 ${grp.length}개?`;
              gx.title = "한 번 더 누르면 그룹 전체 삭제";
              setTimeout(() => { gx.classList.remove("arm"); gx.textContent = "×"; gx.title = "그룹 전체 삭제"; }, 3000);
              return;
            }
            model.set("arrows", (model.get("arrows") || []).filter(a => rowOf(a) !== r));
            model.save_changes();
          });
          const tail = document.createElement("span");  // 그룹 체크박스, 삭제 = 상자 맨 뒤 (오른쪽 끝)
          tail.className = "lg-artail";
          tail.append(gcb, gx);
          line.append(no);
          // 줄의 빈 곳에 놓으면 그 줄 끝으로
          line.addEventListener("dragover", (e) => { e.preventDefault(); line.classList.add("hot"); });
          line.addEventListener("dragleave", (e) => { if (!line.contains(e.relatedTarget)) line.classList.remove("hot"); });
          line.addEventListener("drop", (e) => {
            e.preventDefault();
            const f = dragIdx, g = dragGrp;
            dragEnd();
            if (g !== null) { if (g !== r) mergeRows([r, g]); return; }  // 그룹 번호를 끌어다 놓음 = 합치기
            moveArrow(f, r);
          });
          A.forEach((a, i) => {
            if (rowOf(a) !== r) return;
            const chip = document.createElement("span");
            chip.className = "lg-chip";
            chip.draggable = true;
            chip.title = "끌어서 순서 바꾸기 / 줄 나누기";
            const on = a.on !== false;  // 표시 여부 (없으면 표시)
            chip.classList.toggle("lg-chip-off", !on);
            const cb = document.createElement("input");
            cb.type = "checkbox";
            cb.checked = on;
            cb.title = "표시";
            cb.addEventListener("change", () => {
              const L = [...(model.get("arrows") || [])];
              L[i] = { ...L[i], on: cb.checked };
              model.set("arrows", L);
              model.save_changes();
            });
            const txt = document.createElement("span");
            txt.textContent = `(${a.n}, ${a.m}) ${arLab(a.t)}`;
            const x = document.createElement("button");
            x.className = "lg-chip-x";
            x.textContent = "×";
            x.title = "삭제";
            x.addEventListener("click", () => {
              const L = [...(model.get("arrows") || [])];
              L.splice(i, 1);
              model.set("arrows", L);
              model.save_changes();
            });
            chip.addEventListener("dragstart", (e) => {
              dragIdx = i;
              e.dataTransfer.effectAllowed = "move";
              e.dataTransfer.setData("text/plain", String(i));
              requestAnimationFrame(() => arList.classList.add("lg-dragging"));
            });
            chip.addEventListener("dragend", dragEnd);
            const side = (e) => { const b = chip.getBoundingClientRect(); return e.clientX > b.left + b.width / 2; };  // true = 오른쪽 절반
            chip.addEventListener("dragover", (e) => {
              e.preventDefault();
              e.stopPropagation();
              const af = side(e);
              chip.classList.toggle("ins-after", af);
              chip.classList.toggle("ins-before", !af);
            });
            chip.addEventListener("dragleave", () => chip.classList.remove("ins-after", "ins-before"));
            chip.addEventListener("drop", (e) => {
              e.preventDefault();
              e.stopPropagation();
              if (dragGrp !== null) { const g = dragGrp; dragEnd(); if (g !== r) mergeRows([r, g]); return; }
              const af = side(e), f = dragIdx;
              dragEnd();
              if (f !== i) moveArrow(f, r, i, af);
            });
            chip.append(cb, txt, x);
            line.append(chip);
          });
          line.append(tail);
          arList.append(line, mkGap(r + 0.5));
        }
      }
      bar3.append(
        rowWt,
        wscGrid,
        arrowRow,
      );
      function syncSub() {
        rBasis.sync();
        rLab.sync();
        a3Box.checked = model.get("show_a3");
        rWsc.sync();
        for (const k in repBox) {
          repBox[k].b.checked = model.get("rep_" + k);
          repBox[k].l.style.visibility = model.get("show_wsc_" + k) ? "" : "hidden";  // 표 칸 유지 (열 정렬)
        }
        const w = model.get("show_wsc_host") || model.get("show_wsc_r3") || model.get("show_wsc_r2");
        pill.box.checked = model.get("show_basis");
        a2pill.box.checked = model.get("show_a2");
        r3bpill.box.checked = model.get("show_basis_r3");
        a2pPill.box.checked = model.get("show_a2p");
        a3pPill.box.checked = model.get("show_a3p");
        const b = model.get("show_basis") || model.get("show_a2") || model.get("show_a3");
        const b3 = model.get("show_basis_r3") || model.get("show_a2p") || model.get("show_a3p");
        const PP = ["show_a1pp", "show_a2pp", "show_a3pp"];
        PP.forEach((t, i) => { ppPills[i].box.checked = model.get(t); });
        const b2 = PP.some(t => model.get(t));
        const ar = (model.get("arrows") || []).length > 0;  // 사용자 화살표도 기저 두께·라벨 크기를 씀
        rBasis.wrap.style.display = b || b3 || b2 || ar ? "" : "none";  // 기저 두께: 1×1 / √3 기저 공통
        rLab.wrap.style.display = b || b3 || b2 || ar ? "" : "none";
        rWsc.wrap.style.display = w ? "" : "none";
        rowWt.style.display = w || b || b3 || b2 || ar ? "" : "none";
      }
      // 둘째 줄: 범례 (점 모양 / 반지름 / 3D 조작은 노트북 위쪽 셀의 marimo UI 에서)
      const bar2 = document.createElement("div");
      bar2.className = "lg-bar";
      const legend = document.createElement("span");
      legend.className = "lg-legend";
      bar2.append(legend);
      const svg = document.createElementNS(NS, "svg");
      // 아래 바: 캔버스를 PNG 로 클립보드에 복사
      const foot = document.createElement("div");
      foot.className = "lg-foot";
      const msg = document.createElement("span");
      msg.className = "lg-msg";
      const cpy = document.createElement("button");
      cpy.className = "lg-btn";
      cpy.textContent = "클립보드에 복사 (PNG)";
      cpy.addEventListener("click", () => copyPNG().then(
        () => { msg.textContent = "복사됨 ✓"; setTimeout(() => msg.textContent = "", 2000); },
        (e) => { msg.textContent = "복사 실패: " + e.message; }));
      foot.append(msg, cpy);
      // 시각화 보조도구 상자: 토글 줄 + 세부 핸들 줄 (노트북의 panel() 과 같은 모양)
      const tools = document.createElement("div");
      tools.className = "lg-panel";
      const tTitle = document.createElement("div");
      tTitle.className = "lg-panel-title";
      tTitle.textContent = "시각화 보조도구";
      // 제목을 누르면 접고 펼침 (상태는 fold_tools, 위젯을 새로 만들어도 유지)
      tTitle.classList.add("lg-fold");
      const toolsBody = document.createElement("div");
      toolsBody.append(bar, bar3);
      tools.append(tTitle, toolsBody);
      tTitle.addEventListener("click", () => { model.set("fold_tools", !model.get("fold_tools")); model.save_changes(); });
      function syncFold() {
        const f = model.get("fold_tools");
        toolsBody.style.display = f ? "none" : "";
        tTitle.textContent = (f ? "▸ " : "▾ ") + "시각화 보조도구";
      }
      root.append(tools, hovLine, bar2, svg, foot);
      el.appendChild(root);

      function mk(tag, attrs, parent) {
        const e = document.createElementNS(NS, tag);
        for (const k in attrs) e.setAttribute(k, attrs[k]);
        (parent || svg).appendChild(e);
        return e;
      }
      const key = (n, m) => n + "," + m;
      let circles = new Map();
      let inAtoms = new Map();  // 격자점 키 -> In 원자 요소
      let basisG = null;
      let bondsG = null;
      let wscG = {};
      const WSC_KEYS = ["host", "r3", "r2"];  // host, √3×√3, 2×2

      function draw() {
        svg.replaceChildren();
        circles = new Map();
        inAtoms = new Map();
        const P = model.get("points");
        const C = model.get("cfg");
        const shape = model.get("shape");
        const S = SHAPES[shape] || SHAPES.circle;
        legend.innerHTML = (S.legend || "") + '<span class="lg-dot lg-In"></span>In (켜진 점)';
        const Rs = model.get("radii");
        const R = S.species ? Rs : (Rs.pt ?? 0.09);
        const px = (C.x1 - C.x0) / C.W;
        svg.setAttribute("width", C.W);
        svg.setAttribute("height", C.H);
        svg.setAttribute("viewBox", `${C.x0} ${-C.y1} ${C.x1 - C.x0} ${C.y1 - C.y0}`);

        const defs = mk("defs", {});
        const PC = model.get("colors") || {};  // 컬러 팔레트 (없으면 기본색)
        const pc = (k, d) => PC[k] || d;
        const AR = { ar1: "host_a1", ar2: "host_a2", ar3: "host_a3", ar4: "r3_a1", ar5: "r3_a2", ar6: "r3_a3",
                     ar7: "r2_a1", ar8: "r2_a2", ar9: "r2_a3" };  // 화살촉 id -> 팔레트 키
        const f = mk("filter", { id: uid + "glow", x: "-100%", y: "-100%", width: "300%", height: "300%" }, defs);
        mk("feGaussianBlur", { stdDeviation: 0.06, result: "b" }, f);
        const mg = mk("feMerge", {}, f);
        mk("feMergeNode", { in: "b" }, mg);
        mk("feMergeNode", { in: "SourceGraphic" }, mg);
        for (const [id, d] of [["ar1", "#dc2626"], ["ar2", "#16a34a"], ["ar3", "#2563eb"], ["ar4", "#dc2626"], ["ar5", "#16a34a"], ["ar6", "#2563eb"], ["ar7", "#dc2626"], ["ar8", "#16a34a"], ["ar9", "#2563eb"]]) { const col = pc(AR[id], d);
          const m = mk("marker", { id: uid + id, viewBox: "0 0 10 10", refX: 8, refY: 5,
            markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" }, defs);
          mk("path", { d: "M0,0 L10,5 L0,10 z", fill: col }, m);
        }
        // 3D 원자 음영: 색마다 방사형 그라디언트 (왼쪽 위 하이라이트 -> 본색 -> 가장자리 어둡게)
        const mix = (hex, t, to) => {  // hex 를 to(255=흰, 0=검정) 쪽으로 t 만큼 섞기
          const c = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
          return "#" + c.map(v => Math.round(v + (to - v) * t).toString(16).padStart(2, "0")).join("");
        };
        for (const [k, col] of [["Se", "#fea400"], ["Ta", "#00b0f0"], ["Pt", "#c9ced6"], ["In", "#a67573"]]) {
          const gr = mk("radialGradient", { id: uid + "g" + k, cx: 0.5, cy: 0.5, r: 0.5, fx: 0.35, fy: 0.3 }, defs);
          mk("stop", { offset: "0%", "stop-color": mix(col, 0.75, 255) }, gr);
          mk("stop", { offset: "55%", "stop-color": col }, gr);
          mk("stop", { offset: "100%", "stop-color": mix(col, 0.3, 0) }, gr);
          svg.style.setProperty("--f" + k, `url(#${uid}g${k})`);
          // 글래스: 회색빛 코어(왼쪽 위 밝은 점) + 가장자리에만 본색 테두리
          const q = mk("radialGradient", { id: uid + "q" + k, cx: 0.5, cy: 0.5, r: 0.5 }, defs);  // 중심 동심원
          // 코어는 회색과 본색의 중간, 테두리(본색 띠)는 두껍게: 55% 부터 본색으로 넘어가 72% 이후 거의 순수 본색
          // (반사광은 별도 층 .lg-hl 로 왼쪽 위에)
          for (const [o, c] of [["0%", mix(col, 0.68, 205)], ["55%", mix(col, 0.61, 200)],
                                ["72%", mix(col, 0.1, 200)], ["100%", mix(col, 0.07, 0)]])
            mk("stop", { offset: o, "stop-color": c }, q);
          svg.style.setProperty("--q" + k, `url(#${uid}q${k})`);
        }

        // 글래스 반사광: 흰색 -> 투명, 원의 왼쪽 위 (3D 모드와 같은 빛 방향)
        const hl = mk("radialGradient", { id: uid + "hl", cx: 0.32, cy: 0.3, r: 0.32 }, defs);
        for (const [o, a] of [["0%", 0.95], ["35%", 0.6], ["100%", 0]])
          mk("stop", { offset: o, "stop-color": "#fff", "stop-opacity": a }, hl);
        svg.style.setProperty("--hl", `url(#${uid}hl)`);

        // 프레임(xRng x yRng) 클립: 프레임에 걸친 객체는 잘려서 보임
        const cp = mk("clipPath", { id: uid + "clip" }, defs);
        mk("rect", { x: C.xr[0], y: -C.yr[1], width: C.xr[1] - C.xr[0], height: C.yr[1] - C.yr[0] }, cp);

        // xRng x yRng 범위 사각형
        mk("rect", { x: C.xr[0], y: -C.yr[1], width: C.xr[1] - C.xr[0], height: C.yr[1] - C.yr[0],
          fill: "none", stroke: "#9ca3af", "stroke-dasharray": `${4 * px} ${3 * px}`, "stroke-width": px });

        // 내용물 그룹: 결합선 + 격자점 + 기저 전부 프레임으로 클립
        const content = mk("g", { "clip-path": `url(#${uid}clip)` });

        // 최근접 결합선 (프레임 밖 여백 점까지 포함 -> 격자가 끝없이 이어지는 것처럼)
        const idx = new Map(P.map((p, i) => [key(p.n, p.m), i]));
        // 결합선: 바닥(base) 위에 3D 용 중간/하이라이트 층을 겹침 (3D 끄면 base 만 보임).
        // 두께 bw = 격자상수 단위 (원자 반지름처럼 xRng/yRng 확대·축소와 무관하게 격자에 대한 비율 고정)
        const bw = model.get("bond_w");
        bondsG = mk("g", { class: "lg-bonds" }, content);
        const bonds = mk("g", { class: "lg-bond-base", "stroke-width": bw }, bondsG);
        if (S.bonds) S.bonds(P, C, mk, bonds);  // 모양이 결합선을 직접 정의하면 그것으로
        else for (const p of P) for (const [dn, dm] of [[1, 0], [0, 1], [1, 1]]) {
          const j = idx.get(key(p.n + dn, p.m + dm));
          if (j !== undefined) mk("line", { x1: p.x, y1: -p.y, x2: P[j].x, y2: -P[j].y }, bonds);
        }
        // 3D 원통 느낌: 좁고 밝은 층 + 왼쪽 위로 살짝 옮긴 가는 하이라이트 (원자 하이라이트와 같은 빛 방향)
        for (const [cls, f, sh] of [["lg-bond-mid", 0.55, 0], ["lg-bond-hi", 0.2, 0.18]]) {
          const g = bonds.cloneNode(true);
          g.setAttribute("class", cls);
          g.setAttribute("stroke-width", bw * f);
          if (sh) g.setAttribute("transform", `translate(${-sh * bw},${-sh * bw})`);
          bondsG.appendChild(g);
        }

        // Wigner–Seitz cell (원자를 다 그린 뒤 원자 위로 옮김)
        const W = model.get("wsc") || {};
        wscG = {};
        for (const k of WSC_KEYS) {
          const ww = model.get("wsc_w");  // WSC 선 두께 (격자상수 단위)
          wscG[k] = mk("g", { class: "lg-wsc " + k, "pointer-events": "none", "stroke-width": ww }, content);
          wscG[k].style.setProperty("--wc", pc(k + "_wsc", { host: "#059669", r3: "#9333ea", r2: "#db2777" }[k]));
          if (!(W[k] && W[k].length)) continue;
          const ptsStr = W[k].map(([x, y]) => `${x},${-y}`).join(" ");
          mk("polygon", { points: ptsStr }, wscG[k]);  // 원점 셀 (채움 + 실선)
          // 반복: 그 WSC 의 격자 벡터 b1, b2 로 평행이동한 복사본을 프레임(+여유)을 덮도록 (테두리만)
          const Bv = (model.get("wsc_basis") || {})[k];
          if (model.get("rep_" + k) && Bv) {
            const [b1, b2] = Bv, L = Math.min(Math.hypot(...b1), Math.hypot(...b2));
            const half = Math.hypot(C.x1 - C.x0, C.y1 - C.y0) / 2 + 2 * L;
            const cx = (C.x0 + C.x1) / 2, cy = (C.y0 + C.y1) / 2;
            const N = Math.ceil(2 * half / L) + 2;
            for (let i = -N; i <= N; i++) for (let j = -N; j <= N; j++) {
              if (!i && !j) continue;
              const tx = i * b1[0] + j * b2[0], ty = i * b1[1] + j * b2[1];
              if (Math.abs(tx - cx) > half || Math.abs(ty - cy) > half) continue;
              mk("polygon", { class: "lg-rep", points: ptsStr, transform: `translate(${tx},${-ty})` }, wscG[k]);
            }
          }
        }

        // 기저 벡터
        basisG = mk("g", { class: "lg-basis", "pointer-events": "none" }, content);  // 클릭은 아래 격자점으로 통과
        const vecs = [];
        if (model.get("show_basis")) vecs.push([C.a1, pc("host_a1", "#dc2626"), "ar1", "a₁"]);
        if (model.get("show_a2")) vecs.push([C.a2, pc("host_a2", "#16a34a"), "ar2", "a₂"]);
        if (model.get("show_a3"))  // a₃ = −a₁ − a₂ (선택)
          vecs.push([[-C.a1[0] - C.a2[0], -C.a1[1] - C.a2[1]], pc("host_a3", "#2563eb"), "ar3", "a₃"]);
        for (const [v, col, id, lab] of vecs) {
          mk("line", { x1: 0, y1: 0, x2: v[0], y2: -v[1], stroke: col, "stroke-width": model.get("basis_w"),
            "marker-end": `url(#${uid + id})` }, basisG);
          const t = mk("text", { x: v[0] * 1.12, y: -v[1] * 1.12 + 0.23 * model.get("label_fs"), fill: col,
            "font-size": model.get("label_fs"), "text-anchor": "middle" }, basisG);
          t.textContent = lab;
        }

        // √3×√3 기저: a₁′ = a₂ − a₃ = a₁ + 2a₂, a₂′ = a₃ − a₁ = −2a₁ − a₂ (길이 √3, 120°)
        const basisR3G = mk("g", { class: "lg-basis-r3", "pointer-events": "none" }, content);
        {
          const A = C.a1, B = C.a2;
          const vr3 = [];
          if (model.get("show_basis_r3")) vr3.push([[A[0] + 2 * B[0], A[1] + 2 * B[1]], pc("r3_a1", "#dc2626"), "ar4", "a₁′"]);
          if (model.get("show_a2p")) vr3.push([[-2 * A[0] - B[0], -2 * A[1] - B[1]], pc("r3_a2", "#16a34a"), "ar5", "a₂′"]);
          if (model.get("show_a3p"))  // a₃′ = −a₁′ − a₂′ = a₁ − a₂ (선택)
            vr3.push([[A[0] - B[0], A[1] - B[1]], pc("r3_a3", "#2563eb"), "ar6", "a₃′"]);
          // 2×2 기저 a″ᵢ = 2aᵢ
          if (model.get("show_a1pp")) vr3.push([[2 * A[0], 2 * A[1]], pc("r2_a1", "#dc2626"), "ar7", "a₁″"]);
          if (model.get("show_a2pp")) vr3.push([[2 * B[0], 2 * B[1]], pc("r2_a2", "#16a34a"), "ar8", "a₂″"]);
          if (model.get("show_a3pp")) vr3.push([[-2 * A[0] - 2 * B[0], -2 * A[1] - 2 * B[1]], pc("r2_a3", "#2563eb"), "ar9", "a₃″"]);
          for (const [v, col, id, lab] of vr3) {
            mk("line", { x1: 0, y1: 0, x2: v[0], y2: -v[1], stroke: col, "stroke-width": model.get("basis_w"),
              "marker-end": `url(#${uid + id})` }, basisR3G);
            const t = mk("text", { x: v[0] * 1.1, y: -v[1] * 1.1 + 0.23 * model.get("label_fs"), fill: col,
              "font-size": model.get("label_fs"), "text-anchor": "middle" }, basisR3G);
            t.textContent = lab;
          }
        }

        // 사용자 화살표 (시각화 보조도구의 "화살표" 줄 / grid.widget.add_arrow): 시작점 n₁a₁ + n₂a₂, 벡터 = 종류. 색 = 컬러 팔레트
        const arrowG = mk("g", { class: "lg-arrows", "pointer-events": "none" }, content);
        {
          const A = C.a1, B = C.a2, lin = (p, q) => [p * A[0] + q * B[0], p * A[1] + q * B[1]];
          const VEC = {  // 종류 -> [(a₁, a₂ 계수), 팔레트 키, 화살촉 id, 기본색, 라벨]
            a1: [[1, 0], "host_a1", "ar1", "#dc2626", "a₁"], a2: [[0, 1], "host_a2", "ar2", "#16a34a", "a₂"],
            a3: [[-1, -1], "host_a3", "ar3", "#2563eb", "a₃"],
            a1p: [[1, 2], "r3_a1", "ar4", "#dc2626", "a₁′"], a2p: [[-2, -1], "r3_a2", "ar5", "#16a34a", "a₂′"],
            a3p: [[1, -1], "r3_a3", "ar6", "#2563eb", "a₃′"],
            a1pp: [[2, 0], "r2_a1", "ar7", "#dc2626", "a₁″"], a2pp: [[0, 2], "r2_a2", "ar8", "#16a34a", "a₂″"],
            a3pp: [[-2, -2], "r2_a3", "ar9", "#2563eb", "a₃″"],
          };
          for (const a of model.get("arrows") || []) {
            if (a.on === false) continue;  // 목록에서 체크 해제 = 숨김
            const neg = a.t.startsWith("-"), k = VEC[neg ? a.t.slice(1) : a.t];  // "-a2pp" = −a₂″
            if (!k) continue;
            const sg = neg ? -1 : 1;
            const s = lin(a.n, a.m), v = lin(sg * k[0][0], sg * k[0][1]), col = pc(k[1], k[3]);
            mk("line", { x1: s[0], y1: -s[1], x2: s[0] + v[0], y2: -(s[1] + v[1]), stroke: col,
              "stroke-width": model.get("basis_w"), "marker-end": `url(#${uid + k[2]})` }, arrowG);
            const t = mk("text", { x: s[0] + 1.12 * v[0], y: -(s[1] + 1.12 * v[1]) + 0.23 * model.get("label_fs"), fill: col,
              "font-size": model.get("label_fs"), "text-anchor": "middle" }, arrowG);
            t.textContent = (neg ? "−" : "") + k[4];
          }
        }

        // 격자점
        const inG = mk("g", { class: "lg-Ins" }, content);  // In 원자 그룹 (기판 원자 위로 옮김)
        for (const p of P) {
          const c = mk("g", { class: p.g ? "lg-site lg-ghost" : "lg-site",
            transform: `translate(${p.x},${-p.y})` }, content);
          // 클릭 영역: In 원자 크기의 투명 원. 격자점 자체가 프레임 밖이어도 안쪽에 걸친 부분을 눌러 켤 수 있음
          if (!p.g) mk("circle", { class: "lg-hit", r: Math.max(Rs.In ?? 0.12, R.pt ?? R.Se ?? 0) }, c);
          S.draw(mk, c, R, C);
          if (p.g) continue;  // 프레임 밖 여백 점: 장식용 (클릭·켜기 대상 아님)
          // 흡착 In 원자: 별도 그룹(inG, 맨 위)에 그림. 클릭/호버는 아래 격자점으로 전달
          const inA = mk("circle", { class: "lg-In", cx: p.x, cy: -p.y, r: Rs.In ?? 0.12 }, inG);
          inAtoms.set(key(p.n, p.m), inA);
          for (const ev of ["click", "mouseenter", "mouseleave"])
            inA.addEventListener(ev, () => c.dispatchEvent(new MouseEvent(ev)));
          c.style.setProperty("--glow", `url(#${uid}glow)`);
          const k = key(p.n, p.m);
          circles.set(k, c);
          c.addEventListener("click", () => {
            if (arPick !== null) { pickArrow(p.n, p.m); return; }  // 화살표 시작점 찍는 중
            const lit = model.get("lit").map(([n, m]) => key(n, m));
            const s = new Set(lit);
            if (s.has(k)) s.delete(k); else s.add(k);
            model.set("lit", [...s].map(t => t.split(",").map(Number)));
            model.save_changes();
          });
          c.addEventListener("mouseenter", () =>
            hov.textContent = `(n, m) = (${p.n}, ${p.m})   (x, y) = (${p.x.toFixed(3)}, ${p.y.toFixed(3)})`);
          c.addEventListener("mouseleave", () => hov.textContent = "");
        }
        // 반사광 층: 원자 원마다 같은 크기의 원을 바로 뒤에 붙임 (글래스일 때만 보임)
        for (const e of content.querySelectorAll(".lg-Se, .lg-Ta, .lg-In, .lg-site > circle:not(.lg-H):not(.lg-hit)")) {
          const h = e.cloneNode(false);
          h.setAttribute("class", "lg-hl");
          e.after(h);
        }
        content.appendChild(inG);  // z-order: 결합선 < 기판 원자(Se, Ta) < In < WSC < 기저
        // 도메인 벽 (DW): 격자 좌표 (n, m) 선분 -> 화면 좌표. 색 = 수직인 기저 색. In 위, WSC 아래
        const dwG = mk("g", { class: "lg-dw", "pointer-events": "none" }, content);
        const toXY = ([n, m]) => [n * C.a1[0] + m * C.a2[0], n * C.a1[1] + m * C.a2[1]];
        for (const s of model.get("dw") || []) {
          const [x1, y1] = toXY(s.nm[0]), [x2, y2] = toXY(s.nm[1]);
          // 평행한 5줄: 가운데(3번) 가장 굵고 바깥(1, 5번) 가장 얇게
          const dx = x2 - x1, dy = -y2 + y1, len = Math.hypot(dx, dy) || 1;
          const nx = -dy / len, ny = dx / len, gap = model.get("dw_gap"), w0 = model.get("dw_w");
          for (const [k, f] of [[-2, 0.25], [-1, 0.55], [0, 1], [1, 0.55], [2, 0.25]]) {
            const ox = k * gap * nx, oy = k * gap * ny;
            mk("line", { x1: x1 + ox, y1: -y1 + oy, x2: x2 + ox, y2: -y2 + oy, stroke: s.color,
              "stroke-width": w0 * f, "stroke-linecap": "round" }, dwG);
          }
        }
        // 킹크: 벽 두 개가 꺾여 만나는 점. 정육면체 아이콘 모양 = 육각형 (색 = 그 점에 닿지 않는 벽의 색) + 흰 화살촉.
        // 육각형 중심 = 두 DW 의 교점. 화살촉 두 변은 두 벽과 평행, 홈 끝 = 화살촉 삼각형의 무게중심 = 교점
        for (const kk of model.get("kinks") || []) {
          const V = toXY(kk.nm), T = toXY(kk.tip);  // tip = 꼭짓점에서 각의 이등분선 안쪽으로 1 만큼
          let bx = T[0] - V[0], by = -(T[1] - V[1]);  // 화면 좌표 (y 뒤집음), 안쪽 방향
          const bl = Math.hypot(bx, by) || 1; bx /= bl; by /= bl;
          const h = kk.half, arm = model.get("kink_arm"), c = Math.cos(h), s = Math.sin(h);  // h = 꺾인 각의 절반
          const vx = V[0], vy = -V[1], cd = arm * c * 2 / 3;  // 끝 -> 무게중심 거리
          const ax = vx - cd * bx, ay = vy - cd * by;  // 화살촉 끝 (바깥쪽)
          const p1 = [ax + arm * (bx * c - by * s), ay + arm * (bx * s + by * c)];   // 벽 1 과 평행
          const p2 = [ax + arm * (bx * c + by * s), ay + arm * (-bx * s + by * c)];  // 벽 2 와 평행
          const R = Math.max(cd, Math.hypot(p1[0] - vx, p1[1] - vy)) / 0.9, t0 = Math.atan2(-by, -bx);  // 꼭짓점이 화살촉 끝 방향
          const hex = [0, 1, 2, 3, 4, 5].map(i => `${vx + R * Math.cos(t0 + i * Math.PI / 3)},${vy + R * Math.sin(t0 + i * Math.PI / 3)}`).join(" ");
          mk("polygon", { points: hex, fill: kk.color, stroke: "#fff", "stroke-width": model.get("dw_w") * 0.5, "stroke-linejoin": "round" }, dwG);
          mk("polygon", { points: `${ax},${ay} ${p1[0]},${p1[1]} ${vx},${vy} ${p2[0]},${p2[1]}`, fill: "#fff", "stroke-linejoin": "round" }, dwG);
        }
        // 볼텍스: 벽 세 개가 만나는 점. 킹크 아이콘과 같은 크기의 정육각형 (중심 = 세 DW 교점) 안에 정삼각형. 볼텍스 = 회색 육각형 + 검정 삼각형, 안티볼텍스 = 검정 육각형 + 회색 삼각형.
        // 부호 = 삼각형 방향: +1 (볼텍스) ◀, −1 (안티볼텍스) ▶ (화면 기준). 부호를 못 정하면 (둘레 In 부족) 삼각형 없이 흐리게
        for (const vv of model.get("vortices") || []) {
          const V = toXY(vv.nm), vx = V[0], vy = -V[1], R = model.get("kink_arm") / Math.sqrt(3) / 0.9, r = 0.62 * R;
          const up = vv.sign >= 0 ? -1 : 1;  // 화면 y 는 아래로 증가
          const P = (rr, t) => `${vx + rr * Math.cos(t)},${vy + up * rr * Math.sin(t)}`;
          const hex = [0, 1, 2, 3, 4, 5].map(i => P(R, Math.PI / 2 + i * Math.PI / 3)).join(" ");  // 꼭짓점이 위/아래 (삼각형 꼭짓점과 맞춤)
          mk("polygon", { points: hex, fill: vv.sign > 0 ? "#d1d5db" : "#111827", stroke: "#fff", "stroke-width": model.get("dw_w") * 0.5,
            "stroke-linejoin": "round", opacity: vv.sign ? 1 : 0.35 }, dwG);
          const t0 = vv.sign > 0 ? Math.PI : 0;  // ◀ / ▶
          if (vv.sign) mk("polygon", { points: [0, 1, 2].map(i => `${vx + r * Math.cos(t0 + i * 2 * Math.PI / 3)},${vy + r * Math.sin(t0 + i * 2 * Math.PI / 3)}`).join(" "), fill: vv.sign > 0 ? "#111827" : "#d1d5db", "stroke-linejoin": "round" }, dwG);
        }
        for (const k of WSC_KEYS) content.appendChild(wscG[k]);  // WSC (클릭은 통과)
        content.appendChild(basisR3G);  // 초격자 기저 (aᵢ′, aᵢ″) 를 아래에
        content.appendChild(basisG);    // 1×1 기저 (aᵢ) 를 그 위에 (aᵢ″ = 2aᵢ 와 겹쳐도 aᵢ 가 보이도록)
        content.appendChild(arrowG);
        paint();
        if (pill) showBasis();
        showBonds();
        showWsc();
        show3d();
        showHollow();
      }

      function showHollow() {  // 꺼진 hollow 자리 점선 표식 보이기/숨기기 (켜진 자리는 항상 보임, 클릭은 그대로 가능)
        svg.classList.toggle("lg-nohollow", !model.get("show_hollow"));
      }

      function show3d() {
        const st = model.get("atom_style");  // "flat" | "3d" | "glass"
        svg.classList.toggle("lg-3d", st === "3d");
        svg.classList.toggle("lg-glass", st === "glass");
      }

      // SVG -> PNG -> 클립보드. 위젯 CSS 는 복제본에 안 따라가므로 계산된 스타일을 인라인으로 박아 넣음
      const PROPS = ["fill", "fill-opacity", "stroke", "stroke-width", "stroke-opacity", "stroke-dasharray",
        "stroke-linejoin", "opacity", "display", "filter", "vector-effect", "font-family", "font-size"];
      async function copyPNG(scale = 3) {
        const W = +svg.getAttribute("width"), H = +svg.getAttribute("height");
        const clone = svg.cloneNode(true);
        const src = svg.querySelectorAll("*"), dst = clone.querySelectorAll("*");
        src.forEach((e, i) => {
          const cs = getComputedStyle(e);
          dst[i].setAttribute("style", PROPS.map(p => `${p}:${cs.getPropertyValue(p)}`).join(";"));
        });
        clone.setAttribute("xmlns", NS);
        const img = new Image();
        img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(new XMLSerializer().serializeToString(clone));
        await img.decode();
        const cv = document.createElement("canvas");
        cv.width = Math.round(W * scale);
        cv.height = Math.round(H * scale);
        const g = cv.getContext("2d");
        g.fillStyle = "#fff";
        g.fillRect(0, 0, cv.width, cv.height);
        g.drawImage(img, 0, 0, cv.width, cv.height);
        const blob = await new Promise(r => cv.toBlob(r, "image/png"));
        await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
      }

      function paint() {
        const lit = new Set(model.get("lit").map(([n, m]) => key(n, m)));
        for (const [k, c] of circles) c.classList.toggle("on", lit.has(k));
        for (const [k, a] of inAtoms) a.classList.toggle("on", lit.has(k));
        // 개수 = 지금 보이는 (선택 가능한) 격자점 중 켜진 것만. 회전 전 프레임 쪽 점은 lit 에 있어도 세지 않음
        const vis = model.get("points").filter(p => !p.g && lit.has(key(p.n, p.m))).length;
        cnt.textContent = `In 원자: ${vis}`;
      }

      function showBonds() {
        const on = model.get("show_bonds");
        bpill.box.checked = on;
        if (bondsG) bondsG.style.display = on ? "" : "none";
      }

      function showWsc() {
        for (const [k, b, t] of [["host", whpill, "show_wsc_host"], ["r3", w3pill, "show_wsc_r3"], ["r2", w2pill, "show_wsc_r2"]]) {
          const on = model.get(t);
          b.box.checked = on;
          if (wscG[k]) wscG[k].style.display = on ? "" : "none";
        }
      }

      function showBasis() {
        const on = true;  // 기저는 벡터별 체크로 그리기 단계에서 거름 (그룹은 항상 보임)
        pill.box.checked = model.get("show_basis");
        if (basisG) basisG.style.display = on ? "" : "none";
      }

      clr.addEventListener("click", () => { model.set("lit", []); model.save_changes(); });
      model.on("change:lit", paint);
      model.on("change:show_basis", showBasis);
      model.on("change:show_bonds", showBonds);
      model.on("change:show_wsc_host", showWsc);
      model.on("change:show_wsc_r3", showWsc);
      model.on("change:show_wsc_r2", showWsc);
      model.on("change:wsc", draw);
      model.on("change:dw", draw);
      model.on("change:kinks", draw);
      model.on("change:vortices", draw);
      model.on("change:colors", draw);
      model.on("change:radii", draw);
      model.on("change:atom_style", show3d);
      model.on("change:bond_w", draw);
      model.on("change:wsc_w", draw);
      model.on("change:basis_w", draw);
      model.on("change:label_fs", draw);
      model.on("change:label_fs", syncSub);
      model.on("change:arrows", syncSub);
      model.on("change:show_a3", draw);
      for (const t of ["show_basis", "show_a2", "show_a2p", "show_a1pp", "show_a2pp", "show_a3pp"]) { model.on("change:" + t, draw); model.on("change:" + t, syncSub); }
      model.on("change:show_basis_r3", draw);
      model.on("change:show_basis_r3", syncSub);
      model.on("change:show_a3p", draw);
      model.on("change:show_a3p", syncSub);
      model.on("change:show_a3", syncSub);
      model.on("change:fold_tools", syncFold);
      for (const t of ["rep_host", "rep_r3", "rep_r2", "wsc_basis"]) model.on("change:" + t, draw);
      for (const t of ["show_basis", "show_wsc_host", "show_wsc_r3", "show_wsc_r2", "basis_w", "wsc_w", "rep_host", "rep_r3", "rep_r2"]) model.on("change:" + t, syncSub);
      model.on("change:show_hollow", showHollow);
      model.on("change:points", draw);
      model.on("change:cfg", draw);
      model.on("change:shape", draw);
      model.on("change:arrows", draw);
      model.on("change:arrows", syncArrows);
      draw();
      syncArrows();
      showBasis();
      syncSub();
      syncFold();
      return () => {
        model.off("change:lit", paint);
        model.off("change:show_basis", showBasis);
        model.off("change:show_bonds", showBonds);
        model.off("change:show_wsc_host", showWsc);
        model.off("change:show_wsc_r3", showWsc);
        model.off("change:show_wsc_r2", showWsc);
        model.off("change:wsc", draw);
        model.off("change:dw", draw);
        model.off("change:kinks", draw);
        model.off("change:vortices", draw);
        model.off("change:colors", draw);
        model.off("change:radii", draw);
        model.off("change:atom_style", show3d);
        model.off("change:bond_w", draw);
        model.off("change:wsc_w", draw);
        model.off("change:basis_w", draw);
        model.off("change:label_fs", draw);
        model.off("change:label_fs", syncSub);
        model.off("change:arrows", syncSub);
        model.off("change:show_a3", draw);
        for (const t of ["show_basis", "show_a2", "show_a2p", "show_a1pp", "show_a2pp", "show_a3pp"]) { model.off("change:" + t, draw); model.off("change:" + t, syncSub); }
        model.off("change:show_basis_r3", draw);
        model.off("change:show_basis_r3", syncSub);
        model.off("change:show_a3p", draw);
        model.off("change:show_a3p", syncSub);
        model.off("change:show_a3", syncSub);
        model.off("change:fold_tools", syncFold);
        for (const t of ["rep_host", "rep_r3", "rep_r2", "wsc_basis"]) model.off("change:" + t, draw);
        for (const t of ["show_basis", "show_wsc_host", "show_wsc_r3", "show_wsc_r2", "basis_w", "wsc_w", "rep_host", "rep_r3", "rep_r2"]) model.off("change:" + t, syncSub);
        model.off("change:show_hollow", showHollow);
        model.off("change:points", draw);
        model.off("change:cfg", draw);
        model.off("change:shape", draw);
        model.off("change:arrows", draw);
        model.off("change:arrows", syncArrows);
      };
    }
    export default { render };
    """

    _CSS = """
    .lg-root { font-family: sans-serif; background: #fff; color: #111; }
    .lg-root svg { display: block; }
    .lg-panel { border: 1px solid #e5e7eb; border-radius: 10px; padding: 8px 10px 6px; margin: 4px 0 6px; background: #fcfcfd; }
    .lg-fold { cursor: pointer; user-select: none; }
    .lg-rows > .lg-bar { padding: 3px 4px; }
    .lg-panel-title { font-size: 12px; font-weight: 600; color: #6b7280; letter-spacing: .02em; padding: 0 4px 2px; }
    .lg-bar { padding: 6px 4px; font-size: 13px; display: flex; gap: 10px; align-items: center; }
    .lg-chk, .lg-rng > label { display: inline-flex; align-items: center; gap: 5px; font-size: 13px;
                                color: #374151; cursor: pointer; user-select: none; white-space: nowrap; }
    .lg-root input[type=checkbox] { margin: 0; width: 14px; height: 14px; cursor: pointer; accent-color: #2563eb; }
    .lg-hover { color: #666; font-family: monospace; font-size: 12px; }
    .lg-hovline { height: 20px; line-height: 20px; padding: 0 4px; overflow: hidden; white-space: nowrap; }
    .lg-hovline .lg-hover:empty::before { content: "격자점 위에 마우스를 올리면 (n, m), (x, y) 표시"; color: #bbb;
                                          font-family: sans-serif; }
    .lg-site { fill: #c9ced6; stroke: #6b7280; stroke-width: 1px;
               vector-effect: non-scaling-stroke; cursor: pointer; transition: fill .15s; }
    .lg-site * { vector-effect: non-scaling-stroke; }
    .lg-site .lg-hit { fill: transparent; stroke: none; pointer-events: all; }
    .lg-stripe { fill: none; stroke: #fff; stroke-opacity: .85; stroke-width: 1.5px; }
    .lg-sel { font-size: 12px; padding: 2px 4px; border: 1px solid #d1d5db; border-radius: 6px;
              background: #fff; color: #111; }
    .lg-site:hover { stroke: #111; stroke-width: 2px; }
    .lg-ghost { pointer-events: none; }
    .lg-site .lg-Se { fill: #fea400; stroke: none; }  /* 오렌지 (지정색) */
    .lg-site .lg-Ta { fill: #00b0f0; stroke: none; }  /* 스카이블루 (지정색) */
    .lg-range { width: 110px; }
    .lg-bar { flex-wrap: wrap; row-gap: 6px; }
    .lg-bar span { white-space: nowrap; }
    .lg-site .lg-H { fill: #fff; fill-opacity: 0; stroke: #9ca3af; stroke-dasharray: 2 2; }
    .lg-note { margin-left: 10px; color: #888; }
    .lg-nohollow .lg-site .lg-H { stroke: none; }
    .lg-bonds { stroke-linecap: round; }
    .lg-bond-base { stroke: #e5e7eb; }
    .lg-bond-mid, .lg-bond-hi { display: none; }
    .lg-3d .lg-bond-base { stroke: #8b93a1; }
    .lg-3d .lg-bond-mid { display: inline; stroke: #d3d8df; }
    .lg-3d .lg-bond-hi { display: inline; stroke: #ffffff; stroke-opacity: .85; }
    /* 3D 원자: 그라디언트 채움 (색별 --fSe/--fTa/--fPt/--fIn 은 JS 가 svg 에 설정) */
    .lg-3d .lg-site { fill: var(--fPt); }
    .lg-3d .lg-In { fill: var(--fIn); }
    .lg-3d .lg-site .lg-Se { fill: var(--fSe); }
    .lg-3d .lg-site .lg-Ta { fill: var(--fTa); }
    /* 글래스: 그라디언트 --qSe/--qTa/--qPt/--qIn, 결합선은 평평한 연회색 */
    .lg-glass .lg-site { fill: var(--qPt); }
    .lg-glass .lg-In { fill: var(--qIn); }
    .lg-glass .lg-site .lg-Se { fill: var(--qSe); }
    .lg-glass .lg-site .lg-Ta { fill: var(--qTa); }
    .lg-glass .lg-bond-base { stroke: #e0e0e0; }
    .lg-hl { display: none; pointer-events: none; fill: var(--hl) !important; stroke: none !important; }
    .lg-glass .lg-hl { display: inline; }
    .lg-glass .lg-In:not(.on) + .lg-hl { display: none; }
    .lg-rng { display: inline-flex; align-items: center; gap: 6px; }
    .lg-range { width: 110px; }
    .lg-legend { display: inline-flex; align-items: center; gap: 4px; color: #555; font-size: 12px; }
    .lg-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-left: 8px;
              border: 1px solid; }
    .lg-dot.lg-Se { background: #fea400; border-color: #fea400; }
    .lg-dot.lg-Ta { background: #00b0f0; border-color: #00b0f0; }
    .lg-foot { display: flex; justify-content: flex-end; align-items: center; gap: 10px; padding: 6px 4px; }
    .lg-btn { font-size: 12px; padding: 4px 12px; border: 1px solid #d1d5db; border-radius: 6px;
              background: #f9fafb; color: #111; cursor: pointer; }
    .lg-btn:hover { background: #eff6ff; border-color: #93c5fd; }
    .lg-msg { font-size: 12px; color: #059669; }
    .lg-wsc polygon { stroke-linejoin: round; }
    .lg-wsc polygon { fill: var(--wc); fill-opacity: .1; stroke: var(--wc); }  /* --wc = 컬러 팔레트 WSC 색 */
    .lg-wsc .lg-rep { fill: none !important; }  /* 반복 복사본은 테두리만 */
    .lg-In { display: none; cursor: pointer; vector-effect: non-scaling-stroke; fill: #a67573; stroke: #6b4442; stroke-width: 1px; }
    .lg-In.on { display: inline; }
    .lg-dot.lg-In { background: #a67573; border-color: #6b4442; }
    .lg-num { width: 70px; font-size: 12px; padding: 2px 4px; border: 1px solid #d1d5db; border-radius: 6px; }
    .lg-num.bad { border-color: #dc2626; background: #fef2f2; }
    .lg-arinfo { font-size: 11px; color: #6b7280; }
    .lg-picking-btn { background: #2563eb !important; color: #fff !important; border-color: #2563eb !important; }
    .lg-picking .lg-site, .lg-picking .lg-In { cursor: crosshair; }
    .lg-arinfo.bad { color: #dc2626; }
    .lg-arlist { display: flex; flex-direction: column; gap: 2px; flex-basis: 100%; }
    .lg-arline { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 3px 4px; border: 1px solid #e5e7eb; border-radius: 6px; min-height: 24px; }
    .lg-arno { font-size: 10px; color: #6b7280; min-width: 14px; text-align: center; user-select: none; cursor: pointer;
      border: 1px solid #d1d5db; border-radius: 4px; padding: 0 2px; }
    .lg-arno:hover { border-color: #2563eb; color: #2563eb; }
    .lg-arno.sel { background: #2563eb; color: #fff; border-color: #2563eb; }
    .lg-arbar { display: flex; align-items: center; gap: 6px; font-size: 11px; color: #1d4ed8; padding: 2px 4px;
      background: #eff6ff; border-radius: 6px; }
    .lg-grp-drag { opacity: 0.5; }
    .lg-artail { display: inline-flex; align-items: center; gap: 2px; margin-left: auto; padding-left: 6px; border-left: 1px solid #e5e7eb; }
    .lg-gcb { width: 13px; height: 13px; margin: 0; }
    .lg-gx.arm { color: #fff; background: #dc2626; border-radius: 4px; font-size: 11px; padding: 0 5px; }
    .lg-arline.hot { background: #f0f7ff; }
    .lg-gap { height: 4px; border-radius: 6px; }
    .lg-dragging .lg-gap { height: 16px; border: 1px dashed #9ca3af; }
    .lg-dragging .lg-gap::after { content: "+ 새 줄"; display: block; font-size: 10px; color: #9ca3af; line-height: 14px; padding-left: 6px; }
    .lg-dragging-grp .lg-gap::after { content: "↕ 여기로 이동"; }
    .lg-dragging .lg-gap.hot { border-color: #60a5fa; background: #eff6ff; }
    .lg-chip[draggable=true] { cursor: grab; }
    .lg-chip.ins-before { box-shadow: -3px 0 0 #2563eb; }
    .lg-chip.ins-after { box-shadow: 3px 0 0 #2563eb; }
    .lg-chip { display: inline-flex; align-items: center; gap: 3px; font-size: 12px; padding: 1px 4px 1px 8px;
               border: 1px solid #e5e7eb; border-radius: 999px; background: #f9fafb; color: #374151; }
    .lg-chip-x { border: none; background: none; color: #9ca3af; cursor: pointer; font-size: 13px; padding: 0 2px; }
    .lg-chip-x:hover { color: #dc2626; }
    .lg-chip input[type=checkbox] { width: 12px; height: 12px; margin: 0 2px 0 -3px; }
    .lg-chip-off { color: #9ca3af; background: #fff; }
    """


    class LatticeGrid(anywidget.AnyWidget):
        """클릭하면 In 원자가 얹히는 삼각 격자. lit = In 이 있는 격자점 [[n, m], ...] (Python 과 동기화)."""

        _esm = _ESM
        _css = _CSS
        points = traitlets.List().tag(sync=True)
        cfg = traitlets.Dict().tag(sync=True)
        lit = traitlets.List().tag(sync=True)
        show_basis = traitlets.Bool(True).tag(sync=True)
        colors = traitlets.Dict().tag(sync=True)  # 컬러 팔레트 {"host_wsc", "host_a1", ..., "r2_a3"} -> 화살표 / WSC 색
        show_bonds = traitlets.Bool(True).tag(sync=True)  # 삼각 격자선 표시
        shape = traitlets.Unicode("circle").tag(sync=True)  # 점 모양 (JS SHAPES 의 키)
        wsc = traitlets.Dict().tag(sync=True)  # Wigner–Seitz cell 꼭짓점 {"host": [[x, y], ...], "r3": [...], "r2": [...]}
        show_wsc_host = traitlets.Bool(True).tag(sync=True)
        show_wsc_r3 = traitlets.Bool(True).tag(sync=True)  # √3×√3 WSC
        show_wsc_r2 = traitlets.Bool(False).tag(sync=True)  # 2×2 WSC
        rep_host = traitlets.Bool(False).tag(sync=True)  # WSC 반복 (격자 전체에 타일링)
        rep_r3 = traitlets.Bool(False).tag(sync=True)
        rep_r2 = traitlets.Bool(False).tag(sync=True)
        fold_tools = traitlets.Bool(False).tag(sync=True)  # 시각화 보조도구 상자 접힘
        dw = traitlets.List().tag(sync=True)  # 도메인 벽 선분 [{"nm": [[n1, m1], [n2, m2]], "color": "#..."}, ...]
        dw_w = traitlets.Float(0.06).tag(sync=True)  # DW 가운데 줄 두께 (격자상수 단위). 2·4번 = 0.55배, 1·5번 = 0.25배
        kink_arm = traitlets.Float(0.9).tag(sync=True)  # 킹크 화살촉 변 길이 (격자상수), 육각형 크기도 이것에 비례
        kinks = traitlets.List().tag(sync=True)
        vortices = traitlets.List().tag(sync=True)  # 볼텍스 [{"nm": [n, m], "sign": ±1, "arms": [{"tip": [n, m], "color": "#..."}] * 3}, ...]  # 킹크 [{"nm": [n, m], "tip": [n, m], "color": "#..."}, ...]
        dw_gap = traitlets.Float(0.07).tag(sync=True)  # DW 5줄 사이 간격 (격자상수 단위)
        wsc_basis = traitlets.Dict().tag(sync=True)  # WSC 별 격자 벡터 {"host": [b1, b2], ...} (화면 좌표)
        # WSC 종류별 격자 벡터 (반복 표시용)
        WSC_BASIS = {"host": (A1, A2), "r3": (A1 - A2, 2 * A1 + A2), "r2": (2 * A1, 2 * A2)}
        atom_style = traitlets.Unicode("flat").tag(sync=True)  # 원자 렌더링: flat | 3d (결합선도 원통) | glass
        bond_w = traitlets.Float(0.025).tag(sync=True)  # 결합선 두께 (격자상수 단위)
        wsc_w = traitlets.Float(0.015).tag(sync=True)  # WSC 선 두께 (격자상수 단위, 위젯 안 핸들)
        basis_w = traitlets.Float(0.02).tag(sync=True)  # 기저 화살표 두께 (격자상수 단위, 위젯 안 핸들)
        label_fs = traitlets.Float(0.22).tag(sync=True)  # 기저·화살표 라벨 글자 크기 (격자상수 단위, 위젯 안 핸들)
        # 위젯을 새로 만들어도 (켜기 방식/offset 변경 등) 유지할 값: 마지막 값을 클래스 공용 저장소에 기억
        show_a3 = traitlets.Bool(False).tag(sync=True)  # 기저 a₃ = −a₁−a₂ 표시
        show_a2 = traitlets.Bool(True).tag(sync=True)  # 기저 a₂ 표시 (a₁ 은 show_basis)
        show_a1pp = traitlets.Bool(False).tag(sync=True)  # 2×2 기저 a₁″ = 2a₁
        show_a2pp = traitlets.Bool(False).tag(sync=True)  # 2×2 기저 a₂″ = 2a₂
        show_a3pp = traitlets.Bool(False).tag(sync=True)  # 2×2 기저 a₃″ = 2a₃
        show_a2p = traitlets.Bool(False).tag(sync=True)  # √3 기저 a₂′ = a₃−a₁ 표시 (a₁′ 은 show_basis_r3)
        show_a3p = traitlets.Bool(False).tag(sync=True)  # √3 기저 a₃′ = −a₁′−a₂′ = a₁−a₂ 표시
        show_basis_r3 = traitlets.Bool(False).tag(sync=True)  # √3×√3 기저 a₁′ = a₂−a₃, a₂′ = a₃−a₁
        _STICKY_KEYS = ("show_basis", "show_bonds", "show_wsc_host", "show_wsc_r3", "show_wsc_r2", "basis_w", "wsc_w", "show_a3", "show_basis_r3", "show_a3p", "show_a2", "show_a2p", "show_a1pp", "show_a2pp", "show_a3pp",
                        "rep_host", "rep_r3", "rep_r2", "fold_tools", "arrows", "label_fs")
        _sticky = {}
        show_hollow = traitlets.Bool(True).tag(sync=True)  # hollow 자리 점선 표식
        radii = traitlets.Dict().tag(sync=True)  # 원자 종별 반지름 {"pt": 일반 점, "Se": .., "Ta": ..}, 위젯 슬라이더로 조절

        rot90 = traitlets.Bool(False).tag(sync=True)  # 이미지 90° 회전 (반시계). 바꾸면 Python 이 좌표를 다시 계산
        # 사용자 화살표 [{"n": n₁, "m": n₂, "t": 종류, "on": 표시 여부, "row": 목록의 줄 번호}], 시작점 = n₁a₁ + n₂a₂. 종류: a1..a3 (1×1), a1p..a3p (√3, ′), a1pp..a3pp (2×2, ″)
        arrows = traitlets.List().tag(sync=True)
        ARROW_KINDS = ("a1", "a2", "a3", "a1p", "a2p", "a3p", "a1pp", "a2pp", "a3pp")

        def add_arrow(self, start, kind):
            """화살표 추가. start = (n₁, n₂) -> 시작점 n₁a₁ + n₂a₂. n₁, n₂ 에 리스트/range 를 주면 모든 조합 (예: (range(-3, 3), 0)), [(n₁, n₂), ...] 도 됨. kind = "a2", "a2'", "a2''" (또는 "a2′", "a2″", "a_2p", "a2pp"), 앞에 "-" 면 반대 방향."""
            k = str(kind).replace(" ", "").replace("_", "").replace("″", "''").replace("′", "'")
            neg = k[:1] in ("-", "−")  # 앞에 - 를 붙이면 반대 방향: "-a2''" = −a₂″
            if neg:
                k = k[1:]
            k = k.replace("''", "pp").replace("'", "p")
            if k not in self.ARROW_KINDS:
                raise ValueError(f"화살표 종류 {kind!r} 를 모릅니다. (−)a1~a3, a1'~a3', a1''~a3'' 중 하나")
            # start: (n₁, n₂). 각 자리에 정수 또는 정수 리스트/range 가능 -> 모든 조합. 또는 [(n₁, n₂), ...] 목록.
            if len(start) and all(isinstance(s, (tuple, list)) and len(s) == 2 for s in start) and not all(
                    isinstance(s, (int, np.integer)) for s in start):
                pairs = [tuple(s) for s in start]
            else:
                n1, n2 = start
                L1 = [n1] if np.ndim(n1) == 0 else list(n1)
                L2 = [n2] if np.ndim(n2) == 0 else list(n2)
                pairs = [(a, b) for a in L1 for b in L2]
            row = max((a.get("row", 0) for a in self.arrows), default=-1) + 1  # 추가할 때마다 새 줄(그룹)
            t = ("-" if neg else "") + k
            self.arrows = [*self.arrows, *({"n": int(a), "m": int(b), "t": t, "on": True, "row": row} for a, b in pairs)]

        def clear_arrows(self):
            self.arrows = []

        def __init__(self, pts, xRng, yRng, size=640, r_dot=0.09, pad=0.15, margin=1.0, lit=None, shape="circle",
                     wsc=None, rot90=False, sel=0.0):
            x0, x1 = xRng[0] - pad, xRng[1] + pad
            y0, y1 = yRng[0] - pad, yRng[1] + pad
            # 회전과 무관한 원본 정보 (rot90 이 바뀌면 여기서 다시 계산)
            self._geom = dict(
                pts=pts, xRng=tuple(map(float, xRng)), yRng=tuple(map(float, yRng)), margin=margin, sel=sel,
                wsc=wsc or {"host": [], "r3": [], "r2": []},
                cfg0={
                    "x0": x0, "x1": x1, "y0": y0, "y1": y1,
                    "xr": list(map(float, xRng)), "yr": list(map(float, yRng)),
                    "W": size, "H": size * (y1 - y0) / (x1 - x0), "r": r_dot,
                },
            )
            super().__init__(
                **self._build(rot90),
                rot90=rot90,
                lit=[list(map(int, nm)) for nm in (lit or [])],
                shape=shape,
                radii={"pt": r_dot, "Se": r_dot, "Ta": r_dot, "In": 0.12},
                **type(self)._sticky,
            )
            self.observe(self._remember, names=list(self._STICKY_KEYS))

        def _remember(self, change):
            type(self)._sticky[change["name"]] = change["new"]

        def _build(self, rot):
            """화면 좌표의 points / cfg / wsc 생성. rot=True 면 모든 좌표를 반시계 90° 회전: (x, y) -> (-y, x).

            프레임은 그대로 두고 내용만 돌림. 회전 후 프레임 안에 오는 격자점 = 프레임을 역회전한 범위 안의 점.
            """
            g = self._geom
            xRng, yRng, margin, sel = g["xRng"], g["yRng"], g["margin"], g["sel"]
            if rot:
                R = lambda x, y: (-float(y), float(x))
                sx, sy = yRng, (-xRng[1], -xRng[0])  # 역회전한 프레임 범위
                inside_pts = lattice_points((sx[0] - sel, sx[1] + sel), (sy[0] - sel, sy[1] + sel))  # pts 와 같은 선택 여유
            else:
                R = lambda x, y: (float(x), float(y))
                sx, sy = xRng, yRng
                inside_pts = g["pts"]
            inside = {(int(n), int(m)) for n, m, _x, _y in inside_pts}
            # 프레임 밖 margin 만큼 더 그릴 여백 점 (프레임에서 잘림, 클릭 불가)
            ghost = [p for p in lattice_points((sx[0] - margin, sx[1] + margin), (sy[0] - margin, sy[1] + margin))
                     if (int(p[0]), int(p[1])) not in inside]

            def to_pt(n, m, x, y, gh):
                X, Y = R(x, y)
                return {"n": int(n), "m": int(m), "x": X, "y": Y, "g": gh}

            cfg = dict(g["cfg0"], a1=list(R(*A1)), a2=list(R(*A2)))
            return dict(
                points=[to_pt(*p, False) for p in inside_pts] + [to_pt(*p, True) for p in ghost],
                cfg=cfg,
                wsc={k: [list(R(*v)) for v in vs] for k, vs in g["wsc"].items()},
                wsc_basis={k: [list(R(*b)) for b in bs] for k, bs in self.WSC_BASIS.items()},
            )

        @traitlets.observe("rot90")
        def _on_rot90(self, change):
            b = self._build(change["new"])
            with self.hold_sync():
                self.points, self.cfg, self.wsc, self.wsc_basis = b["points"], b["cfg"], b["wsc"], b["wsc_basis"]


    return (LatticeGrid,)


@app.cell
def _(
    A1,
    A2,
    LIT_MODES,
    LatticeGrid,
    SEL_MARGIN,
    lattice_points,
    lit_mode_ui,
    mo,
    np,
    offset_ui,
    pts,
    tri_L_ui,
    wigner_seitz,
    xRng,
    yRng,
):
    _mode = LIT_MODES[lit_mode_ui.value]
    _off, _note = offset_ui.value, None
    tri_L = None  # 실제로 쓴 삼각형 크기 (size 가 있는 방식만)
    if _mode.get("size"):  # 삼각형 크기 L: 3n − 1 (n ≥ 1) 로 맞춤
        _L = int(round(tri_L_ui.value))
        _Lv = max(2, 3 * round((_L + 1) / 3) - 1)
        if _Lv != _L:
            _note = f"L = {_L} 은 3n−1 (n ≥ 1) 이 아니어서 L = {_Lv} 로 계산했습니다."
        _off = (*_off, _Lv)
        tri_L = _Lv
    # all_pts (켜기 / DW 범위) = 프레임 점 + 90° 회전 시 보이는 점 (역회전 프레임) 의 합집합.
    # (회전은 위젯 안에서 좌표만 돌리므로, 프레임이 비대칭이면 회전 후 보이는 점이 pts 와 다름)
    _rot_pts = lattice_points((yRng[0] - SEL_MARGIN, yRng[1] + SEL_MARGIN), (-xRng[1] - SEL_MARGIN, -xRng[0] + SEL_MARGIN))
    _seen = {(int(p[0]), int(p[1])) for p in pts}
    all_pts = np.vstack([pts] + [p[None] for p in _rot_pts if (int(p[0]), int(p[1])) not in _seen])
    init_lit = _mode["fn"](all_pts, _off)  # 선택한 방식으로 켜고 시작 (이후 클릭으로 수정 가능)
    # Wigner–Seitz cell: 모두 원점 중심 (무게중심 공유). 켜기 방식과 무관, 위젯 토글로 각각 표시
    wsc_polys = {
        "host": wigner_seitz(A1, A2).tolist(),
        "r3": wigner_seitz(A1 - A2, 2 * A1 + A2).tolist(),  # √3×√3 R30°
        "r2": wigner_seitz(2 * A1, 2 * A2).tolist(),  # 2×2
    }
    grid = mo.ui.anywidget(LatticeGrid(pts, xRng, yRng, lit=init_lit, wsc=wsc_polys, sel=SEL_MARGIN))
    mo.vstack([mo.callout(mo.md(_note), kind="warn"), grid]) if _note else grid
    return all_pts, grid, tri_L


@app.cell(hide_code=True)
def _(SHAPE_OPTS, atom_ui, bond_ui, grid, hollow_ui, r_ui, rot_ui, shape_ui):
    # 표시 옵션을 기존 grid 에 적용 (위젯을 다시 만들지 않으므로 켜진 점 유지)
    grid.shape = SHAPE_OPTS[shape_ui.value][0]
    grid.radii = dict(r_ui.value)
    grid.atom_style = atom_ui.value
    grid.bond_w = bond_ui.value
    grid.show_hollow = hollow_ui.value
    grid.rot90 = rot_ui.value


@app.cell(hide_code=True)
def _(grid, palette):
    # 컬러 팔레트 -> 격자 위젯 색
    grid.colors = dict(palette.value["colors"])


@app.cell(hide_code=True)
def _(
    A1,
    A2,
    LIT_MODES,
    all_pts,
    dw_ui,
    grid,
    kink_ui,
    lattice_points,
    lit_mode_ui,
    np,
    offset_ui,
    tri_L,
    vortex_ui,
):
    # 도메인 벽 (DW) + 킹크 + 볼텍스 표시: 방식의 walls(off) 선분들. 범위 = all_pts (90° 회전해도 보이는 범위 전체). 색 = 그 변에 (가장 가깝게) 수직인 기저 색 (a₁ 빨강, a₂ 초록, a₃ 파랑)
    _BASES = [(A1, "#dc2626"), (A2, "#16a34a"), (-A1 - A2, "#2563eb")]
    _segs = []
    _walls = LIT_MODES[lit_mode_ui.value].get("walls")
    if tri_L is not None and _walls:  # 벽은 항상 계산 (킹크 / 볼텍스가 씀), 그리기만 DW 표시에 따름
        for _p, _q in _walls((*offset_ui.value, tri_L), all_pts):
            _d = (_q[0] - _p[0]) * A1 + (_q[1] - _p[1]) * A2
            _d = _d / np.linalg.norm(_d)
            _col = min(_BASES, key=lambda b: abs(_d @ b[0]) / np.linalg.norm(b[0]))[1]
            _segs.append({"nm": [list(map(float, _p)), list(map(float, _q))], "color": _col})
    grid.dw = _segs if dw_ui.value else []

    # 킹크: 끝점을 정확히 두 벽이 공유하고 두 벽이 평행하지 않은 점. 색 = 세 기저 색 중 그 두 벽에 없는 색
    _ends = {}
    for _s in _segs:
        for _i in (0, 1):
            _v, _w = np.array(_s["nm"][_i]), np.array(_s["nm"][1 - _i])
            _ends.setdefault(tuple(np.round(_v, 6)), []).append((_w - _v, _s["color"]))
    _kinks = []
    if kink_ui.value:
        _cart = lambda v: v[0] * A1 + v[1] * A2
        for _v, _es in _ends.items():
            if len(_es) != 2:
                continue
            _u = [_cart(e) / np.linalg.norm(_cart(e)) for e, _c in _es]
            if abs(_u[0] @ _u[1]) > 0.999:  # 일직선 = 꺾이지 않음
                continue
            _b = _u[0] + _u[1]
            _b = _b / np.linalg.norm(_b)
            _bm = 2 * _b[1] / np.sqrt(3)
            _bn = _b[0] + _bm / 2  # 직교 -> (n, m)
            _left = [c for _a, c in _BASES if c not in {_es[0][1], _es[1][1]}]
            _kinks.append({"nm": [float(_v[0]), float(_v[1])], "tip": [float(_v[0] + _bn), float(_v[1] + _bm)], "color": _left[0] if len(_left) == 1 else "#111827",
                           "half": float(np.arccos(np.clip(_u[0] @ _u[1], -1, 1)) / 2)})
    grid.kinks = _kinks

    # 볼텍스: 끝점을 세 벽이 공유하는 점. 부호 = 둘레 세 도메인의 √3 위상 ((n + m) mod 3) 이 반시계로 0 → 1 → 2 순서면 +1, 반대면 −1.
    # 위상은 각 부채꼴 안쪽 (교점에서 1.5) 근처 격자점에 켜기 방식을 직접 적용해서 읽음 -> 프레임 밖 도메인도 정해짐
    _vort = []
    if vortex_ui.value:
        _fn, _off_full = LIT_MODES[lit_mode_ui.value]["fn"], (*offset_ui.value, tri_L)
        _cand = []
        for _v, _es in _ends.items():
            if len(_es) != 3:
                continue
            _arms = []
            for _e, _c in _es:
                _u = _e[0] * A1 + _e[1] * A2
                _u = _u / np.linalg.norm(_u)
                _m = 2 * _u[1] / np.sqrt(3)
                _arms.append((float(np.arctan2(_u[1], _u[0])), [float(_v[0] + _u[0] + _m / 2), float(_v[1] + _m)], _c))
            _arms.sort(key=lambda a: a[0])
            _vc = _v[0] * A1 + _v[1] * A2
            _samp = []
            for _i in range(3):
                _t0, _t1 = _arms[_i][0], _arms[(_i + 1) % 3][0]
                _t1 = _t1 if _t1 > _t0 else _t1 + 2 * np.pi
                _s = _vc + 1.5 * np.array([np.cos((_t0 + _t1) / 2), np.sin((_t0 + _t1) / 2)])
                _lp = lattice_points((_s[0] - 1.2, _s[0] + 1.2), (_s[1] - 1.2, _s[1] + 1.2))
                _samp.append(_lp[np.linalg.norm(_lp[:, 2:] - _s, axis=1) < 1.2])
            _cand.append((_v, _arms, _samp))
        _allc = [p for _v, _a, _sm in _cand for s in _sm for p in s]
        _on = {(int(n), int(m)) for n, m in _fn(np.array(_allc).reshape(-1, 4), _off_full)} if _allc else set()
        for _v, _arms, _samp in _cand:
            _ph = []  # 반시계 순서의 세 부채꼴 (벽 i 와 i+1 사이) 의 도메인 위상
            for _s in _samp:
                _hit = [(int(p[0]) + int(p[1])) % 3 for p in _s if (int(p[0]), int(p[1])) in _on]
                _ph.append(int(np.bincount(_hit, minlength=3).argmax()) if _hit else None)
            if None in _ph:
                _sign = 0
            else:
                _d = [(_ph[(_i + 1) % 3] - _ph[_i]) % 3 for _i in range(3)]
                _sign = 1 if _d == [1, 1, 1] else -1 if _d == [2, 2, 2] else 0
            _vort.append({"nm": [float(_v[0]), float(_v[1])], "sign": _sign, "arms": [{"tip": p, "color": c} for _t, p, c in _arms]})
    grid.vortices = _vort


@app.cell(hide_code=True)
def _(A1, A2, grid, np):
    # In 원자가 있는 격자점 (클릭할 때마다 이 셀이 다시 실행됨)
    lit_nm = np.array(grid.value["lit"], dtype=int).reshape(-1, 2)
    lit_xy = lit_nm[:, :1] * A1 + lit_nm[:, 1:] * A2
    print(f"In 원자 {len(lit_nm)} 개")
    for (n, m), (x, y) in zip(lit_nm, lit_xy):
        print(f"(n, m) = ({n:+d}, {m:+d})   (x, y) = ({x:+.3f}, {y:+.3f})")


if __name__ == "__main__":
    app.run()
