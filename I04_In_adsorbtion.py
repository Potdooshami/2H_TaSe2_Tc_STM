import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import anywidget
    import traitlets

    return anywidget, mo, np, traitlets


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 삼각 격자 인터랙티브 그리드

    기저 $\mathbf{a}_1 = (1, 0)$, $\mathbf{a}_2 = (-\tfrac12, \tfrac{\sqrt3}{2})$ (|a1| = |a2| = 1, 사이각 120°).
    격자점 $\mathbf{r} = n\,\mathbf{a}_1 + m\,\mathbf{a}_2$ 중 `xRng`, `yRng` 안에 들어가는 것을 모두 그린다.
    점을 클릭하면 불이 켜지고, 다시 클릭하면 꺼진다.
    """)


@app.cell
def _(mo):
    # 표시 범위 (직교 좌표, 격자상수 단위): 숫자 직접 입력 (min, max)
    xMin_ui = mo.ui.number(value=-2.0, step=0.5, label="min")
    xMax_ui = mo.ui.number(value=2.0, step=0.5, label="max")
    yMin_ui = mo.ui.number(value=-2.0, step=0.5, label="min")
    yMax_ui = mo.ui.number(value=2.0, step=0.5, label="max")
    mo.vstack([
        mo.hstack([mo.md("**xRng**"), xMin_ui, xMax_ui], justify="start", gap=1),
        mo.hstack([mo.md("**yRng**"), yMin_ui, yMax_ui], justify="start", gap=1),
    ])
    return xMax_ui, xMin_ui, yMax_ui, yMin_ui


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
    rot_ui = mo.ui.switch(value=True, label="90° 회전")  # 내용 전체를 반시계 90° 회전
    hollow_ui = mo.ui.switch(value=False, label="hollow 점선")  # 격자점 = 육각형 중심일 때만 보임

    return SHAPE_OPTS, atom_ui, bond_ui, hollow_ui, r_ui, rot_ui, shape_ui


@app.cell(hide_code=True)
def _(SHAPE_OPTS, atom_ui, bond_ui, hollow_ui, mo, r_ui, rot_ui, shape_ui):
    # 표시 옵션 한 줄: 현재 모양의 원자 종에 해당하는 r 슬라이더만 보임
    _species = SHAPE_OPTS[shape_ui.value][1]
    _items = [shape_ui, *[r_ui[s] for s in _species + ["In"]], bond_ui, atom_ui, rot_ui]
    if SHAPE_OPTS[shape_ui.value][0] == "hc_H":
        _items.append(hollow_ui)
    mo.hstack([x.style({"white-space": "nowrap"}) for x in _items], justify="start", align="center", gap=1.5, wrap=True)


@app.cell
def _(A1, A2, mo):
    # ── 점 켜기 방식 (lit mode) ─────────────────────────────────────────
    # 규칙: 방식 하나 = LIT_MODES 항목 하나 (dict).
    #   fn(pts, off) : 처음에 켤 점 [[n, m], ...]   (pts 열 = (n, m, x, y), off = (dn, dm) 평행이동)
    #   offsets      : 고를 수 있는 offset {표시 이름: (dn, dm)}   (1개뿐이면 선택기 숨김)
    #   basis        : 초격자 기저 (b1, b2) -> 초격자 Wigner–Seitz cell 표시용 (없으면 None)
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


    NO_OFFSET = {"0": (0, 0)}
    LIT_MODES = {
        "수동 (클릭)": dict(fn=lit_manual, offsets=NO_OFFSET, basis=None),
        "전부 켜기": dict(fn=lit_all, offsets=NO_OFFSET, basis=None),
        # 2×2: n, m 모두 짝수. 기저 2a1, 2a2. 도메인(offset) 4개
        "2×2 초격자": dict(
            fn=superlattice(lambda n, m: n % 2 == 0 and m % 2 == 0),
            offsets={"0": (0, 0), "a₁": (1, 0), "a₂": (0, 1), "a₁+a₂": (1, 1)},
            basis=(2 * A1, 2 * A2),
        ),
        # √3×√3 R30°: n + m 이 3의 배수. 기저 a1 - a2, 2a1 + a2 (길이 √3, 30° 회전). 도메인 3개
        "√3×√3 초격자": dict(
            fn=superlattice(lambda n, m: (n + m) % 3 == 0),
            offsets={"0": (0, 0), "a₁": (1, 0), "2a₁": (2, 0)},
            basis=(A1 - A2, 2 * A1 + A2),
        ),
    }

    lit_mode_ui = mo.ui.dropdown(
        options=list(LIT_MODES), value="2×2 초격자", label="켜기 방식",
    )
    return LIT_MODES, lit_mode_ui


@app.cell(hide_code=True)
def _(LIT_MODES, lit_mode_ui, mo):
    # 초격자 offset (도메인) 선택: 방식에 offset 이 2개 이상일 때만 보임
    _offs = LIT_MODES[lit_mode_ui.value]["offsets"]
    offset_ui = mo.ui.dropdown(options=_offs, value=next(iter(_offs)), label="offset")
    mo.hstack([lit_mode_ui, offset_ui] if len(_offs) > 1 else [lit_mode_ui], justify="start", gap=1)
    return (offset_ui,)


@app.cell(hide_code=True)
def _(xMax_ui, xMin_ui, yMax_ui, yMin_ui):
    xRng = tuple(sorted((xMin_ui.value, xMax_ui.value)))  # min > max 로 넣어도 순서 정리
    yRng = tuple(sorted((yMin_ui.value, yMax_ui.value)))
    return xRng, yRng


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
    pts = lattice_points(xRng, yRng)
    print(f"격자점 {len(pts)} 개")
    return (pts,)


@app.cell(hide_code=True)
def _(A1, A2, anywidget, lattice_points, traitlets):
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
      // 기저 보이기/숨기기 알약 토글
      const pill = document.createElement("button");
      pill.className = "lg-pill";
      pill.innerHTML = '<span class="lg-knob"></span><span>기저 a₁, a₂</span>';
      pill.addEventListener("click", () => {
        model.set("show_basis", !model.get("show_basis"));
        model.save_changes();
      });
      // 격자선(최근접 결합선) 보이기/숨기기 알약 토글
      const bpill = document.createElement("button");
      bpill.className = "lg-pill";
      bpill.innerHTML = '<span class="lg-knob"></span><span>격자선</span>';
      bpill.addEventListener("click", () => {
        model.set("show_bonds", !model.get("show_bonds"));
        model.save_changes();
      });
      // Wigner–Seitz cell 토글 (host / 초격자 각각)
      function mkPill(label, trait) {
        const b = document.createElement("button");
        b.className = "lg-pill";
        b.innerHTML = `<span class="lg-knob"></span><span>${label}</span>`;
        b.addEventListener("click", () => { model.set(trait, !model.get(trait)); model.save_changes(); });
        return b;
      }
      const whpill = mkPill("WSC host", "show_wsc_host");
      const wspill = mkPill("WSC 초격자", "show_wsc_super");
      bar.append(cnt, clr, pill, bpill, whpill, wspill);
      // 호버 정보 전용 줄: 높이 고정 + 비었을 때 플레이스홀더 -> 호버해도 아래 그림이 밀리지 않음
      const hovLine = document.createElement("div");
      hovLine.className = "lg-hovline";
      hovLine.append(hov);
      // 토글 바로 아래 줄: 시각화 요소별 세부 핸들. 해당 토글이 켜져 있을 때만 보임 (점진적 공개)
      const bar3 = document.createElement("div");
      bar3.className = "lg-bar lg-sub";
      function mkRange(label, trait) {
        const wrap = document.createElement("span");
        wrap.className = "lg-rng";
        const lab = document.createElement("span");
        lab.textContent = label;
        const inp = document.createElement("input");
        Object.assign(inp, { type: "range", min: 0.002, max: 0.1, step: 0.001 });
        inp.className = "lg-range";
        const val = document.createElement("span");
        val.className = "lg-hover";
        inp.addEventListener("input", () => { model.set(trait, +inp.value); model.save_changes(); });
        wrap.append(lab, inp, val);
        return { wrap, sync: () => { const v = +model.get(trait); inp.value = v; val.textContent = v.toFixed(3); } };
      }
      const rBasis = mkRange("기저 두께", "basis_w");  // 기저 토글에 종속
      const rWsc = mkRange("WSC 두께", "wsc_w");      // WSC host / 초격자 토글에 종속
      bar3.append(rBasis.wrap, rWsc.wrap);
      function syncSub() {
        rBasis.sync();
        rWsc.sync();
        const b = model.get("show_basis"), w = model.get("show_wsc_host") || model.get("show_wsc_super");
        rBasis.wrap.style.display = b ? "" : "none";
        rWsc.wrap.style.display = w ? "" : "none";
        bar3.style.display = b || w ? "" : "none";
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
      root.append(bar, bar3, hovLine, bar2, svg, foot);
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
        const f = mk("filter", { id: uid + "glow", x: "-100%", y: "-100%", width: "300%", height: "300%" }, defs);
        mk("feGaussianBlur", { stdDeviation: 0.06, result: "b" }, f);
        const mg = mk("feMerge", {}, f);
        mk("feMergeNode", { in: "b" }, mg);
        mk("feMergeNode", { in: "SourceGraphic" }, mg);
        for (const [id, col] of [["ar1", "#dc2626"], ["ar2", "#2563eb"]]) {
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
        for (const k of ["host", "super"]) {
          const ww = model.get("wsc_w");  // WSC 선 두께 (격자상수 단위)
          wscG[k] = mk("g", { class: "lg-wsc " + k, "pointer-events": "none", "stroke-width": ww }, content);
          if (W[k] && W[k].length)
            mk("polygon", { points: W[k].map(([x, y]) => `${x},${-y}`).join(" ") }, wscG[k]);  // host, 초격자 모두 실선
        }

        // 기저 벡터
        basisG = mk("g", { class: "lg-basis", "pointer-events": "none" }, content);  // 클릭은 아래 격자점으로 통과
        for (const [v, col, id, lab] of [[C.a1, "#dc2626", "ar1", "a₁"], [C.a2, "#2563eb", "ar2", "a₂"]]) {
          mk("line", { x1: 0, y1: 0, x2: v[0], y2: -v[1], stroke: col, "stroke-width": model.get("basis_w"),
            "marker-end": `url(#${uid + id})` }, basisG);
          const t = mk("text", { x: v[0] * 1.12, y: -v[1] * 1.12 + 0.05, fill: col,
            "font-size": 0.22, "text-anchor": "middle" }, basisG);
          t.textContent = lab;
        }

        // 격자점
        const inG = mk("g", { class: "lg-Ins" }, content);  // In 원자 그룹 (기판 원자 위로 옮김)
        for (const p of P) {
          const c = mk("g", { class: p.g ? "lg-site lg-ghost" : "lg-site",
            transform: `translate(${p.x},${-p.y})` }, content);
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
        for (const e of content.querySelectorAll(".lg-Se, .lg-Ta, .lg-In, .lg-site > circle:not(.lg-H)")) {
          const h = e.cloneNode(false);
          h.setAttribute("class", "lg-hl");
          e.after(h);
        }
        content.appendChild(inG);  // z-order: 결합선 < 기판 원자(Se, Ta) < In < WSC < 기저
        for (const k of ["host", "super"]) content.appendChild(wscG[k]);  // WSC (클릭은 통과)
        content.appendChild(basisG);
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
        cnt.textContent = `In 원자: ${lit.size}`;
      }

      function showBonds() {
        const on = model.get("show_bonds");
        bpill.classList.toggle("on", on);
        bpill.setAttribute("aria-pressed", on);
        if (bondsG) bondsG.style.display = on ? "" : "none";
      }

      function showWsc() {
        const hasSup = ((model.get("wsc") || {}).super || []).length > 0;
        wspill.style.display = hasSup ? "" : "none";  // 초격자가 없으면 토글 숨김
        for (const [k, b, t] of [["host", whpill, "show_wsc_host"], ["super", wspill, "show_wsc_super"]]) {
          const on = model.get(t);
          b.classList.toggle("on", on);
          b.setAttribute("aria-pressed", on);
          if (wscG[k]) wscG[k].style.display = on ? "" : "none";
        }
      }

      function showBasis() {
        const on = model.get("show_basis");
        pill.classList.toggle("on", on);
        pill.setAttribute("aria-pressed", on);
        if (basisG) basisG.style.display = on ? "" : "none";
      }

      clr.addEventListener("click", () => { model.set("lit", []); model.save_changes(); });
      model.on("change:lit", paint);
      model.on("change:show_basis", showBasis);
      model.on("change:show_bonds", showBonds);
      model.on("change:show_wsc_host", showWsc);
      model.on("change:show_wsc_super", showWsc);
      model.on("change:wsc", draw);
      model.on("change:radii", draw);
      model.on("change:atom_style", show3d);
      model.on("change:bond_w", draw);
      model.on("change:wsc_w", draw);
      model.on("change:basis_w", draw);
      for (const t of ["show_basis", "show_wsc_host", "show_wsc_super", "basis_w", "wsc_w"]) model.on("change:" + t, syncSub);
      model.on("change:show_hollow", showHollow);
      model.on("change:points", draw);
      model.on("change:cfg", draw);
      model.on("change:shape", draw);
      draw();
      showBasis();
      syncSub();
      return () => {
        model.off("change:lit", paint);
        model.off("change:show_basis", showBasis);
        model.off("change:show_bonds", showBonds);
        model.off("change:show_wsc_host", showWsc);
        model.off("change:show_wsc_super", showWsc);
        model.off("change:wsc", draw);
        model.off("change:radii", draw);
        model.off("change:atom_style", show3d);
        model.off("change:bond_w", draw);
        model.off("change:wsc_w", draw);
        model.off("change:basis_w", draw);
        for (const t of ["show_basis", "show_wsc_host", "show_wsc_super", "basis_w", "wsc_w"]) model.off("change:" + t, syncSub);
        model.off("change:show_hollow", showHollow);
        model.off("change:points", draw);
        model.off("change:cfg", draw);
        model.off("change:shape", draw);
      };
    }
    export default { render };
    """

    _CSS = """
    .lg-root { font-family: sans-serif; background: #fff; color: #111; }
    .lg-root svg { display: block; }
    .lg-bar { padding: 6px 4px; font-size: 13px; display: flex; gap: 10px; align-items: center; }
    .lg-pill { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px 3px 3px;
               border: 1px solid #d1d5db; border-radius: 999px; background: #f3f4f6;
               color: #6b7280; font-size: 12px; cursor: pointer; transition: all .15s; }
    .lg-pill .lg-knob { width: 14px; height: 14px; border-radius: 50%; background: #9ca3af;
                        transition: all .15s; }
    .lg-pill.on { background: #eff6ff; border-color: #93c5fd; color: #1e40af; }
    .lg-pill.on .lg-knob { background: #2563eb; }
    .lg-hover { color: #666; font-family: monospace; font-size: 12px; }
    .lg-hovline { height: 20px; line-height: 20px; padding: 0 4px; overflow: hidden; white-space: nowrap; }
    .lg-hovline .lg-hover:empty::before { content: "격자점 위에 마우스를 올리면 (n, m), (x, y) 표시"; color: #bbb;
                                          font-family: sans-serif; }
    .lg-site { fill: #c9ced6; stroke: #6b7280; stroke-width: 1px;
               vector-effect: non-scaling-stroke; cursor: pointer; transition: fill .15s; }
    .lg-site * { vector-effect: non-scaling-stroke; }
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
    .lg-wsc.host polygon { fill: rgba(16, 185, 129, .12); stroke: #059669; }
    .lg-wsc.super polygon { fill: rgba(147, 51, 234, .08); stroke: #9333ea; }
    .lg-In { display: none; cursor: pointer; vector-effect: non-scaling-stroke; fill: #a67573; stroke: #6b4442; stroke-width: 1px; }
    .lg-In.on { display: inline; }
    .lg-dot.lg-In { background: #a67573; border-color: #6b4442; }
    """


    class LatticeGrid(anywidget.AnyWidget):
        """클릭하면 In 원자가 얹히는 삼각 격자. lit = In 이 있는 격자점 [[n, m], ...] (Python 과 동기화)."""

        _esm = _ESM
        _css = _CSS
        points = traitlets.List().tag(sync=True)
        cfg = traitlets.Dict().tag(sync=True)
        lit = traitlets.List().tag(sync=True)
        show_basis = traitlets.Bool(True).tag(sync=True)
        show_bonds = traitlets.Bool(True).tag(sync=True)  # 삼각 격자선 표시
        shape = traitlets.Unicode("circle").tag(sync=True)  # 점 모양 (JS SHAPES 의 키)
        wsc = traitlets.Dict().tag(sync=True)  # Wigner–Seitz cell 꼭짓점 {"host": [[x, y], ...], "super": [...]}
        show_wsc_host = traitlets.Bool(True).tag(sync=True)
        show_wsc_super = traitlets.Bool(True).tag(sync=True)
        atom_style = traitlets.Unicode("flat").tag(sync=True)  # 원자 렌더링: flat | 3d (결합선도 원통) | glass
        bond_w = traitlets.Float(0.025).tag(sync=True)  # 결합선 두께 (격자상수 단위)
        wsc_w = traitlets.Float(0.015).tag(sync=True)  # WSC 선 두께 (격자상수 단위, 위젯 안 핸들)
        basis_w = traitlets.Float(0.02).tag(sync=True)  # 기저 화살표 두께 (격자상수 단위, 위젯 안 핸들)
        # 위젯을 새로 만들어도 (켜기 방식/offset 변경 등) 유지할 값: 마지막 값을 클래스 공용 저장소에 기억
        _STICKY_KEYS = ("show_basis", "show_bonds", "show_wsc_host", "show_wsc_super", "basis_w", "wsc_w")
        _sticky = {}
        show_hollow = traitlets.Bool(True).tag(sync=True)  # hollow 자리 점선 표식
        radii = traitlets.Dict().tag(sync=True)  # 원자 종별 반지름 {"pt": 일반 점, "Se": .., "Ta": ..}, 위젯 슬라이더로 조절

        rot90 = traitlets.Bool(False).tag(sync=True)  # 이미지 90° 회전 (반시계). 바꾸면 Python 이 좌표를 다시 계산

        def __init__(self, pts, xRng, yRng, size=640, r_dot=0.09, pad=0.15, margin=1.0, lit=None, shape="circle",
                     wsc=None, rot90=False):
            x0, x1 = xRng[0] - pad, xRng[1] + pad
            y0, y1 = yRng[0] - pad, yRng[1] + pad
            # 회전과 무관한 원본 정보 (rot90 이 바뀌면 여기서 다시 계산)
            self._geom = dict(
                pts=pts, xRng=tuple(map(float, xRng)), yRng=tuple(map(float, yRng)), margin=margin,
                wsc=wsc or {"host": [], "super": []},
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
            xRng, yRng, margin = g["xRng"], g["yRng"], g["margin"]
            if rot:
                R = lambda x, y: (-float(y), float(x))
                sx, sy = yRng, (-xRng[1], -xRng[0])  # 역회전한 프레임 범위
                inside_pts = lattice_points(sx, sy)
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
            )

        @traitlets.observe("rot90")
        def _on_rot90(self, change):
            b = self._build(change["new"])
            with self.hold_sync():
                self.points, self.cfg, self.wsc = b["points"], b["cfg"], b["wsc"]


    return (LatticeGrid,)


@app.cell
def _(
    A1,
    A2,
    LIT_MODES,
    LatticeGrid,
    lit_mode_ui,
    mo,
    offset_ui,
    pts,
    wigner_seitz,
    xRng,
    yRng,
):
    _mode = LIT_MODES[lit_mode_ui.value]
    _dn, _dm = offset_ui.value
    init_lit = _mode["fn"](pts, (_dn, _dm))  # 선택한 방식으로 켜고 시작 (이후 클릭으로 수정 가능)
    # Wigner–Seitz cell: host, 초격자 모두 원점 중심 (무게중심 공유, offset 과 무관)
    wsc_polys = {
        "host": wigner_seitz(A1, A2).tolist(),
        "super": [] if _mode["basis"] is None
        else wigner_seitz(*_mode["basis"]).tolist(),
    }
    grid = mo.ui.anywidget(LatticeGrid(pts, xRng, yRng, lit=init_lit, wsc=wsc_polys))
    grid
    return (grid,)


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
def _(A1, A2, grid, np):
    # In 원자가 있는 격자점 (클릭할 때마다 이 셀이 다시 실행됨)
    lit_nm = np.array(grid.value["lit"], dtype=int).reshape(-1, 2)
    lit_xy = lit_nm[:, :1] * A1 + lit_nm[:, 1:] * A2
    print(f"In 원자 {len(lit_nm)} 개")
    for (n, m), (x, y) in zip(lit_nm, lit_xy):
        print(f"(n, m) = ({n:+d}, {m:+d})   (x, y) = ({x:+.3f}, {y:+.3f})")


if __name__ == "__main__":
    app.run()
