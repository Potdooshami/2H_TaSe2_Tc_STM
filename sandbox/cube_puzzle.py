import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import anywidget
    import traitlets

    return anywidget, mo, traitlets


@app.cell(hide_code=True)
def _(anywidget, traitlets):
    _CUBE_ESM = r"""
    // ── 3x3 큐브 (CSS 3D). 좌표: x 오른쪽, y 아래, z 화면 밖으로.  면: R=+x L=-x U=-y D=+y F=+z B=-z
    const S = 46;  // 작은 큐브 한 변 (px)
    const COLORS = { U: "#ffffff", D: "#ffd500", F: "#009b48", B: "#0046ad", R: "#b71234", L: "#ff5800" };
    const FACES = [  // [이름, 바깥 법선, 면 배치 변환]
      ["R", [1, 0, 0], "rotateY(90deg)"],
      ["L", [-1, 0, 0], "rotateY(-90deg)"],
      ["U", [0, -1, 0], "rotateX(90deg)"],
      ["D", [0, 1, 0], "rotateX(-90deg)"],
      ["F", [0, 0, 1], ""],
      ["B", [0, 0, -1], "rotateY(180deg)"],
    ];
    // 면 돌리기: [축, 층, 각도(시계방향, 그 면을 바라볼 때)]
    const MOVES = { R: ["x", 1, 90], L: ["x", -1, -90], U: ["y", -1, -90],
                    D: ["y", 1, 90], F: ["z", 1, 90], B: ["z", -1, -90] };
    const AX = { x: 0, y: 1, z: 2 };

    function rot(ax, deg) {
      const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
      if (ax === "x") return [[1, 0, 0], [0, c, -s], [0, s, c]];
      if (ax === "y") return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
      return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
    }
    const mul = (A, B) => A.map(r => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
    const mv = (A, v) => A.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
    const I3 = () => [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const css = (R, p) => `matrix3d(${R[0][0]},${R[1][0]},${R[2][0]},0,${R[0][1]},${R[1][1]},${R[2][1]},0,` +
      `${R[0][2]},${R[1][2]},${R[2][2]},0,${p[0] * S},${p[1] * S},${p[2] * S},1)`;

    function render({ model, el }) {
      const root = document.createElement("div");
      root.className = "cb-root";
      root.tabIndex = 0;
      const bar = document.createElement("div");
      bar.className = "cb-bar";
      const stage = document.createElement("div");
      stage.className = "cb-stage";
      const scene = document.createElement("div");
      scene.className = "cb-scene";
      stage.appendChild(scene);
      const status = document.createElement("div");
      status.className = "cb-status";
      root.append(bar, stage, status);
      el.appendChild(root);

      // 작은 큐브 26개
      const cubies = [];
      for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-1, 0, 1]) {
        if (!x && !y && !z) continue;
        const c = document.createElement("div");
        c.className = "cb-cubie";
        const home = [x, y, z];
        for (const [name, n, tf] of FACES) {
          const f = document.createElement("div");
          f.className = "cb-face";
          f.style.transform = `${tf} translateZ(${S / 2}px)`;
          if (n[0] * x + n[1] * y + n[2] * z === 1) {
            const st = document.createElement("div");
            st.className = "cb-sticker";
            st.style.background = COLORS[name];
            f.appendChild(st);
          }
          c.appendChild(f);
        }
        scene.appendChild(c);
        const cb = { el: c, home, pos: home.slice(), R: I3() };
        c.style.transform = css(cb.R, cb.pos);
        cubies.push(cb);
      }

      // 시점 (드래그로 회전)
      let rx = -28, ry = -38;
      const view = () => scene.style.transform = `rotateX(${rx}deg) rotateY(${ry}deg)`;
      view();
      let drag = null;
      stage.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; stage.setPointerCapture(e.pointerId); });
      stage.addEventListener("pointermove", e => {
        if (!drag) return;
        ry += (e.clientX - drag[0]) * 0.5;
        rx -= (e.clientY - drag[1]) * 0.5;
        drag = [e.clientX, e.clientY];
        view();
      });
      stage.addEventListener("pointerup", () => drag = null);

      // 면 돌리기 (애니메이션 큐)
      let hist = [], queue = [], busy = false, gen = 0;
      const solved = () => cubies.every(c =>
        c.pos.every((v, i) => v === c.home[i]) && c.R.every((r, i) => r.every((v, j) => v === (i === j ? 1 : 0))));
      function sync() {
        const ok = solved();
        status.textContent = `돌린 횟수: ${hist.length}   ${ok ? "✔ 맞춰짐" : "섞인 상태"}`;
        status.classList.toggle("ok", ok);
        model.set("history", hist.slice());
        model.set("solved", ok);
        model.save_changes();
      }
      function next() {
        if (!queue.length) { busy = false; sync(); return; }
        busy = true;
        const [m, dur] = queue.shift();
        const [ax, layer, d0] = MOVES[m[0]];
        const deg = m.endsWith("'") ? -d0 : d0;
        const k = AX[ax], my = gen;
        const sel = cubies.filter(c => c.pos[k] === layer);
        const t0 = performance.now();
        function frame(now) {
          if (my !== gen) return;
          const f = Math.min(1, (now - t0) / dur);
          const e = f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
          const Q = rot(ax, deg * e);
          for (const c of sel) c.el.style.transform = css(mul(Q, c.R), mv(Q, c.pos));
          if (f < 1) { requestAnimationFrame(frame); return; }
          const Qi = rot(ax, deg).map(r => r.map(Math.round));
          for (const c of sel) {
            c.R = mul(Qi, c.R).map(r => r.map(Math.round));
            c.pos = mv(Qi, c.pos).map(Math.round);
            c.el.style.transform = css(c.R, c.pos);
          }
          hist.push(m);
          next();
        }
        // 탭이 안 보일 때는 requestAnimationFrame 이 멈추므로 애니메이션 없이 바로 적용
        if (document.hidden) frame(t0 + dur); else requestAnimationFrame(frame);
      }
      const turn = (m, dur = 220) => { queue.push([m, dur]); if (!busy) next(); };

      function scramble() {
        let prev = "";
        for (let i = 0; i < 20; i++) {
          let f;
          do { f = "UDRLFB"[Math.floor(Math.random() * 6)]; } while (f === prev);
          prev = f;
          turn(f + (Math.random() < 0.5 ? "'" : ""), 90);
        }
      }
      function reset() {
        gen++; queue = []; busy = false; hist = [];
        for (const c of cubies) { c.pos = c.home.slice(); c.R = I3(); c.el.style.transform = css(c.R, c.pos); }
        sync();
      }

      // 버튼
      const btn = (label, fn, cls = "") => {
        const b = document.createElement("button");
        b.textContent = label;
        if (cls) b.className = cls;
        b.addEventListener("click", () => { fn(); root.focus(); });
        bar.appendChild(b);
      };
      for (const f of "UDRLFB") { btn(f, () => turn(f)); btn(f + "'", () => turn(f + "'"), "prime"); }
      btn("섞기", scramble, "act");
      btn("초기화", reset, "act");

      // 키보드: u d r l f b  (Shift = 반대 방향)
      root.addEventListener("keydown", e => {
        const f = e.key.toUpperCase();
        if (f.length === 1 && "UDRLFB".includes(f)) { e.preventDefault(); turn(f + (e.shiftKey ? "'" : "")); }
      });

      sync();
      return () => { gen++; };
    }
    export default { render };
    """

    _CUBE_CSS = """
    .cb-root { font-family: sans-serif; background: #f8fafc; color: #111; border-radius: 10px;
               padding: 8px; outline: none; user-select: none; }
    .cb-root:focus { box-shadow: 0 0 0 2px #93c5fd; }
    .cb-bar { display: flex; flex-wrap: wrap; gap: 4px; }
    .cb-bar button { min-width: 34px; padding: 3px 8px; font-size: 13px; font-family: monospace;
                     border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; cursor: pointer; }
    .cb-bar button.prime { margin-right: 6px; color: #475569; }
    .cb-bar button.act { font-family: sans-serif; background: #eff6ff; border-color: #93c5fd; color: #1e40af; }
    .cb-bar button:hover { background: #f1f5f9; }
    .cb-stage { height: 320px; perspective: 900px; display: flex; align-items: center;
                justify-content: center; cursor: grab; touch-action: none; }
    .cb-stage:active { cursor: grabbing; }
    .cb-scene, .cb-cubie { position: relative; width: 0; height: 0; transform-style: preserve-3d; }
    .cb-cubie { position: absolute; }
    .cb-face { position: absolute; width: 46px; height: 46px; left: -23px; top: -23px;
               background: #111; backface-visibility: hidden; }
    .cb-sticker { position: absolute; inset: 3px; border-radius: 6px; }
    .cb-status { font-size: 13px; color: #64748b; padding: 2px 4px; }
    .cb-status.ok { color: #15803d; }
    """

    
    class CubeWidget(anywidget.AnyWidget):
        """3x3 큐브. 드래그 = 시점 회전, 버튼/키보드(u d r l f b, Shift = 반대) = 면 돌리기.

        history : 지금까지 돌린 기호 목록 (예: ["R", "U'", ...])
        solved  : 맞춰진 상태인지
        """

        _esm = _CUBE_ESM
        _css = _CUBE_CSS
        history = traitlets.List().tag(sync=True)
        solved = traitlets.Bool(True).tag(sync=True)
    return (CubeWidget,)


@app.cell
def _(CubeWidget, mo):
    cube = mo.ui.anywidget(CubeWidget())
    mo.vstack([mo.md("## 큐브 돌리기\n드래그 = 시점 회전 · 버튼 또는 위젯 클릭 후 `u d r l f b` (Shift = 반대 방향)"), cube])
    return (cube,)


if __name__ == "__main__":
    app.run()
