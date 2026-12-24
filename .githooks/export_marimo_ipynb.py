"""marimo 노트북(.py)을 Jupyter 노트북(.ipynb)으로 내보낸다 (GitHub 에서 결과를 보기 위함).

사용:
    python .githooks/export_marimo_ipynb.py            # 스테이징된 marimo 노트북만 (pre-commit 훅이 부름)
    python .githooks/export_marimo_ipynb.py --all      # 저장소의 모든 marimo 노트북
    python .githooks/export_marimo_ipynb.py I05_order_parameter_space.py ...

결과는 ipynb/<상대경로>.ipynb 에 저장되고, 훅 모드에서는 git add 까지 한다.
노트북을 실제로 실행해서 출력(그림)을 넣는다(--include-outputs). 실행이 실패하거나
너무 오래 걸리면 코드만 담은 ipynb 로 대신 저장한다.
환경변수 SKIP_IPYNB=1 이면 아무것도 하지 않는다.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "ipynb"
TIMEOUT_S = 600  # 노트북 하나당 실행 제한 시간


def marimo_exe() -> list[str]:
    exe = ROOT / "2Hvenv" / "Scripts" / "marimo.exe"
    if exe.exists():
        return [str(exe)]
    return [sys.executable, "-m", "marimo"]


def is_marimo_notebook(path: Path) -> bool:
    try:
        head = path.read_text(encoding="utf-8", errors="ignore")[:4000]
    except OSError:
        return False
    # 줄 맨 앞의 실제 코드만 본다 (문자열 안의 "import marimo" 는 무시)
    return bool(re.search(r"^import marimo\b", head, re.M)
                and re.search(r"^app = marimo\.App\(", head, re.M))


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", check=True,
    ).stdout


def staged_notebooks() -> list[Path]:
    names = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "--", "*.py").split("\n")
    return [ROOT / n for n in names if n and is_marimo_notebook(ROOT / n)]


def all_notebooks() -> list[Path]:
    names = git("ls-files", "--", "*.py").split("\n")
    return [ROOT / n for n in names if n and is_marimo_notebook(ROOT / n)]


def export(nb: Path) -> Path:
    rel = nb.relative_to(ROOT)
    out = (OUT_DIR / rel).with_suffix(".ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    base = [*marimo_exe(), "export", "ipynb", str(rel), "-o", str(out), "-f"]
    print(f"[ipynb] {rel} -> {out.relative_to(ROOT)} (실행 중...)", flush=True)
    try:
        r = subprocess.run(base + ["--include-outputs"], cwd=ROOT, env=env,
                           capture_output=True, timeout=TIMEOUT_S)
        ok = r.returncode == 0 and out.exists()
    except subprocess.TimeoutExpired:
        ok = False
        print(f"[ipynb]   {TIMEOUT_S}s 초과", flush=True)
    if not ok:
        print("[ipynb]   출력 포함 실패 -> 코드만 내보냄", flush=True)
        r = subprocess.run(base + ["--no-include-outputs"], cwd=ROOT, env=env,
                           capture_output=True)
        if r.returncode != 0 or not out.exists():
            print(f"[ipynb]   내보내기 실패 -> {rel} 건너뜀", flush=True)
            return None
    size_mb = out.stat().st_size / 1e6
    if size_mb > 20:
        print(f"[ipynb]   주의: {size_mb:.1f} MB (GitHub 미리보기가 안 될 수 있음)", flush=True)
    return out


def main() -> int:
    if os.environ.get("SKIP_IPYNB") == "1":
        return 0
    args = sys.argv[1:]
    hook_mode = not args
    if args == ["--all"]:
        notebooks = all_notebooks()
    elif args:
        notebooks = [(ROOT / a).resolve() for a in args]
    else:
        notebooks = staged_notebooks()
    outs = [o for o in (export(nb) for nb in notebooks) if o is not None]
    if hook_mode and outs:
        git("add", "--", *[str(o.relative_to(ROOT)) for o in outs])
    return 0


if __name__ == "__main__":
    sys.exit(main())
