"""범용 셀 복합체 (cell complex) 와 정수 사슬 (chain).

인코딩 (a)
    cells[n]    : n-셀 라벨 목록. 이 순서가 Cₙ = Z^{|Cₙ|} 의 기저 순서다.
    boundary[n] : 경계 행렬 Dₙ (int64), 모양 (|C_{n-1}|, |C_n|), n ≥ 1.

- 라벨은 자연어 문자열 (한국어 가능). 입력과 출력은 라벨로, 계산은 행렬/벡터로 한다.
- n-사슬은 Cₙ 의 원소, 즉 기저 위의 정수 계수 벡터다. 경계는 ∂c = Dₙ @ c.
- 셀을 추가할 때마다 경계가 올바른지 검사한다.
    · 경계에 나온 셀이 존재하고 차원이 n-1 이다.
    · 계수가 정수다.
    · n = 1 : 증강 조건 ε∂₁ = 0 (계수 합 = 0).
    · n ≥ 2 : ∂ₙ₋₁ ∂ₙ = 0.
  새 셀은 위 차원 행렬에 0 행으로만 들어가므로, 모든 추가 뒤에도 ∂∂ = 0 이 유지된다.
- 여기서 하는 검사는 "사슬 복합체로서 올바른가" 까지다. 기하적 실현 가능성은 보지 않는다.

자기동형 (automorphism)
    사슬 수준의 정의를 쓴다. 각 차원 n 마다 셀의 부호 있는 순열 Pₙ (σ ↦ ε_σ·φ(σ)) 을 잡고,
        Dₙ Pₙ = Pₙ₋₁ Dₙ   (모든 n)
    을 만족하면 자기동형이다. 0-셀의 부호는 +1 로 둔다 (증강 ε 를 보존, 꼭짓점은 꼭짓점으로).
    경계가 0 인 셀이 위 차원과도 이어져 있지 않으면 그 셀의 방향만 뒤집는 것도 하나로 센다.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np

__all__ = ["CellComplex", "Chain"]


def _is_int(x) -> bool:
    return isinstance(x, Integral) and not isinstance(x, bool)


class Chain:
    """Cₙ = Z^{|Cₙ|} 의 원소. 정수 계수 벡터와 소속 복합체, 차원을 가진다."""

    __slots__ = ("complex", "dim", "_vec")
    __hash__ = None  # 값이 바뀔 수 있는 객체처럼 다룬다 (== 를 정의했으므로)

    def __init__(self, complex: "CellComplex", dim: int, vec):
        self.complex = complex
        self.dim = int(dim)
        v = np.asarray(vec)
        if v.size and not np.issubdtype(v.dtype, np.integer):
            raise ValueError(f"사슬 계수는 정수여야 합니다 (받은 dtype: {v.dtype}).")
        self._vec = v.astype(np.int64).reshape(-1)
        if len(self._vec) > complex.size(self.dim):
            raise ValueError("사슬 벡터가 기저보다 깁니다.")

    # 기저가 뒤에 늘어났을 수 있으므로 현재 기저 길이에 맞춰 0 을 채운다.
    @property
    def vec(self) -> np.ndarray:
        n = self.complex.size(self.dim)
        v = self._vec
        if len(v) < n:
            v = np.concatenate([v, np.zeros(n - len(v), dtype=np.int64)])
        return v.copy()

    # ---- 계수 읽기 ----
    def __getitem__(self, label: str) -> int:
        d, i = self.complex._locate(label)
        if d != self.dim:
            raise KeyError(f"'{label}' 은 {d}-셀이라 {self.dim}-사슬의 기저가 아닙니다.")
        return int(self._vec[i]) if i < len(self._vec) else 0

    def coeffs(self) -> dict[str, int]:
        """0 이 아닌 항만 {라벨: 계수} 로."""
        labels = self.complex.cells.get(self.dim, [])
        return {labels[i]: int(a) for i, a in enumerate(self._vec) if a != 0}

    # ---- Z-모듈 연산 ----
    def _check_same(self, other: "Chain"):
        if not isinstance(other, Chain):
            raise TypeError("사슬끼리만 더하거나 뺄 수 있습니다.")
        if other.complex is not self.complex:
            raise ValueError("서로 다른 복합체의 사슬입니다.")
        if other.dim != self.dim:
            raise ValueError(f"차원이 다른 사슬끼리 연산할 수 없습니다 ({self.dim} vs {other.dim}).")

    def __add__(self, other):
        self._check_same(other)
        return Chain(self.complex, self.dim, self.vec + other.vec)

    def __sub__(self, other):
        self._check_same(other)
        return Chain(self.complex, self.dim, self.vec - other.vec)

    def __neg__(self):
        return Chain(self.complex, self.dim, -self.vec)

    def __pos__(self):
        return self

    def __mul__(self, k):
        if not _is_int(k):
            raise TypeError(f"Z-모듈이므로 정수 배만 가능합니다 (받은 값: {k!r}).")
        return Chain(self.complex, self.dim, int(k) * self.vec)

    __rmul__ = __mul__

    def __eq__(self, other):
        if _is_int(other) and other == 0:  # c == 0 허용
            return not self
        if not isinstance(other, Chain):
            return NotImplemented
        return (
            other.complex is self.complex
            and other.dim == self.dim
            and np.array_equal(self.vec, other.vec)
        )

    def __bool__(self):
        return bool(np.any(self._vec))

    # ---- 경계 ----
    def boundary(self) -> "Chain":
        """∂c = Dₙ @ c. 0-사슬의 경계는 (-1)차원 영사슬."""
        return self.complex.boundary_op(self)

    # ---- 표시 ----
    def __repr__(self):
        terms = list(self.coeffs().items())
        if not terms:
            return "0"
        out = []
        for k, (label, a) in enumerate(terms):
            sign = "−" if a < 0 else "+"
            mag = abs(a)
            body = f"[{label}]" if mag == 1 else f"{mag}·[{label}]"
            if k == 0:
                out.append(("−" if a < 0 else "") + body)
            else:
                out.append(f" {sign} {body}")
        return "".join(out)


class CellComplex:
    """라벨이 붙은 셀과 정수 경계 행렬로 이루어진 셀 복합체."""

    def __init__(self):
        self.cells: dict[int, list[str]] = {}
        self.boundary: dict[int, np.ndarray] = {}
        self._index: dict[str, tuple[int, int]] = {}
        self._desc: dict[str, str] = {}

    # ---- 기본 정보 ----
    def size(self, n: int) -> int:
        return len(self.cells.get(n, []))

    @property
    def dim(self) -> int:
        """최고 차원. 셀이 없으면 -1."""
        return max((n for n, c in self.cells.items() if c), default=-1)

    def _locate(self, label: str) -> tuple[int, int]:
        try:
            return self._index[label]
        except KeyError:
            raise KeyError(f"'{label}' 이라는 셀이 없습니다.") from None

    def dim_of(self, label: str) -> int:
        return self._locate(label)[0]

    def label_of(self, n: int, i: int) -> str:
        return self.cells[n][i]

    def description(self, label: str) -> str:
        self._locate(label)
        return self._desc.get(label, "")

    def __contains__(self, label) -> bool:
        return label in self._index

    def _D(self, n: int) -> np.ndarray:
        """Dₙ (없으면 알맞은 모양의 0 행렬). 내부용, 복사하지 않는다."""
        if n in self.boundary:
            return self.boundary[n]
        return np.zeros((self.size(n - 1), self.size(n)), dtype=np.int64)

    def boundary_matrix(self, n: int) -> np.ndarray:
        """∂ₙ : Cₙ → Cₙ₋₁ 의 정수 행렬 (복사본), 모양 (|C_{n-1}|, |C_n|)."""
        return self._D(n).copy()

    # ---- 사슬 만들기 ----
    def zero(self, n: int) -> Chain:
        return Chain(self, n, np.zeros(self.size(n), dtype=np.int64))

    def cell(self, label: str) -> Chain:
        """기저 사슬 [label]."""
        n, i = self._locate(label)
        v = np.zeros(self.size(n), dtype=np.int64)
        v[i] = 1
        return Chain(self, n, v)

    def chain(self, n: int, coeffs: dict[str, int]) -> Chain:
        """{라벨: 정수 계수} 로 n-사슬을 만든다."""
        return Chain(self, n, self._vector(n, coeffs, what=f"{n}-사슬"))

    def _vector(self, n: int, coeffs: dict, what: str) -> np.ndarray:
        v = np.zeros(self.size(n), dtype=np.int64)
        bad_dim, missing, bad_coef = [], [], []
        for label, a in coeffs.items():
            if label not in self._index:
                missing.append(label)
                continue
            d, i = self._index[label]
            if d != n:
                bad_dim.append(f"{label}({d}-셀)")
                continue
            if not _is_int(a):
                bad_coef.append(f"{label}: {a!r}")
                continue
            v[i] += int(a)
        errs = []
        if missing:
            errs.append(f"없는 셀: {missing}")
        if bad_dim:
            errs.append(f"{n}-셀이 아님: {bad_dim}")
        if bad_coef:
            errs.append(f"정수가 아닌 계수: {bad_coef}")
        if errs:
            raise ValueError(f"{what}: 만들 수 없습니다 — " + "; ".join(errs))
        return v

    # ---- 셀 추가 ----
    def add_cell(self, label: str, dim: int, boundary=None, description: str = "") -> Chain:
        """n-셀을 추가하고 기저 사슬 [label] 을 돌려준다.

        boundary : {라벨: 정수} / (n-1)-Chain / None (경계 0).
        검사에 실패하면 ValueError 를 내고 복합체는 바뀌지 않는다.
        """
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"라벨은 비어 있지 않은 문자열이어야 합니다 (받은 값: {label!r}).")
        if label in self._index:
            raise ValueError(f"'{label}' 은 이미 있는 라벨입니다.")
        if not _is_int(dim) or dim < 0:
            raise ValueError(f"차원은 0 이상의 정수여야 합니다 (받은 값: {dim!r}).")
        n = int(dim)
        what = f"'{label}'({n}-셀)의 경계"

        # 1) 경계를 C_{n-1} 위의 열 벡터 b 로
        if boundary is None:
            b = np.zeros(self.size(n - 1), dtype=np.int64)
        elif isinstance(boundary, Chain):
            if boundary.complex is not self:
                raise ValueError(f"{what}: 다른 복합체의 사슬입니다.")
            if boundary.dim != n - 1:
                raise ValueError(f"{what}: {n - 1}-사슬이어야 하는데 {boundary.dim}-사슬입니다.")
            b = boundary.vec
        elif isinstance(boundary, dict):
            if n == 0 and boundary:
                raise ValueError(f"{what}: 0-셀은 경계를 가질 수 없습니다.")
            b = self._vector(n - 1, boundary, what=what)
        else:
            raise TypeError(f"{what}: dict, Chain, None 중 하나여야 합니다.")

        # 2) 검사
        if n == 1 and b.sum() != 0:
            raise ValueError(
                f"{what}의 계수 합이 {int(b.sum())} 입니다. "
                "1-셀의 경계는 '끝 − 시작' (합 0) 이거나 0 (고리) 이어야 합니다."
            )
        if n >= 2:
            dd = self._D(n - 1) @ b
            if np.any(dd):
                rest = Chain(self, n - 2, dd)
                raise ValueError(f"{what}가 닫혀 있지 않습니다: ∂(∂[{label}]) = {rest} ≠ 0")

        # 3) 반영: Dₙ 에 열 추가, D_{n+1} 에 0 행 추가
        if n >= 1:
            self.boundary[n] = np.hstack([self._D(n), b[:, None]])
        if n + 1 in self.boundary:
            D = self.boundary[n + 1]
            self.boundary[n + 1] = np.vstack([D, np.zeros((1, D.shape[1]), dtype=np.int64)])
        self.cells.setdefault(n, []).append(label)
        self._index[label] = (n, len(self.cells[n]) - 1)
        if description:
            self._desc[label] = description
        return self.cell(label)

    # ---- 경계 연산 ----
    def boundary_op(self, x) -> Chain:
        """∂ : 사슬 또는 라벨을 받아 경계 사슬을 돌려준다."""
        c = self.cell(x) if isinstance(x, str) else x
        if not isinstance(c, Chain) or c.complex is not self:
            raise TypeError("이 복합체의 사슬이나 라벨이어야 합니다.")
        if c.dim == 0:
            return Chain(self, -1, np.zeros(0, dtype=np.int64))
        return Chain(self, c.dim - 1, self._D(c.dim) @ c.vec)

    # ---- 전체 검사 ----
    def validate(self) -> bool:
        """복합체 전체를 다시 검사한다. 문제가 있으면 ValueError, 없으면 True."""
        errs = []
        for n, D in self.boundary.items():
            if n < 1:
                errs.append(f"D{n} 이 있으면 안 됩니다.")
                continue
            if D.shape != (self.size(n - 1), self.size(n)):
                errs.append(f"D{n} 모양 {D.shape} ≠ ({self.size(n - 1)}, {self.size(n)})")
            if not np.issubdtype(D.dtype, np.integer):
                errs.append(f"D{n} 이 정수 행렬이 아닙니다 ({D.dtype}).")
        if errs:
            raise ValueError("; ".join(errs))
        if self.size(1):
            s = self._D(1).sum(axis=0)
            bad = [self.cells[1][j] for j in np.flatnonzero(s)]
            if bad:
                errs.append(f"증강 조건 위반 (∂ 계수 합 ≠ 0): {bad}")
        for n in range(2, self.dim + 1):
            P = self._D(n - 1) @ self._D(n)
            bad = [self.cells[n][j] for j in np.flatnonzero(np.any(P, axis=0))]
            if bad:
                errs.append(f"∂{n - 1}∂{n} ≠ 0 인 {n}-셀: {bad}")
        if errs:
            raise ValueError("; ".join(errs))
        return True

    # ---- 자기동형 ----
    def automorphisms(self):
        """사슬 자기동형을 하나씩 돌려준다 (생성기).

        각 자기동형은 {라벨: (상 라벨, 부호)} 사전이다. 예) "Rab": ("Gab", -1) 은 Rab ↦ −Gab.
        차원이 낮은 셀부터 차례로 상을 정하고, n-셀 σ 의 상 τ 는
            Pₙ₋₁ (∂σ) = ε_σ · ∂τ
        를 만족하는 아직 쓰이지 않은 n-셀 중에서 고른다 (되추적 탐색).
        셀 수가 많고 경계가 같은 셀이 많으면 경우의 수가 크게 늘 수 있다.
        """
        dims = sorted(n for n, c in self.cells.items() if c)
        order = [(n, i) for n in dims for i in range(self.size(n))]
        phi = {n: [-1] * self.size(n) for n in dims}
        eps = {n: [0] * self.size(n) for n in dims}
        used = {n: [False] * self.size(n) for n in dims}

        # 경계 열 벡터 → 그 경계를 가진 셀 번호들
        cols = {}
        for n in dims:
            if n == 0:
                continue
            D = self._D(n)
            idx = {}
            for j in range(self.size(n)):
                idx.setdefault(D[:, j].tobytes(), []).append(j)
            cols[n] = (D, idx)

        def candidates(n, i):
            if n == 0:
                return [(j, 1) for j in range(self.size(0)) if not used[0][j]]
            D, idx = cols[n]
            col = D[:, i]
            v = np.zeros(self.size(n - 1), dtype=np.int64)
            for k in np.flatnonzero(col):
                v[phi[n - 1][k]] += eps[n - 1][k] * col[k]
            out = [(j, 1) for j in idx.get(v.tobytes(), []) if not used[n][j]]
            out += [(j, -1) for j in idx.get((-v).tobytes(), []) if not used[n][j]]
            return out  # v = 0 이면 같은 셀이 부호 ±1 로 두 번 나온다

        def search(k):
            if k == len(order):
                yield {
                    self.cells[n][i]: (self.cells[n][phi[n][i]], eps[n][i])
                    for n, i in order
                }
                return
            n, i = order[k]
            for j, s in candidates(n, i):
                phi[n][i], eps[n][i], used[n][j] = j, s, True
                yield from search(k + 1)
                used[n][j] = False
            phi[n][i], eps[n][i] = -1, 0

        yield from search(0)

    def count_automorphisms(self) -> int:
        """사슬 자기동형의 개수 (항등사상 포함)."""
        return sum(1 for _ in self.automorphisms())

    def euler_characteristic(self) -> int:
        return sum((-1) ** n * len(c) for n, c in self.cells.items())

    def __repr__(self):
        parts = ", ".join(f"{n}-셀 {len(self.cells[n])}개" for n in sorted(self.cells))
        return f"CellComplex({parts or '비어 있음'})"
