"""Modelos clássicos de referência (curvas elípticas, Euclides/Bézout, pós-processamento de Shor).

O ponto no infinito O é codificado como (0, 0), exatamente como no notebook original; isso
exige b != 0 (para que (0, 0) não pertença à curva).
"""
from __future__ import annotations

from functools import lru_cache
from math import gcd

Point = tuple[int, int]
INF: Point = (0, 0)


# ---------------------------------------------------------------------------
# Curvas elípticas y^2 = x^3 + a x + b sobre F_p
# ---------------------------------------------------------------------------
class Curve:
    def __init__(self, a: int, b: int, p: int):
        if b % p == 0:
            raise ValueError("b deve ser != 0 para codificar O como (0,0)")
        if p < 5 or p % 2 == 0:
            raise ValueError("p deve ser primo ímpar >= 5")
        self.a, self.b, self.p = a % p, b % p, p
        self.n = p.bit_length()

    def __repr__(self) -> str:
        return f"Curve(y^2 = x^3 + {self.a}x + {self.b} mod {self.p})"

    def on_curve(self, P: Point) -> bool:
        if P == INF:
            return True
        x, y = P
        return (y * y - (x * x * x + self.a * x + self.b)) % self.p == 0

    def neg(self, P: Point) -> Point:
        if P == INF:
            return INF
        return (P[0], (-P[1]) % self.p)

    def add(self, P: Point, Q: Point) -> Point:
        p = self.p
        if P == INF:
            return Q
        if Q == INF:
            return P
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2 and (y1 + y2) % p == 0:
            return INF
        if P == Q:
            lam = (3 * x1 * x1 + self.a) * pow(2 * y1, -1, p) % p
        else:
            lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
        x3 = (lam * lam - x1 - x2) % p
        y3 = (lam * (x1 - x3) - y1) % p
        return (x3, y3)

    def mul(self, k: int, P: Point) -> Point:
        if k < 0:
            return self.mul(-k, self.neg(P))
        R, A = INF, P
        while k:
            if k & 1:
                R = self.add(R, A)
            A = self.add(A, A)
            k >>= 1
        return R

    def points(self) -> list[Point]:
        p = self.p
        sq: dict[int, list[int]] = {}
        for y in range(p):
            sq.setdefault(y * y % p, []).append(y)
        pts = [INF]
        for x in range(p):
            for y in sq.get((x ** 3 + self.a * x + self.b) % p, []):
                pts.append((x, y))
        return pts

    def order(self, P: Point) -> int:
        k, R = 1, P
        while R != INF:
            R = self.add(R, P)
            k += 1
        return k


# ---------------------------------------------------------------------------
# Algoritmo de Euclides binário (Alg. 2 de Schrottenloher 2026) e Bézout (Alg. 3)
# ---------------------------------------------------------------------------
def euclid_step(u: int, v: int) -> tuple[int, int, int, int]:
    """Uma iteração do Alg. 2: devolve (u', v', b0, b01) com b01 = b0 & (u > v)."""
    b0 = v & 1
    b01 = b0 & int(u > v)
    if b01:
        u, v = v, u
    if b0:
        v -= u
    assert v % 2 == 0
    return u, v >> 1, b0, b01


def euclid_trace(q: int, x: int, L: int) -> tuple[list[tuple[int, int]], int, int]:
    """Executa L iterações a partir de (u, v) = (q, x). Devolve (bits, u_final, v_final)."""
    u, v = q, x
    bits = []
    for _ in range(L):
        u, v, b0, b01 = euclid_step(u, v)
        bits.append((b0, b01))
    return bits, u, v


def euclid_iterations_needed(q: int, x: int) -> int:
    u, v, k = q, x, 0
    while v:
        u, v, _, _ = euclid_step(u, v)
        k += 1
    return k


@lru_cache(maxsize=None)
def euclid_max_iterations(q: int) -> int:
    """Número exato de iterações que garante v = 0 para todo x em [1, q).

    Exaustivo para q < 2^20; acima disso usa o limite seguro 2n (n = bits de q).
    """
    if q >= 1 << 20:
        return 2 * q.bit_length()
    return max(euclid_iterations_needed(q, x) for x in range(1, q))


@lru_cache(maxsize=None)
def euclid_width_profile(q: int, L: int | None = None) -> tuple[int, ...]:
    """Largura exata W_j (bits) suficiente para u e v no INÍCIO da iteração j, para todo x em [1,q).

    W_j = max_x max(bitlen(u_j), bitlen(v_j)).  Para q >= 2^20 devolve n em todas as iterações.
    """
    n = q.bit_length()
    if L is None:
        L = euclid_max_iterations(q)
    if q >= 1 << 20:
        return tuple([n] * L)
    W = [0] * L
    for x in range(1, q):
        u, v = q, x
        for j in range(L):
            W[j] = max(W[j], u.bit_length(), v.bit_length())
            u, v, _, _ = euclid_step(u, v)
    return tuple(max(w, 1) for w in W)


def bezout_reconstruct(q: int, bits: list[tuple[int, int]], r: int, s: int) -> tuple[int, int]:
    """Alg. 3: percorre os bits em ordem reversa aplicando s<-2s; s<-s+r se b0; swap se b01."""
    for b0, b01 in reversed(bits):
        s = 2 * s % q
        if b0:
            s = (s + r) % q
        if b01:
            r, s = s, r
    return r, s


def inplace_mul_reference(q: int, x: int, y: int) -> int:
    """Semântica exigida do multiplicador in-place: y <- x*y mod q (x != 0); y se x == 0."""
    return y if x % q == 0 else (x * y) % q


# ---------------------------------------------------------------------------
# Compressão de garbage: 3 pares (b0, b0&b1) -> 5 bits (modelo de validação)
# ---------------------------------------------------------------------------
VALID_PAIRS = ((0, 0), (1, 0), (1, 1))


def valid_garbage_words() -> list[int]:
    """As 27 palavras de 6 bits válidas: bits (2k, 2k+1) = (b0, b01) da iteração k."""
    words = []
    for p0 in VALID_PAIRS:
        for p1 in VALID_PAIRS:
            for p2 in VALID_PAIRS:
                w = 0
                for k, (b0, b01) in enumerate((p0, p1, p2)):
                    w |= b0 << (2 * k) | b01 << (2 * k + 1)
                words.append(w)
    return words


# ---------------------------------------------------------------------------
# Pós-processamento clássico do algoritmo de Shor para o ECDLP
# ---------------------------------------------------------------------------
def shor_candidates(c: int, d: int, r: int, t: int, radius: int = 1) -> list[int]:
    """Candidatos a m a partir da medição (c, d) dos dois registradores de t bits.

    c ~ 2^t * j / r e d ~ 2^t * j*m / r (mod 2^t), com o mesmo sinal de convenção.  Para
    cada arredondamento vizinho (raio ``radius``) calcula m = (j m) * j^{-1} mod r.
    """
    N = 1 << t
    out: list[int] = []
    base_j = round(c * r / N)
    base_jm = round(d * r / N)
    for dj in range(-radius, radius + 1):
        j = (base_j + dj) % r
        if j == 0 or gcd(j, r) != 1:
            continue
        for dk in range(-radius, radius + 1):
            jm = (base_jm + dk) % r
            m = jm * pow(j, -1, r) % r
            if m not in out:
                out.append(m)
    return out


def shor_recover(curve: Curve, P: Point, Q: Point, r: int, c: int, d: int, t: int,
                 radius: int = 1) -> int | None:
    """Devolve m com [m]P == Q a partir de (c, d), ou None (verificação clássica)."""
    for m in shor_candidates(c, d, r, t, radius):
        if curve.mul(m, P) == Q:
            return m
    return None
