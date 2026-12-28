"""Testes de ecdlp_opt/point_add.py (adição de pontos janelada, Alg. 1 de Schrottenloher + casos
excepcionais exatos).

Cada teste exaustivo simula o circuito com ``shor.simulate_checked`` (bit-sliced, como o
``revsim``, conferindo porta a porta que todo ``and_c`` tem alvo 0 e todo ``and_u`` tem alvo =
AND dos controles) sobre TODAS as combinações (R, i), R ∈ ⟨P⟩ ∪ {O}, i ∈ [0, 2^w), num único
lote, e confere: (X, Y) == ``Curve.add(R, P_i)``, addr preservado, ancillas limpas, Toffolis
(total e por etapa) e ancillas criadas pelo pool == ``cost_point_add``.  No modo
``adder='cdkm'`` confere-se também que a rede é Toffoli pura (nenhum and_c/and_u).
"""
from __future__ import annotations

import random
import re
import time
import warnings
from math import isqrt

import numpy as np
import pytest
from qiskit import QuantumRegister

from ecdlp_opt import point_add as pa
from ecdlp_opt.classical import Curve
from ecdlp_opt.core import AncillaPool, RevBuilder
from ecdlp_opt.inplace_mul import cost_inplace_mul
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.point_add import (ADDERS, STAGES, controlled_point_add, cost_mod_square_sub_lean,
                                 cost_point_add, mod_square_sub_lean, point_add_layout,
                                 window_point_add)
from ecdlp_opt.revsim import simulate
from ecdlp_opt.shor import OracleCheckError, simulate_checked

ALLOWED = {"x", "cx", "ccx", "swap", "cswap", "and_c", "and_u"}
O = (0, 0)

# Curvas da especificação (a, b, p, P) — subgrupos de ordem prima r
SPEC_CURVES = {
    5: (3, 2, 5, (1, 1)),        # r = 5
    7: (0, 3, 7, (1, 2)),        # r = 13
    11: (1, 6, 11, (2, 7)),      # r = 13
    13: (0, 2, 13, (1, 4)),      # r = 19
    17: (1, 3, 17, (2, 8)),      # r = 17
}
# Curvas com pontos de x = 0 no subgrupo (exercitam os testes de igualdade completos)
X0_CURVES = {
    "p7x0": (1, 1, 7, (0, 1)),     # r = 5: T = (0,1), 2T = (2,5), 4T = −T = (0,6)
    "p11x0": (5, 1, 11, (0, 1)),   # r = 11
}
# Curvas maiores (#E primo) para os testes lentos e o relatório
BIG_CURVES = {
    31: (0, 3, 31, (1, 2)),        # r = 43
    61: (0, 2, 61, (1, 8)),        # r = 61
    127: (0, 3, 127, (1, 2)),      # r = 127
    251: (1, 4, 251, (0, 2)),      # r = 271 (gerador com x = 0)
    509: (1, 17, 509, (4, 175)),   # r = 503
    1021: (0, 10, 1021, (1, 197)),  # r = 1069
}


def _curve(spec):
    a, b, p, P = spec
    C = Curve(a, b, p)
    assert C.on_curve(P)
    return C, P


def _subgroup(C, P):
    r = C.order(P)
    return [C.mul(k, P) for k in range(r)]


def build(C, points, adder="lean", ctrl_form=False, **kw):
    w = (len(points) - 1).bit_length()
    n = C.n
    addr = list(QuantumRegister(w, "a"))
    X = list(QuantumRegister(n, "X"))
    Y = list(QuantumRegister(n, "Y"))
    pool, b, stats = AncillaPool(), RevBuilder(), {}
    if ctrl_form:
        assert w == 1
        controlled_point_add(b, addr[0], X, Y, points[1], C, pool, adder=adder, stats=stats, **kw)
    else:
        window_point_add(b, addr, X, Y, points, C, pool, adder=adder, stats=stats, **kw)
    return b, addr, X, Y, pool, stats


def check(C, P, points, adder="lean", ctrl_form=False, **kw):
    """Exaustivo em (R, i) com verificação MBU; confere semântica, ancillas e custos."""
    b, addr, X, Y, pool, stats = build(C, points, adder, ctrl_form, **kw)
    names = {nm for nm, _ in b.ops}
    assert names <= ALLOWED
    if adder == "cdkm":
        assert not names & {"and_c", "and_u"}, "modo cdkm deve ser rede Toffoli pura"
    sub = _subgroup(C, P)
    N = len(points)
    As = [i for i in range(N) for _ in sub]
    Xs = [R[0] for _ in range(N) for R in sub]
    Ys = [R[1] for _ in range(N) for R in sub]
    U = addr + X + Y + pool.qubits
    sim = simulate_checked(b, U, [(addr, As), (X, Xs), (Y, Ys)])
    exp = [C.add((x, y), points[i]) for i, x, y in zip(As, Xs, Ys)]
    assert np.array_equal(sim.values(addr), As), "addr alterado"
    assert np.array_equal(sim.values(X), [e[0] for e in exp]), "X errado"
    assert np.array_equal(sim.values(Y), [e[1] for e in exp]), "Y errado"
    assert sim.dirty_cases(pool.qubits).size == 0, "ancilla suja"
    assert pool.in_use == 0
    cost = cost_point_add(C, len(addr), points, adder=adder, **kw)
    m = builder_metrics(b, U)
    assert m["toffoli"] == cost["toffoli"]
    assert {k: stats.get(k, 0) for k in STAGES} == cost["toffoli_breakdown"]
    assert pool.num_created == cost["qubits_peak_ancilla"]
    assert len(U) == cost["qubits"]
    # o pico é o das multiplicações (+ cg): as demais etapas não aumentam o pico
    assert cost["peak_phase"] in ("inplace_mul", "inplace_mul_inv")
    assert cost["qubits_peak_ancilla"] == 1 + cost["inplace_mul"]["qubits_peak_ancilla"]
    return b, cost, m


def window_tables(C, P, w, count=2):
    """Tabelas de Shor [i·2^{jw}]P para j = 0..count−1."""
    return [[C.mul(i << (j * w), P) for i in range(1 << w)] for j in range(count)]


# ---------------------------------------------------------------------------
# 1. Exaustivos nas curvas da especificação
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("adder", ["lean", "cdkm"])
@pytest.mark.parametrize("p", sorted(SPEC_CURVES))
def test_exhaustive_w1(p, adder):
    C, P = _curve(SPEC_CURVES[p])
    for j in range(4):                                   # [2^j]P
        check(C, P, [O, C.mul(1 << j, P)], adder)


@pytest.mark.parametrize("adder", ["lean", "cdkm"])
@pytest.mark.parametrize("p", sorted(SPEC_CURVES))
def test_exhaustive_w2(p, adder):
    C, P = _curve(SPEC_CURVES[p])
    for pts in window_tables(C, P, 2, count=2):
        check(C, P, pts, adder)


@pytest.mark.parametrize("adder", ["lean", "cdkm"])
@pytest.mark.parametrize("p", [7, 11, 13, 17])           # 2^3 <= r
def test_exhaustive_w3(p, adder):
    C, P = _curve(SPEC_CURVES[p])
    for pts in window_tables(C, P, 3, count=2):
        check(C, P, pts, adder)


@pytest.mark.parametrize("p", [13, 17])                   # 2^4 <= r
def test_exhaustive_w4(p):
    C, P = _curve(SPEC_CURVES[p])
    check(C, P, window_tables(C, P, 4, count=1)[0], "lean")


@pytest.mark.parametrize("adder", ["lean", "cdkm"])
@pytest.mark.parametrize("p", [7, 13, 17])
def test_random_tables(p, adder):
    """Tabelas arbitrárias (não janelas de Shor; com repetições), w = 2 e 3."""
    C, P = _curve(SPEC_CURVES[p])
    r = C.order(P)
    rng = random.Random(p)
    for w in (2, 3):
        for _ in range(2):
            pts = [O] + [C.mul(rng.randrange(1, r), P) for _ in range((1 << w) - 1)]
            check(C, P, pts, adder)


@pytest.mark.parametrize("adder", ["hybrid", "gidney"])
@pytest.mark.parametrize("p,w", [(5, 1), (5, 2), (13, 1), (13, 3)])
def test_other_adders(p, w, adder):
    C, P = _curve(SPEC_CURVES[p])
    check(C, P, window_tables(C, P, w, count=1)[0], adder)


@pytest.mark.parametrize("adder", ["lean", "cdkm"])
@pytest.mark.parametrize("name", sorted(X0_CURVES))
def test_points_with_x_zero(name, adder):
    """Pontos com x = 0 no subgrupo: os testes reduzidos dão lugar aos completos (2n bits)."""
    C, P = _curve(X0_CURVES[name])
    r = C.order(P)
    full_seen = False
    for k in range(1, r):
        cost = check(C, P, [O, C.mul(k, P)], adder)[1]
        kinds = cost["tests"]["classificacao"] + cost["tests"]["descomputacao"]
        full_seen |= any(bits == 2 * C.n for _, bits in kinds)
    for pts in window_tables(C, P, 2, count=2):
        check(C, P, pts, adder)
    assert full_seen, "nenhum teste completo exercitado"


@pytest.mark.parametrize("adder", ["lean", "cdkm"])
def test_controlled_point_add(adder):
    C, P = _curve(SPEC_CURVES[11])
    for k in (1, 2, 5, 12):
        check(C, P, [O, C.mul(k, P)], adder, ctrl_form=True)


def test_extra_euclid_iterations():
    """L maior que o mínimo também é exato (custos acompanham)."""
    C, P = _curve(SPEC_CURVES[7])
    L = cost_inplace_mul(C.p)["L"] + 2
    check(C, P, [O, P], "lean", L=L)


# ---------------------------------------------------------------------------
# 2. Validação e casos triviais
# ---------------------------------------------------------------------------
def test_validation_errors():
    C, P = _curve(SPEC_CURVES[5])

    def mk(points, w=1, n=None):
        n = n or C.n
        return (RevBuilder(), list(QuantumRegister(w, "a")), list(QuantumRegister(n, "X")),
                list(QuantumRegister(n, "Y")), AncillaPool())

    b, a, X, Y, pool = mk(None)
    with pytest.raises(ValueError):
        window_point_add(b, a, X, Y, [P, P], C, pool)            # points[0] != O
    with pytest.raises(ValueError):
        window_point_add(b, a, X, Y, [O, O], C, pool)            # P_i = O
    with pytest.raises(ValueError):
        window_point_add(b, a, X, Y, [O, (1, 2)], C, pool)       # fora da curva
    with pytest.raises(ValueError):
        window_point_add(b, a, X, Y, [O, P, P, P], C, pool)      # 2^w errado
    with pytest.raises(ValueError):
        window_point_add(b, a, X, Y, [O, P], C, pool, adder="xyz")
    b, a, X, Y, pool = mk(None, n=C.n + 1)
    with pytest.raises(ValueError):
        window_point_add(b, a, X, Y, [O, P], C, pool)            # largura errada
    # ponto de ordem 2 (y = 0) e ponto de ordem 3
    for Cx, T, order in ((Curve(1, 3, 5), (1, 0), 2), (Curve(0, 1, 7), (0, 1), 3)):
        assert Cx.on_curve(T) and Cx.order(T) == order
        b, a, X, Y, pool = (RevBuilder(), list(QuantumRegister(1, "a")),
                            list(QuantumRegister(Cx.n, "X")), list(QuantumRegister(Cx.n, "Y")),
                            AncillaPool())
        with pytest.raises(ValueError):
            window_point_add(b, a, X, Y, [O, T], Cx, pool)
        assert b.ops == [] and pool.num_created == 0
    with pytest.raises(ValueError):
        cost_point_add(5, 1, [O, P])                             # pontos sem curva


# Curvas pequenas com pontos de ordens variadas (#E entre parênteses): ordens pares ≥ 4 e
# ímpares compostas, ao lado de pontos de ordem prima ≥ 5.
ORDER_CURVES = (
    (0, 5, 13),    # #E = 16: ordens 2, 4, 8 (exemplo do revisor: (4, 2) tem ordem 4)
    (7, 5, 13),    # #E = 20: (8, 1) ordem 4, (2, 1) ordem 5
    (4, 5, 13),    # #E = 10: ordem 10
    (2, 2, 13),    # #E = 15 (ímpar): ordens 3, 5, 15
    (1, 8, 17),    # #E = 25 (ímpar): ordens 5, 25
    (1, 16, 23),   # #E = 30: ordem 6
    (8, 2, 29),    # #E = 40: ordem 8
    (5, 1, 37),    # #E = 45 (ímpar): ordem 9
)


def _is_prime(r: int) -> bool:
    return r >= 2 and all(r % d for d in range(2, isqrt(r) + 1))


def _all_curves():
    yield from (Curve(a, b, p) for a, b, p in ORDER_CURVES)
    yield from (Curve(a, b, p) for a, b, p, _ in SPEC_CURVES.values())


def test_validation_rejects_even_order_regression():
    """Regressão (revisor): ponto de ordem 4 era aceito e dava resultado errado em silêncio."""
    C, T = Curve(0, 5, 13), (4, 2)
    assert C.order(T) == 4
    b, a, X, Y, pool = (RevBuilder(), list(QuantumRegister(1, "a")),
                        list(QuantumRegister(C.n, "X")), list(QuantumRegister(C.n, "Y")),
                        AncillaPool())
    with pytest.raises(ValueError, match="ordem 4"):
        window_point_add(b, a, X, Y, [O, T], C, pool)
    assert b.ops == [] and pool.num_created == 0
    with pytest.raises(ValueError, match="ordem 4"):
        cost_point_add(C, 1, [O, T])
    # ponto ruim só no meio da tabela: o índice aparece na mensagem
    C, P5, T4 = Curve(7, 5, 13), (2, 1), (8, 1)
    assert (C.order(P5), C.order(T4)) == (5, 4)
    b, a, X, Y, pool = (RevBuilder(), list(QuantumRegister(2, "a")),
                        list(QuantumRegister(C.n, "X")), list(QuantumRegister(C.n, "Y")),
                        AncillaPool())
    with pytest.raises(ValueError, match=r"points\[2\]"):
        window_point_add(b, a, X, Y, [O, P5, T4, P5], C, pool)
    assert b.ops == [] and pool.num_created == 0


def test_validation_exact_order_sweep():
    """p < 2^32: aceita [O, P] ⇔ ordem de P é prima ≥ 5 (todos os pontos de várias curvas,
    incluindo ordens pares 2, 4, 6, 8, 10 e ímpares compostas 9, 15, 25)."""
    seen = set()
    for C in _all_curves():
        for P in C.points()[1:]:
            r = C.order(P)
            seen.add(r)
            if r >= 5 and _is_prime(r):
                pa._validate(C, [O, P], 1)
            else:
                with pytest.raises(ValueError, match=f"ordem {r}"):
                    pa._validate(C, [O, P], 1)
    assert {2, 3, 4, 6, 8, 9, 10, 15, 25} <= seen
    # tabela com um P_i de outra ordem prima: cada P_i é conferido (atalho [r]P = O só
    # quando a ordem coincide)
    C = Curve(4, 5, 13)                                        # #E = 10: ordens 2, 5, 10
    P5 = next(P for P in C.points()[1:] if C.order(P) == 5)
    P10 = next(P for P in C.points()[1:] if C.order(P) == 10)
    with pytest.raises(ValueError, match=r"points\[3\].*ordem 10"):
        pa._validate(C, [O, P5, C.mul(2, P5), P10], 2)


def test_point_order_matches_bruteforce():
    for C in _all_curves():
        for P in C.points()[1:]:
            assert pa._point_order(C.a, C.b, C.p, P) == C.order(P)
    # p logo abaixo de 2^32 (limite do cálculo exato): O(p^¼) somas, instantâneo
    q = 4294967291
    C = Curve(0, 7, q)
    x = next(x for x in range(1, 100) if pow((x ** 3 + 7) % q, (q - 1) // 2, q) == 1)
    y = pow((x ** 3 + 7) % q, (q + 1) // 4, q)                # q ≡ 3 (mod 4)
    P = (x, y)
    assert C.on_curve(P)
    t0 = time.time()
    r = pa._point_order(C.a, C.b, q, P)
    assert time.time() - t0 < 5
    assert C.mul(r, P) == O
    assert all(C.mul(r // ell, P) != O for ell in pa._factor(r))
    lo, hi = q + 1 - 2 * isqrt(q) - 2, q + 1 + 2 * isqrt(q) + 2   # r divide #E (Hasse)
    assert (hi // r) * r >= lo


def test_has_2_torsion():
    """x³ + ax + b tem raiz em F_p (força bruta) ⇔ ``_has_2_torsion``; #E ímpar nas curvas
    de 256 bits usadas (ordem prima)."""
    for p in (5, 7, 11, 13, 17, 19, 23):
        for a in range(p):
            for b in range(1, p):
                brute = any((x ** 3 + a * x + b) % p == 0 for x in range(p))
                assert pa._has_2_torsion(a, b, p) == brute, (a, b, p)
    assert not pa._has_2_torsion(0, 7, SECP256K1_P)
    p256 = 2 ** 256 - 2 ** 224 + 2 ** 192 + 2 ** 96 - 1
    b256 = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
    assert not pa._has_2_torsion(p256 - 3, b256, p256)


def test_validation_large_p_fallback(monkeypatch):
    """Caminho de p ≥ 2^32 (forçado em curvas pequenas): rejeita ordens 2, 3, 4, 6; aceita as
    demais, com ``UserWarning`` exatamente quando a curva tem 2-torção (#E par)."""
    monkeypatch.setattr(pa, "_EXACT_ORDER_LIMIT", 0)
    warned_even = False
    for C in _all_curves():
        npts = len(C.points())
        assert pa._has_2_torsion(C.a, C.b, C.p) == (npts % 2 == 0)
        for P in C.points()[1:]:
            r = C.order(P)
            if r in (2, 3, 4, 6):
                with pytest.raises(ValueError, match="ordem 2, 3, 4 ou 6"):
                    pa._validate(C, [O, P], 1)
                continue
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                assert pa._validate(C, [O, P], 1) == [O, P]
            got = any(issubclass(x.category, UserWarning) for x in rec)
            assert got == (npts % 2 == 0), (C, P, r)
            warned_even |= got and r % 2 == 0
    assert warned_even        # p.ex. ordem 8: não detectável barato, mas há aviso
    # #E ímpar: nenhum aviso (filtro "error" transformaria o aviso em exceção)
    C, P = _curve(SPEC_CURVES[13])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cost_point_add(C, 2, window_tables(C, P, 2, count=1)[0])


def _canon(b, U):
    idx = {q: k for k, q in enumerate(U)}
    return [(nm, tuple(idx[q] for q in qs)) for nm, qs in b.ops]


def test_numpy_coordinates():
    """Coordenadas numpy (np.int64, np.uint16, arrays) são convertidas para int: mesmo circuito
    e mesmos custos que com int (antes: TypeError em pow(np.int64, -1, p))."""
    C, P = _curve(SPEC_CURVES[13])
    pts = window_tables(C, P, 2, count=1)[0]
    b, addr, X, Y, pool, _ = build(C, pts)
    ref = _canon(b, addr + X + Y + pool.qubits)
    ref_cost = cost_point_add(C, 2, pts)
    variants = (np.array(pts, dtype=np.int64),
                [tuple(np.int64(c) for c in Q) for Q in pts],
                [np.array(Q, dtype=np.uint16) for Q in pts])
    for npts in variants:
        b, addr, X, Y, pool, _ = build(C, npts)
        assert _canon(b, addr + X + Y + pool.qubits) == ref
        assert cost_point_add(C, 2, npts) == ref_cost
    # controlled_point_add com Pconst numpy
    b, addr, X, Y, pool, _ = build(C, [O, P], ctrl_form=True)
    ref1 = _canon(b, addr + X + Y + pool.qubits)
    b, addr, X, Y, pool, _ = build(C, [O, np.array(P, dtype=np.int64)], ctrl_form=True)
    assert _canon(b, addr + X + Y + pool.qubits) == ref1
    # não inteiros continuam rejeitados
    b, a, Xr, Yr, pool = (RevBuilder(), list(QuantumRegister(1, "a")),
                          list(QuantumRegister(C.n, "X")), list(QuantumRegister(C.n, "Y")),
                          AncillaPool())
    with pytest.raises(ValueError, match="par de inteiros"):
        window_point_add(b, a, Xr, Yr, [O, (float(P[0]), float(P[1]))], C, pool)
    with pytest.raises(ValueError):
        window_point_add(b, a, Xr, Yr, [O, (P[0],)], C, pool)


def test_w0_is_identity():
    C, _ = _curve(SPEC_CURVES[5])
    b, pool = RevBuilder(), AncillaPool()
    window_point_add(b, [], list(QuantumRegister(3, "X")), list(QuantumRegister(3, "Y")), [O],
                     C, pool)
    assert b.ops == [] and pool.num_created == 0


def test_mbu_checker_catches_invalid_and_u():
    """Sanidade do verificador: um and_u com alvo errado é detectado."""
    q = list(QuantumRegister(3, "t"))
    with pytest.raises(OracleCheckError):
        simulate_checked([("and_u", tuple(q))], q, [(q, [3])])


# ---------------------------------------------------------------------------
# 3. mod_square_sub_lean (exaustivo, com e sem controle)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("use_ctrl", [True, False])
@pytest.mark.parametrize("q", [5, 7, 11, 13])
def test_mod_square_sub_lean_exhaustive(q, use_ctrl):
    n = q.bit_length()
    y, acc = list(QuantumRegister(n, "y")), list(QuantumRegister(n, "acc"))
    c = list(QuantumRegister(1, "c"))
    pool, b = AncillaPool(), RevBuilder()
    mod_square_sub_lean(b, y, acc, q, pool, ctrl=c[0] if use_ctrl else None)
    cs = [k for k in (0, 1) for _ in range(q) for _ in range(q)] if use_ctrl else \
        [1] * (q * q)
    ys = [v for _ in (range(2) if use_ctrl else range(1)) for v in range(q) for _ in range(q)]
    accs = [a for _ in (range(2) if use_ctrl else range(1)) for _ in range(q) for a in range(q)]
    U = c + y + acc + pool.qubits
    sim = simulate_checked(b, U, [(c, cs), (y, ys), (acc, accs)])
    assert np.array_equal(sim.values(y), ys)
    assert np.array_equal(sim.values(acc), [(a - k * v * v) % q for k, v, a in zip(cs, ys, accs)])
    assert sim.dirty_cases(pool.qubits).size == 0
    tof, peak = cost_mod_square_sub_lean(n, ctrl=use_ctrl)
    assert builder_metrics(b, U)["toffoli"] == tof
    assert pool.num_created == peak


def test_mod_square_sub_lean_ctrl0_any_y():
    """ctrl = 0 é a identidade exata mesmo com y fora de [0, q)."""
    q, n = 11, 4
    y, acc = list(QuantumRegister(n, "y")), list(QuantumRegister(n, "acc"))
    c = list(QuantumRegister(1, "c"))
    pool, b = AncillaPool(), RevBuilder()
    mod_square_sub_lean(b, y, acc, q, pool, ctrl=c[0])
    ys = [v for v in range(1 << n) for _ in range(q)]
    accs = [a for _ in range(1 << n) for a in range(q)]
    U = c + y + acc + pool.qubits
    sim = simulate_checked(b, U, [(c, [0] * len(ys)), (y, ys), (acc, accs)])
    assert np.array_equal(sim.values(acc), accs)
    assert sim.dirty_cases(pool.qubits).size == 0


# ---------------------------------------------------------------------------
# 4. Função de custo: n = 256, estimativa genérica, layout
# ---------------------------------------------------------------------------
SECP256K1_P = 2 ** 256 - 2 ** 32 - 977
SECP256K1_G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
               0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)


@pytest.mark.parametrize("adder", ["lean", "cdkm"])
def test_cost_n256_fast(adder):
    C = Curve(0, 7, SECP256K1_P)
    t0 = time.time()
    for w in (1, 2, 4):
        pts = [O] + [C.mul(i, SECP256K1_G) for i in range(1, 1 << w)]
        c = cost_point_add(C, w, pts, adder=adder)
        assert c["n"] == 256 and c["w"] == w
        assert sum(c["toffoli_breakdown"].values()) == c["toffoli"]
        assert c["qubits"] == 2 * 256 + w + c["qubits_peak_ancilla"]
        mul = cost_inplace_mul(SECP256K1_P, adder=adder, mbu=adder != "cdkm")
        assert c["toffoli_breakdown"]["inplace_mul"] == mul["toffoli"]
        assert c["qubits_peak_ancilla"] == 1 + mul["qubits_peak_ancilla"]
        assert not c["generic"]
    g = cost_point_add(SECP256K1_P, 4, adder=adder)              # tabela genérica
    assert g["generic"] and g["toffoli"] > 0
    assert time.time() - t0 < 30


def test_cost_generic_close_to_exact():
    """A estimativa genérica difere da exata só nos lookups/testes (poucas dezenas)."""
    C, P = _curve(SPEC_CURVES[17])
    for w in (1, 2, 3):
        pts = window_tables(C, P, w, count=1)[0]
        ex = cost_point_add(C, w, pts)
        ge = cost_point_add(C.p, w)
        assert abs(ex["toffoli"] - ge["toffoli"]) <= 4 * (1 << (w + 2)) + 8 * C.n
        assert ex["qubits"] == ge["qubits"]


def test_layout():
    C, P = _curve(SPEC_CURVES[13])
    lay = point_add_layout(C, 2, window_tables(C, P, 2, count=1)[0])
    regs = lay["registers"]
    assert regs["X"] == regs["Y"] == C.n and regs["addr"] == 2
    assert lay["total"] == 2 * C.n + 2 + regs["ancillas"]
    assert regs["ancillas"] == regs["cg"] + regs["inplace_mul_ancillas"]
    assert lay["peak_phase"] in ("inplace_mul", "inplace_mul_inv")


def test_adders_tuple():
    assert set(ADDERS) == {"lean", "cdkm", "hybrid", "gidney"}


# ---------------------------------------------------------------------------
# 5. Qiskit/Aer (MPS) x revsim em entradas da base (p = 5, w = 1)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("adder,mode", [("lean", "unitary"), ("lean", "dynamic"),
                                        ("cdkm", "unitary")])
def test_aer_mps_matches_revsim(adder, mode):
    from qiskit import ClassicalRegister, QuantumCircuit, transpile

    from ecdlp_opt.shor import make_aer_simulator

    C, P = _curve(SPEC_CURVES[5])
    n = C.n
    ar, xr, yr = QuantumRegister(1, "a"), QuantumRegister(n, "X"), QuantumRegister(n, "Y")
    pool, b = AncillaPool(), RevBuilder()
    pts = [O, C.mul(2, P)]
    window_point_add(b, list(ar), list(xr), list(yr), pts, C, pool, adder=adder)
    blk = b.to_qiskit([ar, xr, yr], pool, mode=mode)
    U = list(ar) + list(xr) + list(yr) + pool.qubits
    inputs = [(1, C.mul(3, P)), (1, O), (0, C.mul(4, P))]       # geral, O, endereço 0
    res = simulate(b, U, [(list(ar), [i for i, _ in inputs]),
                          (list(xr), [R[0] for _, R in inputs]),
                          (list(yr), [R[1] for _, R in inputs])])
    sim = make_aer_simulator("matrix_product_state")
    nq = blk.num_qubits
    for k, (i, R) in enumerate(inputs):
        out = ClassicalRegister(nq, "out")
        qc = QuantumCircuit(*blk.qregs, *blk.cregs, out)
        if i:
            qc.x(ar[0])
        for j in range(n):
            if (R[0] >> j) & 1:
                qc.x(xr[j])
            if (R[1] >> j) & 1:
                qc.x(yr[j])
        qc.compose(blk, qubits=qc.qubits, clbits=list(blk.clbits), inplace=True)
        qc.measure(qc.qubits, out)
        counts = sim.run(transpile(qc, sim, optimization_level=0), shots=4,
                         seed_simulator=7).result().get_counts()
        finals = {key.split()[0] for key in counts}               # 'out' é o último creg
        assert len(finals) == 1
        bits = finals.pop()[::-1]
        state = {qb: int(bits[j]) for j, qb in enumerate(qc.qubits)}
        for qb in U:                                              # TODOS os qubits
            assert state[qb] == res.read_bit(qb)[k]
        exp = C.add(R, pts[i])
        val = lambda reg: sum(state[qb] << j for j, qb in enumerate(reg))  # noqa: E731
        assert (val(list(xr)), val(list(yr))) == exp


# ---------------------------------------------------------------------------
# 6. Integração com Shor (distribuição exata)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("w", [1, 2])
def test_shor_exact_distribution(w):
    from ecdlp_opt.shor import exact_distribution

    C, P = _curve(SPEC_CURVES[5])
    Q = C.mul(3, P)
    dist = exact_distribution(C, P, Q, t=3, w=w)        # confere ancillas, and_u e acumulador
    assert abs(dist.probs.sum() - 1) < 1e-9
    assert dist.m == 3 and dist.r == 5


# ---------------------------------------------------------------------------
# 7. Lentos: curvas maiores (exaustivo em ⟨P⟩ × endereços)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("p", [31, 61])
def test_exhaustive_mid(p):
    C, P = _curve(BIG_CURVES[p])
    for adder in ("lean", "cdkm"):
        check(C, P, [O, C.mul(3, P)], adder)
        check(C, P, window_tables(C, P, 2, count=1)[0], adder)


@pytest.mark.slow
@pytest.mark.parametrize("p", [127, 251, 509, 1021])
def test_exhaustive_big(p):
    C, P = _curve(BIG_CURVES[p])
    for adder in ("lean", "cdkm"):
        check(C, P, [O, P], adder)
        check(C, P, window_tables(C, P, 2, count=1)[0], adder)
    check(C, P, window_tables(C, P, 3, count=1)[0], "lean")


_TABLE_ROW = re.compile(r"^\s+(\d+)(\*?)\s+(\d+)\s+(\d+)" + r"\s+(\d+) /\s+(\d+)" * 3 + r"\s*$")


def test_docstring_table_w1():
    """TODAS as linhas da tabela da docstring de point_add (w = 1): qubits, Toffolis,
    profundidade Toffoli e total, lean e cdkm, no circuito construído (e Toffolis/qubits ==
    ``cost_point_add``).  Regressão: a linha p = 251 usa P_1 = 267·(0, 2) = (7, 75); a linha
    "251*" usa o gerador (0, 2), que tem x = 0 (testes completos)."""
    rows = [m.groups() for m in map(_TABLE_ROW.match, pa.__doc__.splitlines()) if m]
    labels = [p + star for p, star, *_ in rows]
    assert labels == ["5", "11", "13", "31", "61", "127", "251", "251*", "509", "1021"]
    for p, star, n, nq, tl, tc, dl, dc, zl, zc in rows:
        p = int(p)
        C, G = _curve(SPEC_CURVES[p] if p in SPEC_CURVES else BIG_CURVES[p])
        P = G
        if p == 251:
            assert G == (0, 2)
            if not star:
                P = C.mul(267, G)
                assert P == (7, 75)
        assert P[0] != 0 or star
        assert C.n == int(n)
        for adder, tof, tdep, dep in (("lean", tl, dl, zl), ("cdkm", tc, dc, zc)):
            b, addr, X, Y, pool, _ = build(C, [O, P], adder)
            m = builder_metrics(b, addr + X + Y + pool.qubits)
            assert (m["qubits"], m["toffoli"], m["toffoli_depth"], m["depth"]) == (
                int(nq), int(tof), int(tdep), int(dep)), (p, star, adder)
            c = cost_point_add(C, 1, [O, P], adder)
            assert (c["qubits"], c["toffoli"]) == (int(nq), int(tof))
    # com x = 0 os testes de igualdade completos (2n bits) custam mais
    C, G = _curve(BIG_CURVES[251])
    kinds = cost_point_add(C, 1, [O, G])["tests"]
    assert any(bits == 2 * C.n for _, bits in kinds["classificacao"] + kinds["descomputacao"])


def test_cost_time_by_window_n256():
    """Docstring de cost_point_add: em n = 256, w ≤ 6 é rápido (< 0,2 s medido; limite folgado
    aqui) e o custo é exato com a tabela real de secp256k1."""
    C = Curve(0, 7, SECP256K1_P)
    pts = [O] + [C.mul(i, SECP256K1_G) for i in range(1, 1 << 6)]
    pa._lookup_peak.cache_clear()
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # #E primo: nenhum aviso
        c = cost_point_add(C, 6, pts)
    assert time.time() - t0 < 5
    assert c["w"] == 6 and not c["generic"] and c["toffoli"] > 0


def test_inplace_mul_lean_vs_cdkm_qubits():
    """Docstring de inplace_mul (só custos): 'lean' = 'cdkm' em qubits para q < 2^20, mas para
    q ≥ 2^20 o pico de 'lean'/'hybrid' é no Euclides, com n − 3 ancillas a mais."""
    for q, n in ((1021, 10), (1048583, 21), (SECP256K1_P, 256)):
        cd = cost_inplace_mul(q, adder="cdkm")
        for ad in ("lean", "hybrid"):
            c = cost_inplace_mul(q, adder=ad)
            if q < 1 << 20:
                assert c["qubits_peak_ancilla"] == cd["qubits_peak_ancilla"]
            else:
                assert c["qubits_peak_ancilla"] - cd["qubits_peak_ancilla"] == n - 3
                assert c["peak_phase"] == "euclid"
    assert cost_inplace_mul(1021, adder="lean")["qubits_total"] == 64
    assert (cost_inplace_mul(1048583, adder="lean")["qubits_peak_ancilla"],
            cost_inplace_mul(1048583, adder="cdkm")["qubits_peak_ancilla"]) == (112, 94)
    assert (cost_inplace_mul(SECP256K1_P, adder="lean")["qubits_peak_ancilla"],
            cost_inplace_mul(SECP256K1_P, adder="cdkm")["qubits_peak_ancilla"]) == (1365, 1112)
