"""Testes exaustivos de ``ecdlp_opt.arith`` (Seção 2 da ARQUITETURA).

Cada teste constrói o bloco num :class:`RevBuilder`, simula TODAS as entradas num único
lote com ``revsim.simulate`` e confere: (i) a saída contra o modelo clássico, (ii) que as
entradas são preservadas, (iii) que todas as ancillas do pool terminam em |0> e (iv) que a
contagem de Toffolis (``metrics.builder_metrics``) e o pico de ancillas do pool batem
EXATAMENTE com as fórmulas documentadas (``arith.cost_*``).
"""
from __future__ import annotations

import itertools
import random

import numpy as np
import pytest
from qiskit import QuantumRegister

from ecdlp_opt import arith as A
from ecdlp_opt.core import AncillaPool, RevBuilder
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.revsim import simulate

IMPLS = ("ttk", "cdkm", "gidney")
ADDERS = ("cdkm", "gidney")
SMALL_Q = (5, 7, 11, 13, 31)
BIG_Q = (251, 509, 65521)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def R(n: int, name: str) -> list:
    return list(QuantumRegister(n, name))


def col(cases, k):
    return [c[k] for c in cases]


class Block:
    """Bloco em construção + simulação em lote com as verificações comuns."""

    def __init__(self, *regs):
        self.b = RevBuilder()
        self.pool = AncillaPool()
        self.regs = regs

    def run(self, inputs):
        self.U = [q for r in self.regs for q in r] + self.pool.qubits
        res = simulate(self.b, self.U, inputs)
        assert self.pool.in_use == 0, "ancillas não devolvidas ao pool"
        assert res.dirty_cases(self.pool.qubits) == [], "ancilla suja"
        return res

    def metrics(self):
        return builder_metrics(self.b, self.U)

    def assert_cost(self, expected):
        tof = self.metrics()["toffoli"]
        assert (tof, self.pool.high_water) == tuple(expected), \
            f"(Toffolis, pico) medidos {(tof, self.pool.high_water)} != fórmula {expected}"


def mod_cases(q: int, rng: random.Random, k: int):
    """Amostras (x, y) para q grande, incluindo os casos de borda (x + y = q etc.)."""
    edge = [(0, 0), (0, q - 1), (q - 1, 0), (q - 1, q - 1), (1, q - 1), (q - 1, 1),
            (q // 2, q - q // 2), (q // 2 + 1, q // 2)]
    return edge + [(rng.randrange(q), rng.randrange(q)) for _ in range(k)]


# ---------------------------------------------------------------------------
# Somadores, subtratores, comparadores
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("carry", [False, True])
@pytest.mark.parametrize("op", ["add", "sub", "cadd", "csub"])
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("n", range(1, 6))
def test_adders_exhaustive(n, impl, op, carry):
    a, y, z, c = R(n, "a"), R(n, "y"), R(1, "z"), R(1, "c")
    blk = Block(a, y, z, c)
    zz = z[0] if carry else None
    if op == "add":
        A.add(blk.b, a, y, blk.pool, cout=zz, impl=impl)
    elif op == "sub":
        A.sub(blk.b, a, y, blk.pool, bout=zz, impl=impl)
    elif op == "cadd":
        A.cadd(blk.b, c[0], a, y, blk.pool, cout=zz, impl=impl)
    else:
        A.csub(blk.b, c[0], a, y, blk.pool, bout=zz, impl=impl)
    cases = list(itertools.product(range(2 ** n), range(2 ** n), (0, 1), (0, 1)))
    res = blk.run([(a, col(cases, 0)), (y, col(cases, 1)), (z, col(cases, 2)),
                   (c, col(cases, 3))])
    ra, ry, rz, rc = res.read(a), res.read(y), res.read(z), res.read(c)
    for j, (av, yv, zv, cv) in enumerate(cases):
        g = cv if op in ("cadd", "csub") else 1
        if op in ("add", "cadd"):
            s, flag = yv + g * av, (yv + g * av) >> n
        else:
            s, flag = yv - g * av, int(yv - g * av < 0)
        assert ra[j] == av and rc[j] == cv
        assert ry[j] == s % 2 ** n
        assert rz[j] == (zv ^ flag if carry else zv)
    ctrl = op in ("cadd", "csub")
    blk.assert_cost(A.cost_cadd(n, carry, impl) if ctrl else A.cost_add(n, carry, impl))


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("n", range(1, 6))
def test_lt_exhaustive(n, impl):
    for use_ctrl in (False, True):
        x, y, o, c = R(n, "x"), R(n, "y"), R(1, "o"), R(1, "c")
        blk = Block(x, y, o, c)
        A.lt(blk.b, x, y, o[0], blk.pool, ctrl=c[0] if use_ctrl else None, impl=impl)
        cases = list(itertools.product(range(2 ** n), range(2 ** n), (0, 1), (0, 1)))
        res = blk.run([(x, col(cases, 0)), (y, col(cases, 1)), (o, col(cases, 2)),
                       (c, col(cases, 3))])
        rx, ry, ro = res.read(x), res.read(y), res.read(o)
        for j, (xv, yv, ov, cv) in enumerate(cases):
            g = cv if use_ctrl else 1
            assert rx[j] == xv and ry[j] == yv
            assert ro[j] == ov ^ (g & int(xv < yv))
        blk.assert_cost(A.cost_lt(n, use_ctrl, impl))


@pytest.mark.parametrize("impl", ("ttk", "gidney"))
@pytest.mark.parametrize("n", range(1, 6))
def test_lt_const_exhaustive(n, impl):
    for C in range(-1, 2 ** n + 2):
        for use_ctrl in (False, True):
            x, o, c = R(n, "x"), R(1, "o"), R(1, "c")
            blk = Block(x, o, c)
            A.lt_const(blk.b, x, C, o[0], blk.pool, ctrl=c[0] if use_ctrl else None, impl=impl)
            cases = list(itertools.product(range(2 ** n), (0, 1), (0, 1)))
            res = blk.run([(x, col(cases, 0)), (o, col(cases, 1)), (c, col(cases, 2))])
            rx, ro = res.read(x), res.read(o)
            for j, (xv, ov, cv) in enumerate(cases):
                g = cv if use_ctrl else 1
                assert rx[j] == xv and ro[j] == ov ^ (g & int(xv < C)), (C, xv, cv)
            blk.assert_cost(A.cost_lt_const(n, C, impl))


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("n", range(1, 6))
def test_add_const_exhaustive(n, impl):
    consts = list(range(2 ** n)) + [-3, 2 ** n + 5]
    for C, use_ctrl, carry, op in itertools.product(consts, (False, True), (False, True),
                                                    ("add", "sub")):
        if carry and not 0 <= C < 2 ** n:
            continue
        y, z, c = R(n, "y"), R(1, "z"), R(1, "c")
        blk = Block(y, z, c)
        ctrl = c[0] if use_ctrl else None
        zz = z[0] if carry else None
        if op == "add":
            A.add_const(blk.b, C, y, blk.pool, ctrl=ctrl, cout=zz, impl=impl)
        else:
            A.sub_const(blk.b, C, y, blk.pool, ctrl=ctrl, bout=zz, impl=impl)
        cases = list(itertools.product(range(2 ** n), (0, 1), (0, 1)))
        res = blk.run([(y, col(cases, 0)), (z, col(cases, 1)), (c, col(cases, 2))])
        ry, rz = res.read(y), res.read(z)
        for j, (yv, zv, cv) in enumerate(cases):
            g = cv if use_ctrl else 1
            if op == "add":
                s, flag = yv + g * C, (yv + g * C) >> n
            else:
                s, flag = yv - g * C, int(yv - g * C < 0)
            assert ry[j] == s % 2 ** n, (C, op, yv, cv)
            assert rz[j] == (zv ^ flag if carry else zv)
        blk.assert_cost(A.cost_add_const(n, C, carry, impl))


@pytest.mark.parametrize("n", range(1, 6))
def test_is_zero_exhaustive(n):
    for use_ctrl, mbu in itertools.product((False, True), (False, True)):
        r, o, c = R(n, "r"), R(1, "o"), R(1, "c")
        blk = Block(r, o, c)
        A.is_zero(blk.b, r, o[0], blk.pool, ctrl=c[0] if use_ctrl else None, mbu=mbu)
        cases = list(itertools.product(range(2 ** n), (0, 1), (0, 1)))
        res = blk.run([(r, col(cases, 0)), (o, col(cases, 1)), (c, col(cases, 2))])
        rr, ro = res.read(r), res.read(o)
        for j, (rv, ov, cv) in enumerate(cases):
            g = cv if use_ctrl else 1
            assert rr[j] == rv and ro[j] == ov ^ (g & int(rv == 0))
        blk.assert_cost(A.cost_is_zero(n, use_ctrl, mbu))


# ---------------------------------------------------------------------------
# Aritmética modular
# ---------------------------------------------------------------------------
def _check_mod_add(q, pairs, op, use_ctrl, adder):
    n = q.bit_length()
    x, y, c = R(n, "x"), R(n, "y"), R(1, "c")
    blk = Block(x, y, c)
    fn = A.mod_add if op == "add" else A.mod_sub
    fn(blk.b, x, y, q, blk.pool, ctrl=c[0] if use_ctrl else None, adder=adder)
    cases = [(xv, yv, cv) for xv, yv in pairs for cv in (0, 1)]
    res = blk.run([(x, col(cases, 0)), (y, col(cases, 1)), (c, col(cases, 2))])
    rx, ry, rc = res.read(x), res.read(y), res.read(c)
    sgn = 1 if op == "add" else -1
    for j, (xv, yv, cv) in enumerate(cases):
        g = cv if use_ctrl else 1
        assert rx[j] == xv and rc[j] == cv
        assert ry[j] == (yv + sgn * g * xv) % q, (q, op, xv, yv, cv)
    blk.assert_cost(A.cost_mod_add(n, use_ctrl, adder))


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", (3,) + SMALL_Q)
def test_mod_add_sub_exhaustive(q, adder):
    pairs = list(itertools.product(range(q), range(q)))
    assert any(xv + yv == q for xv, yv in pairs)
    for op, use_ctrl in itertools.product(("add", "sub"), (False, True)):
        _check_mod_add(q, pairs, op, use_ctrl, adder)


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", BIG_Q)
def test_mod_add_sub_random(q, adder):
    rng = random.Random(q)
    pairs = mod_cases(q, rng, 300)
    for op, use_ctrl in itertools.product(("add", "sub"), (False, True)):
        _check_mod_add(q, pairs, op, use_ctrl, adder)


def _check_mod_add_const(q, C, ys, op, use_ctrl, adder):
    n = q.bit_length()
    y, c = R(n, "y"), R(1, "c")
    blk = Block(y, c)
    fn = A.mod_add_const if op == "add" else A.mod_sub_const
    fn(blk.b, C, y, q, blk.pool, ctrl=c[0] if use_ctrl else None, adder=adder)
    cases = [(yv, cv) for yv in ys for cv in (0, 1)]
    res = blk.run([(y, col(cases, 0)), (c, col(cases, 1))])
    ry = res.read(y)
    sgn = 1 if op == "add" else -1
    for j, (yv, cv) in enumerate(cases):
        g = cv if use_ctrl else 1
        assert ry[j] == (yv + sgn * g * C) % q, (q, C, op, yv, cv)
    Ceff = C % q if op == "add" else (-C) % q
    blk.assert_cost(A.cost_mod_add_const(n, q, Ceff, adder))


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", SMALL_Q)
def test_mod_add_const_exhaustive(q, adder):
    for C in list(range(q)) + [-3, q + 2]:
        for op, use_ctrl in itertools.product(("add", "sub"), (False, True)):
            _check_mod_add_const(q, C, range(q), op, use_ctrl, adder)


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", BIG_Q)
def test_mod_add_const_random(q, adder):
    rng = random.Random(7 * q)
    ys = [0, 1, q - 1, q // 2] + [rng.randrange(q) for _ in range(150)]
    for C in (1, 2, q - 1, q // 2, rng.randrange(q), 3 * 2 ** (q.bit_length() - 3)):
        for op, use_ctrl in itertools.product(("add", "sub"), (False, True)):
            _check_mod_add_const(q, C, ys, op, use_ctrl, adder)


def _check_dbl(q, xs, adder):
    n = q.bit_length()
    for op in ("dbl", "halve"):
        x = R(n, "x")
        blk = Block(x)
        (A.mod_dbl if op == "dbl" else A.mod_halve)(blk.b, x, q, blk.pool, adder=adder)
        res = blk.run([(x, list(xs))])
        inv2 = pow(2, -1, q)
        exp = [(2 * v if op == "dbl" else v * inv2) % q for v in xs]
        assert res.read(x) == exp
        blk.assert_cost(A.cost_mod_dbl(n, adder))


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", (3,) + SMALL_Q)
def test_mod_dbl_halve_exhaustive(q, adder):
    _check_dbl(q, range(q), adder)


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", BIG_Q)
def test_mod_dbl_halve_random(q, adder):
    rng = random.Random(3 * q)
    _check_dbl(q, [0, 1, q - 1, q // 2, q // 2 + 1] + [rng.randrange(q) for _ in range(300)],
               adder)


def _check_neg(q, xs, use_ctrl, adder):
    n = q.bit_length()
    x, c = R(n, "x"), R(1, "c")
    blk = Block(x, c)
    A.mod_neg(blk.b, x, q, blk.pool, ctrl=c[0] if use_ctrl else None, adder=adder)
    cases = [(xv, cv) for xv in xs for cv in (0, 1)]
    res = blk.run([(x, col(cases, 0)), (c, col(cases, 1))])
    rx = res.read(x)
    for j, (xv, cv) in enumerate(cases):
        g = cv if use_ctrl else 1
        assert rx[j] == (-xv % q if g else xv), (q, xv, cv)
    blk.assert_cost(A.cost_mod_neg(n, use_ctrl, adder))


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", (3,) + SMALL_Q)
def test_mod_neg_exhaustive(q, adder):
    for use_ctrl in (False, True):
        _check_neg(q, range(q), use_ctrl, adder)   # inclui x = 0


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", BIG_Q)
def test_mod_neg_random(q, adder):
    rng = random.Random(11 * q)
    for use_ctrl in (False, True):
        _check_neg(q, [0, 1, q - 1] + [rng.randrange(q) for _ in range(200)], use_ctrl, adder)


def _check_square_sub(q, cases, ctrl_mode, adder):
    """cases: (y, acc, c).  ctrl_mode: None (sem ctrl) ou 'q' (qubit de controle)."""
    n = q.bit_length()
    y, acc, c = R(n, "y"), R(n, "acc"), R(1, "c")
    blk = Block(y, acc, c)
    A.mod_square_sub(blk.b, y, acc, q, blk.pool, ctrl=c[0] if ctrl_mode else None,
                     adder=adder)
    res = blk.run([(y, col(cases, 0)), (acc, col(cases, 1)), (c, col(cases, 2))])
    ry, racc = res.read(y), res.read(acc)
    for j, (yv, av, cv) in enumerate(cases):
        g = cv if ctrl_mode else 1
        assert ry[j] == yv
        exp = (av - yv * yv) % q if g else av   # ctrl=0: identidade EXATA (inclusive y ≥ q)
        assert racc[j] == exp, (q, yv, av, cv)
    blk.assert_cost(A.cost_mod_square_sub(n, bool(ctrl_mode), adder))


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", SMALL_Q)
def test_mod_square_sub_exhaustive(q, adder):
    n = q.bit_length()
    # com controle: ctrl=1 para y ∈ [0, q); ctrl=0 para y ARBITRÁRIO em [0, 2^n)
    cases = [(yv, av, 1) for yv in range(q) for av in range(q)]
    cases += [(yv, av, 0) for yv in range(2 ** n) for av in range(q)]
    _check_square_sub(q, cases, "q", adder)
    _check_square_sub(q, [(yv, av, 0) for yv in range(q) for av in range(q)], None, adder)


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", BIG_Q)
def test_mod_square_sub_random(q, adder):
    n = q.bit_length()
    rng = random.Random(5 * q)
    cases = [(rng.randrange(q), rng.randrange(q), 1) for _ in range(120)]
    cases += [(0, 0, 1), (q - 1, 0, 1), (1, q - 1, 1)]
    cases += [(rng.randrange(2 ** n), rng.randrange(q), 0) for _ in range(60)]
    cases += [(2 ** n - 1, q - 1, 0)]
    _check_square_sub(q, cases, "q", adder)


@pytest.mark.parametrize("adder", ADDERS)
@pytest.mark.parametrize("q", (5, 7, 11, 13))
def test_mod_mul_add_exhaustive(q, adder):
    n = q.bit_length()
    for use_ctrl in (False, True):
        a, y, acc, c = R(n, "a"), R(n, "y"), R(n, "acc"), R(1, "c")
        blk = Block(a, y, acc, c)
        A.mod_mul_add(blk.b, a, y, acc, q, blk.pool, ctrl=c[0] if use_ctrl else None,
                      adder=adder)
        cases = list(itertools.product(range(q), range(q), range(q), (0, 1)))
        res = blk.run([(a, col(cases, 0)), (y, col(cases, 1)), (acc, col(cases, 2)),
                       (c, col(cases, 3))])
        ra, ry, racc = res.read(a), res.read(y), res.read(acc)
        for j, (av, yv, accv, cv) in enumerate(cases):
            g = cv if use_ctrl else 1
            assert ra[j] == av and ry[j] == yv
            assert racc[j] == (accv + g * av * yv) % q
        blk.assert_cost(A.cost_mod_mul_add(n, use_ctrl, adder))


# ---------------------------------------------------------------------------
# Uso dentro de Bézout: pool com qubits emprestados (pool.lend)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("q", (13, 31, 251))
def test_bezout_pattern_with_lent_pool(q):
    """~2n chamadas alternadas de mod_dbl / mod_add controlado com n qubits emprestados.

    Com o registrador de n qubits emprestado (como o x zerado em inplace_mul), o pool só
    precisa CRIAR 1 qubit novo (pico n+1 − n) e o registrador emprestado volta a |0>.
    """
    n = q.bit_length()
    r, s, g, lent = R(n, "r"), R(n, "s"), R(2 * n, "g"), R(n, "lent")
    blk = Block(r, s, g, lent)
    blk.pool.lend(lent)
    for j in range(2 * n):
        A.mod_dbl(blk.b, s, q, blk.pool)
        A.mod_add(blk.b, r, s, q, blk.pool, ctrl=g[j])
    blk.pool.reclaim(lent)
    assert len(blk.pool.qubits) == 1          # só 1 qubit novo
    rng = random.Random(q)
    cases = [(rng.randrange(q), rng.randrange(q), rng.randrange(2 ** (2 * n)))
             for _ in range(200)] + [(q - 1, 1, 2 ** (2 * n) - 1), (0, 0, 0)]
    blk.U = r + s + g + lent + blk.pool.qubits
    res = simulate(blk.b, blk.U, [(r, col(cases, 0)), (s, col(cases, 1)), (g, col(cases, 2))])
    assert res.dirty_cases(lent + blk.pool.qubits) == []
    rs = res.read(s)
    for j, (rv, sv, gv) in enumerate(cases):
        e = sv
        for k in range(2 * n):
            e = (2 * e + ((gv >> k) & 1) * rv) % q
        assert rs[j] == e
    td, _ = A.cost_mod_dbl(n)
    ta, _ = A.cost_mod_add(n, ctrl=True)
    assert blk.metrics()["toffoli"] == 2 * n * (td + ta)


# ---------------------------------------------------------------------------
# Equivalência revsim × Qiskit (Operator) em blocos pequenos (≤ 12 qubits)
# ---------------------------------------------------------------------------
def _operator_matches(blk: Block, regs: list[QuantumRegister]):
    from qiskit.quantum_info import Operator

    qc = blk.b.to_qiskit(regs, blk.pool)
    k = qc.num_qubits
    assert k <= 12
    allq = list(qc.qubits)
    res = simulate(blk.b, allq, [(allq, list(range(2 ** k)))])
    perm = res.read(allq)
    P = np.zeros((2 ** k, 2 ** k))
    P[perm, np.arange(2 ** k)] = 1.0
    U = Operator(qc).data
    assert np.allclose(U, P), "revsim e Qiskit discordam"


def test_qiskit_equivalence_cadd_ttk():
    a, y, z, c = (QuantumRegister(2, "a"), QuantumRegister(2, "y"), QuantumRegister(1, "z"),
                  QuantumRegister(1, "c"))
    blk = Block(list(a), list(y), list(z), list(c))
    A.cadd(blk.b, c[0], list(a), list(y), blk.pool, cout=z[0])
    _operator_matches(blk, [a, y, z, c])


def test_qiskit_equivalence_gidney_sub():
    a, y, z = QuantumRegister(3, "a"), QuantumRegister(3, "y"), QuantumRegister(1, "z")
    blk = Block(list(a), list(y), list(z))
    A.sub(blk.b, list(a), list(y), blk.pool, bout=z[0], impl="gidney")
    assert any(nm == "and_u" for nm, _ in blk.b.ops)
    _operator_matches(blk, [a, y, z])


def test_qiskit_equivalence_mod_dbl():
    x = QuantumRegister(3, "x")
    blk = Block(list(x))
    A.mod_dbl(blk.b, list(x), 5, blk.pool)
    _operator_matches(blk, [x])


def test_qiskit_equivalence_mod_add_ctrl():
    x, y, c = QuantumRegister(3, "x"), QuantumRegister(3, "y"), QuantumRegister(1, "c")
    blk = Block(list(x), list(y), list(c))
    A.mod_add(blk.b, list(x), list(y), 5, blk.pool, ctrl=c[0])
    _operator_matches(blk, [x, y, c])     # 3 + 3 + 1 + (n+1 = 4) = 11 qubits


# ---------------------------------------------------------------------------
# Regras de construção e validação
# ---------------------------------------------------------------------------
def test_only_primitive_gates():
    n, q = 4, 13
    x, y, acc, c = R(n, "x"), R(n, "y"), R(n, "acc"), R(1, "c")
    pool = AncillaPool()
    for adder in ADDERS:
        b = RevBuilder()
        A.mod_add(b, x, y, q, pool, ctrl=c[0], adder=adder)
        A.mod_neg(b, x, q, pool, ctrl=c[0], adder=adder)
        A.mod_square_sub(b, y, acc, q, pool, ctrl=c[0], adder=adder)
        names = {nm for nm, _ in b.ops}
        allowed = {"x", "cx", "ccx", "swap", "cswap"} | ({"and_c", "and_u"} if adder == "gidney"
                                                        else set())
        assert names <= allowed, names
    assert pool.in_use == 0


def test_validation_errors():
    b, pool = RevBuilder(), AncillaPool()
    x, y = R(3, "x"), R(3, "y")
    with pytest.raises(ValueError):
        A.add(b, x, x, pool)                       # registradores sobrepostos
    with pytest.raises(ValueError):
        A.cadd(b, x[0], x, y, pool)                # controle dentro do operando
    with pytest.raises(ValueError):
        A.mod_add(b, x, y, 9, pool)                # q não cabe em 3 bits
    with pytest.raises(ValueError):
        A.mod_dbl(b, x, 6, pool)                   # q par
    with pytest.raises(ValueError):
        A.add(b, x, R(2, "w"), pool)               # tamanhos diferentes
    with pytest.raises(ValueError):
        A.mod_add(b, x, y, 5, pool, adder="xyz")


def test_closed_form_table():
    """As fórmulas fechadas da docstring do módulo (amostradas para alguns n)."""
    for n in range(2, 20):
        assert A.cost_add(n) == (2 * n - 2, 0) and A.cost_add(n, True) == (2 * n - 1, 0)
        assert A.cost_cadd(n) == (3 * n - 2, 0) and A.cost_cadd(n, True) == (3 * n + 1, 1)
        assert A.cost_lt(n) == (2 * n - 1, 0) and A.cost_lt(n, True) == (2 * n + 1, 1)
        assert A.cost_mod_add(n) == (8 * n - 5, n + 1)
        assert A.cost_mod_add(n, True) == (9 * n - 1, n + 1)
        assert A.cost_mod_dbl(n) == (4 * n - 3, n + 1)
        assert A.cost_mod_square_sub(n, True)[0] == n * (9 * n - 1) + 2 * (n - 1) * (4 * n - 3) + 2 * n
        assert A.cost_mod_add(n, True, "gidney") == (5 * n + 1, 2 * n)
        assert A.cost_mod_dbl(n, "gidney") == (2 * n - 1, 2 * n)
