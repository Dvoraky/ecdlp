"""Testes de ``ecdlp_opt.modbackend`` e ``ecdlp_opt.sparse_arith`` (§7 de docs/DIVSTEPS.md).

* Primitivas esparsas (somas/comparações de constantes em blocos, teste de zero): exaustivo.
* :class:`SparseBackend` EXATO: exaustivo (todas as entradas, ctrl 0/1) nos primos
  pseudo-Mersenne q ∈ {31, 127, 251, 509, 1021, 2039, 4093}; multiplicações exaustivas até
  q = 251 e aleatórias acima.
* :class:`GenericBackend`: exaustivo em q ∈ {5, 7, 11, 13} (adders cdkm/gidney/lean).
* Modo ORÇAMENTADO em secp256k1: N entradas aleatórias por operação (simulação do
  circuito), comparação bit a bit com os modelos clássicos de ``sparse_arith``, taxa de falha
  empírica × estimativa analítica.
* Custos: as fórmulas ``cost_*`` batem EXATAMENTE com o circuito construído (Toffolis e pico
  de ancillas = ``pool.num_created``), inclusive em n = 256; comparação com o genérico.

Toda simulação usa ``shor.simulate_checked`` (confere cada ``and_c``/``and_u``) e exige
ancillas limpas.  Rode via ``scripts/py -m pytest tests/test_modbackend.py``.
"""
from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pytest
from qiskit import QuantumRegister
from qiskit.circuit import Qubit

from ecdlp_opt import sparse_arith as S
from ecdlp_opt.core import INVERSE_NAME, AncillaPool, RevBuilder
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.modbackend import (GenericBackend, ModBackend, SparseBackend, horner_offset,
                                  horner_plan, horner_start, make_backend)
from ecdlp_opt.shor import simulate_checked

PM_PRIMES = (31, 127, 251, 509, 1021, 2039, 4093)
GEN_PRIMES = (5, 7, 11, 13)
P256 = 2 ** 256 - 2 ** 32 - 977
CHUNK = 1 << 21


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def R(n: int, name: str) -> list:
    return list(QuantumRegister(n, name))


class Blk:
    """Bloco em construção (builder + pool) com simulação conferida e checagem de custo."""

    def __init__(self, *regs):
        self.b = RevBuilder()
        self.pool = AncillaPool()
        self.regs = regs

    @property
    def U(self):
        return [q for r in self.regs for q in r] + self.pool.qubits

    def sim(self, inputs):
        assert self.pool.in_use == 0, "ancillas não devolvidas ao pool"
        res = simulate_checked(self.b, self.U, inputs)
        return res

    def assert_clean(self, res):
        assert len(res.dirty_cases(self.pool.qubits)) == 0, "ancilla suja"

    def assert_cost(self, cost):
        tof = builder_metrics(self.b, self.U)["toffoli"]
        assert (tof, self.pool.num_created) == tuple(cost), \
            f"(Toffolis, pico) medidos {(tof, self.pool.num_created)} != fórmula {tuple(cost)}"


def decode(idx: np.ndarray, dims) -> list[np.ndarray]:
    """Índice misto (primeira dimensão mais significativa) -> lista de arrays."""
    out = []
    for d in reversed(dims):
        out.append(idx % d)
        idx = idx // d
    return out[::-1]


def run_exhaustive(blk: Blk, regs, dims, check, chunk: int = CHUNK) -> None:
    """Simula todas as combinações (produto de ``dims``) em lotes; ``check(res, vals)``."""
    total = int(np.prod(dims))
    for s in range(0, total, chunk):
        idx = np.arange(s, min(total, s + chunk), dtype=np.int64)
        vals = decode(idx, dims)
        res = blk.sim([(r, v) for r, v in zip(regs, vals)])
        blk.assert_clean(res)
        check(res, vals)


# -- valores grandes (n = 256): entrada qubit a qubit e leitura via bytes -------------
def big_inputs(reg, vals) -> list:
    nbytes = (len(reg) + 7) // 8
    raw = np.frombuffer(b"".join(int(v).to_bytes(nbytes, "little") for v in vals),
                        dtype=np.uint8).reshape(len(vals), nbytes)
    bits = np.unpackbits(raw, axis=1, bitorder="little")
    return [([q], bits[:, i].astype(np.int64)) for i, q in enumerate(reg)]


def _col_bits(col: int, batch: int) -> np.ndarray:
    raw = np.frombuffer(col.to_bytes((batch + 7) // 8, "little"), dtype=np.uint8)
    return np.unpackbits(raw, bitorder="little")[:batch]


def read_big(res, reg) -> list[int]:
    M = np.stack([_col_bits(res.state[res.index[q]], res.batch) for q in reg])
    P = np.packbits(M, axis=0, bitorder="little")
    return [int.from_bytes(P[:, j].tobytes(), "little") for j in range(res.batch)]


def dirty_mask(res, qubits) -> np.ndarray:
    m = np.zeros(res.batch, dtype=bool)
    m[res.dirty_cases(qubits)] = True
    return m


class CountBuilder(RevBuilder):
    """Construtor que só CONTA Toffolis (n = 256 sem guardar a lista de portas)."""

    TOF = {"ccx": 1, "cswap": 1, "and_c": 1}

    def __init__(self):
        super().__init__()
        self.toffoli = 0

    def _add(self, name, *qs):
        if len(set(qs)) != len(qs):
            raise ValueError("porta com qubits repetidos")
        self.toffoli += self.TOF.get(name, 0)

    def extend(self, ops):
        for nm, qs in ops:
            self._add(nm, *qs)

    def extend_inverse(self, ops):
        for nm, qs in reversed(list(ops)):
            self._add(INVERSE_NAME[nm], *qs)


def sparse_configs(q: int) -> list[SparseBackend]:
    """Exato com blocos (padrão), exato em uma passada e exato com comparador TTK."""
    n = q.bit_length()
    return [SparseBackend(q), SparseBackend(q, block=n + 1),
            SparseBackend(q, block=2, cmp_impl="gidney")]


# ---------------------------------------------------------------------------
# 1. Primitivas esparsas
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("block", [None, 2, 3])
@pytest.mark.parametrize("m", range(1, 6))
def test_const_add_sub_exhaustive(m, block):
    for D in range(-1, (1 << m) + 1):
        for use_ctrl in (False, True):
            for use_cout in (False, True):
                if use_cout and not 0 <= D < (1 << m):
                    continue
                for op in ("add", "sub"):
                    y, c, o = R(m, "y"), R(1, "c"), R(1, "o")
                    blk = Blk(y, c, o)
                    fn = S.const_add if op == "add" else S.const_sub
                    kw = {"cout" if op == "add" else "bout": o[0] if use_cout else None}
                    fn(blk.b, D, y, blk.pool, ctrl=c[0] if use_ctrl else None, block=block, **kw)

                    def check(res, vals):
                        ys, cs = vals
                        g = cs if use_ctrl else 1
                        v = ys + g * D if op == "add" else ys - g * D
                        assert (res.values(y) == v % (1 << m)).all(), (D, op)
                        flag = (v >> m) & 1 if op == "add" else (v < 0).astype(int)
                        assert (res.values(o) == (flag if use_cout else 0)).all()
                        assert (res.values(c) == cs).all()
                    run_exhaustive(blk, (y, c), (1 << m, 2), check)
                    blk.assert_cost(S.cost_const_add(m, D, use_ctrl, use_cout, block))


@pytest.mark.parametrize("block", [None, 2, 3])
@pytest.mark.parametrize("m", range(1, 6))
def test_const_lt_and_zero_test_exhaustive(m, block):
    for use_ctrl in (False, True):
        for C in range(-1, (1 << m) + 2):
            y, c, o = R(m, "y"), R(1, "c"), R(1, "o")
            blk = Blk(y, c, o)
            S.const_lt(blk.b, y, C, o[0], blk.pool, ctrl=c[0] if use_ctrl else None,
                       block=block)

            def check(res, vals):
                ys, cs = vals
                exp = (ys < C).astype(int) & (cs if use_ctrl else 1)
                assert (res.values(o) == exp).all() and (res.values(y) == ys).all()
            run_exhaustive(blk, (y, c), (1 << m, 2), check)
            blk.assert_cost(S.cost_const_lt(m, C, use_ctrl, block))
        y, c, o = R(m, "y"), R(1, "c"), R(1, "o")
        blk = Blk(y, c, o)
        S.zero_test(blk.b, y, o[0], blk.pool, ctrl=c[0] if use_ctrl else None, block=block)

        def check_z(res, vals):
            ys, cs = vals
            exp = (ys == 0).astype(int) & (cs if use_ctrl else 1)
            assert (res.values(o) == exp).all() and (res.values(y) == ys).all()
        run_exhaustive(blk, (y, c), (1 << m, 2), check_z)
        blk.assert_cost(S.cost_zero_test(m, use_ctrl, block))


def test_long_chains_blocked_random():
    """Cadeias longas (m = 40) em blocos de 7: soma/comparação/zero contra Python."""
    rng = random.Random(7)
    m = 40
    for D in (1, (1 << m) - 1, rng.getrandbits(m) | 1, rng.getrandbits(m - 3) << 3):
        y, c, o = R(m, "y"), R(1, "c"), R(1, "o")
        blk = Blk(y, c, o)
        S.const_add(blk.b, D, y, blk.pool, ctrl=c[0], cout=o[0], block=7)
        ys = [rng.getrandbits(m) for _ in range(300)] + [0, (1 << m) - 1, (1 << m) - D]
        cs = [rng.getrandbits(1) for _ in ys]
        res = blk.sim(big_inputs(y, ys) + [(c, np.array(cs))])
        blk.assert_clean(res)
        out, ov = read_big(res, y), read_big(res, o)
        for yv, cv, r, f in zip(ys, cs, out, ov):
            s = yv + cv * D
            assert r == s % (1 << m) and f == s >> m
        blk.assert_cost(S.cost_const_add(m, D, True, True, 7))
        z = R(1, "z")
        blk = Blk(y, c, o, z)
        S.const_lt(blk.b, y, D, o[0], blk.pool, ctrl=c[0], block=7)
        S.zero_test(blk.b, y, z[0], blk.pool, block=7)
        res = blk.sim(big_inputs(y, ys) + [(c, np.array(cs))])
        blk.assert_clean(res)
        for yv, cv, f, zz in zip(ys, cs, read_big(res, o), read_big(res, z)):
            assert f == (cv & int(yv < D)) and zz == int(yv == 0)


# ---------------------------------------------------------------------------
# 2. SparseBackend EXATO: primitivas modulares exaustivas
# ---------------------------------------------------------------------------
def _mod_add_block(be: ModBackend, op: str, use_ctrl: bool):
    n = be.n
    x, y, c = R(n, "x"), R(n, "y"), R(1, "c")
    blk = Blk(x, y, c)
    fn = be.mod_add if op == "add" else be.mod_sub
    fn(blk.b, x, y, blk.pool, ctrl=c[0] if use_ctrl else None)
    return blk, x, y, c


def _check_mod_add_exhaustive(be: ModBackend, op: str, use_ctrl: bool) -> None:
    q = be.q
    blk, x, y, c = _mod_add_block(be, op, use_ctrl)
    sgn = 1 if op == "add" else -1

    def check(res, vals):
        if use_ctrl:
            xs, ys, cs = vals
        else:
            (xs, ys), cs = vals, 1
        assert (res.values(y) == (ys + sgn * cs * xs) % q).all()
        assert (res.values(x) == xs).all()
    if use_ctrl:
        run_exhaustive(blk, (x, y, c), (q, q, 2), check)
    else:
        run_exhaustive(blk, (x, y), (q, q), check)
    blk.assert_cost(be.cost_mod_add(use_ctrl))


@pytest.mark.parametrize("op", ["add", "sub"])
@pytest.mark.parametrize("q", PM_PRIMES)
def test_sparse_exact_mod_add_exhaustive(q, op):
    be = SparseBackend(q)
    _check_mod_add_exhaustive(be, op, True)
    _check_mod_add_exhaustive(be, op, False)


@pytest.mark.parametrize("q", (31, 251, 1021))
def test_sparse_exact_mod_add_variants(q):
    """Uma passada (block > n) e blocos de 2 com comparador de Gidney."""
    for be in sparse_configs(q)[1:]:
        _check_mod_add_exhaustive(be, "add", True)


@pytest.mark.parametrize("q", PM_PRIMES)
def test_sparse_exact_dbl_halve_neg_exhaustive(q):
    for be in sparse_configs(q):
        n = be.n
        for op in ("dbl", "halve"):
            x = R(n, "x")
            blk = Blk(x)
            (be.mod_dbl if op == "dbl" else be.mod_halve)(blk.b, x, blk.pool)

            def check(res, vals):
                xs, = vals
                exp = (2 * xs) % q if op == "dbl" else (xs * pow(2, -1, q)) % q
                assert (res.values(x) == exp).all()
            run_exhaustive(blk, (x,), (q,), check)
            blk.assert_cost(be.cost_mod_dbl())
        for use_ctrl in (False, True):
            x, c = R(n, "x"), R(1, "c")
            blk = Blk(x, c)
            be.mod_neg(blk.b, x, blk.pool, ctrl=c[0] if use_ctrl else None)

            def check_n(res, vals):
                xs, cs = vals
                g = cs if use_ctrl else 1
                assert (res.values(x) == np.where(g == 1, (-xs) % q, xs)).all()
            run_exhaustive(blk, (x, c), (q, 2), check_n)
            blk.assert_cost(be.cost_mod_neg(use_ctrl))


@pytest.mark.parametrize("q", PM_PRIMES)
def test_sparse_exact_mod_add_const(q):
    rng = random.Random(q)
    if q <= 127:
        consts = list(range(q)) + [q, q + 3, -1, 2 * q - 1]
    else:
        n = q.bit_length()
        consts = [0, 1, 2, q - 1, q - 2, q // 2, (1 << (n - 1)), (1 << n) - q, -5,
                  q + 7] + rng.sample(range(q), 6)
    for be in sparse_configs(q)[:2]:
        for C in consts:
            for use_ctrl in (False, True):
                y, c = R(be.n, "y"), R(1, "c")
                blk = Blk(y, c)
                be.mod_add_const(blk.b, C, y, blk.pool, ctrl=c[0] if use_ctrl else None)

                def check(res, vals):
                    ys, cs = vals
                    g = cs if use_ctrl else 1
                    assert (res.values(y) == (ys + g * C) % q).all(), C
                run_exhaustive(blk, (y, c), (q, 2), check)
                blk.assert_cost(be.cost_mod_add_const(C, use_ctrl))
        y = R(be.n, "y")
        blk = Blk(y)
        be.mod_sub_const(blk.b, 5, y, blk.pool)
        run_exhaustive(blk, (y,), (q,),
                       lambda res, v: (res.values(y) == (v[0] - 5) % q).all() or pytest.fail())


# ---------------------------------------------------------------------------
# 3. Multiplicações (Horner) — exaustivo até q = 251, aleatório acima
# ---------------------------------------------------------------------------
def _mul_block(be: ModBackend, kind: str, use_ctrl: bool, m: int | None = None,
               acc_zero: bool = False, inverse: bool = False):
    n = be.n
    m = n if m is None else m
    a, y, acc, c = R(m, "a"), R(n, "y"), R(n, "acc"), R(1, "c")
    blk = Blk(a, y, acc, c)
    ctrl = c[0] if use_ctrl else None
    if kind == "mul":
        be.mod_mul_add(blk.b, a, y, acc, blk.pool, ctrl=ctrl, acc_zero=acc_zero,
                       inverse=inverse)
    elif kind == "signed":
        be.mod_mul_add_signed(blk.b, a, y, acc, blk.pool, ctrl=ctrl, acc_zero=acc_zero,
                              inverse=inverse)
    else:
        be.mod_square_sub(blk.b, y, acc, blk.pool, ctrl=ctrl, acc_zero=acc_zero,
                          inverse=inverse)
    return blk, a, y, acc, c


def _signed(A: np.ndarray, m: int) -> np.ndarray:
    return np.where(A >> (m - 1), A - (1 << m), A)


def _mul_expected(q, kind, As, ys, accs, cs, m, inverse=False):
    sgn = -1 if inverse else 1
    if kind == "mul":
        return (accs + sgn * cs * (As % q) * ys) % q
    if kind == "signed":
        return (accs + sgn * cs * (_signed(As, m) % q) * ys) % q
    return (accs - sgn * cs * ys * ys) % q


def _check_mul(be, kind, use_ctrl, exhaustive, samples=0, m=None, acc_zero=False,
               inverse=False, seed=0):
    q, n = be.q, be.n
    if kind == "square":
        m = n
    m = n if m is None else m
    blk, a, y, acc, c = _mul_block(be, kind, use_ctrl, m, acc_zero, inverse)
    mA = q if kind == "mul" and m == n else 1 << m

    def check(res, vals):
        As, ys, accs, cs = vals
        g = cs if use_ctrl else np.ones_like(cs)
        assert (res.values(acc) == _mul_expected(q, kind, As, ys, accs, g, m, inverse)).all()
        assert (res.values(y) == ys).all()
        if kind != "square":
            assert (res.values(a) == As).all()

    if exhaustive:
        dims = (1 if kind == "square" else mA, q, 1 if acc_zero else q, 2 if use_ctrl else 1)

        def check_ex(res, vals):
            As, ys, accs, cs = vals
            if kind == "square":
                As = ys
            check(res, [As, ys, accs, cs])
        regs = (a, y, acc, c)
        total = int(np.prod(dims))
        for s in range(0, total, CHUNK):
            idx = np.arange(s, min(total, s + CHUNK), dtype=np.int64)
            As, ys, accs, cs = decode(idx, dims)
            if kind == "square":
                As = np.zeros_like(ys)
            if not use_ctrl:
                cs = np.zeros_like(ys)
            inputs = [(y, ys), (acc, accs), (c, cs)] + ([] if kind == "square" else [(a, As)])
            res = blk.sim(inputs)
            blk.assert_clean(res)
            check_ex(res, [As, ys, accs, cs if use_ctrl else np.ones_like(cs)])
    else:
        rng = np.random.default_rng(seed)
        As = rng.integers(0, mA, samples)
        ys = rng.integers(0, q, samples)
        accs = np.zeros(samples, dtype=np.int64) if acc_zero else rng.integers(0, q, samples)
        cs = rng.integers(0, 2, samples) if use_ctrl else np.zeros(samples, dtype=np.int64)
        if kind == "square":
            As = ys
        inputs = [(y, ys), (acc, accs), (c, cs)] + ([] if kind == "square" else [(a, As)])
        res = blk.sim(inputs)
        blk.assert_clean(res)
        check(res, [As, ys, accs, cs if use_ctrl else np.ones_like(cs)])
    blk.assert_cost(_horner_cost(be, kind, use_ctrl, m, acc_zero))


def _horner_cost(be, kind, use_ctrl, m=None, acc_zero=False):
    if kind == "square":
        return be.cost_mod_square_sub(use_ctrl, acc_zero)
    if kind == "signed":
        return be.cost_mod_mul_add_signed(m, use_ctrl, acc_zero)
    return be.cost_mod_mul_add(m, use_ctrl, acc_zero)


@pytest.mark.parametrize("q", (31, 127, 251))
def test_sparse_exact_mul_exhaustive(q):
    be = SparseBackend(q)
    for kind in ("mul", "square"):
        for use_ctrl in (True, False):
            _check_mul(be, kind, use_ctrl, exhaustive=True)


@pytest.mark.parametrize("q", (31, 127, 251))
def test_sparse_exact_signed_mul(q):
    """A com m = n+2 bits em complemento de dois; exaustivo em (A, y, acc) para q = 31."""
    be = SparseBackend(q)
    m = be.n + 2
    if q == 31:
        _check_mul(be, "signed", True, exhaustive=True, m=m)
    else:
        _check_mul(be, "signed", True, exhaustive=False, samples=60000, m=m, seed=q)
    _check_mul(be, "signed", False, exhaustive=False, samples=20000, m=m, seed=q + 1)
    _check_mul(be, "signed", True, exhaustive=False, samples=20000, m=m, acc_zero=True,
               seed=q + 2)
    _check_mul(be, "signed", True, exhaustive=False, samples=5000, m=1, seed=q + 3)


@pytest.mark.parametrize("q", (509, 1021, 2039, 4093))
def test_sparse_exact_mul_random(q):
    be = SparseBackend(q)
    for i, kind in enumerate(("mul", "square", "signed")):
        _check_mul(be, kind, True, exhaustive=False, samples=20000,
                   m=be.n + 3 if kind == "signed" else None, seed=q + i)
    _check_mul(be, "mul", False, exhaustive=False, samples=20000, seed=q + 9)


@pytest.mark.parametrize("q", (31, 251))
def test_mul_inverse_and_acc_zero(q):
    """``inverse=True`` = circuito inverso exato (acc ← acc − ctrl·a·y); ``acc_zero``."""
    be = SparseBackend(q)
    for kind in ("mul", "signed", "square"):
        _check_mul(be, kind, True, exhaustive=False, samples=20000, inverse=True,
                   m=be.n + 1 if kind == "signed" else None, seed=3)
    _check_mul(be, "mul", True, exhaustive=False, samples=20000, acc_zero=True, seed=4)
    # inverso emitido passo a passo == inverso do bloco inteiro (mesma lista de portas)
    n = be.n
    a, y, acc, c = R(n, "a"), R(n, "y"), R(n, "acc"), R(1, "c")
    b1, b2 = RevBuilder(), RevBuilder()
    pool = AncillaPool()
    be.mod_mul_add(b1, a, y, acc, pool, ctrl=c[0], inverse=True)
    b2.inverse_of(be.mod_mul_add, a, y, acc, pool, ctrl=c[0])
    assert b1.ops == b2.ops


# ---------------------------------------------------------------------------
# 4. GenericBackend (primos quaisquer)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("adder", GenericBackend.ADDERS)
@pytest.mark.parametrize("q", GEN_PRIMES)
def test_generic_backend_exhaustive(q, adder):
    be = GenericBackend(q, adder=adder)
    n = be.n
    for op in ("add", "sub"):
        for use_ctrl in (True, False):
            _check_mod_add_exhaustive(be, op, use_ctrl)
    for op in ("dbl", "halve"):
        x = R(n, "x")
        blk = Blk(x)
        (be.mod_dbl if op == "dbl" else be.mod_halve)(blk.b, x, blk.pool)
        run_exhaustive(blk, (x,), (q,), lambda res, v: (
            res.values(x) == ((2 * v[0]) % q if op == "dbl" else (v[0] * pow(2, -1, q)) % q)
        ).all() or pytest.fail(op))
        blk.assert_cost(be.cost_mod_dbl())
    for use_ctrl in (False, True):
        x, c = R(n, "x"), R(1, "c")
        blk = Blk(x, c)
        be.mod_neg(blk.b, x, blk.pool, ctrl=c[0] if use_ctrl else None)
        run_exhaustive(blk, (x, c), (q, 2), lambda res, v: (
            res.values(x) == np.where((v[1] if use_ctrl else 1) == 1, (-v[0]) % q, v[0])
        ).all() or pytest.fail("neg"))
        blk.assert_cost(be.cost_mod_neg(use_ctrl))
        for C in range(-1, q + 2):
            y, c = R(n, "y"), R(1, "c")
            blk = Blk(y, c)
            be.mod_add_const(blk.b, C, y, blk.pool, ctrl=c[0] if use_ctrl else None)
            run_exhaustive(blk, (y, c), (q, 2), lambda res, v: (
                res.values(y) == (v[0] + (v[1] if use_ctrl else 1) * C) % q
            ).all() or pytest.fail(f"add_const {C}"))
            blk.assert_cost(be.cost_mod_add_const(C, use_ctrl))
    for use_ctrl in (True, False):
        _check_mul(be, "mul", use_ctrl, exhaustive=True)
        _check_mul(be, "square", use_ctrl, exhaustive=True)
        _check_mul(be, "signed", use_ctrl, exhaustive=True, m=n + 1)


def test_generic_matches_arith_costs():
    """Horner do back-end genérico reproduz os custos de ``arith.cost_mod_mul_add`` etc."""
    from ecdlp_opt import arith
    for n_q in (13, 251, 65521):
        for adder in ("cdkm", "gidney"):
            be = GenericBackend(n_q, adder=adder)
            for ctrl in (False, True):
                assert tuple(be.cost_mod_mul_add(ctrl=ctrl)) == \
                    arith.cost_mod_mul_add(be.n, ctrl=ctrl, adder=adder)
                assert tuple(be.cost_mod_square_sub(ctrl=ctrl)) == \
                    arith.cost_mod_square_sub(be.n, ctrl=ctrl, adder=adder)


def test_backend_factory_and_validation():
    assert isinstance(make_backend("generic", 13), GenericBackend)
    assert isinstance(make_backend("sparse", 251, carry_window=4), SparseBackend)
    with pytest.raises(ValueError):
        make_backend("outro", 13)
    with pytest.raises(ValueError):
        SparseBackend(251, carry_window=2)          # c = 5 tem 3 bits
    with pytest.raises(ValueError):
        SparseBackend(251, cmp_bits=9)
    with pytest.raises(ValueError):
        SparseBackend(250)
    with pytest.raises(ValueError):
        GenericBackend(13, adder="xyz")
    be = SparseBackend(13)
    with pytest.raises(ValueError):
        be.mod_add(RevBuilder(), R(3, "x"), R(4, "y"), AncillaPool())


# ---------------------------------------------------------------------------
# 5. Modo ORÇAMENTADO: circuito == modelo clássico; ctrl = 0 é identidade exata
# ---------------------------------------------------------------------------
def _budget_small_configs():
    """Configurações orçamentadas agressivas em primos pequenos (falhas frequentes)."""
    return [SparseBackend(4093, carry_window=3, cmp_bits=4),
            SparseBackend(2039, carry_window=5, cmp_bits=3, block=3),
            SparseBackend(251, carry_window=3, cmp_bits=2, cmp_impl="ttk")]


@pytest.mark.parametrize("be", _budget_small_configs(), ids=lambda b: b.cfg.describe())
def test_budget_circuit_matches_model_exhaustive(be):
    q, n, cfg = be.q, be.n, be.cfg
    N = 1 << n
    rng = np.random.default_rng(q)
    if q * q <= 70000:      # todos os pares; acima disso, amostra + bordas
        xs, ys = np.repeat(np.arange(q), q), np.tile(np.arange(q), q)
    else:
        xs = np.concatenate([rng.integers(0, q, 60000), [0, q - 1, q - 1, 1, q // 2]])
        ys = np.concatenate([rng.integers(0, q, 60000), [q - 1, q - 1, 1, q - 1, q - q // 2]])
    for op in ("add", "sub"):
        blk, x, y, c = _mod_add_block(be, op, True)
        model = S.model_mod_add if op == "add" else S.model_mod_sub
        res = blk.sim([(x, xs), (y, ys), (c, np.ones(len(xs), dtype=np.int64))])
        out, dm = res.values(y), dirty_mask(res, blk.pool.qubits)
        mod = [model(cfg, int(a), int(v)) for a, v in zip(xs, ys)]
        assert (out == np.array([t[0] for t in mod])).all()
        assert (dm == (np.array([t[1] for t in mod]) != 0)).all()
        # ctrl = 0: identidade exata até para entradas inválidas (x, y ∈ [0, 2^n))
        xi, yi = rng.integers(0, N, 50000), rng.integers(0, N, 50000)
        res = blk.sim([(x, xi), (y, yi), (c, np.zeros(len(xi), dtype=np.int64))])
        blk.assert_clean(res)
        assert (res.values(y) == yi).all() and (res.values(x) == xi).all()
    for op in ("dbl", "halve"):
        x = R(n, "x")
        blk = Blk(x)
        (be.mod_dbl if op == "dbl" else be.mod_halve)(blk.b, x, blk.pool)
        model = S.model_mod_dbl if op == "dbl" else S.model_mod_halve
        res = blk.sim([(x, np.arange(q))])
        mod = [model(cfg, v) for v in range(q)]
        assert (res.values(x) == np.array([t[0] for t in mod])).all()
        assert (dirty_mask(res, blk.pool.qubits) == (np.array([t[1] for t in mod]) != 0)).all()
    for C in (0, 1, q - 1, q // 3):
        y, c = R(n, "y"), R(1, "c")
        blk = Blk(y, c)
        be.mod_add_const(blk.b, C, y, blk.pool, ctrl=c[0])
        res = blk.sim([(y, np.arange(q)), (c, np.ones(q, dtype=np.int64))])
        mod = [S.model_mod_add_const(cfg, C, v) for v in range(q)]
        assert (res.values(y) == np.array([t[0] for t in mod])).all()
        assert (dirty_mask(res, blk.pool.qubits) == (np.array([t[1] for t in mod]) != 0)).all()
    x, c = R(n, "x"), R(1, "c")
    blk = Blk(x, c)
    be.mod_neg(blk.b, x, blk.pool, ctrl=c[0])
    res = blk.sim([(x, np.arange(q)), (c, np.ones(q, dtype=np.int64))])
    mod = [S.model_mod_neg(cfg, v) for v in range(q)]
    assert (res.values(x) == np.array([t[0] for t in mod])).all()
    assert (dirty_mask(res, blk.pool.qubits) == (np.array([t[1] for t in mod]) != 0)).all()


# ---------------------------------------------------------------------------
# 6. Modo ORÇAMENTADO em secp256k1 (n = 256)
# ---------------------------------------------------------------------------
def _p256_cases(N: int, seed: int):
    rng = random.Random(seed)
    xs = [rng.randrange(P256) for _ in range(N)]
    ys = [rng.randrange(P256) for _ in range(N)]
    return xs, ys


def _budget_run_p256(be: SparseBackend, N: int, seed: int) -> dict:
    """Simula cada operação em N entradas aleatórias; confere circuito == modelo e devolve
    as falhas observadas por operação."""
    cfg, n = be.cfg, be.n
    xs, ys = _p256_cases(N, seed)
    cs = [1] * N
    fails = {}
    for op, use_ctrl in (("add", False), ("add", True), ("sub", True)):
        blk, x, y, c = _mod_add_block(be, op, use_ctrl)
        res = blk.sim(big_inputs(x, xs) + big_inputs(y, ys) + [(c, np.array(cs))])
        out, dm = read_big(res, y), dirty_mask(res, blk.pool.qubits)
        model = S.model_mod_add if op == "add" else S.model_mod_sub
        mod = [model(cfg, a, v) for a, v in zip(xs, ys)]
        assert out == [t[0] for t in mod] and list(dm) == [t[1] != 0 for t in mod]
        sgn = 1 if op == "add" else -1
        exp = [(v + sgn * a) % P256 for a, v in zip(xs, ys)]
        fails[f"mod_{op}" + ("_c" if use_ctrl else "")] = sum(
            (o != e) or d for o, e, d in zip(out, exp, dm))
    for op in ("dbl", "halve"):
        x = R(n, "x")
        blk = Blk(x)
        (be.mod_dbl if op == "dbl" else be.mod_halve)(blk.b, x, blk.pool)
        res = blk.sim(big_inputs(x, xs))
        out, dm = read_big(res, x), dirty_mask(res, blk.pool.qubits)
        model = S.model_mod_dbl if op == "dbl" else S.model_mod_halve
        mod = [model(cfg, v) for v in xs]
        assert out == [t[0] for t in mod] and list(dm) == [t[1] != 0 for t in mod]
        inv2 = pow(2, -1, P256)
        exp = [(2 * v) % P256 if op == "dbl" else (v * inv2) % P256 for v in xs]
        fails[f"mod_{op}"] = sum((o != e) or d for o, e, d in zip(out, exp, dm))
    x, c = R(n, "x"), R(1, "c")
    blk = Blk(x, c)
    be.mod_neg(blk.b, x, blk.pool, ctrl=c[0])
    vals = xs[:-2] + [0, P256 - 1]
    res = blk.sim(big_inputs(x, vals) + [(c, np.array(cs))])
    out, dm = read_big(res, x), dirty_mask(res, blk.pool.qubits)
    mod = [S.model_mod_neg(cfg, v) for v in vals]
    assert out == [t[0] for t in mod] and list(dm) == [t[1] != 0 for t in mod]
    fails["mod_neg"] = sum((o != (-v) % P256) or d for o, v, d in zip(out, vals, dm))
    C = 3 * 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798 % P256
    y, c = R(n, "y"), R(1, "c")
    blk = Blk(y, c)
    be.mod_add_const(blk.b, C, y, blk.pool, ctrl=c[0])
    res = blk.sim(big_inputs(y, ys) + [(c, np.array(cs))])
    out, dm = read_big(res, y), dirty_mask(res, blk.pool.qubits)
    mod = [S.model_mod_add_const(cfg, C, v) for v in ys]
    assert out == [t[0] for t in mod] and list(dm) == [t[1] != 0 for t in mod]
    fails["mod_add_const"] = sum((o != (v + C) % P256) or d for o, v, d in zip(out, ys, dm))
    return fails


def test_budget_p256_paper_params():
    """W = 58, K = 27 (artigo): 2000 entradas por operação, sem falhas (taxa ~1e-8)."""
    be = SparseBackend.secp256k1()
    fails = _budget_run_p256(be, 2000, seed=256)
    assert all(v == 0 for v in fails.values()), fails
    est = be.failure_estimates()
    assert 5e-9 < est["mod_add"] < 2e-8 and 5e-9 < est["mod_dbl"] < 1e-8
    # mesma checagem com blocos pequenos (pico baixo) e comparador TTK
    fails = _budget_run_p256(SparseBackend.secp256k1(block=16), 300, seed=257)
    assert all(v == 0 for v in fails.values()), fails


def test_budget_p256_failure_rates_match_analytic():
    """Janela/comparação reduzidas (W = 37, K = 7): taxa empírica do CIRCUITO (N = 2000)
    × estimativa analítica e × Monte Carlo do modelo (N = 200 000)."""
    be = SparseBackend.secp256k1(carry_window=37, cmp_bits=7)
    cfg = be.cfg
    N = 2000
    fails = _budget_run_p256(be, N, seed=99)
    est = be.failure_estimates()
    for op, key in (("mod_add", "mod_add"), ("mod_add_c", "mod_add"), ("mod_dbl", "mod_dbl"),
                    ("mod_halve", "mod_halve")):
        p = est[key]
        sigma = (N * p * (1 - p)) ** 0.5
        assert abs(fails[op] - N * p) <= 4 * sigma + 3, (op, fails[op], N * p)
    rng = random.Random(5)
    M = 200_000
    bad_add = bad_dbl = 0
    for _ in range(M):
        a, v = rng.randrange(P256), rng.randrange(P256)
        r, d = S.model_mod_add(cfg, a, v)
        bad_add += (r != (a + v) % P256) or d != 0
        r, d = S.model_mod_dbl(cfg, a)
        bad_dbl += (r != (2 * a) % P256) or d != 0
    assert abs(bad_add / M - est["mod_add"]) < 0.08 * est["mod_add"]
    assert abs(bad_dbl / M - est["mod_dbl"]) < 0.08 * est["mod_dbl"]


@pytest.mark.slow
def test_budget_p256_mul_simulated():
    """Multiplicação controlada completa em n = 256 (artigo), 64 entradas, e
    ``mod_square_sub`` sobre os mesmos registradores — simulação STREAMING
    (``stream.StreamSimBuilder``: a lista de portas de n = 256 nunca é guardada)."""
    from ecdlp_opt import stream
    be = SparseBackend.secp256k1()
    n = be.n
    a, y, acc, c = R(n, "a"), R(n, "y"), R(n, "acc"), R(1, "c")
    rng = random.Random(1)
    N = 64
    As = [rng.randrange(P256) for _ in range(N)]
    ys = [rng.randrange(P256) for _ in range(N)]
    accs = [rng.randrange(P256) for _ in range(N)]
    cs = [j % 2 for j in range(N)]
    b = stream.StreamSimBuilder()
    for reg, vals in ((a, As), (y, ys), (acc, accs), (c, cs)):
        b.set_inputs(reg, vals)
    pool = AncillaPool()
    be.mod_mul_add(b, a, y, acc, pool, ctrl=c[0])
    assert b.dirty(pool.qubits) == []
    mid = [(v + g * u * w) % P256 for u, w, v, g in zip(As, ys, accs, cs)]
    assert b.read(acc) == mid
    assert pool.num_created == be.cost_mod_mul_add(ctrl=True).peak
    be.mod_square_sub(b, y, acc, pool, ctrl=c[0])
    assert b.dirty(pool.qubits) == [] and b.read(y) == ys
    assert b.read(acc) == [(v - g * w * w) % P256 for w, v, g in zip(ys, mid, cs)]


# ---------------------------------------------------------------------------
# 7. Custos: fórmulas == circuito; n = 256 contra o genérico
# ---------------------------------------------------------------------------
def _measure_single(be: ModBackend, op: str, use_ctrl: bool = False, C: int = 0):
    n = be.n
    x, y, c = R(n, "x"), R(n, "y"), R(1, "c")
    b = CountBuilder()
    pool = AncillaPool()
    ctrl = c[0] if use_ctrl else None
    if op == "add":
        be.mod_add(b, x, y, pool, ctrl=ctrl)
    elif op == "sub":
        be.mod_sub(b, x, y, pool, ctrl=ctrl)
    elif op == "dbl":
        be.mod_dbl(b, x, pool)
    elif op == "halve":
        be.mod_halve(b, x, pool)
    elif op == "neg":
        be.mod_neg(b, x, pool, ctrl=ctrl)
    elif op == "add_const":
        be.mod_add_const(b, C, y, pool, ctrl=ctrl)
    assert pool.in_use == 0
    return b.toffoli, pool.num_created


def _measure_mul(be: ModBackend, kind: str, use_ctrl: bool, m: int | None = None,
                 acc_zero: bool = False, inverse: bool = False):
    n = be.n
    m = n if m is None else m
    a, y, acc, c = R(m, "a"), R(n, "y"), R(n, "acc"), R(1, "c")
    b = CountBuilder()
    pool = AncillaPool()
    ctrl = c[0] if use_ctrl else None
    kw = dict(ctrl=ctrl, acc_zero=acc_zero, inverse=inverse)
    if kind == "square":
        be.mod_square_sub(b, y, acc, pool, **kw)
    elif kind == "signed":
        be.mod_mul_add_signed(b, a, y, acc, pool, **kw)
    else:
        be.mod_mul_add(b, a, y, acc, pool, **kw)
    assert pool.in_use == 0
    return b.toffoli, pool.num_created


@pytest.mark.parametrize("q", (31, 4093, 65521, (1 << 61) - 1))
def test_cost_formulas_match_circuits(q):
    configs = [SparseBackend(q), SparseBackend(q, block=q.bit_length() + 1),
               SparseBackend(q, block=3, cmp_impl="gidney"), SparseBackend(q, zero_safe=True)]
    c = (1 << q.bit_length()) - q
    W = max(c.bit_length(), 2)
    if W < q.bit_length():
        configs += [SparseBackend(q, carry_window=W, cmp_bits=max(1, q.bit_length() // 2)),
                    SparseBackend(q, carry_window=W + 1, cmp_bits=2, block=4, cmp_impl="ttk"),
                    SparseBackend(q, carry_window=W, cmp_bits=2, zero_safe=False)]
    for be in configs:
        for use_ctrl in (False, True):
            assert _measure_single(be, "add", use_ctrl) == tuple(be.cost_mod_add(use_ctrl))
            assert _measure_single(be, "sub", use_ctrl) == tuple(be.cost_mod_sub(use_ctrl))
            assert _measure_single(be, "neg", use_ctrl) == tuple(be.cost_mod_neg(use_ctrl))
            for C in (1, q - 1, q // 3, 12345 % q):
                assert _measure_single(be, "add_const", use_ctrl, C) == \
                    tuple(be.cost_mod_add_const(C, use_ctrl))
            for kind, m in (("mul", None), ("square", None), ("signed", be.n + 5)):
                for acc_zero in (False, True):
                    for inverse in (False, True):
                        assert _measure_mul(be, kind, use_ctrl, m, acc_zero, inverse) == \
                            tuple(_horner_cost(be, kind, use_ctrl, m, acc_zero)), \
                            (be, kind, use_ctrl, acc_zero, inverse)
        assert _measure_single(be, "dbl") == tuple(be.cost_mod_dbl())
        assert _measure_single(be, "halve") == tuple(be.cost_mod_halve())


P256_BACKENDS = {
    "generic-cdkm": lambda: GenericBackend(P256, "cdkm"),
    "generic-lean": lambda: GenericBackend(P256, "lean"),
    "sparse-exato": lambda: SparseBackend.secp256k1(budget=False),
    "sparse-artigo": lambda: SparseBackend.secp256k1(),
    "sparse-artigo-B16": lambda: SparseBackend.secp256k1(block=16),
    "artigo-simples": lambda: SparseBackend.secp256k1(zero_safe=False),
}


def test_costs_n256_single_ops_exact():
    """Custos das primitivas em n = 256: fórmula == circuito (todas as configurações)."""
    for name, mk in P256_BACKENDS.items():
        be = mk()
        for use_ctrl in (False, True):
            assert _measure_single(be, "add", use_ctrl) == tuple(be.cost_mod_add(use_ctrl)), name
            assert _measure_single(be, "neg", use_ctrl) == tuple(be.cost_mod_neg(use_ctrl)), name
        assert _measure_single(be, "dbl") == tuple(be.cost_mod_dbl()), name
        assert _measure_single(be, "add_const", True, 0x1234567890ABCDEF1234) == \
            tuple(be.cost_mod_add_const(0x1234567890ABCDEF1234, True)), name


def test_costs_n256_report(capsys):
    """Tabela n = 256 (secp256k1) e as metas de pico: esparso ≪ genérico."""
    rows = {}
    for name, mk in P256_BACKENDS.items():
        be = mk()
        rows[name] = {
            "mod_add": be.cost_mod_add(False), "mod_add(c)": be.cost_mod_add(True),
            "mod_dbl": be.cost_mod_dbl(), "mod_neg(c)": be.cost_mod_neg(True),
            "mul_add(c)": be.cost_mod_mul_add(ctrl=True),
            "mul_add(c,acc0)": be.cost_mod_mul_add(ctrl=True, acc_zero=True),
            "signed m=290 (c,acc0)": be.cost_mod_mul_add_signed(290, True, True),
            "square_sub(c)": be.cost_mod_square_sub(True),
            "square_sub(c,acc0)": be.cost_mod_square_sub(True, True),
            "fail mul_add": be.failure_estimate("mod_mul_add"),
            "fail signed m=290 acc0": be.failure_estimate("mod_mul_add_signed", 290, True),
        }
    with capsys.disabled():
        ops = list(next(iter(rows.values())))
        print("\nCustos n = 256 (Toffolis / pico de ancillas):")
        print(f"{'operação':24s}" + "".join(f"{k:>22s}" for k in rows))
        for op in ops:
            cells = []
            for k in rows:
                v = rows[k][op]
                cells.append(f"{v:22.3g}" if isinstance(v, float)
                             else f"{v.toffoli:>14d} / {v.peak:<5d}")
            print(f"{op:24s}" + "".join(cells))
    gen, art, ex = rows["generic-cdkm"], rows["sparse-artigo"], rows["sparse-exato"]
    for op in ("mod_add", "mod_add(c)", "mod_dbl", "mul_add(c)", "square_sub(c)"):
        assert art[op].peak <= 64 < gen[op].peak
        assert art[op].toffoli < gen[op].toffoli
        assert ex[op].peak <= 40 and ex[op].toffoli <= gen[op].toffoli
    # B = 16: pico 16 no plano simples; com zero_safe o ±K (soma de constante de n bits em
    # blocos) sobe para 31 — o mesmo pico de mod_neg, necessário de todo modo nos blocos D/M
    b16 = rows["sparse-artigo-B16"]
    assert b16["mul_add(c)"].peak <= b16["mod_neg(c)"].peak <= 32
    assert SparseBackend.secp256k1(block=16, zero_safe=False).cost_mod_mul_add(
        ctrl=True).peak <= 24
    assert art["mod_neg(c)"].peak <= 64 and ex["mod_neg(c)"].peak <= 40
    assert art["fail mul_add"] < 1e-5 and art["fail signed m=290 acc0"] < 1e-5
    # plano simples: o termo de sinal sobre acc = 0 falha sempre (estimativa honesta = 1)
    assert rows["artigo-simples"]["fail signed m=290 acc0"] == 1.0
    # custo extra do zero_safe: 1 (acc_zero) ou 2 somas de constante controladas
    simp, k = rows["artigo-simples"], art["mod_add(c)"].toffoli
    assert 0 < art["mul_add(c)"].toffoli - simp["mul_add(c)"].toffoli < 3 * k
    assert 0 < art["signed m=290 (c,acc0)"].toffoli - simp["signed m=290 (c,acc0)"].toffoli < k
    assert art["mul_add(c)"].peak == simp["mul_add(c)"].peak


@pytest.mark.slow
def test_costs_n256_horner_measured():
    """Horner em n = 256 contado porta a porta (construtor de contagem) == fórmula."""
    for name in ("sparse-artigo", "sparse-exato", "sparse-artigo-B16"):
        be = P256_BACKENDS[name]()
        assert _measure_mul(be, "mul", True) == tuple(be.cost_mod_mul_add(ctrl=True)), name
        assert _measure_mul(be, "signed", True, m=290, acc_zero=True) == \
            tuple(be.cost_mod_mul_add_signed(290, True, True)), name
        assert _measure_mul(be, "square", True, acc_zero=True) == \
            tuple(be.cost_mod_square_sub(True, True)), name
        assert _measure_mul(be, "signed", False, m=290, inverse=True) == \
            tuple(be.cost_mod_mul_add_signed(290, False)), name


# ---------------------------------------------------------------------------
# 8. Construtores streaming (``ecdlp_opt.stream``): n = 256 sem guardar portas
# ---------------------------------------------------------------------------
def test_streaming_p256_mul_forward_inverse(capsys):
    """Multiplicação controlada orçamentada (artigo) simulada em streaming (120 casos):
    acc ← acc + ctrl·a·y e, em seguida, o inverso exato (``inverse=True``) restaura acc.
    O ``CountingBuilder`` confere Toffolis == fórmula e reporta a profundidade Toffoli."""
    stream = pytest.importorskip("ecdlp_opt.stream")
    be = SparseBackend.secp256k1()
    n = be.n
    a, y, acc, c = R(n, "a"), R(n, "y"), R(n, "acc"), R(1, "c")
    rng = random.Random(11)
    N = 120
    As = [rng.randrange(P256) for _ in range(N)]
    ys = [rng.randrange(P256) for _ in range(N)]
    accs = [rng.randrange(P256) for _ in range(N)]
    cs = [rng.getrandbits(1) for _ in range(N)]
    b = stream.StreamSimBuilder()
    for reg, vals in ((a, As), (y, ys), (acc, accs), (c, cs)):
        b.set_inputs(reg, vals)
    pool = AncillaPool()
    be.mod_mul_add(b, a, y, acc, pool, ctrl=c[0])
    assert b.dirty(pool.qubits) == []
    assert b.read(acc) == [(v + g * u * w) % P256 for u, w, v, g in zip(As, ys, accs, cs)]
    be.mod_mul_add(b, a, y, acc, pool, ctrl=c[0], inverse=True)
    assert b.dirty(pool.qubits) == [] and b.read(acc) == accs and b.read(a) == As
    assert pool.num_created == be.cost_mod_mul_add(ctrl=True).peak
    cb = stream.CountingBuilder()
    pool = AncillaPool()
    be.mod_mul_add(cb, a, y, acc, pool, ctrl=c[0])
    assert (cb.toffoli, pool.num_created) == tuple(be.cost_mod_mul_add(ctrl=True))
    with capsys.disabled():
        print(f"\nmul_add(ctrl) n=256 artigo: Toffolis {cb.toffoli}, profundidade Toffoli "
              f"{cb.toffoli_depth}, profundidade {cb.depth}, pico {pool.num_created}")


# ---------------------------------------------------------------------------
# 9. Acumulador estruturado (``zero_safe``): regressão da subtração de acc pequeno
# ---------------------------------------------------------------------------
def test_horner_plan_structure():
    """Plano simples = Horner clássico; ``zero_safe`` = o mesmo plano entre ±K."""
    assert horner_plan(4, True, False, False, False) == (("halve",),) * 3 + (
        ("sub", 3), ("dbl",), ("add", 2), ("dbl",), ("add", 1), ("dbl",), ("add", 0))
    assert horner_plan(4, True, False, True, False)[0] == ("sub", 3)
    assert all(st[0] == "sub" for st in horner_plan(3, False, True, True, False)
               if st[0] not in ("dbl",))
    for acc_zero in (False, True):
        for signed, sub in ((False, False), (True, False), (False, True)):
            zp = horner_plan(5, signed, sub, acc_zero, True)
            assert zp[0] == (("kset",) if acc_zero else ("kadd",)) and zp[-1] == ("kinv",)
            assert zp[1:-1] == horner_plan(5, signed, sub, acc_zero, False)
    assert horner_plan(1, True, False, True, True) == (("kset",), ("sub", 0), ("kinv",))
    with pytest.raises(ValueError):
        horner_plan(0, False, False, False, False)
    # padrões: orçamentado (qualquer truncamento) ⇒ zero_safe; exato/genérico ⇒ não
    assert SparseBackend.secp256k1().zero_safe and SparseBackend(251, cmp_bits=4).zero_safe
    assert not SparseBackend.secp256k1(budget=False).zero_safe
    assert not SparseBackend.secp256k1(zero_safe=False).zero_safe
    assert not GenericBackend(13).zero_safe and GenericBackend(13, zero_safe=True).zero_safe
    K = horner_offset(P256)
    assert 0 < K < P256 and horner_start(P256, 1) == K
    assert horner_start(P256, 290) * pow(2, 289, P256) % P256 == K


ZS_EXACT = {
    "sparse31": lambda: SparseBackend(31, zero_safe=True),
    "sparse127-B3": lambda: SparseBackend(127, block=3, zero_safe=True),
    "generic13-cdkm": lambda: GenericBackend(13, "cdkm", zero_safe=True),
    "generic11-lean": lambda: GenericBackend(11, "lean", zero_safe=True),
}


def _roundtrip(be: ModBackend, kind: str, m: int, use_ctrl: bool, samples: int, seed: int):
    """Direto com ``acc_zero`` (confere acc = ctrl·A·y) e direto seguido do inverso com
    ``acc_zero`` (descomputação): acc volta a 0, a e y preservados, ancillas limpas."""
    n, q = be.n, be.q
    rng = np.random.default_rng(seed)
    As, ys = rng.integers(0, 1 << m, samples), rng.integers(0, q, samples)
    cs = rng.integers(0, 2, samples) if use_ctrl else np.zeros(samples, dtype=np.int64)
    if kind == "square":
        As = ys
    g = cs if use_ctrl else np.ones(samples, dtype=np.int64)
    for both in (False, True):
        a, y, acc, c = R(m, "a"), R(n, "y"), R(n, "acc"), R(1, "c")
        ctrl = c[0] if use_ctrl else None
        blk = Blk(a, y, acc, c)
        for inverse in ((False, True) if both else (False,)):
            if kind == "square":
                be.mod_square_sub(blk.b, y, acc, blk.pool, ctrl=ctrl, acc_zero=True,
                                  inverse=inverse)
            else:
                fn = be.mod_mul_add if kind == "mul" else be.mod_mul_add_signed
                fn(blk.b, a, y, acc, blk.pool, ctrl=ctrl, acc_zero=True, inverse=inverse)
        res = blk.sim([(a, As), (y, ys), (acc, np.zeros(samples, dtype=np.int64)), (c, cs)])
        blk.assert_clean(res)
        exp = 0 if both else _mul_expected(q, kind, As, ys, 0, g, m)
        assert (res.values(acc) == exp).all(), (kind, use_ctrl, both)
        assert (res.values(y) == ys).all() and (res.values(a) == As).all()


@pytest.mark.parametrize("name", list(ZS_EXACT))
def test_zero_safe_plans_exact(name):
    """Planos ``zero_safe`` (±K) com aritmética EXATA: resultado exato (exaustivo em q ≤ 31,
    aleatório acima), com/sem ctrl, ``acc_zero``, inverso como subtração e descomputação;
    custos == fórmulas."""
    be = ZS_EXACT[name]()
    q, n = be.q, be.n
    ex = q <= 31
    for kind, m in (("mul", None), ("square", None), ("signed", n + 2)):
        for use_ctrl in (True, False):
            for acc_zero in (False, True):
                _check_mul(be, kind, use_ctrl, exhaustive=ex, samples=6000, m=m,
                           acc_zero=acc_zero, seed=q)
            _check_mul(be, kind, use_ctrl, exhaustive=False, samples=4000, m=m, inverse=True,
                       seed=q + 1)
            _roundtrip(be, kind, n if m is None else m, use_ctrl, 3000, seed=q + 2)


def _budget_mid_configs():
    """Orçamentados com falhas frequentes mas não dominantes (Horner falha ~10–40%)."""
    return [SparseBackend(65521, carry_window=10, cmp_bits=8),
            SparseBackend(65521, carry_window=10, cmp_bits=8, zero_safe=False),
            SparseBackend(4093, carry_window=8, cmp_bits=6, block=3)]


@pytest.mark.parametrize("be", _budget_mid_configs(), ids=lambda b: repr(b))
def test_budget_horner_circuit_matches_model(be):
    """Orçamentado: em todo caso em que o modelo bit-exato (``SparseBackend.model_mul_add``)
    não deixa ancilla suja, o circuito dá o MESMO acc (inclusive falhas silenciosas) e
    ancillas limpas — mul/signed/square × (acc_zero, inverso) × ctrl, com acc = 0 em 1/4 dos
    casos.  (Casos sujos ficam de fora: a ancilla suja volta ao pool e o and_c seguinte é
    inválido.)"""
    q, n = be.q, be.n
    rng = np.random.default_rng(q + int(be.zero_safe))
    N = 1200
    total = bad = 0
    for kind, m in (("mul", n), ("signed", n + 2), ("square", n)):
        for acc_zero, inverse in ((False, False), (True, False), (False, True)):
            for use_ctrl in (True, False):
                blk, a, y, acc, c = _mul_block(be, kind, use_ctrl, m, acc_zero, inverse)
                As, ys = rng.integers(0, 1 << m, N), rng.integers(0, q, N)
                accs = (np.zeros(N, dtype=np.int64) if acc_zero else
                        np.concatenate([np.zeros(N // 4, dtype=np.int64),
                                        rng.integers(0, q, N - N // 4)]))
                cs = rng.integers(0, 2, N) if use_ctrl else np.ones(N, dtype=np.int64)
                if kind == "square":
                    As = ys
                mod = [be.model_mul_add(int(A), m, int(v), int(w), ctrl=int(g), kind=kind,
                                        acc_zero=acc_zero, inverse=inverse)
                       for A, v, w, g in zip(As, ys, accs, cs)]
                out = np.array([r for r, _ in mod], dtype=np.int64)
                sel = np.array([d == 0 for _, d in mod])
                cin = cs if use_ctrl else np.zeros(N, dtype=np.int64)
                res = blk.sim([(a, As[sel]), (y, ys[sel]), (acc, accs[sel]), (c, cin[sel])])
                blk.assert_clean(res)
                assert (res.values(acc) == out[sel]).all(), (kind, acc_zero, inverse, use_ctrl)
                exp = _mul_expected(q, kind, As, ys, accs, cs, m, inverse)
                total += N
                bad += int(((out != exp) | ~sel).sum())
    assert 0 < bad < total      # o teste exercita falhas (e não só falhas)


def test_budget_zero_acc_small_config_regression():
    """Mesma regressão em n = 16 (W = 10, K = 8): sem zero_safe, acc ← A·y com A < 0 e
    ``acc_zero`` (e ``mod_square_sub`` sobre acc = 0) falha em ~100% dos casos; com zero_safe
    a taxa cai para a taxa aleatória."""
    q, m = 65521, 18
    rng = random.Random(3)
    rates = {}
    for zs in (False, True):
        be = SparseBackend(q, carry_window=10, cmp_bits=8, zero_safe=zs)
        bad_s = bad_q = 0
        N = 800
        for _ in range(N):
            y = rng.randrange(1, q)
            v = rng.randrange(1, 1 << (m - 2))
            r, d = be.model_mul_add((1 << m) - v, m, y, 0, kind="signed", acc_zero=True)
            bad_s += r != (-v * y) % q or d != 0
            r, d = be.model_mul_add(0, 0, y, 0, kind="square")
            bad_q += r != (-y * y) % q or d != 0
        rates[zs] = (bad_s / N, bad_q / N)
    assert rates[False][0] > 0.97 and rates[False][1] > 0.97
    assert rates[True][0] < 0.6 and rates[True][1] < 0.6


def test_zero_safe_p256_structured_regression():
    """REGRESSÃO (revisão adversarial), secp256k1 com W = 58, K = 27, modelo bit-exato:
    termo de sinal com A < 0 e ``acc_zero`` (acc ← a·fv), o mesmo sem promessa, ``mod_square_sub``
    sobre acc = 0, ``inverse=True`` como subtração de acc = 0 e soma sobre acc ≡ −a·y
    (resultado 0) falhavam em 100% dos casos.  Com ``zero_safe`` (padrão): 0 falhas; o plano
    simples continua falhando (classe documentada) e ``failure_estimate`` diz 1.0."""
    rng = random.Random(2024)
    m, N = 290, 60
    for zs in (True, False):
        be = SparseBackend.secp256k1(zero_safe=zs)
        fails: Counter = Counter()
        for _ in range(N):
            y, a = rng.randrange(1, P256), rng.randrange(1, P256)
            v = rng.getrandbits(m - 2) | 1
            A = (1 << m) - v                                  # padrão de bits de −v
            cases = {
                "signed_acc0": (be.model_mul_add(A, m, y, 0, kind="signed", acc_zero=True),
                                (-v * y) % P256),
                "signed_acc0_sem_promessa": (be.model_mul_add(A, m, y, 0, kind="signed"),
                                             (-v * y) % P256),
                "square_acc0": (be.model_mul_add(0, 0, y, 0, kind="square", acc_zero=True),
                                (-y * y) % P256),
                "square_acc0_sem_promessa": (be.model_mul_add(0, 0, y, 0, kind="square"),
                                             (-y * y) % P256),
                "mul_inverso_de_0": (be.model_mul_add(a, 256, y, 0, inverse=True),
                                     (-a * y) % P256),
                "mul_resultado_0": (be.model_mul_add(a, 256, y, (-a * y) % P256), 0),
            }
            for k, ((r, d), e) in cases.items():
                fails[k] += (r != e) or d != 0
        if zs:
            assert all(f == 0 for f in fails.values()), fails
        else:
            assert all(f == N for f in fails.values()), fails
    be, plain = SparseBackend.secp256k1(), SparseBackend.secp256k1(zero_safe=False)
    for op in ("mod_mul_add", "mod_mul_add_signed", "mod_square_sub"):
        for acc_zero in (False, True):
            assert be.failure_estimate(op, m, acc_zero) < 1e-5
    assert plain.failure_estimate("mod_mul_add_signed", m, True) == 1.0
    assert plain.failure_estimate("mod_square_sub", acc_zero=True) == 1.0
    assert plain.failure_estimate("mod_mul_add", acc_zero=True) < 1e-5
    # a primitiva mantém a classe documentada: mod_sub(x, 0) erra por 2^W com ancillas limpas
    for _ in range(20):
        x = rng.randrange(1 << 230, P256)
        assert S.model_mod_sub(be.cfg, x, 0) == (P256 - x + 2 ** 58, 0)


def test_zero_safe_p256_streaming():
    """n = 256 (artigo), CIRCUITO em streaming: acc ← A·y (signed, m = 290, ``acc_zero``,
    ctrl) com metade dos A negativos, y ∈ {0, q−1} e ctrl = 0 incluídos — exato, == modelo,
    ancillas limpas — e o inverso (descomputação) volta a 0; ``mod_square_sub`` sobre
    acc = 0 com e sem ``acc_zero``.  ``CountingBuilder``: Toffolis e pico == fórmulas."""
    stream = pytest.importorskip("ecdlp_opt.stream")
    be = SparseBackend.secp256k1()
    n, m = be.n, 290
    a, y, acc, c = R(m, "a"), R(n, "y"), R(n, "acc"), R(1, "c")
    rng = random.Random(5)
    N = 24
    As = [((1 << m) - rng.getrandbits(m - 2)) if j % 2 else rng.getrandbits(m - 2)
          for j in range(N)]
    ys = [rng.randrange(P256) for _ in range(N)]
    ys[0], ys[1], ys[3] = 0, 0, P256 - 1
    cs = [0 if j in (5, 6) else 1 for j in range(N)]
    sv = [A - (1 << m) if A >> (m - 1) else A for A in As]
    b = stream.StreamSimBuilder()
    for reg, vals in ((a, As), (y, ys), (acc, [0] * N), (c, cs)):
        b.set_inputs(reg, vals)
    pool = AncillaPool()
    be.mod_mul_add_signed(b, a, y, acc, pool, ctrl=c[0], acc_zero=True)
    out = b.read(acc)
    assert b.dirty(pool.qubits) == []
    assert out == [g * s * v % P256 for s, v, g in zip(sv, ys, cs)]
    assert out == [be.model_mul_add(A, m, v, 0, ctrl=g, kind="signed", acc_zero=True)[0]
                   for A, v, g in zip(As, ys, cs)]
    be.mod_mul_add_signed(b, a, y, acc, pool, ctrl=c[0], acc_zero=True, inverse=True)
    assert b.dirty(pool.qubits) == [] and b.read(acc) == [0] * N and b.read(a) == As
    assert pool.num_created == be.cost_mod_mul_add_signed(m, True, True).peak
    # (y = q − 1 fica de fora do quadrado: −y² = −1 é um RESULTADO ≡ −pequeno, caso residual
    # documentado em ``modbackend`` — a comparação dos K bits do topo de −K erra)
    ysq = ys[:3] + [rng.randrange(P256)] + ys[4:]
    for acc_zero in (True, False):
        b = stream.StreamSimBuilder()
        for reg, vals in ((y, ysq), (acc, [0] * N), (c, cs)):
            b.set_inputs(reg, vals)
        pool = AncillaPool()
        be.mod_square_sub(b, y, acc, pool, ctrl=c[0], acc_zero=acc_zero)
        assert b.dirty(pool.qubits) == [] and b.read(y) == ysq
        assert b.read(acc) == [(-g * v * v) % P256 for v, g in zip(ysq, cs)]
    cb = stream.CountingBuilder()
    pool = AncillaPool()
    be.mod_mul_add_signed(cb, a, y, acc, pool, ctrl=c[0], acc_zero=True)
    assert (cb.toffoli, pool.num_created) == tuple(be.cost_mod_mul_add_signed(m, True, True))


@pytest.mark.parametrize("budget_kw", [{}, {"block": 16}], ids=["artigo", "artigo-B16"])
def test_offset_orbit_secp256k1(budget_kw):
    """Órbita fixa K·2^{−i} (i ≤ 1024) percorrida quando acc = 0 e os termos processados são
    nulos: nenhuma metade/dobra falha e todo valor admite subtração (v mod 2^W ≥ c); ±K
    corretos em 0 e em K."""
    cfg = SparseBackend.secp256k1(**budget_kw).cfg
    K, inv2 = horner_offset(P256), pow(2, -1, P256)
    assert S.model_mod_add_const(cfg, K, 0) == (K, 0)
    assert S.model_mod_add_const_inv(cfg, K, K) == (0, 0)
    v = K
    for i in range(1025):
        assert v % (1 << cfg.window) >= cfg.c, i
        w, d = S.model_mod_halve(cfg, v)
        assert d == 0 and w == v * inv2 % P256, i
        v = w


def test_zero_safe_ctrl0_identity_budget():
    """``zero_safe`` em configurações orçamentadas agressivas: ctrl = 0 é a identidade EXATA
    (sem ``acc_zero``: para QUALQUER padrão de n bits em acc e y; com ``acc_zero``: acc = 0
    fica 0), inclusive no circuito inverso."""
    for be in _budget_small_configs():
        n = be.n
        rng = np.random.default_rng(n)
        M = 3000
        for kind, m in (("mul", n), ("signed", n + 1), ("square", n)):
            for acc_zero, inverse in ((False, False), (False, True), (True, False)):
                blk, a, y, acc, c = _mul_block(be, kind, True, m, acc_zero, inverse)
                As, ys = rng.integers(0, 1 << m, M), rng.integers(0, 1 << n, M)
                accs = (np.zeros(M, dtype=np.int64) if acc_zero
                        else rng.integers(0, 1 << n, M))
                res = blk.sim([(a, As), (y, ys), (acc, accs),
                               (c, np.zeros(M, dtype=np.int64))])
                blk.assert_clean(res)
                assert (res.values(acc) == accs).all() and (res.values(y) == ys).all()


def test_ctrl0_identity_scope():
    """Escopo documentado de ``ctrl = 0`` ⇒ identidade: no modo EXATO só para entradas válidas
    (y ∈ [0, q): a redução não é controlada e age sobre y ∈ [q, 2^n)); no ORÇAMENTADO para
    qualquer padrão de n bits (mod_add, mod_sub, mod_add_const)."""
    q = 29
    n = q.bit_length()
    N = 1 << n
    xs, ys = np.repeat(np.arange(N), N), np.tile(np.arange(N), N)
    for be, any_pattern in ((SparseBackend(q), False),
                            (SparseBackend(q, carry_window=3, cmp_bits=2), True)):
        for op in ("add", "sub", "const"):
            x, y, c = R(n, "x"), R(n, "y"), R(1, "c")
            blk = Blk(x, y, c)
            if op == "const":
                be.mod_add_const(blk.b, 7, y, blk.pool, ctrl=c[0])
            else:
                (be.mod_add if op == "add" else be.mod_sub)(blk.b, x, y, blk.pool, ctrl=c[0])
            res = blk.sim([(x, xs), (y, ys), (c, np.zeros(len(xs), dtype=np.int64))])
            same = (res.values(y) == ys) & (res.values(x) == xs) & ~dirty_mask(res,
                                                                                blk.pool.qubits)
            valid = (ys < q) & ((xs < q) | (op == "const"))
            assert same[valid].all(), (be, op)
            assert same.all() == any_pattern, (be, op)


def test_horner_failure_estimate_matches_monte_carlo():
    """``failure_estimate`` das multiplicações (plano ``zero_safe``) contra Monte Carlo do
    modelo bit-exato com janela/comparação reduzidas (W = 44, K = 14; secp256k1): a taxa
    empírica fica abaixo da união (pior caso = todos os bits 1) e acima de 35% dela —
    inclusive para acc ← A·y com A em complemento de dois (m = 290) e ``acc_zero``."""
    be = SparseBackend.secp256k1(carry_window=44, cmp_bits=14)
    rng = random.Random(7)
    m, N = 290, 3000
    for kind in ("signed", "mul", "square"):
        bad = 0
        for _ in range(N):
            y = rng.randrange(P256)
            if kind == "signed":
                A = rng.getrandbits(m)
                val = A - (1 << m) if A >> (m - 1) else A
                r, d = be.model_mul_add(A, m, y, 0, kind="signed", acc_zero=True)
                exp = val * y % P256
            elif kind == "mul":
                A, acc = rng.randrange(P256), rng.randrange(P256)
                r, d = be.model_mul_add(A, 256, y, acc)
                exp = (acc + A * y) % P256
            else:
                acc = rng.randrange(P256)
                r, d = be.model_mul_add(0, 0, y, acc, kind="square")
                exp = (acc - y * y) % P256
            bad += (r != exp) or d != 0
        op = {"signed": "mod_mul_add_signed", "mul": "mod_mul_add",
              "square": "mod_square_sub"}[kind]
        est = be.failure_estimate(op, m if kind == "signed" else None, kind == "signed")
        rate = bad / N
        sigma = (est * (1 - est) / N) ** 0.5
        assert 0.35 * est < rate < est + 3 * sigma, (kind, rate, est)


# ---------------------------------------------------------------------------
# Produto escalado LSB-first (mod_mul_scaled_signed): acc ← ctrl·A·y·2^{−h}
# ---------------------------------------------------------------------------
def _scaled_run(be, m, h, use_ctrl, inverse, As, ys, cs, accs):
    from ecdlp_opt.stream import StreamSimBuilder as _SSB
    n = be.n
    A = [Qubit() for _ in range(m)]
    y = [Qubit() for _ in range(n)]
    acc = [Qubit() for _ in range(n)]
    c = Qubit()
    b = _SSB()
    b.set_inputs(A, [int(v) for v in As])
    b.set_inputs(y, [int(v) for v in ys])
    b.set_inputs(acc, [int(v) for v in accs])
    b.set_inputs([c], [int(v) for v in cs])
    pool = AncillaPool()
    be.mod_mul_scaled_signed(b, A, y, acc, pool, halvings=h,
                             ctrl=c if use_ctrl else None, inverse=inverse, spare=0)
    assert b.dirty(pool.qubits) == [] and pool.in_use == 0
    return b, A, y, acc, c, pool


@pytest.mark.parametrize("be", [GenericBackend(13), GenericBackend(31, adder="gidney"),
                                SparseBackend(31), SparseBackend(127), SparseBackend(251)],
                         ids=repr)
def test_mul_scaled_signed_exact(be):
    """acc ← ctrl·A·y·2^{−h} (A com sinal, m bits; h ≥ m) para TODO (A, y, ctrl) em back-ends
    EXATOS (genérico e esparso), direto e inverso (promessa acc = 0 na saída); custo e pico =
    fórmula; sem dobras (Toffolis = m·termo + h·metade + [zero_safe]·K)."""
    from ecdlp_opt.stream import CountingBuilder as _CB
    q, n = be.q, be.n
    for m, h in ((1, 1), (3, 3), (4, 1), (n + 2, n + 5), (n + 3, 2 * n + 1)):
        Avals = list(range(1 << m)) if m <= 8 else [(0x5A5A >> s) % (1 << m) for s in range(9)]
        for use_ctrl in (False, True):
            cases = [(a, yv, cv) for a in Avals for yv in range(q) for cv in ((0, 1) if use_ctrl
                                                                            else (1,))]
            As = [t[0] for t in cases]
            ys = [t[1] for t in cases]
            cs = [t[2] for t in cases]
            sA = [a - (1 << m) if a >> (m - 1) else a for a in As]
            inv2h = pow(2, -h, q)
            exp = [cv * sa * yv * inv2h % q for sa, yv, cv in zip(sA, ys, cs)]
            b, A, y, acc, c, pool = _scaled_run(be, m, h, use_ctrl, False, As, ys, cs,
                                                [0] * len(cases))
            assert b.read(acc) == exp, (m, h, use_ctrl)
            assert b.read(A) == As and b.read(y) == ys and b.read([c]) == cs
            b2, *_ , acc2, _c2, _p2 = _scaled_run(be, m, h, use_ctrl, True, As, ys, cs, exp)
            assert b2.read(acc2) == [0] * len(cases), (m, h, use_ctrl, "inverso")
            cb, pool3 = _CB(), AncillaPool()
            be.mod_mul_scaled_signed(cb, [Qubit() for _ in range(m)],
                                     [Qubit() for _ in range(n)], [Qubit() for _ in range(n)],
                                     pool3, halvings=h, ctrl=Qubit() if use_ctrl else None,
                                     spare=0)
            cst = be.cost_mod_mul_scaled_signed(m, h, use_ctrl, spare=0)
            assert (cb.toffoli, pool3.num_created) == tuple(cst), (m, h, use_ctrl)
    with pytest.raises(ValueError):
        be.mod_mul_scaled_signed(RevBuilder(), [Qubit(), Qubit()],
                                 [Qubit() for _ in range(n)], [Qubit() for _ in range(n)],
                                 AncillaPool(), halvings=-1)


def test_mul_scaled_signed_secp256k1_vs_msb():
    """secp256k1 orçamentado: o LSB-first dá a mesma função que o MSB-first + T metades
    (48 pares aleatórios, fv com 290 bits com sinal, n = 256) e economiza (m − 1) dobras."""
    from ecdlp_opt.stream import StreamSimBuilder as _SSB
    be = SparseBackend.secp256k1()
    q, n, m, T = be.q, 256, 290, 533
    rng = random.Random(533)
    N = 48
    As = [rng.randrange(1 << m) for _ in range(N)]
    ys = [rng.randrange(q) for _ in range(N)]
    sA = [a - (1 << m) if a >> (m - 1) else a for a in As]
    exp = [sa * yv * pow(2, -T, q) % q for sa, yv in zip(sA, ys)]
    b, A, y, acc, c, pool = _scaled_run(be, m, T, False, False, As, ys, [0] * N, [0] * N)
    assert b.read(acc) == exp
    msb = (be.cost_mod_mul_add_signed(m, False, True, spare=0).toffoli
           + T * be.cost_mod_halve().toffoli)
    lsb = be.cost_mod_mul_scaled_signed(m, T, spare=0).toffoli
    assert msb - lsb == (m - 1) * be.cost_mod_dbl().toffoli
    assert be.cost_mod_mul_scaled_signed(m, T, spare=0).peak == \
        be.cost_mod_mul_add_signed(m, False, True, spare=0).peak
    f = be.failure_estimate_scaled(m, T)
    assert 0 < f < 1e-5
