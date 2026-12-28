"""Somador controlado HÍBRIDO (``sparse_arith.cadd_hybrid``) e ``spare`` das multiplicações n×n
(``ModBackend.mod_mul_add``; correção de fase de D e T' ← λ·e de M em ``ecdlp_opt.divsteps``).

* ``cadd_hybrid``: exaustivo (n ≤ 6, todo L, com/sem cout, ctrl 0/1, direto e inverso) com
  simulação ESTRITA (``StreamSimBuilder``: ``and_c`` com alvo 0, ``and_u`` com alvo = AND);
  Toffolis e pico = :func:`~ecdlp_opt.sparse_arith.cost_cadd_hybrid`.
* ``mod_add``/``mod_sub`` com ``cadd_low``: exaustivo nos primos pseudo-Mersenne (modo
  exato); orçamentado: mesma saída E mesma ancilla suja que o somador TTK em TODA entrada
  (o somador é exato: falhas, modelos e estimativas inalterados).
* ``mod_mul_add(spare=…)``: exaustivo (q = 31) direto e inverso, custo = fórmula, pico ≤
  pico padrão + spare; secp256k1: L = W − 1 = 57 com spare = 0, contagem em n = 256 =
  fórmula e simulação streaming em n = 256.
* Blocos D/M: exaustivos com ``SparseBackend`` exato e ``mul_spare`` automático e explícito
  (L no meio e L = n), pico do bloco inalterado no automático, Toffolis = fórmula, M∘D = id;
  adição de pontos (p = 31) com o somador híbrido em todos os Horners.
"""
from __future__ import annotations

import itertools
import random

import numpy as np
import pytest
from qiskit import QuantumRegister
from qiskit.circuit import Qubit

from ecdlp_opt import point_add as pa
from ecdlp_opt import sparse_arith as S
from ecdlp_opt.classical import Curve
from ecdlp_opt.core import AncillaPool, RevBuilder
from ecdlp_opt.divsteps import (DivstepsPlan, as_plan, cost_formula, inplace_div,
                                inplace_mul_dv, qubit_layout)
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.modbackend import GenericBackend, SparseBackend
from ecdlp_opt.shor import simulate_checked
from ecdlp_opt.stream import CountingBuilder, StreamSimBuilder

P256 = 2 ** 256 - 2 ** 32 - 977
BLOCKS = {"div": inplace_div, "mul": inplace_mul_dv}


def R(n: int, name: str) -> list:
    return list(QuantumRegister(n, name))


def qubits(k: int) -> list:
    return [Qubit() for _ in range(k)]


# ---------------------------------------------------------------------------
# 1. cadd_hybrid: exaustivo
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", range(1, 7))
def test_cadd_hybrid_exhaustive(n):
    """y ← y ± ctrl·a (mod 2^n), cout ^= ctrl ∧ carry/borrow; a, ctrl restaurados; ancillas
    limpas; custo = fórmula — para todo L ∈ [0, n] (e L > n saturado)."""
    M = 1 << n
    for L, use_cout, inverse in itertools.product(range(n + 2), (False, True), (False, True)):
        a, y, c = qubits(n), qubits(n), Qubit()
        co = Qubit() if use_cout else None
        cases = list(itertools.product(range(M), range(M), (0, 1), (0, 1) if use_cout else (0,)))
        b = StreamSimBuilder()
        b.set_inputs(a, [t[0] for t in cases])
        b.set_inputs(y, [t[1] for t in cases])
        b.set_inputs([c], [t[2] for t in cases])
        if use_cout:
            b.set_inputs([co], [t[3] for t in cases])
        pool = AncillaPool()
        if inverse:
            b.inverse_of(S.cadd_hybrid, c, a, y, pool, L, cout=co)
            exp_y = [(v - g * u) % M for u, v, g, _ in cases]
            exp_c = [z ^ (g & int(v < u)) for u, v, g, z in cases]
        else:
            S.cadd_hybrid(b, c, a, y, pool, L, cout=co)
            exp_y = [(v + g * u) % M for u, v, g, _ in cases]
            exp_c = [z ^ (g & int(u + v >= M)) for u, v, g, z in cases]
        key = (n, L, use_cout, inverse)
        assert b.read(y) == exp_y, key
        assert b.read(a) == [t[0] for t in cases] and b.read([c]) == [t[2] for t in cases], key
        if use_cout:
            assert b.read([co]) == exp_c, key
        assert b.dirty(pool.qubits) == [] and pool.in_use == 0, key
        cb = CountingBuilder()
        pool2 = AncillaPool()
        S.cadd_hybrid(cb, c, a, y, pool2, L, cout=co)
        assert (cb.toffoli, pool2.num_created) == tuple(S.cost_cadd_hybrid(n, L, use_cout)), key


def test_cadd_hybrid_costs_and_errors():
    """3n − L + [cout] com L ancillas (1 ≤ L < n); L = 0 é o TTK; L = n é Gidney puro."""
    for n in (8, 256):
        assert S.cost_cadd_hybrid(n, 0, True) == (3 * n + 1, 1)
        assert S.cost_cadd_hybrid(n, 0, False) == (3 * n - 2, 0)
        for L in (1, n // 3, n - 1):
            assert S.cost_cadd_hybrid(n, L, True) == (3 * n + 1 - L, L)
            assert S.cost_cadd_hybrid(n, L, False) == (3 * n - L, L)
        assert S.cost_cadd_hybrid(n, n, True) == (2 * n + 1, n)
        assert S.cost_cadd_hybrid(n, n, False) == (2 * n - 1, n - 1)
        assert S.cost_cadd_hybrid(n, n + 5, True) == S.cost_cadd_hybrid(n, n, True)
    a, y, c = qubits(3), qubits(3), Qubit()
    with pytest.raises(ValueError):
        S.cadd_hybrid(RevBuilder(), c, a, y[:2], AncillaPool(), 1)
    with pytest.raises(ValueError):
        S.cadd_hybrid(RevBuilder(), a[0], a, y, AncillaPool(), 1)
    with pytest.raises(ValueError):
        S.SparseConfig(31, cadd_low=6)
    with pytest.raises(ValueError):
        SparseBackend(31).with_cadd_low(-1)


# ---------------------------------------------------------------------------
# 2. mod_add / mod_sub com cadd_low
# ---------------------------------------------------------------------------
def _lows(n: int) -> list[int]:
    return sorted({1, 2, n // 2, n - 1, n} - {0})


def _sim_mod_add(be, op, xs, ys, cs):
    n = be.n
    x, y, c = R(n, "x"), R(n, "y"), R(1, "c")
    b, pool = RevBuilder(), AncillaPool()
    (be.mod_add if op == "add" else be.mod_sub)(b, x, y, pool, ctrl=c[0])
    assert pool.in_use == 0
    U = x + y + c + pool.qubits
    res = simulate_checked(b, U, [(x, xs), (y, ys), (c, cs)])
    m = builder_metrics(b, U)
    return res, x, y, pool, (m["toffoli"], pool.num_created)


@pytest.mark.parametrize("q", (31, 127, 251))
def test_mod_add_hybrid_exact_exhaustive(q):
    """SparseBackend EXATO com cadd_low = L: y ← y ± ctrl·x mod q para TODO (x, y, ctrl);
    Toffolis = TTK − L e pico = 1 + max(L, pico da redução/comparação)."""
    for base in (SparseBackend(q), SparseBackend(q, block=2, cmp_impl="gidney")):
        n = base.n
        xs = np.repeat(np.arange(q), 2 * q)
        ys = np.tile(np.repeat(np.arange(q), 2), q)
        cs = np.tile(np.arange(2), q * q)
        for L in _lows(n):
            be = base.with_cadd_low(L)
            assert be.cfg.cadd_low == L and base.cfg.cadd_low == 0
            for op, sgn in (("add", 1), ("sub", -1)):
                res, x, y, pool, cost = _sim_mod_add(be, op, xs, ys, cs)
                assert res.dirty_cases(pool.qubits).size == 0, (q, L, op)
                assert (res.values(y) == (ys + sgn * cs * xs) % q).all(), (q, L, op)
                assert (res.values(x) == xs).all()
                assert cost == tuple(be.cost_mod_add(True)) == tuple(be.cost_mod_sub(True))
                t0 = base.cost_mod_add(True)
                assert cost[0] == t0.toffoli - L
            assert be.cost_mod_add(False) == base.cost_mod_add(False)     # sem ctrl: TTK


@pytest.mark.parametrize("be", [SparseBackend(4093, carry_window=3, cmp_bits=4),
                                SparseBackend(2039, carry_window=5, cmp_bits=3, block=3),
                                SparseBackend(251, carry_window=3, cmp_bits=2, cmp_impl="ttk")],
                         ids=lambda b: b.cfg.describe())
def test_mod_add_hybrid_budget_same_as_ttk(be):
    """Orçamentado (falhas frequentes): o híbrido dá a MESMA saída e a MESMA ancilla suja que
    o TTK em toda entrada (inclusive inválidas, ctrl 0/1) e bate com o modelo bit-exato."""
    q, n, cfg = be.q, be.n, be.cfg
    N = 1 << n
    rng = np.random.default_rng(q)
    if N * N * 2 <= 600000:
        xs = np.repeat(np.arange(N), 2 * N)
        ys = np.tile(np.repeat(np.arange(N), 2), N)
        cs = np.tile(np.arange(2), N * N)
    else:
        k = 120000
        xs = np.concatenate([rng.integers(0, N, k), rng.integers(0, q, k)])
        ys = np.concatenate([rng.integers(0, N, k), rng.integers(0, q, k)])
        cs = rng.integers(0, 2, 2 * k)
    for op in ("add", "sub"):
        ref, x0, y0, p0, _ = _sim_mod_add(be, op, xs, ys, cs)
        out0 = ref.values(y0)
        d0 = np.zeros(len(xs), dtype=bool)
        d0[ref.dirty_cases(p0.qubits)] = True
        assert d0.any()                                  # o teste exercita falhas
        valid = (xs < q) & (ys < q) & (cs == 1)
        model = S.model_mod_add if op == "add" else S.model_mod_sub
        for L in _lows(n):
            res, x, y, pool, cost = _sim_mod_add(be.with_cadd_low(L), op, xs, ys, cs)
            d = np.zeros(len(xs), dtype=bool)
            d[res.dirty_cases(pool.qubits)] = True
            assert (res.values(y) == out0).all() and (d == d0).all(), (op, L)
            assert (res.values(x) == xs).all()
            assert cost == tuple(be.with_cadd_low(L).cost_mod_add(True))
        idx = np.flatnonzero(valid)[:4000]
        mod = [model(cfg, int(a), int(v)) for a, v in zip(xs[idx], ys[idx])]
        assert (out0[idx] == np.array([t[0] for t in mod])).all()
        assert (d0[idx] == (np.array([t[1] for t in mod]) != 0)).all()
    assert be.with_cadd_low(n).failure_estimates() == be.failure_estimates()


# ---------------------------------------------------------------------------
# 3. mod_mul_add com spare
# ---------------------------------------------------------------------------
def _mul_run(be, use_ctrl, acc_zero, inverse, spare, vals):
    n = be.n
    a, y, acc, c = R(n, "a"), R(n, "y"), R(n, "acc"), R(1, "c")
    b, pool = RevBuilder(), AncillaPool()
    be.mod_mul_add(b, a, y, acc, pool, ctrl=c[0] if use_ctrl else None, acc_zero=acc_zero,
                   inverse=inverse, spare=spare)
    assert pool.in_use == 0
    U = a + y + acc + c + pool.qubits
    As, ys, accs, cs = vals
    res = simulate_checked(b, U, [(a, As), (y, ys), (acc, accs), (c, cs)])
    assert res.dirty_cases(pool.qubits).size == 0
    return res, a, y, acc, (builder_metrics(b, U)["toffoli"], pool.num_created)


@pytest.mark.parametrize("q", (31, 127))
def test_mul_add_spare_exact(q):
    """acc ← acc ± ctrl·a·y (exaustivo em q = 31, amostras em 127) para vários ``spare``:
    custo = fórmula, pico ≤ pico padrão + spare, Toffolis = padrão − (nº de termos)·L."""
    be = SparseBackend(q)
    n = be.n
    rng = np.random.default_rng(q)
    seen = {}
    for spare in range(0, 3 * n + 8):
        seen.setdefault(be.spare_low(n, True, False, spare), spare)
    Ls = sorted(seen)
    assert Ls[0] >= 1 and Ls[-1] == n and len(Ls) >= 3
    assert [be.spare_low(n, True, False, s) for s in range(40)] == sorted(
        be.spare_low(n, True, False, s) for s in range(40))           # monótono em spare
    assert GenericBackend(q).spare_low(n, True, False, 50) == 0      # sem variante
    for use_ctrl, acc_zero, inverse in ((True, False, False), (True, False, True),
                                        (False, True, False), (False, True, True)):
        if q == 31:
            dims = (q, q, 1 if acc_zero else q, 2 if use_ctrl else 1)
            idx = np.arange(int(np.prod(dims)))
            vals = []
            for d in reversed(dims):
                vals.append(idx % d)
                idx = idx // d
            As, ys, accs, cs = vals[::-1]
        else:
            N = 6000
            As, ys = rng.integers(0, q, N), rng.integers(0, q, N)
            accs = np.zeros(N, dtype=np.int64) if acc_zero else rng.integers(0, q, N)
            cs = rng.integers(0, 2, N) if use_ctrl else np.zeros(N, dtype=np.int64)
        g = cs if use_ctrl else np.ones_like(cs)
        sgn = -1 if inverse else 1
        if inverse and acc_zero:          # promessa sobre a SAÍDA: entra acc = a·y
            accs = (g * As * ys) % q
            exp = np.zeros_like(accs)
        else:
            exp = (accs + sgn * g * As * ys) % q
        plain = be.cost_mod_mul_add(n, use_ctrl, acc_zero)
        for L, spare in seen.items():
            res, a, y, acc, cost = _mul_run(be, use_ctrl, acc_zero, inverse, spare,
                                            (As, ys, accs, cs))
            key = (q, use_ctrl, acc_zero, inverse, spare, L)
            assert (res.values(acc) == exp).all(), key
            assert (res.values(a) == As).all() and (res.values(y) == ys).all(), key
            c = be.cost_mod_mul_add(n, use_ctrl, acc_zero, spare=spare)
            assert cost == tuple(c), key
            assert c.peak <= plain.peak + spare and c.toffoli == plain.toffoli - n * L, key
    # spare=None num back-end derivado mantém o L dele; com spare a referência é o TTK (L = 0)
    hb = be.with_cadd_low(2)
    assert hb.cost_mod_mul_add(n, True).toffoli == be.cost_mod_mul_add(n, True).toffoli - 2 * n
    assert hb.spare_low(n, True, False, 0) == be.spare_low(n, True, False, 0)
    assert hb.with_cadd_low(0).cfg == be.cfg and be.with_cadd_low(0) is be
    with pytest.raises(ValueError):
        be.spare_low(n, True, False, -1)


def test_mul_add_spare_secp256k1_counts():
    """secp256k1 orçamentado (W = 58, K = 27): L = W − 1 = 57 sem subir o pico (spare = 0)
    e L = 57 + spare em geral; contagem porta a porta em n = 256 = fórmula."""
    be = SparseBackend.secp256k1()
    n = 256
    plain = be.cost_mod_mul_add(n, False, True)
    assert plain.peak == 58
    for spare in (0, 1, 74):
        L = be.spare_low(n, False, True, spare)
        assert L == 57 + spare
        c = be.cost_mod_mul_add(n, False, True, spare=spare)
        assert c == (plain.toffoli - n * L, max(plain.peak, 1 + L))
    assert be.spare_low(n, True, False, 0) == 57          # com ctrl: t ocupa 1 qubit (pico 59)
    a, y, acc = qubits(n), qubits(n), qubits(n)
    for spare, inverse in ((74, False), (74, True), (0, False)):
        cb, pool = CountingBuilder(), AncillaPool()
        be.mod_mul_add(cb, a, y, acc, pool, acc_zero=True, inverse=inverse, spare=spare)
        assert (cb.toffoli, pool.num_created) == tuple(
            be.cost_mod_mul_add(n, False, True, spare=spare)), (spare, inverse)
    assert be.with_cadd_low(131).failure_estimate("mod_mul_add", n, True) == \
        be.failure_estimate("mod_mul_add", n, True)


def test_mul_add_spare_secp256k1_streaming():
    """n = 256 (orçamentado, spare = 74 ⇒ L = 131): T' ← a·y e o inverso exato, 48 casos."""
    be = SparseBackend.secp256k1()
    n = 256
    a, y, acc = qubits(n), qubits(n), qubits(n)
    rng = random.Random(131)
    N = 48
    As = [rng.randrange(P256) for _ in range(N)]
    ys = [rng.randrange(P256) for _ in range(N)]
    b = StreamSimBuilder()
    b.set_inputs(a, As)
    b.set_inputs(y, ys)
    b.set_inputs(acc, [0] * N)
    pool = AncillaPool()
    be.mod_mul_add(b, a, y, acc, pool, acc_zero=True, spare=74)
    assert b.dirty(pool.qubits) == []
    assert b.read(acc) == [u * v % P256 for u, v in zip(As, ys)]
    be.mod_mul_add(b, a, y, acc, pool, acc_zero=True, inverse=True, spare=74)
    assert b.read(acc) == [0] * N and b.read(a) == As and b.read(y) == ys
    assert b.dirty(pool.qubits) == [] and pool.num_created == 132


# ---------------------------------------------------------------------------
# 4. Blocos D e M (divsteps) com o somador híbrido nas multiplicações n×n
# ---------------------------------------------------------------------------
def _check_block(kind, q, pairs, be, plan=None, mul_spare="auto"):
    n = q.bit_length()
    X, Y = qubits(n), qubits(n)
    pool = AncillaPool()
    b = StreamSimBuilder()
    b.set_inputs(X, [p[0] for p in pairs])
    b.set_inputs(Y, [p[1] for p in pairs])
    trace: list = []
    BLOCKS[kind](b, X, Y, q, pool, backend=be, plan=plan, trace=trace, mul_spare=mul_spare)
    b.check_all_keys_fixed()
    pl = as_plan(q, plan)
    ws = [x if x else pl.wstar for x, _ in pairs]
    exp = [(y * pow(w, -1, q) if kind == "div" else y * w) % q for w, (_, y) in zip(ws, pairs)]
    assert b.read(X) == [p[0] for p in pairs] and b.read(Y) == exp
    assert b.dirty(pool.qubits) == []
    lay = qubit_layout(q, kind, be, pl, mul_spare=mul_spare)
    assert pool.num_created + 2 * n == lay["peak"]
    for item in trace:
        assert item["created"] + 2 * n == lay[item["phase"]], item["phase"]
    cb, pool2 = CountingBuilder(), AncillaPool()
    BLOCKS[kind](cb, qubits(n), qubits(n), q, pool2, backend=be, plan=pl, mul_spare=mul_spare)
    cf = cost_formula(q, kind, be, pl, mul_spare=mul_spare)
    assert cb.toffoli == cf["total"] and pool2.num_created + 2 * n == lay["peak"]
    return cf, lay


@pytest.mark.parametrize("q", (13, 31, 61))
@pytest.mark.parametrize("kind", ["div", "mul"])
def test_blocks_hybrid_exhaustive(q, kind):
    """D/M exatos para TODO par (w, a) com SparseBackend exato e mul_spare automático (o pico
    do bloco não muda; −n·L Toffolis por multiplicação n×n), explícito (L no meio) e None."""
    be = SparseBackend(q)
    n = be.n
    pairs = list(itertools.product(range(q), range(q)))
    cf0, lay0 = _check_block(kind, q, pairs, be, mul_spare=None)
    cf, lay = _check_block(kind, q, pairs, be)
    assert lay["peak"] == lay0["peak"] and lay["mul_phase"] <= lay["peak"]
    assert cf["mul_low"] >= 1 and cf["mul_spare"] == lay0["peak"] - lay0["mul_phase"]
    uses = 2 if kind == "div" else 1
    assert cf["total"] == cf0["total"] - uses * n * cf["mul_low"]
    mid = next((s for s in range(64) if 1 <= be.spare_low(n, False, True, s) < n), None)
    if mid is not None:                   # L no meio: parte CDKM com carry-in de Gidney
        cfm, _ = _check_block(kind, q, pairs, be, mul_spare=mid)
        assert 1 <= cfm["mul_low"] < n
    else:
        _check_block(kind, q, pairs, be.with_cadd_low(max(1, n // 2)), mul_spare=None)


@pytest.mark.parametrize("q", (31, 127))
def test_blocks_hybrid_compositions_and_lowered_backend(q):
    """M∘D = D∘M = id com o híbrido; back-end com cadd_low fixo (híbrido em TODOS os
    Horners: produto escalado e multiplicações) também é exato e bate com a fórmula."""
    be = SparseBackend(q)
    rng = random.Random(q)
    pairs = ([(x, y) for x in range(q) for y in range(q)] if q <= 31 else
             [(rng.randrange(q), rng.randrange(q)) for _ in range(400)] + [(0, 5), (1, q - 1)])
    n = be.n
    for first, second in (("div", "mul"), ("mul", "div")):
        X, Y = qubits(n), qubits(n)
        pool = AncillaPool()
        b = StreamSimBuilder()
        b.set_inputs(X, [p[0] for p in pairs])
        b.set_inputs(Y, [p[1] for p in pairs])
        BLOCKS[first](b, X, Y, q, pool, backend=be)
        BLOCKS[second](b, X, Y, q, pool, backend=be)
        b.check_all_keys_fixed()
        assert b.read(X) == [p[0] for p in pairs] and b.read(Y) == [p[1] for p in pairs]
        assert b.dirty(pool.qubits) == []
    for kind in ("div", "mul"):
        _check_block(kind, q, pairs, be.with_cadd_low(2))


def test_blocks_generic_backend_ignores_spare():
    """GenericBackend não tem a variante: 'auto' = None (mesmo circuito, mesmos custos)."""
    q = 13
    be = GenericBackend(q)
    for kind in ("div", "mul"):
        a = cost_formula(q, kind, be)
        z = cost_formula(q, kind, be, mul_spare=None)
        assert a["total"] == z["total"] and a["mul_low"] == 0
        assert qubit_layout(q, kind, be) == qubit_layout(q, kind, be, mul_spare=None)
        b1, b2 = RevBuilder(), RevBuilder()
        X, Y = qubits(4), qubits(4)
        BLOCKS[kind](b1, X, Y, q, AncillaPool(), backend=be)
        BLOCKS[kind](b2, X, Y, q, AncillaPool(), backend=be, mul_spare=None)
        assert [nm.partition(":")[0] for nm, _ in b1.ops] == \
            [nm.partition(":")[0] for nm, _ in b2.ops]


def test_secp256k1_formula_saving():
    """secp256k1 (plano e back-end orçamentados): o automático usa as ancillas livres sob o
    pico do bloco (L = W − 1 + spare), não muda o pico de D/M nem da adição de pontos e
    economiza 3·n·L Toffolis (2 multiplicações em D, 1 em M)."""
    plan = DivstepsPlan.secp256k1()
    be = SparseBackend.secp256k1()
    n = 256
    save = 0
    for kind, uses in (("div", 2), ("mul", 1)):
        lay0 = qubit_layout(P256, kind, be, plan, mul_spare=None)
        lay = qubit_layout(P256, kind, be, plan)
        cf0 = cost_formula(P256, kind, be, plan, mul_spare=None)
        cf = cost_formula(P256, kind, be, plan)
        assert lay["peak"] == lay0["peak"] and lay["mul_phase"] <= lay["peak"]
        assert cf["mul_spare"] == lay0["peak"] - (3 * n + 1 + 58)
        assert cf["mul_low"] == min(n, 57 + cf["mul_spare"])
        assert cf0["total"] - cf["total"] == uses * n * cf["mul_low"]
        save += uses * n * cf["mul_low"]
    C = Curve(0, 7, P256)
    G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
         0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)
    c = pa.cost_point_add(C, 1, [pa.O, G], inversion="divsteps")
    assert c["qubits"] == 2 * n + 1 + 1 + max(
        qubit_layout(P256, k, be, plan, mul_spare=None)["peak"] - 2 * n for k in ("div", "mul"))
    assert save >= 90_000


# ---------------------------------------------------------------------------
# 5. Adição de pontos (p = 31) com o somador híbrido em todos os Horners
# ---------------------------------------------------------------------------
def test_point_add_sparse_hybrid_p31():
    """Exaustivo em (R, c) na curva y² = x³ + 3 (p = 31): SparseBackend exato com
    cadd_low = 2 (híbrido em quadrado, produto escalado e multiplicações n×n), conferência
    estrita de and_c/and_u/mbu/zfix; Toffolis, etapas e qubits = ``cost_point_add``."""
    C = Curve(0, 3, 31)
    P = (1, 2)
    be = SparseBackend(31).with_cadd_low(2)
    sub = [C.mul(k, P) for k in range(C.order(P))]
    points = [pa.O, C.mul(3, P)]
    n = C.n
    addr, X, Y = R(1, "a"), R(n, "X"), R(n, "Y")
    pool, b, stats = AncillaPool(), RevBuilder(), {}
    pa.window_point_add(b, addr, X, Y, points, C, pool, stats=stats, inversion="divsteps",
                        backend=be)
    As = [i for i in range(2) for _ in sub]
    Rs = [R_ for _ in range(2) for R_ in sub]
    U = addr + X + Y + pool.qubits
    sim = simulate_checked(b, U, [(addr, As), (X, [r[0] for r in Rs]), (Y, [r[1] for r in Rs])])
    exp = [C.add(r, points[i]) for i, r in zip(As, Rs)]
    assert np.array_equal(sim.values(X), [e[0] for e in exp])
    assert np.array_equal(sim.values(Y), [e[1] for e in exp])
    assert sim.dirty_cases(pool.qubits).size == 0
    cost = pa.cost_point_add(C, 1, points, inversion="divsteps", backend=be)
    m = builder_metrics(b, U)
    assert m["toffoli"] == cost["toffoli"] and len(U) == cost["qubits"]
    assert {k: stats.get(k, 0) for k in pa.STAGES_DV} == cost["toffoli_breakdown"]
    # com ``spare`` (multiplicações, produto escalado e quadrado) o L é escolhido pelas
    # ancillas livres, independentemente do cadd_low do back-end-base: mesmo custo do padrão
    plain = pa.cost_point_add(C, 1, points, inversion="divsteps", backend=SparseBackend(31))
    assert cost["toffoli"] == plain["toffoli"] and cost["qubits"] == plain["qubits"]
    # e o quadrado usa de fato o somador híbrido (mais barato que o TTK puro)
    assert plain["toffoli_breakdown"]["mod_square_sub"] < \
        SparseBackend(31).cost_mod_square_sub(ctrl=True).toffoli
