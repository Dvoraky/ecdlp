"""Testes exaustivos de ecdlp_opt/lookup.py (QROM por iteração unária e flags de igualdade)."""
from __future__ import annotations

import itertools
import random

import numpy as np
import pytest
from qiskit import QuantumRegister
from qiskit.quantum_info import Operator

from ecdlp_opt.core import AncillaPool, RevBuilder
from ecdlp_opt.lookup import (compare_to_table, compare_toffoli_count, eq_const_flag,
                              is_nonzero_flag, lookup_toffoli_count, lookup_toffoli_formula,
                              lookup_xor, mcx_mbu_toffoli, or_flag_nonzero)
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.revsim import simulate

ALLOWED = {"x", "cx", "ccx", "and_c", "and_u"}


def run_checking_mbu(ops, qubits, inputs):
    """Simulação bit-sliced que confere a validade de and_c (alvo 0) e and_u (alvo = AND)."""
    res = simulate([], qubits, inputs)
    s, mask, idx = list(res.state), res.mask, res.index
    for nm, qs in ops:
        ii = [idx[q] for q in qs]
        if nm == "x":
            s[ii[0]] ^= mask
        elif nm == "cx":
            s[ii[1]] ^= s[ii[0]]
        elif nm in ("ccx", "and_c", "and_u"):
            prod = s[ii[0]] & s[ii[1]]
            if nm == "and_c":
                assert s[ii[2]] == 0, "and_c com alvo sujo"
            if nm == "and_u":
                assert s[ii[2]] == prod, "and_u com alvo != AND dos controles"
            s[ii[2]] ^= prod
        else:  # pragma: no cover
            raise AssertionError(f"porta inesperada {nm}")
    return s


def _random_table(rng, w, widths, scalar):
    tab = []
    for _ in range(1 << w):
        e = tuple(rng.randrange(1 << k) for k in widths)
        tab.append(e[0] if scalar else e)
    return tab


def _entry(e):
    return (e,) if isinstance(e, int) else tuple(e)


def _check_lookup(w, widths, table, use_ctrl, prune):
    """Monta lookup_xor e confere TODAS as entradas (addr × ctrl × valores dos alvos)."""
    addr = list(QuantumRegister(w, "a")) if w else []
    regs = [list(QuantumRegister(k, f"t{i}")) for i, k in enumerate(widths)]
    ctrl = QuantumRegister(1, "c")[0] if use_ctrl else None
    pool = AncillaPool()
    b = RevBuilder()
    targets = regs[0] if (len(regs) == 1 and isinstance(table[0], int)) else regs
    lookup_xor(b, addr, table, targets, pool, ctrl=ctrl, prune=prune)
    assert pool.in_use == 0
    assert {nm for nm, _ in b.ops} <= ALLOWED
    flat_t = [q for r in regs for q in r]
    qubits = addr + flat_t + ([ctrl] if ctrl is not None else []) + pool.qubits
    tbits = len(flat_t)
    cases = list(itertools.product(range(1 << w), (0, 1) if use_ctrl else (1,),
                                   range(1 << tbits)))
    A = [a for a, _, _ in cases]
    C = [c for _, c, _ in cases]
    T = [t for _, _, t in cases]
    inputs = [(addr, A), (flat_t, T)] + ([([ctrl], C)] if use_ctrl else [])
    res = simulate(b, qubits, inputs)
    assert res.read(addr) == A
    if use_ctrl:
        assert res.read([ctrl]) == C
    assert res.dirty_cases(pool.qubits) == []
    out = res.read(flat_t)
    for a, c, t, o in zip(A, C, T, out):
        exp = t
        if c:
            off = 0
            for r, v in zip(regs, _entry(table[a])):
                exp ^= v << off
                off += len(r)
        assert o == exp
    run_checking_mbu(b.ops, qubits, inputs)
    tof = builder_metrics(b, qubits)["toffoli"]
    assert tof == lookup_toffoli_count(table, use_ctrl, prune=prune, widths=widths)
    formula = lookup_toffoli_formula(w, use_ctrl)
    if prune:
        assert tof <= formula
        assert pool.high_water <= (w if use_ctrl else max(w - 1, 0))
    else:
        assert tof == formula
        assert pool.high_water == (w if use_ctrl else max(w - 1, 0))
    return b, tof


@pytest.mark.parametrize("w", [1, 2, 3, 4])
@pytest.mark.parametrize("use_ctrl", [False, True])
@pytest.mark.parametrize("prune", [False, True])
@pytest.mark.parametrize("widths,scalar", [((3,), True), ((2, 3), False)])
def test_lookup_xor_exhaustive(w, use_ctrl, prune, widths, scalar):
    rng = random.Random(1000 * w + 10 * use_ctrl + prune + 7 * len(widths))
    for _ in range(3):
        table = _random_table(rng, w, widths, scalar)
        _check_lookup(w, widths, table, use_ctrl, prune)


def test_lookup_formula_values():
    assert [lookup_toffoli_formula(w, True) for w in range(6)] == [0, 1, 3, 7, 15, 31]
    assert [lookup_toffoli_formula(w, False) for w in range(6)] == [0, 0, 1, 4, 11, 26]


def test_lookup_w1_uncontrolled_is_clifford():
    for t0, t1 in itertools.product(range(4), repeat=2):
        b, tof = _check_lookup(1, (2,), [t0, t1], False, True)
        assert tof == 0
        assert {nm for nm, _ in b.ops} <= {"x", "cx"}


def test_lookup_w0():
    for use_ctrl in (False, True):
        _check_lookup(0, (3,), [5], use_ctrl, True)


@pytest.mark.parametrize("w", [1, 2, 3, 4])
@pytest.mark.parametrize("use_ctrl", [False, True])
def test_lookup_pruning_structured_tables(w, use_ctrl):
    """Tabelas com muitos zeros/repetições exercitam as formas podadas e 'delta'."""
    n = 1 << w
    # tabela toda nula: nenhuma porta
    b, tof = _check_lookup(w, (2,), [0] * n, use_ctrl, True)
    assert tof == 0 and b.ops == []
    # tabela constante: sem Toffoli
    _, tof = _check_lookup(w, (2,), [3] * n, use_ctrl, True)
    assert tof == 0
    # uma única entrada não nula: custo de uma mcx (w ou w-1 Toffolis)
    for i in (0, n - 1, n // 2):
        tab = [0] * n
        tab[i] = 2
        _, tof = _check_lookup(w, (2,), tab, use_ctrl, True)
        assert tof == (w if use_ctrl else max(w - 1, 0))
    # valores aleatórios em {0,1}: muitas sub-tabelas nulas ou iguais
    rng = random.Random(w + 17 * use_ctrl)
    for _ in range(6):
        tab = [rng.randrange(2) for _ in range(n)]
        _check_lookup(w, (1,), tab, use_ctrl, True)
        tab2 = [(rng.randrange(2), rng.choice((0, 0, 1))) for _ in range(n)]
        _check_lookup(w, (1, 1), tab2, use_ctrl, True)


def test_lookup_self_inverse_and_inverse_of():
    rng = random.Random(5)
    w, widths = 3, (2, 2)
    table = _random_table(rng, w, widths, False)
    addr = list(QuantumRegister(w, "a"))
    regs = [list(QuantumRegister(k, f"t{i}")) for i, k in enumerate(widths)]
    ctrl = QuantumRegister(1, "c")[0]
    pool = AncillaPool()
    b = RevBuilder()
    lookup_xor(b, addr, table, regs, pool, ctrl=ctrl)
    b.inverse_of(lookup_xor, addr, table, regs, pool, ctrl=ctrl)
    lookup_xor(b, addr, table, regs, pool)
    lookup_xor(b, addr, table, regs, pool)
    flat_t = [q for r in regs for q in r]
    qubits = addr + flat_t + [ctrl] + pool.qubits
    cases = list(itertools.product(range(8), range(2), range(16)))
    inputs = [(addr, [a for a, _, _ in cases]), ([ctrl], [c for _, c, _ in cases]),
              (flat_t, [t for _, _, t in cases])]
    res = simulate(b, qubits, inputs)
    assert res.read(flat_t) == [t for _, _, t in cases]
    assert res.dirty_cases(pool.qubits) == []
    run_checking_mbu(b.ops, qubits, inputs)


def test_lookup_argument_errors():
    addr = list(QuantumRegister(2, "a"))
    t = list(QuantumRegister(2, "t"))
    u = list(QuantumRegister(2, "u"))
    pool = AncillaPool()
    with pytest.raises(ValueError):
        lookup_xor(RevBuilder(), addr, [0, 1, 2], [t], pool)            # tamanho
    with pytest.raises(ValueError):
        lookup_xor(RevBuilder(), addr, [0, 1, 2, 3], [t, u], pool)      # int com 2 regs
    with pytest.raises(ValueError):
        lookup_xor(RevBuilder(), addr, [0, 1, 2, 4], [t], pool)         # não cabe
    with pytest.raises(ValueError):
        lookup_xor(RevBuilder(), addr, [0, 1, 2, 3], [t], pool, ctrl=addr[0])  # sobreposição
    with pytest.raises(ValueError):
        lookup_xor(RevBuilder(), addr, [(0, 1)] * 4, [t], pool)         # aridade da entrada


# ---------------------------------------------------------------------------
# compare_to_table
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("w", [1, 2, 3])
@pytest.mark.parametrize("use_ctrl", [False, True])
@pytest.mark.parametrize("prune", [False, True])
def test_compare_to_table_exhaustive(w, use_ctrl, prune):
    rng = random.Random(31 * w + use_ctrl + 2 * prune)
    widths = (2, 1)
    for _ in range(3):
        table = _random_table(rng, w, widths, False)
        addr = list(QuantumRegister(w, "a"))
        regs = [list(QuantumRegister(k, f"t{i}")) for i, k in enumerate(widths)]
        out = QuantumRegister(1, "o")[0]
        ctrl = QuantumRegister(1, "c")[0] if use_ctrl else None
        pool = AncillaPool()
        b = RevBuilder()
        compare_to_table(b, addr, table, regs, out, pool, ctrl=ctrl, prune=prune)
        assert pool.in_use == 0
        assert {nm for nm, _ in b.ops} <= ALLOWED
        flat_t = [q for r in regs for q in r]
        qubits = addr + flat_t + [out] + ([ctrl] if use_ctrl else []) + pool.qubits
        cases = list(itertools.product(range(1 << w), range(8), (0, 1),
                                       (0, 1) if use_ctrl else (1,)))
        A, T, O, C = (list(x) for x in zip(*cases))
        inputs = [(addr, A), (flat_t, T), ([out], O)] + ([([ctrl], C)] if use_ctrl else [])
        res = simulate(b, qubits, inputs)
        assert res.read(addr) == A and res.read(flat_t) == T
        assert res.dirty_cases(pool.qubits) == []
        for a, t, o, c, r in zip(A, T, O, C, res.read([out])):
            v0, v1 = table[a]
            assert r == o ^ (c & int(t == v0 | (v1 << 2)))
        run_checking_mbu(b.ops, qubits, inputs)
        tof = builder_metrics(b, qubits)["toffoli"]
        assert tof == compare_toffoli_count(table, 3, use_ctrl, prune=prune)
        if not prune:
            assert tof == 2 * lookup_toffoli_formula(w, False) + mcx_mbu_toffoli(3 + use_ctrl)


# ---------------------------------------------------------------------------
# or_flag_nonzero / eq_const_flag
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("use_ctrl", [False, True])
def test_or_flag_nonzero(k, use_ctrl):
    reg = list(QuantumRegister(k, "r")) if k else []
    out = QuantumRegister(1, "o")[0]
    ctrl = QuantumRegister(1, "c")[0] if use_ctrl else None
    pool = AncillaPool()
    b = RevBuilder()
    or_flag_nonzero(b, reg, out, pool, ctrl=ctrl)
    assert pool.in_use == 0
    qubits = reg + [out] + ([ctrl] if use_ctrl else []) + pool.qubits
    cases = list(itertools.product(range(1 << k), (0, 1), (0, 1) if use_ctrl else (1,)))
    R, O, C = (list(x) for x in zip(*cases))
    inputs = [(reg, R), ([out], O)] + ([([ctrl], C)] if use_ctrl else [])
    res = simulate(b, qubits, inputs)
    assert res.read(reg) == R
    assert res.read([out]) == [o ^ (c & int(r != 0)) for r, o, c in zip(R, O, C)]
    assert res.dirty_cases(pool.qubits) == []
    run_checking_mbu(b.ops, qubits, inputs)
    tof = builder_metrics(b, qubits)["toffoli"]
    assert tof == (k if use_ctrl else max(k - 1, 0))
    assert is_nonzero_flag is or_flag_nonzero


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("use_ctrl", [False, True])
def test_eq_const_flag(k, use_ctrl):
    for Cst in range(1 << k):
        reg = list(QuantumRegister(k, "r"))
        out = QuantumRegister(1, "o")[0]
        ctrl = QuantumRegister(1, "c")[0] if use_ctrl else None
        pool = AncillaPool()
        b = RevBuilder()
        eq_const_flag(b, reg, Cst, out, pool, ctrl=ctrl)
        qubits = reg + [out] + ([ctrl] if use_ctrl else []) + pool.qubits
        cases = list(itertools.product(range(1 << k), (0, 1), (0, 1) if use_ctrl else (1,)))
        R, O, C = (list(x) for x in zip(*cases))
        inputs = [(reg, R), ([out], O)] + ([([ctrl], C)] if use_ctrl else [])
        res = simulate(b, qubits, inputs)
        assert res.read(reg) == R
        assert res.read([out]) == [o ^ (c & int(r == Cst)) for r, o, c in zip(R, O, C)]
        assert res.dirty_cases(pool.qubits) == []
        run_checking_mbu(b.ops, qubits, inputs)
        assert builder_metrics(b, qubits)["toffoli"] == mcx_mbu_toffoli(k + use_ctrl)
    with pytest.raises(ValueError):
        eq_const_flag(RevBuilder(), reg, 1 << k, out, AncillaPool())


# ---------------------------------------------------------------------------
# revsim × qiskit.quantum_info.Operator
# ---------------------------------------------------------------------------
def _assert_operator_matches(b, regs, pool):
    qc = b.to_qiskit(regs, pool)
    n = qc.num_qubits
    assert n <= 12
    qs = list(qc.qubits)
    perm = simulate(b, qs, [(qs, list(range(1 << n)))]).read(qs)
    P = np.zeros((1 << n, 1 << n))
    for i, j in enumerate(perm):
        P[j, i] = 1.0
    assert np.allclose(Operator(qc).data, P)


@pytest.mark.parametrize("use_ctrl", [False, True])
def test_lookup_operator_matches_revsim(use_ctrl):
    a = QuantumRegister(2, "a")
    t0, t1 = QuantumRegister(2, "t0"), QuantumRegister(1, "t1")
    regs = [a, t0, t1]
    ctrl = None
    if use_ctrl:
        c = QuantumRegister(1, "c")
        regs.append(c)
        ctrl = c[0]
    pool = AncillaPool()
    b = RevBuilder()
    lookup_xor(b, list(a), [(1, 1), (2, 0), (3, 1), (0, 1)], [list(t0), list(t1)], pool,
               ctrl=ctrl)
    assert builder_metrics(b, b.qubits_used())["toffoli"] == lookup_toffoli_formula(2, use_ctrl)
    _assert_operator_matches(b, regs, pool)


def test_compare_operator_matches_revsim():
    a = QuantumRegister(2, "a")
    t = QuantumRegister(2, "t")
    o = QuantumRegister(1, "o")
    c = QuantumRegister(1, "c")
    pool = AncillaPool()
    b = RevBuilder()
    compare_to_table(b, list(a), [1, 2, 3, 0], [list(t)], o[0], pool, ctrl=c[0])
    _assert_operator_matches(b, [a, t, o, c], pool)


@pytest.mark.parametrize("w", [1, 2, 3])
@pytest.mark.parametrize("use_ctrl", [False, True])
def test_lookup_all_one_bit_tables(w, use_ctrl):
    """Todas as tabelas de 1 bit (2^(2^w)) — cobre todas as formas do plano podado."""
    for tab in itertools.product(range(2), repeat=1 << w):
        _check_lookup(w, (1,), list(tab), use_ctrl, True)
