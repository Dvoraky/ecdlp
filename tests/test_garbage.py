"""Testes exaustivos da compressão de garbage (ecdlp_opt/garbage.py)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from qiskit import QuantumRegister
from qiskit.quantum_info import Operator

from ecdlp_opt.classical import euclid_trace, euclid_max_iterations, valid_garbage_words
from ecdlp_opt.core import RevBuilder
from ecdlp_opt.garbage import (COMPRESS_GATES, COMPRESS_TOFFOLI, DECOMPRESS_TOFFOLI,
                               compress3, compress_map, decompress3, decompress_map,
                               garbage_layout)
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.revsim import simulate

WORDS = valid_garbage_words()
ALLOWED = {"x", "cx", "ccx", "swap", "cswap", "and_c", "and_u"}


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
        elif nm == "swap":
            d = s[ii[0]] ^ s[ii[1]]
            s[ii[0]] ^= d
            s[ii[1]] ^= d
        elif nm == "cswap":
            d = (s[ii[1]] ^ s[ii[2]]) & s[ii[0]]
            s[ii[1]] ^= d
            s[ii[2]] ^= d
        else:  # pragma: no cover
            raise AssertionError(nm)
    return s


def _build(fn, mbu):
    reg = QuantumRegister(6, "g")
    b = RevBuilder()
    fn(b, list(reg), mbu=mbu)
    return b, reg


@pytest.mark.parametrize("mbu", [True, False])
def test_compress3_valid_words(mbu):
    b, reg = _build(compress3, mbu)
    assert {nm for nm, _ in b.ops} <= ALLOWED
    res = simulate(b, list(reg), [(list(reg), WORDS)])
    out = res.read(list(reg))
    assert len(set(out)) == 27                       # injetivo
    assert all(y >> 5 == 0 for y in out)             # bit liberado em |0>
    assert dict(zip(WORDS, out)) == compress_map()
    run_checking_mbu(b.ops, list(reg), [(list(reg), WORDS)])
    m = builder_metrics(b, list(reg))
    assert m["toffoli"] == COMPRESS_TOFFOLI[mbu]
    assert m["gate_counts"].get("and_u", 0) == (1 if mbu else 0)


@pytest.mark.parametrize("mbu", [True, False])
def test_decompress3_inverts(mbu):
    cmap = compress_map()
    b, reg = _build(decompress3, mbu)
    imgs = [cmap[w] for w in WORDS]
    res = simulate(b, list(reg), [(list(reg), imgs)])
    assert res.read(list(reg)) == WORDS
    run_checking_mbu(b.ops, list(reg), [(list(reg), imgs)])
    assert builder_metrics(b, list(reg))["toffoli"] == DECOMPRESS_TOFFOLI[mbu]
    assert decompress_map() == {v: k for k, v in cmap.items()}


@pytest.mark.parametrize("mbu", [True, False])
def test_roundtrip(mbu):
    reg = QuantumRegister(6, "g")
    b = RevBuilder()
    compress3(b, list(reg), mbu=mbu)
    decompress3(b, list(reg), mbu=mbu)
    res = simulate(b, list(reg), [(list(reg), WORDS)])
    assert res.read(list(reg)) == WORDS
    run_checking_mbu(b.ops, list(reg), [(list(reg), WORDS)])
    # decompress ∘ compress também é identidade como permutação de todas as 64 palavras
    # no modo unitário (and_u = Toffoli)
    res64 = simulate(b, list(reg), [(list(reg), list(range(64)))])
    assert res64.read(list(reg)) == list(range(64))


def test_compress_only_touches_its_qubits_and_fixed_gates():
    assert sum(g[0] == "ccx" for g in COMPRESS_GATES) == 3
    assert [g[0] for g in COMPRESS_GATES].count("and_u") == 1
    assert COMPRESS_GATES[-1][0] == "and_u" and COMPRESS_GATES[-1][3] == 5
    with pytest.raises(ValueError):
        compress3(RevBuilder(), list(QuantumRegister(5)))


def test_euclid_garbage_groups_roundtrip():
    """Pares reais do Euclides binário (classical.euclid_trace) agrupados de 3 em 3."""
    cmap, dmap = compress_map(), decompress_map()
    for q in (11, 13, 31, 61):
        L = euclid_max_iterations(q)
        for x in range(1, q):
            bits, u, v = euclid_trace(q, x, L)
            assert (u, v) == (1, 0)
            for g in range(L // 3):
                w = 0
                for k, (b0, b01) in enumerate(bits[3 * g: 3 * g + 3]):
                    w |= b0 << (2 * k) | b01 << (2 * k + 1)
                assert w in cmap
                assert dmap[cmap[w]] == w and cmap[w] < 32


def test_garbage_layout():
    for L in range(0, 40):
        assert garbage_layout(L) == 5 * (L // 3) + 2 * (L % 3)
        assert garbage_layout(L, compress=False) == 2 * L
        assert garbage_layout(L) <= 2 * L
    assert [garbage_layout(L) for L in range(1, 7)] == [2, 4, 5, 7, 9, 10]
    with pytest.raises(ValueError):
        garbage_layout(-1)


def _perm_matrix(perm, n):
    P = np.zeros((1 << n, 1 << n))
    for i, j in enumerate(perm):
        P[j, i] = 1.0
    return P


@pytest.mark.parametrize("fn", [compress3, decompress3])
@pytest.mark.parametrize("mbu", [True, False])
def test_operator_matches_revsim(fn, mbu):
    """revsim × qiskit.quantum_info.Operator (6 qubits, modo unitário)."""
    reg = QuantumRegister(6, "g")
    b = RevBuilder()
    fn(b, list(reg), mbu=mbu)
    qc = b.to_qiskit([reg])
    qs = list(qc.qubits)
    perm = simulate(b, qs, [(qs, list(range(64)))]).read(qs)
    assert np.allclose(Operator(qc).data, _perm_matrix(perm, 6))


def test_valid_words_definition():
    pairs = {(0, 0), (1, 0), (1, 1)}
    assert len(WORDS) == 27
    for w, k in itertools.product(WORDS, range(3)):
        assert ((w >> 2 * k) & 1, (w >> (2 * k + 1)) & 1) in pairs


def test_docstring_mapping_table_is_current():
    import re

    import ecdlp_opt.garbage as g

    D = {(0, 0): "0", (1, 0): "1", (1, 1): "2"}
    found = {int(w): int(v) for _, w, v in re.findall(r"(\d{3}):\s*(\d+)->(\d+)", g.__doc__)}
    assert found == compress_map()
    for key, w, _ in re.findall(r"(\d{3}):\s*(\d+)->(\d+)", g.__doc__):
        w = int(w)
        assert key == "".join(D[((w >> 2 * k) & 1, (w >> (2 * k + 1)) & 1)] for k in range(3))
