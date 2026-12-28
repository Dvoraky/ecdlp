"""Testes de ecdlp_opt/inplace_mul.py (multiplicação modular in-place, Algs. 2–4 de Schrottenloher).

Cada teste simula o circuito com um verificador bit-sliced (o mesmo de tests/test_garbage.py)
que confere, porta a porta e em TODAS as entradas do lote, que todo ``and_c`` tem alvo |0> e
todo ``and_u`` tem alvo = AND dos controles.  Também conferimos: y final ==
``classical.inplace_mul_reference`` (ou y·x⁻¹ no inverso), x preservado, ancillas limpas,
Toffolis e pico de qubits do pool == ``cost_inplace_mul``.
"""
from __future__ import annotations

import random

import pytest
from qiskit import QuantumRegister

from ecdlp_opt.classical import (euclid_max_iterations, euclid_trace, inplace_mul_reference)
from ecdlp_opt.core import AncillaPool, RevBuilder
from ecdlp_opt.garbage import garbage_layout
from ecdlp_opt import arith
from ecdlp_opt.inplace_mul import (const_add, const_sub, cost_const_add, cost_inplace_mul,
                                   cost_mod_add_lean, cost_mod_dbl_lean, euclid_kinds,
                                   euclid_pair_sets, euclid_plan, format_layout, inplace_mul,
                                   inplace_mul_layout, mod_add_lean, mod_dbl_lean)
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.revsim import simulate

ALLOWED = {"x", "cx", "ccx", "swap", "cswap", "and_c", "and_u"}
SMALL_Q = (5, 7, 11, 13, 17, 31)
MID_Q = (61, 127, 251)
BIG_Q = (61, 127, 251, 509, 1021)
TABLE_Q = (5, 13, 31, 61, 127, 251, 509, 1021)

# Configurações nomeadas (kwargs de inplace_mul; 'shift' não entra no custo)
CONFIGS = {
    "padrao": {},
    "sem_trim": {"trim": False},
    "sem_compress": {"compress": False},
    "sem_prune": {"prune": False},
    "literal": {"trim": False, "compress": False, "prune": False, "shift": "swap"},
    "gidney": {"adder": "gidney"},
    "hybrid": {"adder": "hybrid"},
    "lean": {"adder": "lean"},
    "lean_sem_mbu": {"adder": "lean", "mbu": False},
    "sem_mbu": {"mbu": False},
    "swap": {"shift": "swap"},
}


# ---------------------------------------------------------------------------
# Verificador (o de tests/test_garbage.py::run_checking_mbu, com empacotamento linear)
# ---------------------------------------------------------------------------
def run_checking_mbu(ops, qubits, inputs):
    """Simulação bit-sliced que confere a validade de and_c (alvo 0) e and_u (alvo = AND).

    Mesma lógica de ``tests/test_garbage.py``; o estado inicial é montado com
    :func:`_columns` (linear no tamanho do lote) em vez de ``revsim.simulate([], ...)``, cujo
    empacotamento é quadrático — relevante nos testes exaustivos com ~10^6 casos.
    """
    idx = {q: i for i, q in enumerate(qubits)}
    batch = max(len(v) for _, v in inputs)
    mask = (1 << batch) - 1
    s = [0] * len(qubits)
    for reg, vals in inputs:
        assert len(vals) == batch
        for qb, col in zip(reg, _columns(vals, len(reg))):
            s[idx[qb]] ^= col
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
    return s, idx


def _columns(values, nbits):
    """Empacota valores (um por caso) em colunas bit-sliced: bit j da coluna i = bit i do caso j."""
    rev = list(reversed(values))
    for v in rev:
        assert 0 <= v < 1 << nbits
    return [int("".join("1" if (v >> i) & 1 else "0" for v in rev) or "0", 2)
            for i in range(nbits)]


def _expected(q, xs, ys, inverse):
    if inverse:
        return [y if x == 0 else y * pow(x, -1, q) % q for x, y in zip(xs, ys)]
    return [inplace_mul_reference(q, x, y) for x, y in zip(xs, ys)]


def build(q, inverse=False, **kw):
    n = q.bit_length()
    x = list(QuantumRegister(n, "x"))
    y = list(QuantumRegister(n, "y"))
    pool = AncillaPool()
    b = RevBuilder()
    if inverse:
        b.inverse_of(inplace_mul, x, y, q, pool, **kw)
    else:
        inplace_mul(b, x, y, q, pool, **kw)
    return b, x, y, pool


def check(q, xs, ys, inverse=False, **kw):
    """Simula com verificação de MBU e confere semântica, ancillas, Toffolis e pico."""
    b, x, y, pool = build(q, inverse, **kw)
    U = x + y + pool.qubits
    assert {nm for nm, _ in b.ops} <= ALLOWED
    s, idx = run_checking_mbu(b.ops, U, [(x, xs), (y, ys)])
    n = len(x)
    assert [s[idx[qb]] for qb in x] == _columns(xs, n), "x não foi preservado"
    assert [s[idx[qb]] for qb in y] == _columns(_expected(q, xs, ys, inverse), n), "y errado"
    dirty = 0
    for qb in pool.qubits:
        dirty |= s[idx[qb]]
    assert dirty == 0, "ancilla suja"
    cost = cost_inplace_mul(q, **{k: v for k, v in kw.items() if k != "shift"})
    m = builder_metrics(b, U)
    assert m["toffoli"] == cost["toffoli"]
    assert len(pool.qubits) == cost["qubits_peak_ancilla"]
    assert pool.in_use == 0
    return b, m, cost


def all_pairs(q):
    xs = [a for a in range(q) for _ in range(q)]
    ys = [c for _ in range(q) for c in range(q)]
    return xs, ys


def random_pairs(q, k, seed):
    rng = random.Random(seed)
    edge = [0, 1, 2, q - 2, q - 1]
    xs = [rng.randrange(q) for _ in range(k)] + [a for a in edge for _ in edge]
    ys = [rng.randrange(q) for _ in range(k)] + [c for _ in edge for c in edge]
    return xs, ys


# ---------------------------------------------------------------------------
# 1. Exaustivos (configuração padrão), direto e inverso
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("q", (3,) + SMALL_Q + MID_Q)
def test_exhaustive_default(q, inverse):
    check(q, *all_pairs(q), inverse=inverse)


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("q", (3,) + SMALL_Q + MID_Q)
def test_exhaustive_lean(q, inverse):
    """Configuração recomendada (adder='lean'), exaustiva."""
    check(q, *all_pairs(q), inverse=inverse, adder="lean")


@pytest.mark.parametrize("adder", ["cdkm", "lean"])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("q", (509, 1021))
def test_exhaustive_big(q, inverse, adder):
    """Exaustivo também para q = 509 e 1021 (~10^6 casos num único lote; ~2,5 s cada)."""
    check(q, *all_pairs(q), inverse=inverse, adder=adder)


# ---------------------------------------------------------------------------
# 2. Aleatórios (inclui bordas 0, 1, 2, q−2, q−1); q > 2^20 só pode ser aleatório
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("q", BIG_Q)
def test_random_default(q, inverse):
    check(q, *random_pairs(q, 300, seed=q), inverse=inverse)


def test_random_beyond_exhaustive_plan():
    """q > 2^20: sem análise exaustiva (L = 2n, W = n, só j=0 é 'E'); semântica ainda exata."""
    q = 1048583  # primo > 2^20
    assert all(q % p for p in range(2, 1025))
    plan = euclid_plan(q)
    assert plan.L == 2 * q.bit_length() and set(plan.widths) == {q.bit_length()}
    assert plan.kinds == ("E",) + ("F",) * (plan.L - 1)
    check(q, *random_pairs(q, 60, seed=7))
    check(q, *random_pairs(q, 60, seed=8), inverse=True)
    check(q, *random_pairs(q, 60, seed=9), adder="lean")
    check(q, *random_pairs(q, 60, seed=10), inverse=True, adder="lean")


# ---------------------------------------------------------------------------
# 3. Variantes (cada otimização desligada, Gidney, híbrido, sem MBU, SWAPs)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("q", (5, 7, 13, 17, 31, 61, 127))
def test_variants_exhaustive(q, name):
    check(q, *all_pairs(q), **CONFIGS[name])


@pytest.mark.parametrize("name", ["gidney", "hybrid", "lean", "literal", "sem_mbu"])
@pytest.mark.parametrize("q", (5, 13, 31))
def test_variants_inverse_exhaustive(q, name):
    check(q, *all_pairs(q), inverse=True, **CONFIGS[name])


@pytest.mark.parametrize("name", ["gidney", "hybrid", "lean", "literal"])
@pytest.mark.parametrize("q", BIG_Q)
def test_variants_random(q, name):
    check(q, *random_pairs(q, 100, seed=3 * q), **CONFIGS[name])


@pytest.mark.parametrize("q", (7, 13))
def test_extra_iterations(q):
    """L maior que o necessário: iterações 'N' (só v/2) e Bézout pulando s = 0."""
    L = euclid_max_iterations(q) + 4
    plan = euclid_plan(q, L)
    assert plan.kinds[-4:] == ("N",) * 4
    for kw in ({}, {"prune": False}, {"adder": "gidney"}, {"adder": "lean"}):
        check(q, *all_pairs(q), L=L, **kw)
        check(q, *all_pairs(q), inverse=True, L=L, **kw)


def test_roundtrip_identity():
    """inplace_mul seguido do inverso é a identidade (mesmos qubits, ancillas limpas)."""
    q = 31
    n = q.bit_length()
    x, y = list(QuantumRegister(n, "x")), list(QuantumRegister(n, "y"))
    pool, b = AncillaPool(), RevBuilder()
    inplace_mul(b, x, y, q, pool)
    b.inverse_of(inplace_mul, x, y, q, pool)
    xs, ys = all_pairs(q)
    s, idx = run_checking_mbu(b.ops, x + y + pool.qubits, [(x, xs), (y, ys)])
    assert [s[idx[qb]] for qb in x] == _columns(xs, n)
    assert [s[idx[qb]] for qb in y] == _columns(ys, n)
    assert all(s[idx[qb]] == 0 for qb in pool.qubits)


# ---------------------------------------------------------------------------
# 4. Custos: fórmula == circuito para todas as configurações; ganhos de cada otimização
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("q", (3,) + SMALL_Q + BIG_Q)
def test_cost_matches_circuit(q, name):
    kw = CONFIGS[name]
    b, x, y, pool = build(q, **kw)
    cost = cost_inplace_mul(q, **{k: v for k, v in kw.items() if k != "shift"})
    m = builder_metrics(b, x + y + pool.qubits)
    assert m["toffoli"] == cost["toffoli"]
    assert len(pool.qubits) == cost["qubits_peak_ancilla"]
    assert cost["qubits_total"] == m["qubits"]
    b2, x2, y2, pool2 = build(q, inverse=True, **kw)
    assert builder_metrics(b2, x2 + y2 + pool2.qubits)["toffoli"] == cost["toffoli"]
    assert len(pool2.qubits) == cost["qubits_peak_ancilla"]


@pytest.mark.parametrize("q", TABLE_Q)
def test_optimization_gains(q):
    base = cost_inplace_mul(q)
    off = {k: cost_inplace_mul(q, **{k: False}) for k in ("trim", "compress", "prune")}
    # trim: menos Toffolis, mesmos qubits
    assert off["trim"]["toffoli"] > base["toffoli"]
    assert off["trim"]["qubits_total"] == base["qubits_total"]
    # compress: menos qubits quando há >= 2 grupos (1 qubit de descompressão)
    if len(base["chunks"]) >= 2:
        assert off["compress"]["qubits_total"] > base["qubits_total"]
    assert off["compress"]["qubits_total"] >= base["qubits_total"]
    # prune: menos Toffolis e menos qubits
    assert off["prune"]["toffoli"] > base["toffoli"]
    assert off["prune"]["qubits_total"] > base["qubits_total"]
    # Gidney: menos Toffolis, mais qubits; híbrido: menos Toffolis com o MESMO pico
    gid, hyb = cost_inplace_mul(q, adder="gidney"), cost_inplace_mul(q, adder="hybrid")
    assert gid["toffoli"] < hyb["toffoli"] < base["toffoli"]
    assert hyb["qubits_total"] == base["qubits_total"] < gid["qubits_total"]
    # lean: Toffolis <= gidney com os qubits do cdkm
    lean = cost_inplace_mul(q, adder="lean")
    assert lean["toffoli"] < gid["toffoli"]
    assert lean["qubits_total"] == base["qubits_total"]
    # sem MBU: só a escada de z e a compressão ficam mais caras
    assert cost_inplace_mul(q, mbu=False)["toffoli"] > base["toffoli"]


@pytest.mark.parametrize("adder", ["cdkm", "lean"])
@pytest.mark.parametrize("q", TABLE_Q)
def test_qubit_layout(q, adder):
    """Pico = x + y + u + z + G + 1 (descompressão) + 1 (aritmética), G <= garbage_layout(L)."""
    c = cost_inplace_mul(q, adder=adder)
    n, L, G = c["n"], c["L"], c["garbage_qubits"]
    assert G <= garbage_layout(L)
    extra = 2 if c["chunks"] else 1
    assert c["qubits_total"] == 3 * n + 1 + G + extra
    assert c["qubits_total"] <= 3 * n + garbage_layout(L) + 3
    assert c["peak_phase"] == "bezout"
    lay = inplace_mul_layout(q, adder=adder)
    assert sum(lay["registers"].values()) == lay["total"] == c["qubits_total"]
    assert [it["W"] for it in lay["iterations"]] == list(c["widths"])
    assert lay["iterations"][-1]["garbage_after"] == G
    assert "garbage" in format_layout(q)
    # sem prune e sem compress: exatamente 2 bits por iteração
    c2 = cost_inplace_mul(q, compress=False, prune=False)
    assert c2["garbage_qubits"] == garbage_layout(L, compress=False) == 2 * L
    assert cost_inplace_mul(q, prune=False)["garbage_qubits"] == garbage_layout(L)


def test_cost_formula_closed_form():
    """Confere a soma por fases com a fórmula fechada da configuração padrão ('cdkm')."""
    for q in TABLE_Q:
        c = cost_inplace_mul(q)
        n, plan = c["n"], euclid_plan(q)
        e = 0
        for k, W in zip(plan.kinds, plan.widths):
            e += {"F": 6 * W - 7, "E": 4 * W - 6, "Z": max(3 * W - 5, 0), "N": 0}[k]
        ch = len(plan.chunks)
        assert c["toffoli_breakdown"]["euclid_forward"] == e + 3 * ch
        assert c["toffoli_breakdown"]["euclid_inverse"] == e + 4 * ch
        useful = sum(k != "N" for k in plan.kinds)
        nf = sum(k in "EF" for k in plan.kinds)
        bez = n + (plan.L - 1) * (4 * n - 3) + (useful - 1) * (9 * n - 1) + (nf - (
            1 if plan.kinds[-1] in "EF" else 0)) * n + 7 * ch
        assert c["toffoli_breakdown"]["bezout"] == bez
        assert c["toffoli_breakdown"]["zero_flag"] == (n - 1) + (n - 2)


# ---------------------------------------------------------------------------
# 5. Plano clássico
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("q", SMALL_Q + BIG_Q)
def test_plan_kinds(q):
    L = euclid_max_iterations(q)
    kinds = euclid_kinds(q, L)
    sets = euclid_pair_sets(q, L)
    assert kinds[0] == "E" and kinds[-1] == "Z"
    for k, s in zip(kinds, sets):
        if k == "E":
            assert all(b0 == b01 for b0, b01 in s)
        if k == "Z":
            assert all(b01 == 0 for _, b01 in s)
    for x in range(1, q, max(1, q // 50)):
        bits, u, v = euclid_trace(q, x, L)
        assert (u, v) == (1, 0)
        assert all(p in sets[j] for j, p in enumerate(bits))
    plan = euclid_plan(q)
    assert plan.garbage_qubits == cost_inplace_mul(q)["garbage_qubits"]


def test_errors():
    q = 13
    x, y = list(QuantumRegister(4, "x")), list(QuantumRegister(4, "y"))
    with pytest.raises(ValueError):
        inplace_mul(RevBuilder(), x, y, 14, AncillaPool())
    with pytest.raises(ValueError):
        inplace_mul(RevBuilder(), x[:3], y, q, AncillaPool())
    with pytest.raises(ValueError):
        inplace_mul(RevBuilder(), x, x, q, AncillaPool())
    with pytest.raises(ValueError):
        inplace_mul(RevBuilder(), x, y, q, AncillaPool(), L=euclid_max_iterations(q) - 1)
    with pytest.raises(ValueError):
        inplace_mul(RevBuilder(), x, y, q, AncillaPool(), adder="ripple")
    with pytest.raises(ValueError):
        inplace_mul(RevBuilder(), x, y, q, AncillaPool(), shift="rot")
    with pytest.raises(ValueError):
        cost_inplace_mul(10)


def test_lent_and_external_pool_state():
    """Funciona com pool já populado/emprestado pelo chamador e o devolve no mesmo estado."""
    q = 13
    n = 4
    x, y = list(QuantumRegister(n, "x")), list(QuantumRegister(n, "y"))
    lent = list(QuantumRegister(3, "l"))
    pool, b = AncillaPool(), RevBuilder()
    pre = pool.get(5)
    pool.put(pre)
    pool.lend(lent)
    inplace_mul(b, x, y, q, pool)
    pool.reclaim(lent)
    assert pool.in_use == 0
    xs, ys = all_pairs(q)
    s, idx = run_checking_mbu(b.ops, x + y + lent + pool.qubits, [(x, xs), (y, ys)])
    assert [s[idx[qb]] for qb in y] == _columns(_expected(q, xs, ys, False), n)
    assert all(s[idx[qb]] == 0 for qb in lent + pool.qubits)


# ---------------------------------------------------------------------------
# 6. Exportação Qiskit + Aer (statevector, <= 22 qubits) x revsim
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("adder", ["cdkm", "lean"])
@pytest.mark.parametrize("mode", ["unitary", "dynamic"])
@pytest.mark.parametrize("q,inputs", [(5, [(3, 4), (0, 2), (4, 4)]), (7, [(5, 6), (1, 3)])])
def test_aer_matches_revsim(q, inputs, mode, adder):
    from qiskit import ClassicalRegister, QuantumCircuit, transpile

    from ecdlp_opt.shor import make_aer_simulator

    n = q.bit_length()
    xr, yr = QuantumRegister(n, "x"), QuantumRegister(n, "y")
    pool, b = AncillaPool(), RevBuilder()
    inplace_mul(b, list(xr), list(yr), q, pool, adder=adder)
    blk = b.to_qiskit([xr, yr], pool, mode=mode)
    nq = blk.num_qubits
    assert nq <= 22
    U = list(xr) + list(yr) + pool.qubits
    xs, ys = [a for a, _ in inputs], [c for _, c in inputs]
    res = simulate(b, U, [(list(xr), xs), (list(yr), ys)])
    sim = make_aer_simulator("statevector", nq)
    for k, (a, c) in enumerate(inputs):
        out = ClassicalRegister(nq, "out")
        qc = QuantumCircuit(*blk.qregs, *blk.cregs, out)
        for i in range(n):
            if (a >> i) & 1:
                qc.x(xr[i])
            if (c >> i) & 1:
                qc.x(yr[i])
        qc.compose(blk, qubits=qc.qubits, clbits=list(blk.clbits), inplace=True)
        qc.measure(qc.qubits, out)
        counts = sim.run(transpile(qc, sim, optimization_level=0), shots=4,
                         seed_simulator=11).result().get_counts()
        finals = {key.split()[0] for key in counts}      # 'out' é o último creg: 1º campo
        assert len(finals) == 1
        bits = finals.pop()[::-1]                         # bit i = qubit i do circuito
        state = {qb: int(bits[i]) for i, qb in enumerate(qc.qubits)}
        val = lambda reg: sum(state[qb] << i for i, qb in enumerate(reg))  # noqa: E731
        assert val(list(xr)) == res.read(list(xr))[k] == a
        assert val(list(yr)) == res.read(list(yr))[k] == inplace_mul_reference(q, a, c)
        assert all(state[qb] == 0 for qb in pool.qubits)


# ---------------------------------------------------------------------------
# 7. Aritmética 'lean': somas de constantes sem registrador K, mod_add / mod_dbl
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sub", [False, True])
@pytest.mark.parametrize("use_cout", [False, True])
@pytest.mark.parametrize("use_ctrl", [False, True])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5])
def test_const_add_exhaustive(m, use_ctrl, use_cout, sub):
    """Todas as constantes C ∈ [0, 2^m) × todas as entradas (y, ctrl, cout)."""
    for C in range(1 << m):
        y = list(QuantumRegister(m, "y"))
        c, z = QuantumRegister(1, "c")[0], QuantumRegister(1, "z")[0]
        pool, b = AncillaPool(), RevBuilder()
        kw = {"ctrl": c if use_ctrl else None}
        if use_cout:
            kw["bout" if sub else "cout"] = z
        (const_sub if sub else const_add)(b, C, y, pool, **kw)
        U = y + [c, z] + pool.qubits
        assert {nm for nm, _ in b.ops} <= ALLOWED
        cases = [(yv, cv, zv) for yv in range(1 << m) for cv in (0, 1) for zv in (0, 1)]
        s, idx = run_checking_mbu(b.ops, U, [(y, [a for a, _, _ in cases]),
                                             ([c], [a for _, a, _ in cases]),
                                             ([z], [a for _, _, a in cases])])
        ey, ez = [], []
        for yv, cv, zv in cases:
            k = cv if use_ctrl else 1
            if sub:
                ey.append((yv - k * C) % (1 << m))
                ez.append(zv ^ (k & int(yv < C)) if use_cout else zv)
            else:
                ey.append((yv + k * C) % (1 << m))
                ez.append(zv ^ (k & int(yv + C >= 1 << m)) if use_cout else zv)
        assert [s[idx[qb]] for qb in y] == _columns(ey, m)
        assert s[idx[z]] == _columns(ez, 1)[0]
        assert all(s[idx[qb]] == 0 for qb in pool.qubits)
        tof = builder_metrics(b, U)["toffoli"]
        assert (tof, len(pool.qubits)) == cost_const_add(m, C, use_ctrl, use_cout)


@pytest.mark.parametrize("use_ctrl", [False, True])
@pytest.mark.parametrize("q", (3, 5, 7, 11, 13, 17, 31))
def test_mod_add_lean_exhaustive(q, use_ctrl):
    n = q.bit_length()
    x, y = list(QuantumRegister(n, "x")), list(QuantumRegister(n, "y"))
    c = QuantumRegister(1, "c")[0]
    pool, b = AncillaPool(), RevBuilder()
    mod_add_lean(b, x, y, q, pool, ctrl=c if use_ctrl else None)
    U = x + y + [c] + pool.qubits
    cases = [(a, d, e) for a in range(q) for d in range(q) for e in (0, 1)]
    s, idx = run_checking_mbu(b.ops, U, [(x, [a for a, _, _ in cases]),
                                         (y, [d for _, d, _ in cases]),
                                         ([c], [e for _, _, e in cases])])
    exp = [(d + (e if use_ctrl else 1) * a) % q for a, d, e in cases]
    assert [s[idx[qb]] for qb in y] == _columns(exp, n)
    assert [s[idx[qb]] for qb in x] == _columns([a for a, _, _ in cases], n)
    assert all(s[idx[qb]] == 0 for qb in pool.qubits)
    tof = builder_metrics(b, U)["toffoli"]
    assert (tof, len(pool.qubits)) == cost_mod_add_lean(n, use_ctrl)
    # comparação com arith: mesmos qubits do 'cdkm', Toffolis abaixo do 'gidney'
    assert cost_mod_add_lean(n, use_ctrl)[1] == arith.cost_mod_add(n, use_ctrl, "cdkm")[1] - (
        0 if use_ctrl else 1)
    assert tof < arith.cost_mod_add(n, use_ctrl, "gidney")[0] + 1


@pytest.mark.parametrize("q", (3, 5, 7, 11, 13, 17, 31, 61, 127))
def test_mod_dbl_lean_exhaustive(q):
    n = q.bit_length()
    x = list(QuantumRegister(n, "x"))
    pool, b = AncillaPool(), RevBuilder()
    mod_dbl_lean(b, x, q, pool)
    U = x + pool.qubits
    s, idx = run_checking_mbu(b.ops, U, [(x, list(range(q)))])
    assert [s[idx[qb]] for qb in x] == _columns([2 * a % q for a in range(q)], n)
    assert all(s[idx[qb]] == 0 for qb in pool.qubits)
    tof = builder_metrics(b, U)["toffoli"]
    assert (tof, len(pool.qubits)) == cost_mod_dbl_lean(n) == (2 * n - 2, n)
    b2, pool2 = RevBuilder(), AncillaPool()       # inverso = metade modular
    b2.inverse_of(mod_dbl_lean, x, q, pool2)
    s, idx = run_checking_mbu(b2.ops, x + pool2.qubits, [(x, list(range(q)))])
    assert [s[idx[qb]] for qb in x] == _columns([a * pow(2, -1, q) % q for a in range(q)], n)


@pytest.mark.parametrize("q", (13, 61, 251))
def test_lean_bezout_pattern_with_lent_pool(q):
    """Padrão de Bézout (mod_dbl + mod_add controlado) com n qubits emprestados: 1 qubit novo."""
    n = q.bit_length()
    r, s_, g = (list(QuantumRegister(n, "r")), list(QuantumRegister(n, "s")),
                list(QuantumRegister(2 * n, "g")))
    lent = list(QuantumRegister(n, "lent"))
    pool, b = AncillaPool(), RevBuilder()
    pool.lend(lent)
    for j in range(2 * n):
        mod_dbl_lean(b, s_, q, pool)
        mod_add_lean(b, r, s_, q, pool, ctrl=g[j])
    pool.reclaim(lent)
    assert len(pool.qubits) == 1
    rng = random.Random(q)
    cases = [(rng.randrange(q), rng.randrange(q), rng.randrange(2 ** (2 * n)))
             for _ in range(300)] + [(q - 1, q - 1, 2 ** (2 * n) - 1), (0, 0, 0), (1, q - 1, 1)]
    U = r + s_ + g + lent + pool.qubits
    st, idx = run_checking_mbu(b.ops, U, [(r, [a for a, _, _ in cases]),
                                          (s_, [d for _, d, _ in cases]),
                                          (g, [e for _, _, e in cases])])
    exp = []
    for rv, sv, gv in cases:
        e = sv
        for k in range(2 * n):
            e = (2 * e + ((gv >> k) & 1) * rv) % q
        exp.append(e)
    assert [st[idx[qb]] for qb in s_] == _columns(exp, n)
    assert all(st[idx[qb]] == 0 for qb in lent + pool.qubits)
    assert builder_metrics(b, U)["toffoli"] == 2 * n * (cost_mod_dbl_lean(n)[0]
                                                        + cost_mod_add_lean(n, True)[0])
