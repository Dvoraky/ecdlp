"""Testes do circuito de inversão por *divsteps* (``ecdlp_opt.divsteps``; docs/DIVSTEPS.md §3–§5).

Toda simulação é clássica bit-sliced CONFERIDA (``StreamSimBuilder`` ou
``shor.simulate_checked``): ``and_c`` com alvo 0, ``and_u`` com alvo = AND, ``mbu`` registra o
valor por chave e ``zfix`` exige o mesmo valor em TODOS os casos (fase cancelada), toda chave
corrigida no fim.  Conferimos também X preservado, ancillas limpas, qubits físicos medidos
(``pool.num_created`` + 2n) = previstos (:func:`qubit_layout`) e Toffolis = fórmula
(:func:`cost_formula`).  Testes de n = 256 (secp256k1 orçamentado) e Aer com p = 5 são
``@pytest.mark.slow``.
"""
from __future__ import annotations

import dataclasses
import itertools
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit

from ecdlp_opt import divsteps as dv
from ecdlp_opt.core import AncillaPool, RevBuilder, op_key
from ecdlp_opt.divsteps import (DivstepsPlan, as_plan, block_metrics, cost_formula,
                                decoder_program, inplace_div, inplace_mul_dv, qubit_layout)
from ecdlp_opt.divsteps_model import (SECP256K1_P, decode, decoder_cost_proxy, decoder_rule,
                                      divstep, exact_params, walk, walk_failures)
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.modbackend import GenericBackend, SparseBackend
from ecdlp_opt.shor import OracleCheckError, simulate_checked
from ecdlp_opt.stream import CountingBuilder, StreamSimBuilder

BLOCKS = {"div": inplace_div, "mul": inplace_mul_dv}


# ---------------------------------------------------------------------------
# utilidades
# ---------------------------------------------------------------------------
def regs(n):
    return [Qubit() for _ in range(n)], [Qubit() for _ in range(n)]


def expected(kind, q, x, y, wstar=1):
    w = x if x else wstar
    return y * pow(w, -1, q) % q if kind == "div" else y * w % q


def signed(v, W):
    return v - (1 << W) if v >> (W - 1) & 1 else v


def run_block(kind, q, pairs, backend=None, plan=None, jstore=5, trace=None):
    """Simula o bloco em todos os pares; devolve (builder, X, Y, pool)."""
    n = q.bit_length()
    X, Y = regs(n)
    pool = AncillaPool()
    b = StreamSimBuilder()
    xs, ys = zip(*pairs)
    b.set_inputs(X, xs)
    b.set_inputs(Y, ys)
    BLOCKS[kind](b, X, Y, q, pool, backend=backend, plan=plan, jstore=jstore, trace=trace)
    b.check_all_keys_fixed()
    return b, X, Y, pool


def check_block(kind, q, pairs, backend=None, plan=None, jstore=5):
    """Exatidão + X preservado + ancillas limpas + qubits/Toffolis = previstos."""
    trace = []
    b, X, Y, pool = run_block(kind, q, pairs, backend, plan, jstore, trace)
    pl = as_plan(q, plan, jstore)
    xs, ys = zip(*pairs)
    assert b.read(X) == list(xs)
    assert b.read(Y) == [expected(kind, q, x, y, pl.wstar) for x, y in pairs]
    assert b.dirty(pool.qubits) == []
    n = q.bit_length()
    lay = qubit_layout(q, kind, backend, pl)
    assert pool.num_created + 2 * n == lay["peak"]
    for item in trace:                               # pico acumulado por fase = previsto
        assert item["created"] + 2 * n == lay[item["phase"]], item["phase"]
    bm = block_metrics(q, kind, backend, pl)
    cf = cost_formula(q, kind, backend, pl)
    assert bm["metrics"]["toffoli"] == cf["total"]
    assert bm["metrics"]["measurements"] == bm["metrics"]["phase_fixes"] == pl.T + n
    assert bm["qubits"] == lay["peak"]
    return b


def all_pairs(q):
    return list(itertools.product(range(q), range(q)))


def random_pairs(q, N, seed):
    rng = random.Random(seed)
    edge = [(0, 0), (0, q - 1), (1, 0), (1, q - 1), (q - 1, q - 1), (2, 1)]
    return edge + [(rng.randrange(q), rng.randrange(q)) for _ in range(N)]


# ---------------------------------------------------------------------------
# 1. primitivas
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_cadd_cin_sext_exhaustive(m):
    """y ← y + ctrl·(sext(a) + cin) mod 2^{m+1}; a, cin, ctrl preservados; 3m+2 Toffolis."""
    a, y = regs(m)[0], regs(m + 1)[0]
    ctrl, cin = Qubit(), Qubit()
    cases = list(itertools.product(range(1 << m), range(1 << (m + 1)), (0, 1), (0, 1)))
    b = StreamSimBuilder()
    b.set_inputs(a, [c[0] for c in cases])
    b.set_inputs(y, [c[1] for c in cases])
    b.set_inputs([ctrl], [c[2] for c in cases])
    b.set_inputs([cin], [c[3] for c in cases])
    dv._cadd_cin_sext(b, ctrl, cin, a, y)
    mod = 1 << (m + 1)
    exp = [(yy + cc * (signed(aa, m) + ci)) % mod for aa, yy, cc, ci in cases]
    assert b.read(y) == exp
    assert b.read(a) == [c[0] for c in cases]
    assert b.read([ctrl]) == [c[2] for c in cases] and b.read([cin]) == [c[3] for c in cases]
    cb = CountingBuilder()
    dv._cadd_cin_sext(cb, ctrl, cin, a, y)
    assert cb.toffoli == 3 * m + 2


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5])
def test_cadd_cin_sext_hybrid_exhaustive(m):
    """Somador HÍBRIDO da caminhada (``tmp`` com L ≤ m ancillas): mesmo resultado que o CDKM
    para toda entrada (a, y, ctrl, cin), direto e inverso, com conferência estrita de
    and_c/and_u; ancillas limpas; 3m + 2 − L Toffolis."""
    a, y = regs(m)[0], regs(m + 1)[0]
    ctrl, cin = Qubit(), Qubit()
    cases = list(itertools.product(range(1 << m), range(1 << (m + 1)), (0, 1), (0, 1)))
    mod = 1 << (m + 1)
    for L in range(m + 1):
        tmp = [Qubit() for _ in range(L)]
        for inverse in (False, True):
            b = StreamSimBuilder()
            b.set_inputs(a, [c[0] for c in cases])
            b.set_inputs(y, [c[1] for c in cases])
            b.set_inputs([ctrl], [c[2] for c in cases])
            b.set_inputs([cin], [c[3] for c in cases])
            if inverse:
                b.inverse_of(dv._cadd_cin_sext, ctrl, cin, a, y, tmp)
                sgn = -1
            else:
                dv._cadd_cin_sext(b, ctrl, cin, a, y, tmp)
                sgn = 1
            exp = [(yy + sgn * cc * (signed(aa, m) + ci)) % mod for aa, yy, cc, ci in cases]
            assert b.read(y) == exp, (m, L, inverse)
            assert b.read(a) == [c[0] for c in cases]
            assert b.read([ctrl]) == [c[2] for c in cases]
            assert b.read([cin]) == [c[3] for c in cases]
            assert b.dirty(tmp) == [], (m, L, inverse)
        cb = CountingBuilder()
        dv._cadd_cin_sext(cb, ctrl, cin, a, y, tmp)
        assert cb.toffoli == 3 * m + 2 - L
    with pytest.raises(ValueError):
        dv._cadd_cin_sext(RevBuilder(), ctrl, cin, a, y, [Qubit() for _ in range(m + 1)])


def test_walk_hybrid_lows_secp256k1():
    """secp256k1: L_k automáticos dos somadores híbridos do núcleo não sobem o pico de D/M e
    poupam Σ_k (min(L_k, A_k) + min(L_k, B_k)) Toffolis por caminhada."""
    plan = dv.DivstepsPlan.secp256k1()
    be = SparseBackend.secp256k1()
    for kind in ("div", "mul"):
        lay0 = dv.qubit_layout(SECP256K1_P, kind, be, plan, walk_hybrid=None)
        lay = dv.qubit_layout(SECP256K1_P, kind, be, plan)
        assert lay["peak"] == lay0["peak"]
        lows = dv._walk_lows(SECP256K1_P, kind, be, plan, "auto")
        assert len(lows) == plan.T and min(lows) >= 1
        c0 = dv.cost_formula(SECP256K1_P, kind, be, plan, walk_hybrid=None)
        c = dv.cost_formula(SECP256K1_P, kind, be, plan)
        exp = sum(min(L, plan.layout(k)[0]) + min(L, plan.layout(k)[1])
                  for k, L in enumerate(lows))
        assert c["walk_saved"] == exp and c0["F"] - c["F"] == exp and c0["R"] - c["R"] == exp
        assert c0["total"] - c["total"] == 2 * exp


@pytest.mark.parametrize("q", [13, 31, 61])
@pytest.mark.parametrize("kind", ["div", "mul"])
def test_blocks_walk_hybrid_vs_plain(q, kind):
    """Blocos exaustivos com walk_hybrid = None (CDKM puro) e 'auto' (híbrido): ambos exatos,
    custo = fórmula, mesmo pico; o híbrido é mais barato."""
    pairs = all_pairs(q)
    for wh in (None, "auto"):
        n = q.bit_length()
        X, Y = regs(n)[0], regs(n)[0]
        pool = AncillaPool()
        b = StreamSimBuilder()
        b.set_inputs(X, [p_[0] for p_ in pairs])
        b.set_inputs(Y, [p_[1] for p_ in pairs])
        fn = dv.inplace_div if kind == "div" else dv.inplace_mul_dv
        fn(b, X, Y, q, pool, walk_hybrid=wh)
        b.check_all_keys_fixed()
        assert b.read(Y) == [expected(kind, q, x, y) for x, y in pairs]
        assert b.read(X) == [p_[0] for p_ in pairs]
        assert b.dirty(pool.qubits) == []
        lay = dv.qubit_layout(q, kind, walk_hybrid=wh)
        assert pool.num_created + 2 * n == lay["peak"] == dv.qubit_layout(
            q, kind, walk_hybrid=None)["peak"]
        cb, pool2 = CountingBuilder(), AncillaPool()
        fn(cb, regs(n)[0], regs(n)[0], q, pool2, walk_hybrid=wh)
        assert cb.toffoli == dv.cost_formula(q, kind, walk_hybrid=wh)["total"]
    assert dv.cost_formula(q, kind)["total"] < dv.cost_formula(q, kind, walk_hybrid=None)["total"]


@pytest.mark.parametrize("W", [1, 2, 3, 4, 6])
def test_inc_dec_exhaustive(W):
    z = regs(W)[0]
    pool = AncillaPool()
    alloc = dv._Alloc(pool, [])
    vals = list(range(1 << W))
    for fn, d in ((dv._inc, 1), (dv._dec, -1)):
        b = StreamSimBuilder()
        b.set_inputs(z, vals)
        fn(b, z, alloc)
        assert b.read(z) == [(v + d) % (1 << W) for v in vals]
        assert b.dirty(pool.qubits) == []
        cb = CountingBuilder()
        fn(cb, z, alloc)
        assert cb.toffoli == max(W - 2, 0)


# ---------------------------------------------------------------------------
# 2. decodificadores
# ---------------------------------------------------------------------------
def eval_trie(node, val):
    acc = int(node[0])
    for slot, child in node[1]:
        if val(slot):
            acc ^= eval_trie(child, val)
    return acc


def eval_program(prog, j, u, fv):
    """Valor de ``regra_j`` calculado pelo programa (trie direta ou com mudança de base)."""
    if isinstance(prog, dv.BasisProgram):
        y = [(u >> i) & 1 for i in range(1, j)] + [(fv >> (j + i)) & 1 for i in range(1, j)]
        for i, k in prog.ops:
            y[i] ^= y[k]
        acc = int(prog.const)
        for i in prog.lin:
            acc ^= y[i]
        return acc ^ eval_trie(prog.trie, lambda var: y[var])

    def val(slot):
        src = u if slot[0] == "u" else fv
        return (src >> slot[1]) & 1
    return eval_trie(prog.trie, val)


@pytest.mark.parametrize("p", [5, 13, 61, 1021, SECP256K1_P])
def test_decoder_program_matches_rule(p):
    """O programa escolhido (mudança de base na forma 'gv' sem saturação) reproduz a regra do
    Teorema A.6 em todos os resíduos; a trie direta também (formas 'f' e 'gv')."""
    for j in range(2, 8):
        m = 1 << j
        prog = decoder_program(p, j, 300, 300, 300)
        assert isinstance(prog, dv.BasisProgram) and prog.form == "gv"
        tries = [dv._program_form(p, j, f, j + 1, 2 * j + 1) for f in ("f", "gv")]
        assert prog.nodes <= min(t.nodes for t in tries)
        for t in tries:
            assert t.nodes >= t.terms - int(t.trie[0])          # ≥ 1 nó por monômio
        for u in range(1, m, 2):
            for qv in range(1, m, 2):
                fv = qv << j
                assert eval_program(prog, j, u, fv) == decoder_rule(p, j, u, qv, "gv"), \
                    (p, j, u, qv)
                for t in tries:
                    assert eval_program(t, j, u, fv) == decoder_rule(p, j, u, qv, t.form)


@pytest.mark.parametrize("p", [13, 127])
def test_decoder_program_saturation(p):
    """Campos estreitos: bits além da largura valem o bit de sinal (valores com sinal)."""
    for j in range(2, 6):
        for lu in range(2, j + 2):
            for lv in range(j + 1, 2 * j + 2):
                for form in ("f", "gv"):
                    prog = dv._program_form(p, j, form, lu, lv)
                    umax, qmax = 1 << (lu - 1), 1 << (lv - 1 - j)
                    for u in [v for v in range(-umax, umax) if v & 1]:
                        for qv in [v for v in range(-qmax, qmax) if v & 1]:
                            fv = qv << j

                            def val(slot, u=u, fv=fv):
                                src = u if slot[0] == "u" else fv
                                return (src >> slot[1]) & 1

                            assert eval_trie(prog.trie, val) == decoder_rule(p, j, u, qv, form)


def test_decoder_program_secp256k1_paper_equations():
    """Forma 'f' para secp256k1 = Eqs. 56a–56d do artigo (j = 2..5), todos os resíduos."""
    from ecdlp_opt.divsteps_model import paper_decoder_secp256k1
    for j in range(2, 6):
        prog = dv._program_form(SECP256K1_P, j, "f", j + 1, 2 * j + 1)
        for u in range(1, 1 << j, 2):
            for qv in range(1, 1 << j, 2):
                fv = qv << j

                def val(slot, u=u, fv=fv):
                    return ((u if slot[0] == "u" else fv) >> slot[1]) & 1

                assert eval_trie(prog.trie, val) == paper_decoder_secp256k1(j, u, qv)


def test_decoder_costs_secp256k1():
    """Mudança de base: Toffolis por passo reverso j = 2..7 = 1, 1, 3, 5, 11, 35 (a trie direta
    da ANF custa ≥ os termos não constantes do proxy do modelo); ancillas = profundidade."""
    proxy = decoder_cost_proxy(SECP256K1_P, 7)["per_depth"]
    exp = {2: 1, 3: 1, 4: 3, 5: 5, 6: 11, 7: 35}
    for j in range(2, 8):
        prog = decoder_program(SECP256K1_P, j, 300, 300, 300)
        assert prog.nodes == exp[j], (j, prog.nodes)
        if j in proxy:
            t = dv._program_form(SECP256K1_P, j, proxy[j][0], j + 1, 2 * j + 1)
            assert t.nodes >= proxy[j][1] > prog.nodes or j <= 3
    assert decoder_program(SECP256K1_P, 6, 300, 300, 300).depth <= 3


# ---------------------------------------------------------------------------
# 3. um passo contra o modelo
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("p,jstore", [(13, 5), (61, 3), (127, 5), (127, 0), (251, 8)])
def test_single_step_matches_model(p, jstore):
    """F_k leva cada estado alcançável a divstep(estado), mede b só nas ambíguas
    decodificáveis; R_k desfaz exatamente (zfix confere a fase; ancillas limpas)."""
    plan = DivstepsPlan.exact(p, jstore)
    walks = [walk(p, w, plan.T, jstore) for w in range(1, p)]
    for k in range(plan.T):
        before = [wk[k].before for wk in walks]
        A, B = plan.layout(k)
        g, f = regs(A)
        fv, gv = regs(B)
        z = regs(plan.Wz)[0]
        stack = regs(plan.K)[0]
        W = dv._Walk(g, f, fv, gv, z, stack)
        b = StreamSimBuilder()
        for reg, idx, width in ((z, 0, plan.Wz), (f, 1, A), (g, 2, A), (fv, 3, B), (gv, 4, B)):
            b.set_inputs(reg, [st[idx] % (1 << width) for st in before])
        pool = AncillaPool()
        alloc = dv._Alloc(pool, [])
        dv._forward_step(b, W, plan, k, alloc)
        A1, B1 = plan.layout(k + 1)
        got = list(zip(*[[signed(v, len(reg)) for v in b.read(reg)]
                         for reg in (W.z, W.f, W.g, W.fv, W.gv)]))
        assert got == [wk[k].after for wk in walks], k
        meas = b.measured[str(W.keys[-1])]
        exp_m = [wk[k].b if decode(wk[k].after, p, jstore)[2] == "decoded" else 0
                 for wk in walks]
        assert [(meas >> i) & 1 for i in range(len(walks))] == exp_m
        dv._reverse_step(b, W, plan, k, alloc)
        b.check_all_keys_fixed()
        back = list(zip(*[[signed(v, len(reg)) for v in b.read(reg)]
                          for reg in (W.z, W.f, W.g, W.fv, W.gv)]))
        assert back == before
        live = set(W.g + W.f + W.fv + W.gv + W.z)
        assert b.dirty([qb for qb in b.state if qb not in live]) == []


# ---------------------------------------------------------------------------
# 4. blocos D e M: exaustivos / aleatórios
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("q", [5, 7, 11, 13, 17, 31, 61, 127])
@pytest.mark.parametrize("kind", ["div", "mul"])
def test_blocks_exhaustive_generic(q, kind):
    check_block(kind, q, all_pairs(q))


@pytest.mark.parametrize("q", [251, 509, 1021])
@pytest.mark.parametrize("kind", ["div", "mul"])
def test_blocks_random_generic(q, kind):
    check_block(kind, q, random_pairs(q, 400, q))


@pytest.mark.parametrize("q", [31, 127, 251, 1021])
@pytest.mark.parametrize("kind", ["div", "mul"])
def test_blocks_sparse_exact(q, kind):
    be = SparseBackend(q)
    assert be.exact
    pairs = all_pairs(q) if q <= 127 else random_pairs(q, 300, q + 1)
    check_block(kind, q, pairs, backend=be)


@pytest.mark.parametrize("jstore", [0, 2, 3, 4, 6, 8])
@pytest.mark.parametrize("q", [13, 17])
def test_blocks_jstore_variants(q, jstore):
    for kind in ("div", "mul"):
        check_block(kind, q, all_pairs(q), jstore=jstore)


@pytest.mark.parametrize("adder", ["lean", "gidney"])
def test_blocks_other_adders(adder):
    be = GenericBackend(13, adder=adder)
    for kind in ("div", "mul"):
        check_block(kind, 13, all_pairs(13), backend=be)


@pytest.mark.parametrize("q,backend", [(13, None), (31, None), (127, "sparse"), (251, None)])
def test_compositions_identity(q, backend):
    """M∘D = id e D∘M = id (X inalterado entre os blocos)."""
    be = SparseBackend(q) if backend == "sparse" else None
    pairs = all_pairs(q) if q <= 31 else random_pairs(q, 300, 7)
    for first, second in (("div", "mul"), ("mul", "div")):
        n = q.bit_length()
        X, Y = regs(n)
        pool = AncillaPool()
        b = StreamSimBuilder()
        b.set_inputs(X, [p[0] for p in pairs])
        b.set_inputs(Y, [p[1] for p in pairs])
        BLOCKS[first](b, X, Y, q, pool, backend=be)
        BLOCKS[second](b, X, Y, q, pool, backend=be)
        b.check_all_keys_fixed()
        assert b.read(X) == [p[0] for p in pairs]
        assert b.read(Y) == [p[1] for p in pairs]
        assert b.dirty(pool.qubits) == []


def test_x_qubits_and_result_location():
    """O resultado fica nos MESMOS objetos Qubit de Y e w volta aos qubits de X."""
    q = 13
    b, X, Y, pool = run_block("div", q, [(5, 7), (0, 3), (12, 12)])
    assert b.read(X) == [5, 0, 12] and b.read(Y) == [7 * pow(5, -1, 13) % 13, 3, 1]
    assert not set(X) & set(pool.qubits) and not set(Y) & set(pool.qubits)


# ---------------------------------------------------------------------------
# 5. RevBuilder, simulate_checked, exportação e erros
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["div", "mul"])
def test_revbuilder_simulate_checked_and_export(kind):
    q = 13
    n = q.bit_length()
    xr, yr = QuantumRegister(n, "x"), QuantumRegister(n, "y")
    X, Y = list(xr), list(yr)
    pool = AncillaPool()
    b = RevBuilder()
    BLOCKS[kind](b, X, Y, q, pool)
    pairs = all_pairs(q)
    U = X + Y + pool.qubits
    sim = simulate_checked(b, U, [(X, [p[0] for p in pairs]), (Y, [p[1] for p in pairs])])
    assert sim.values(Y).tolist() == [expected(kind, q, x, y) for x, y in pairs]
    assert sim.values(X).tolist() == [p[0] for p in pairs]
    assert not any(sim.state[sim.index[qb]] for qb in pool.qubits)
    plan = DivstepsPlan.exact(q)
    keys = {op_key(nm) for nm, _ in b.ops if nm.startswith("mbu:")}
    assert len(keys) == plan.T + n
    cb = CountingBuilder()
    pool2 = AncillaPool()
    X2, Y2 = regs(n)
    BLOCKS[kind](cb, X2, Y2, q, pool2)
    m_ref = builder_metrics(b, U)
    m_cnt = cb.metrics(X2 + Y2 + pool2.qubits)
    assert {k: m_ref[k] for k in ("toffoli", "toffoli_depth", "depth", "gates")} == \
        {k: m_cnt[k] for k in ("toffoli", "toffoli_depth", "depth", "gates")}
    with pytest.raises(ValueError):
        b.to_qiskit([xr, yr], pool, mode="unitary")
    qc = b.to_qiskit([xr, yr], pool, mode="dynamic")
    assert len(qc.metadata["mbu_key_clbits"]) == plan.T + n
    with pytest.raises(ValueError):
        RevBuilder().inverse_of(BLOCKS[kind], X, Y, q, AncillaPool())


def test_wrong_zfix_detected():
    """Remover um zfix (ou trocar seu qubit) é detectado pela simulação conferida."""
    q = 13
    n = q.bit_length()
    X, Y = regs(n)
    pool = AncillaPool()
    b = RevBuilder()
    inplace_div(b, X, Y, q, pool)
    pairs = all_pairs(q)
    U = X + Y + pool.qubits
    inputs = [(X, [p[0] for p in pairs]), (Y, [p[1] for p in pairs])]
    zf = [i for i, (nm, _) in enumerate(b.ops) if nm.startswith("zfix:")]
    ops = list(b.ops)
    del ops[zf[-1]]
    with pytest.raises(OracleCheckError, match="sem zfix"):
        simulate_checked(ops, U, inputs)
    ops = list(b.ops)
    nm, (qq,) = ops[zf[-1]]
    ops[zf[-1]] = (nm, (X[0],))
    with pytest.raises(OracleCheckError, match="zfix"):
        simulate_checked(ops, U, inputs)


def test_argument_errors_and_plans():
    q = 13
    X, Y = regs(4)
    with pytest.raises(ValueError):
        inplace_div(RevBuilder(), X[:3], Y, q, AncillaPool())
    with pytest.raises(ValueError):
        inplace_div(RevBuilder(), X, X, q, AncillaPool())
    with pytest.raises(ValueError):
        inplace_div(RevBuilder(), X, Y, q, AncillaPool(), plan=DivstepsPlan.exact(11))
    with pytest.raises(ValueError):
        inplace_div(RevBuilder(), X, Y, q, AncillaPool(), backend=GenericBackend(11))
    e = exact_params(q, 5)
    pl = as_plan(q, e)
    assert pl == DivstepsPlan.exact(q, 5) and pl.mode == "exact" and pl.wstar == 1
    with pytest.raises(ValueError):
        DivstepsPlan(p=q, T=e["T"], jstore=5, Wfg=tuple(e["Wfg"][:-1]), Wv=tuple(e["Wv"]),
                     K=e["K"], Wz=e["Wz"])
    with pytest.raises(ValueError):
        DivstepsPlan.exact(q, 5, T=e["T"] - 1)        # caminhadas sem terminar
    assert DivstepsPlan.exact(q).R == e["R"]


def test_budgeted_small_failures_only_where_predicted():
    """Layout reduzido (pilha K−1 e uma largura −1) em p = 127: o circuito é exato em toda
    caminhada que o modelo diz caber, e só falha onde o modelo prevê falha."""
    p = 127
    e = exact_params(p, 5)
    cfg = dict(e)
    cfg["K"] = e["K"] - 1
    Wv = list(e["Wv"])
    Wv[e["k_R"]] -= 1
    cfg["Wv"] = Wv
    plan = DivstepsPlan.from_config(p, cfg)
    assert walk_failures(p, plan.wstar, plan.as_config()) == []
    fail = [w for w in range(1, p) if walk_failures(p, w, plan.as_config())]
    fit = [w for w in range(0, p) if w not in fail]
    assert fail and len(fit) > p // 2
    rng = random.Random(5)
    pairs = [(w, rng.randrange(p)) for w in fit for _ in range(3)]
    for kind in ("div", "mul"):
        b, X, Y, pool = run_block(kind, p, pairs, plan=plan)
        assert b.read(X) == [w for w, _ in pairs]
        assert b.read(Y) == [expected(kind, p, w, a, plan.wstar) for w, a in pairs]
        assert b.dirty(pool.qubits) == []
    detected = 0
    for w in fail:
        try:
            b, X, Y, pool = run_block("div", p, [(w, 77)], plan=plan)
            ok = (b.read(X) == [w] and b.read(Y) == [expected("div", p, w, 77)]
                  and not b.dirty(pool.qubits))
        except OracleCheckError:
            ok = False
        detected += not ok
    assert 0 < detected <= len(fail)


# ---------------------------------------------------------------------------
# 6. Aer: modo dinâmico com entrada em superposição
# ---------------------------------------------------------------------------
def aer_zero_shots(q, kind, drop_y0=False, shots=48):
    """Prepara ψ em (X, Y), aplica o bloco (mode='dynamic'), o inverso da permutação ideal e
    o inverso da preparação: se o bloco é exato (fases inclusive) todo shot mede 0…0."""
    import qiskit_aer  # noqa: F401
    from qiskit import transpile
    from qiskit.circuit.library import StatePreparation, UnitaryGate

    from ecdlp_opt.shor import make_aer_simulator

    n = q.bit_length()
    xr, yr = QuantumRegister(n, "x"), QuantumRegister(n, "y")
    X, Y = list(xr), list(yr)
    pool = AncillaPool()
    b = RevBuilder()
    BLOCKS[kind](b, X, Y, q, pool)
    if drop_y0:                                       # controle negativo
        key = next(op_key(nm) for nm, qs in b.ops if nm.startswith("mbu:") and qs[0] is Y[0])
        b.ops = [op for op in b.ops if op[0] != f"zfix:{key}"]
    dyn = b.to_qiskit([xr, yr], pool, mode="dynamic")
    N = 1 << (2 * n)
    valid = [x + (y << n) for x in range(q) for y in range(q)]
    rng = np.random.default_rng(7)
    psi = np.zeros(N, complex)
    psi[valid] = rng.normal(size=len(valid)) + 1j * rng.normal(size=len(valid))
    psi /= np.linalg.norm(psi)
    perm = {x + (y << n): x + (expected(kind, q, x, y) << n) for x in range(q) for y in range(q)}
    rest = iter(j for j in range(N) if j not in set(perm.values()))
    U = np.zeros((N, N))
    for i in range(N):
        U[perm[i] if i in perm else next(rest), i] = 1
    qc = QuantumCircuit(*dyn.qregs, *dyn.cregs)
    qc.append(StatePreparation(psi), X + Y)          # (initialize em subconjunto: bug no MPS)
    qc.compose(dyn, inplace=True)
    qc.append(UnitaryGate(U.T), X + Y)
    qc.append(StatePreparation(psi).inverse(), X + Y)
    qc.measure_all()
    assert qc.num_qubits <= 30
    sim = make_aer_simulator("matrix_product_state")
    res = sim.run(transpile(qc, sim, optimization_level=0), shots=shots, seed_simulator=11).result()
    zero = sum(v for key, v in res.get_counts().items()
               if key.split()[0] == "0" * qc.num_qubits)
    return zero, qc.num_qubits


@pytest.mark.parametrize("kind", ["div", "mul"])
def test_aer_dynamic_p3(kind):
    zero, nq = aer_zero_shots(3, kind)
    assert nq == qubit_layout(3, kind)["peak"] <= 25
    assert zero == 48


def test_aer_dynamic_p3_missing_zfix_breaks():
    zero, _ = aer_zero_shots(3, "div", drop_y0=True)
    assert zero < 40


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["div", "mul"])
def test_aer_dynamic_p5(kind):
    zero, nq = aer_zero_shots(5, kind, shots=32)
    assert nq == qubit_layout(5, kind)["peak"] and zero == 32


# ---------------------------------------------------------------------------
# 7. secp256k1 (n = 256), parâmetros orçamentados — lentos
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def secp():
    return DivstepsPlan.secp256k1(), SparseBackend.secp256k1(budget=True)


@pytest.mark.slow
def test_secp256k1_budgeted_simulation(secp):
    """StreamSimBuilder em 256 pares aleatórios (+ w = 0 com w*): sucesso em todo par cujo
    w cabe no layout segundo o modelo; D, M e M∘D."""
    plan, be = secp
    p, n = plan.p, 256
    rng = random.Random(2610)
    ws = [rng.randrange(1, p) for _ in range(255)] + [0]
    As = [rng.randrange(p) for _ in range(256)]
    pred = [walk_failures(p, w, plan.as_config()) if w else [] for w in ws]
    assert sum(1 for f in pred if f) == 0
    for kind in ("div", "mul"):
        b, X, Y, pool = run_block(kind, p, list(zip(ws, As)), backend=be, plan=plan)
        ok = [x == w and y == expected(kind, p, w, a, plan.wstar)
              for w, a, x, y in zip(ws, As, b.read(X), b.read(Y))]
        print(f"\n{kind}: sucesso {sum(ok)}/{len(ok)}; qubits {pool.num_created + 2 * n}")
        assert all(ok) and b.dirty(pool.qubits) == []
    X, Y = regs(n)
    pool = AncillaPool()
    b = StreamSimBuilder()
    b.set_inputs(X, ws[:64])
    b.set_inputs(Y, As[:64])
    inplace_div(b, X, Y, p, pool, backend=be, plan=plan)
    inplace_mul_dv(b, X, Y, p, pool, backend=be, plan=plan)
    b.check_all_keys_fixed()
    assert b.read(X) == ws[:64] and b.read(Y) == As[:64] and b.dirty(pool.qubits) == []


@pytest.mark.slow
def test_secp256k1_structured_inputs_fail_as_predicted(secp):
    """Entradas de baixa entropia que o modelo reprova falham (detectado) no circuito."""
    plan, be = secp
    p = plan.p
    for w in (1, 3, p - 1, 1 << 100):
        assert walk_failures(p, w, plan.as_config())
        with pytest.raises(OracleCheckError):
            run_block("div", p, [(w, 12345)], backend=be, plan=plan)


@pytest.mark.slow
def test_secp256k1_counting_report(secp):
    """CountingBuilder em n = 256: qubits = previstos, Toffolis = fórmula; relatório."""
    plan, be = secp
    p, n = plan.p, 256
    out = {}
    for kind in ("div", "mul"):
        bm = block_metrics(p, kind, be, plan)
        lay = qubit_layout(p, kind, be, plan)
        cf = cost_formula(p, kind, be, plan)
        m = bm["metrics"]
        assert bm["qubits"] == lay["peak"]
        assert bm["created_by_phase"] == {k: lay[k] for k in bm["created_by_phase"]}
        assert m["toffoli"] == cf["total"]
        assert m["measurements"] == m["phase_fixes"] == plan.T + n
        out[kind] = (bm, lay, cf)
        print(f"\n{kind}: qubits {bm['qubits']} (pico da caminhada {lay['walk_step_peak']}; "
              f"2R+n+K = {2 * plan.R + n + plan.K}); Toffolis {m['toffoli']}; prof. Toffoli "
              f"{m['toffoli_depth']}; prof. {m['depth']}; portas {m['gates']}; medições "
              f"{m['measurements']}")
        print("   fases (Toffolis):", {k: v["toffoli"] for k, v in bm["phases"].items()})
        print("   fórmula:", {k: cf[k] for k in ("F", "R", "decoders", "scaled", "mul")})
    lay = out["div"][1]
    assert lay["walk_step_peak"] - (2 * plan.R + n + plan.K) <= 32
    assert max(o[0]["qubits"] for o in out.values()) < 1000


# ---------------------------------------------------------------------------
# Dobra de fv (back-end esparso orçamentado)
# ---------------------------------------------------------------------------
def test_fold_spec_only_budgeted_sparse():
    """A dobra só se aplica ao SparseBackend ORÇAMENTADO com janelas abaixo do bit n."""
    assert dv.fold_spec(GenericBackend(13), 4, 9) is None
    assert dv.fold_spec(SparseBackend(1021), 10, 14) is None            # exato
    assert dv.fold_spec(SparseBackend(4093, carry_window=3, cmp_bits=4), 12, 16) is None
    be = SparseBackend.secp256k1()
    c, h, terms = dv.fold_spec(be, 256, 290)
    assert c == 2 ** 32 + 977 and h == 34 and terms == (0, 4, 6, 7, 8, 9, 32)
    assert dv.fold_spec(be, 256, 256) is None


def test_fold_secp256k1_random():
    """n = 256: F = L + H·c exato (64 casos aleatórios, H com sinal, inclusive H = 0, −1 e os
    extremos), fv[n:] intacto, inverso restaura; custo e pico = cost_fold."""
    be = SparseBackend.secp256k1()
    n, m = 256, 290
    spec = dv.fold_spec(be, n, m)
    c, h, _ = spec
    rng = random.Random(290)
    Hs = [0, -1, 1, (1 << (h - 1)) - 1, -(1 << (h - 1))] + [rng.randrange(-(1 << (h - 1)),
                                                                          1 << (h - 1))
                                                           for _ in range(59)]
    Ls = [rng.randrange(1 << 200, (1 << n) - (1 << 200)) for _ in Hs]
    fvs = [(H_ << n) + L_ for H_, L_ in zip(Hs, Ls)]
    fv = [Qubit() for _ in range(m)]
    b = StreamSimBuilder()
    b.set_inputs(fv, [v % (1 << m) for v in fvs])
    pool = AncillaPool()
    dv._fold(b, fv, n, spec, pool)
    assert b.dirty(pool.qubits) == []
    assert b.read(fv[:n]) == [L_ + H_ * c for H_, L_ in zip(Hs, Ls)]
    assert b.read(fv[n:]) == [H_ % (1 << h) for H_ in Hs]
    assert all((L_ + H_ * c) % SECP256K1_P == v % SECP256K1_P for H_, L_, v in zip(Hs, Ls, fvs))
    b.inverse_of(dv._fold, fv, n, spec, pool)
    assert b.read(fv) == [v % (1 << m) for v in fvs] and b.dirty(pool.qubits) == []
    cb, pool2 = CountingBuilder(), AncillaPool()
    dv._fold(cb, [Qubit() for _ in range(m)], n, spec, pool2)
    assert (cb.toffoli, pool2.num_created) == dv.cost_fold(spec)


def test_fold_saves_secp256k1():
    """Com a dobra o produto escalado tem n termos sem sinal: D e M ficam mais baratos, mesmo
    pico (a dobra roda antes de alocar acc)."""
    plan = dv.DivstepsPlan.secp256k1()
    be = SparseBackend.secp256k1()
    for kind in ("div", "mul"):
        cf = dv.cost_formula(SECP256K1_P, kind, be, plan)
        assert cf["folded"] and cf["fold"] == 2 * dv.cost_fold(dv.fold_spec(be, 256, 290))[0]
        uses = 1 if kind == "div" else 2
        rows = (plan.Wv[plan.T] - 256) * uses
        add = be.with_cadd_low(be.spare_low(256, False, True, 0)).cost_mod_add(True).toffoli
        unfolded = (be.cost_mod_mul_scaled_signed(plan.Wv[plan.T], plan.T, spare=0).toffoli
                    - be.cost_mod_mul_scaled_signed(256, plan.T, spare=0).toffoli)
        assert unfolded == rows // uses * add
        lay = dv.qubit_layout(SECP256K1_P, kind, be, plan)
        assert lay["peak"] == dv._plain_peak(SECP256K1_P, kind, be, plan)


def test_lsb_offset_small_result_secp256k1():
    """Regressão (revisão adversarial): no produto escalado LSB-first o offset K do
    ``zero_safe`` é removido ANTES das metades finais — com K ainda presente, (K + R)·2^j para
    um resultado R pequeno é entrada estruturada das metades (K tem 160 bits 1 seguidos) e
    M(X = 0 → w*, λ pequeno) falhava em silêncio.  n = 256, orçamentado, simulação estrita."""
    plan = dv.DivstepsPlan.secp256k1()
    be = SparseBackend.secp256k1()
    lams = [1, 2, 3, 5, 7, 12345]          # (λ ≡ −pequeno falha antes e depois: comparação K)
    n = 256
    X, Y = regs(n)[0], regs(n)[0]
    b = StreamSimBuilder()
    b.set_inputs(X, [0] * len(lams))
    b.set_inputs(Y, lams)
    pool = AncillaPool()
    dv.inplace_mul_dv(b, X, Y, SECP256K1_P, pool, backend=be, plan=plan)
    b.check_all_keys_fixed()
    assert b.read(Y) == [lam * plan.wstar % SECP256K1_P for lam in lams]
    assert b.read(X) == [0] * len(lams) and b.dirty(pool.qubits) == []
    # o primitivo isolado: resultado pequeno (σ = 0) sai exato
    m, T = 256, plan.T
    for R in (1, 2, 5, 1 << 40):
        A = [Qubit() for _ in range(m)]
        y = [Qubit() for _ in range(n)]
        acc = [Qubit() for _ in range(n)]
        sb = StreamSimBuilder()
        yv = R * pow(2, T, SECP256K1_P) % SECP256K1_P          # A = 1 ⇒ resultado = y·2^{−T} = R
        sb.set_inputs(A, [1])
        sb.set_inputs(y, [yv])
        sb.set_inputs(acc, [0])
        p2 = AncillaPool()
        be.mod_mul_scaled_signed(sb, A, y, acc, p2, halvings=T, spare=0, signed=False)
        assert sb.read(acc) == [R] and sb.dirty(p2.qubits) == [], R


@pytest.mark.parametrize("q,jstore", [(13, 3), (61, 4), (127, 5), (251, 7)])
def test_stack_caps_exact_and_cheaper(q, jstore):
    """Capacidade da pilha por passo (Kcap, exaustiva no plano exato): blocos exatos para todo
    par, custo = fórmula e menor que deslocar a pilha inteira; com Kcap = 0 em todo passo o
    modelo e o circuito acusam a falha de pilha nas caminhadas que empilham 2+ decisões."""
    plan = DivstepsPlan.exact(q, jstore)
    assert plan.K > 0 and len(plan.Kcap) == plan.T and max(plan.Kcap) <= plan.K - 1
    full = dataclasses.replace(plan, Kcap=())
    assert cost_formula(q, "div", plan=plan)["total"] < cost_formula(q, "div", plan=full)["total"]
    check_block("div", q, all_pairs(q), plan=plan)
    check_block("mul", q, all_pairs(q), plan=plan)
    zero = dataclasses.replace(plan, Kcap=(0,) * plan.T)
    cfg = zero.as_config()
    many = [w for w in range(1, q) if len(walk_failures(q, w, plan.as_config())) == 0
            and "stack" in walk_failures(q, w, cfg)]
    if many:
        X, Y = regs(q.bit_length())
        b = StreamSimBuilder()
        b.set_inputs(X, many)
        b.set_inputs(Y, [1] * len(many))
        with pytest.raises(OracleCheckError):
            inplace_div(b, X, Y, q, AncillaPool(), plan=zero)
            b.check_all_keys_fixed()
