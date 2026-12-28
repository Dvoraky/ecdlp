"""Testes da adição de pontos com inversão por *divsteps* (``point_add`` com
``inversion='divsteps'``; docs/DIVSTEPS.md §5).

Cada teste exaustivo simula o circuito com ``shor.simulate_checked`` (bit-sliced, conferindo
porta a porta ``and_c`` com alvo 0, ``and_u`` com alvo = AND dos controles, ``mbu:<chave>``
registra/zera e ``zfix:<chave>`` exige o mesmo valor em TODOS os casos; ao fim toda chave tem
de estar fechada) sobre TODAS as combinações (R, i), R ∈ ⟨P⟩ ∪ {O}, i ∈ [0, 2^w), num único
lote, e confere: (X, Y) == ``Curve.add(R, P_i)``, addr preservado, ancillas limpas, nº de
``mbu`` = nº de ``zfix`` = 2(T + n), Toffolis (total e por etapa) e qubits == ``cost_point_add``.
Com i = 0 (cg = 0) o caminho geral é M∘D sobre o mesmo X: identidade exata.
"""
from __future__ import annotations

import random

import numpy as np
import pytest
from qiskit import QuantumRegister
from qiskit.circuit import Qubit

from ecdlp_opt import point_add as pa
from ecdlp_opt.classical import Curve
from ecdlp_opt.core import AncillaPool, RevBuilder
from ecdlp_opt.divsteps import DivstepsPlan, cost_formula, qubit_layout
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.modbackend import GenericBackend, SparseBackend
from ecdlp_opt.point_add import (STAGES_DV, controlled_point_add, cost_point_add,
                                 point_add_layout, window_point_add)
from ecdlp_opt.shor import EllipticGroup, OracleCheckError, simulate_checked
from ecdlp_opt.stream import CountingBuilder, StreamSimBuilder

O = (0, 0)
ALLOWED = {"x", "cx", "ccx", "swap", "cswap", "and_c", "and_u", "mbu", "zfix"}

# (a, b, p, P): subgrupos de ordem prima r (mesmas curvas de tests/test_point_add.py)
SPEC_CURVES = {
    5: (3, 2, 5, (1, 1)),        # r = 5   (curva do notebook)
    7: (0, 3, 7, (1, 2)),        # r = 13
    11: (1, 6, 11, (2, 7)),      # r = 13
    13: (0, 2, 13, (1, 4)),      # r = 19
    17: (1, 3, 17, (2, 8)),      # r = 17
}
# primos pseudo-Mersenne (SparseBackend exato) e curvas maiores (lentos)
MID_CURVES = {
    31: (0, 3, 31, (1, 2)),        # r = 43, 31 = 2^5 − 1
    61: (0, 2, 61, (1, 8)),        # r = 61
    127: (0, 3, 127, (1, 2)),      # r = 127, 2^7 − 1
}


def _curve(spec):
    a, b, p, P = spec
    C = Curve(a, b, p)
    assert C.on_curve(P)
    return C, P


def _subgroup(C, P):
    return [C.mul(k, P) for k in range(C.order(P))]


def window_tables(C, P, w, count=2):
    """Tabelas de Shor [i·2^{jw}]P para j = 0..count−1."""
    return [[C.mul(i << (j * w), P) for i in range(1 << w)] for j in range(count)]


def build(C, points, adder="lean", ctrl_form=False, **kw):
    w = (len(points) - 1).bit_length()
    n = C.n
    addr = list(QuantumRegister(w, "a"))
    X = list(QuantumRegister(n, "X"))
    Y = list(QuantumRegister(n, "Y"))
    pool, b, stats, full = AncillaPool(), RevBuilder(), {}, {}
    if ctrl_form:
        assert w == 1
        controlled_point_add(b, addr[0], X, Y, points[1], C, pool, adder=adder, stats=stats,
                             inversion="divsteps", stage_metrics=full, **kw)
    else:
        window_point_add(b, addr, X, Y, points, C, pool, adder=adder, stats=stats,
                         inversion="divsteps", stage_metrics=full, **kw)
    return b, addr, X, Y, pool, stats, full


def check(C, P, points, adder="lean", ctrl_form=False, **kw):
    """Exaustivo em (R, i) com conferência MBU/mbu/zfix; semântica, ancillas e custos."""
    b, addr, X, Y, pool, stats, full = build(C, points, adder, ctrl_form, **kw)
    kinds = {nm.partition(":")[0] for nm, _ in b.ops}
    assert kinds <= ALLOWED
    sub = _subgroup(C, P)
    N = len(points)
    As = [i for i in range(N) for _ in sub]
    Xs = [R[0] for _ in range(N) for R in sub]
    Ys = [R[1] for _ in range(N) for R in sub]
    U = addr + X + Y + pool.qubits
    sim = simulate_checked(b, U, [(addr, As), (X, Xs), (Y, Ys)])    # exige toda chave fechada
    exp = [C.add((x, y), points[i]) for i, x, y in zip(As, Xs, Ys)]
    assert np.array_equal(sim.values(addr), As), "addr alterado"
    assert np.array_equal(sim.values(X), [e[0] for e in exp]), "X errado"
    assert np.array_equal(sim.values(Y), [e[1] for e in exp]), "Y errado"
    assert sim.dirty_cases(pool.qubits).size == 0, "ancilla suja"
    assert pool.in_use == 0
    cost = cost_point_add(C, len(addr), points, adder=adder, inversion="divsteps", **kw)
    m = builder_metrics(b, U)
    assert m["toffoli"] == cost["toffoli"]
    assert {k: stats.get(k, 0) for k in STAGES_DV} == cost["toffoli_breakdown"]
    assert pool.num_created == cost["qubits_peak_ancilla"]
    assert len(U) == cost["qubits"]
    T = cost["divsteps"]["config"]["T"]
    assert m["measurements"] == m["phase_fixes"] == cost["measurements"] == 2 * (T + C.n)
    assert len(sim.measured) == cost["measurements"]
    # o pico é o de D ou M (+ cg)
    assert cost["peak_phase"] in ("divsteps_div", "divsteps_mul")
    # fases internas de D/M (RevBuilder: só contagens) somam a etapa
    assert {k: full[k]["toffoli"] for k in STAGES_DV if k in full} == \
        {k: v for k, v in cost["toffoli_breakdown"].items() if k in full}
    return b, cost, m


# ---------------------------------------------------------------------------
# 1. Exaustivos nas curvas da especificação (w = 1 e w = 2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("p", sorted(SPEC_CURVES))
def test_exhaustive_w1(p):
    C, P = _curve(SPEC_CURVES[p])
    for j in range(3):                                   # [2^j]P
        check(C, P, [O, C.mul(1 << j, P)])


@pytest.mark.parametrize("p", sorted(SPEC_CURVES))
def test_exhaustive_w2(p):
    C, P = _curve(SPEC_CURVES[p])
    for pts in window_tables(C, P, 2, count=2):
        check(C, P, pts)


@pytest.mark.parametrize("adder", ["cdkm", "gidney"])
@pytest.mark.parametrize("p,w", [(5, 1), (11, 2), (17, 1)])
def test_other_generic_adders(p, w, adder):
    C, P = _curve(SPEC_CURVES[p])
    check(C, P, window_tables(C, P, w, count=1)[0], adder)


@pytest.mark.parametrize("p", [7, 13])
def test_exhaustive_w3_and_random_tables(p):
    C, P = _curve(SPEC_CURVES[p])
    check(C, P, window_tables(C, P, 3, count=1)[0])
    rng = random.Random(p)
    r = C.order(P)
    pts = [O] + [C.mul(rng.randrange(1, r), P) for _ in range(3)]    # com possíveis repetições
    check(C, P, pts)


def test_controlled_point_add_form():
    C, P = _curve(SPEC_CURVES[11])
    for k in (1, 2, 5, 12):
        check(C, P, [O, C.mul(k, P)], ctrl_form=True)


def test_points_with_x_zero():
    """Curva com pontos x = 0 (testes de igualdade completos e X = 0 com cg = 0/1)."""
    C, P = _curve((1, 1, 7, (0, 1)))          # r = 5
    for k in range(1, 5):
        check(C, P, [O, C.mul(k, P)])


def test_sparse_exact_backend_p31():
    """SparseBackend EXATO (31 = 2^5 − 1) em toda a aritmética do caminho geral."""
    C, P = _curve(MID_CURVES[31])
    be = SparseBackend(31)
    assert be.exact
    check(C, P, [O, C.mul(3, P)], backend=be)


def test_explicit_plan_jstore():
    C, P = _curve(SPEC_CURVES[13])
    for js in (2, 7):
        plan = DivstepsPlan.exact(13, jstore=js)
        _, cost, _ = check(C, P, [O, P], dv_plan=plan)
        assert cost["divsteps"]["config"]["jstore"] == js


# ---------------------------------------------------------------------------
# 2. Integração com Shor (distribuição exata, p = 5, t = 4, w = 1)
# ---------------------------------------------------------------------------
class _DivstepsGroup(EllipticGroup):
    """``shor.EllipticGroup`` cujo somador usa ``inversion='divsteps'`` (adaptador de teste:
    mesma interface e mesmas pré-condições de ``EllipticGroup.adder``)."""

    def adder(self, b, addr, work, pool, table) -> None:
        table = list(table)
        if len(table) != 1 << len(addr):
            raise ValueError("tabela deve ter 2^w entradas")
        if not self.check_window_points(table):
            return
        window_point_add(b, list(addr), list(work[0]), list(work[1]), table, self.curve, pool,
                         inversion="divsteps")


def test_shor_exact_distribution_divsteps():
    from ecdlp_opt.shor import exact_distribution

    C, P = _curve(SPEC_CURVES[5])
    Q = C.mul(3, P)
    dv = exact_distribution(_DivstepsGroup(C), P, Q, t=4, w=1)   # confere chaves e ancillas
    eu = exact_distribution(C, P, Q, t=4, w=1)
    assert abs(dv.probs.sum() - 1) < 1e-9
    assert dv.m == 3 and dv.r == 5
    assert np.allclose(dv.probs, eu.probs)                       # mesma permutação
    assert dv.oracle_metrics["measurements"] == dv.oracle_metrics["phase_fixes"] > 0
    assert eu.oracle_metrics["measurements"] == 0


# ---------------------------------------------------------------------------
# 3. Construtores streaming: snapshots (nunca b.ops) e simulação
# ---------------------------------------------------------------------------
def test_counting_builder_stages_by_snapshot():
    """CountingBuilder (b.ops vazio): stats por snapshot = fórmula; métricas = RevBuilder."""
    C, P = _curve(SPEC_CURVES[13])
    pts = window_tables(C, P, 2, count=1)[0]
    rb, addr, X, Y, pool, _, _ = build(C, pts)
    U = addr + X + Y + pool.qubits
    ref = builder_metrics(rb, U)
    b = CountingBuilder()
    pool2, stats, full = AncillaPool(), {}, {}
    window_point_add(b, addr, X, Y, pts, C, pool2, stats=stats, inversion="divsteps",
                     stage_metrics=full)
    assert list(b.ops) == []
    m = b.metrics(addr + X + Y + pool2.qubits)
    for k in ("toffoli", "toffoli_depth", "depth", "gates", "measurements", "phase_fixes"):
        assert m[k] == ref[k], k
    cost = cost_point_add(C, 2, pts, inversion="divsteps")
    assert {k: stats.get(k, 0) for k in STAGES_DV} == cost["toffoli_breakdown"]
    assert pool2.num_created == cost["qubits_peak_ancilla"]
    # fases internas de D e M: somam a etapa e batem com divsteps.cost_formula
    for stage, kind in (("divsteps_div", "div"), ("divsteps_mul", "mul")):
        sub = {k.split(":")[1]: v for k, v in full.items() if k.startswith(stage + ":")}
        assert set(sub) == {"zero", "F", "acc", "R", "phase", "end"}
        assert sum(v["toffoli"] for v in sub.values()) == full[stage]["toffoli"]
        cf = cost["divsteps"][kind]["formula"]
        assert sub["F"]["toffoli"] == cf["F"] and sub["R"]["toffoli"] == cf["R"]
        assert sum(v["measurements"] for v in sub.values()) == cf["measurements"]
    assert sum(v["toffoli_depth"] for k, v in full.items() if ":" not in k) == m["toffoli_depth"]


def test_stream_sim_builder_matches():
    """StreamSimBuilder (conferência estrita na emissão) em todas as entradas de p = 11."""
    C, P = _curve(SPEC_CURVES[11])
    pts = window_tables(C, P, 2, count=1)[0]
    n = C.n
    addr, X, Y = [Qubit() for _ in range(2)], [Qubit() for _ in range(n)], [Qubit() for _ in
                                                                              range(n)]
    sub = _subgroup(C, P)
    As = [i for i in range(4) for _ in sub]
    Rs = [R for _ in range(4) for R in sub]
    b = StreamSimBuilder()
    b.set_inputs(addr, As)
    b.set_inputs(X, [R[0] for R in Rs])
    b.set_inputs(Y, [R[1] for R in Rs])
    pool = AncillaPool()
    window_point_add(b, addr, X, Y, pts, C, pool, inversion="divsteps")
    b.check_all_keys_fixed()
    exp = [C.add(R, pts[i]) for i, R in zip(As, Rs)]
    assert b.read(X) == [e[0] for e in exp] and b.read(Y) == [e[1] for e in exp]
    assert b.read(addr) == As and b.dirty(pool.qubits) == []


def test_missing_zfix_is_detected():
    """Remover um zfix, ou corromper o valor que ele confere, é detectado (simulador estrito)."""
    C, P = _curve(SPEC_CURVES[5])
    b, addr, X, Y, pool, _, _ = build(C, [O, P])
    sub = _subgroup(C, P)
    U = addr + X + Y + pool.qubits
    inputs = [(addr, [c for c in (0, 1) for _ in sub]), (X, [R[0] for _ in (0, 1) for R in sub]),
              (Y, [R[1] for _ in (0, 1) for R in sub])]
    zf = [k for k, (nm, _) in enumerate(b.ops) if nm.startswith("zfix:")]
    ops = list(b.ops)
    with pytest.raises(OracleCheckError):
        simulate_checked(ops[:zf[0]] + ops[zf[0] + 1:], U, inputs)
    for k in (zf[0], zf[len(zf) // 2], zf[-1]):     # X antes do zfix: valor ≠ do medido
        with pytest.raises(OracleCheckError):
            simulate_checked(ops[:k] + [("x", ops[k][1])] + ops[k:], U, inputs)
    mb = next(k for k, (nm, _) in enumerate(ops) if nm.startswith("mbu:"))
    with pytest.raises(OracleCheckError):            # zfix sem mbu
        simulate_checked(ops[:mb] + ops[mb + 1:], U, inputs)


# ---------------------------------------------------------------------------
# 4. Parâmetros, erros e custos
# ---------------------------------------------------------------------------
def test_argument_errors():
    C, P = _curve(SPEC_CURVES[5])
    addr, X, Y = [Qubit()], [Qubit() for _ in range(3)], [Qubit() for _ in range(3)]
    with pytest.raises(ValueError):
        window_point_add(RevBuilder(), addr, X, Y, [O, P], C, AncillaPool(), inversion="x")
    with pytest.raises(ValueError):          # back-end só com divsteps
        window_point_add(RevBuilder(), addr, X, Y, [O, P], C, AncillaPool(),
                         backend=GenericBackend(5))
    with pytest.raises(ValueError):          # orçamentado genérico não existe
        window_point_add(RevBuilder(), addr, X, Y, [O, P], C, AncillaPool(),
                         inversion="divsteps", budgeted=True)
    with pytest.raises(ValueError):          # 'hybrid' não tem GenericBackend
        window_point_add(RevBuilder(), addr, X, Y, [O, P], C, AncillaPool(),
                         inversion="divsteps", adder="hybrid")
    with pytest.raises(ValueError):          # back-end de outro módulo
        window_point_add(RevBuilder(), addr, X, Y, [O, P], C, AncillaPool(),
                         inversion="divsteps", backend=GenericBackend(7))
    with pytest.raises(ValueError):          # sem plano exato para q >= 2^20
        cost_point_add((1 << 31) - 1, 1, inversion="divsteps")
    assert pa.stages("euclid") == pa.STAGES and pa.stages("divsteps") == STAGES_DV


def test_layout_divsteps():
    C, P = _curve(SPEC_CURVES[13])
    lay = point_add_layout(C, 1, [O, P], inversion="divsteps")
    c = cost_point_add(C, 1, [O, P], inversion="divsteps")
    assert lay["total"] == c["qubits"] == 2 * C.n + 1 + c["qubits_peak_ancilla"]
    kind = {"divsteps_div": "div", "divsteps_mul": "mul"}[c["peak_phase"]]
    be = GenericBackend(13, adder="lean")             # padrão de adder='lean'
    peak = qubit_layout(13, kind, be)["peak"]
    assert lay["registers"]["divsteps_ancillas"] == peak - 2 * C.n
    assert lay["registers"]["cg"] == 1
    for stage, k in (("divsteps_div", "div"), ("divsteps_mul", "mul")):
        assert c["toffoli_breakdown"][stage] == cost_formula(13, k, be)["total"]
    cd = cost_point_add(C, 1, [O, P], inversion="divsteps", adder="cdkm")
    assert cd["toffoli_breakdown"]["divsteps_div"] == cost_formula(13, "div")["total"]


def test_cost_secp256k1_fast():
    """secp256k1 (só fórmula, < 1 s): < 1000 qubits; orçamentado e exato; janelas."""
    p = 2 ** 256 - 2 ** 32 - 977
    C = Curve(0, 7, p)
    G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
         0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)
    bud = cost_point_add(C, 1, [O, G], inversion="divsteps")
    ex = cost_point_add(C, 1, [O, G], inversion="divsteps", budgeted=False)
    assert bud["qubits"] < 1000 and ex["qubits"] < 1000
    assert bud["divsteps"]["config"]["budgeted_backend"]
    assert not ex["divsteps"]["config"]["budgeted_backend"]
    assert bud["toffoli"] < ex["toffoli"]
    assert bud["measurements"] == 2 * (533 + 256)
    gen = cost_point_add(p, 4, inversion="divsteps")
    assert gen["qubits"] == bud["qubits"] + 3          # c descomputado: só +w − 1 qubits


# ---------------------------------------------------------------------------
# 5. Lentos: curvas maiores
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("p", [31, 61, 127])
def test_exhaustive_mid(p):
    C, P = _curve(MID_CURVES[p])
    check(C, P, [O, C.mul(3, P)])
    check(C, P, window_tables(C, P, 2, count=1)[0])
    if p in (31, 127):
        check(C, P, [O, P], backend=SparseBackend(p))


@pytest.mark.slow
def test_secp256k1_stream_simulation_few_points():
    """n = 256 (plano e back-end orçamentados): 8 pontos aleatórios + casos de controle 0."""
    p = 2 ** 256 - 2 ** 32 - 977
    C = Curve(0, 7, p)
    G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
         0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)
    rng = random.Random(2610)
    order = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    Rs = [C.mul(rng.randrange(1, order), G) for _ in range(8)] + [O, O, G]
    cs = [1] * 6 + [0, 0, 1, 0, 1]
    n = 256
    ctrl, X, Y = Qubit(), [Qubit() for _ in range(n)], [Qubit() for _ in range(n)]
    b = StreamSimBuilder()
    b.set_inputs([ctrl], cs)
    b.set_inputs(X, [R[0] for R in Rs])
    b.set_inputs(Y, [R[1] for R in Rs])
    pool = AncillaPool()
    controlled_point_add(b, ctrl, X, Y, G, C, pool, inversion="divsteps")
    b.check_all_keys_fixed()
    exp = [C.add(R, G) if c else R for R, c in zip(Rs, cs)]
    assert b.read(X) == [e[0] for e in exp] and b.read(Y) == [e[1] for e in exp]
    assert b.dirty(pool.qubits) == [] and pool.num_created + 2 * n + 1 < 1000
