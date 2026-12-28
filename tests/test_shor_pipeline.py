"""Testes do pipeline de Shor (``ecdlp_opt/shor.py``), genérico no grupo.

O pipeline é validado no grupo aditivo Z_r (somador janelado sintetizado diretamente,
sem depender de ``arith.py``/``point_add.py``):

* o somador janelado de Z_r é exato (exaustivo via revsim) e o seu custo Toffoli bate
  com a fórmula fechada;
* a distribuição exata de (c, d) (revsim + FFT 2D) recupera m;
* o circuito dinâmico semiclássico (Griffiths–Niu) executado no Aer reproduz a
  distribuição exata (distância de variação total ~ ruído de amostragem) — isto valida as
  correções de fase condicionadas e a montagem de c, d.

Valores obtidos (t padrão = bits(r) + 1, QFT exata, raio 1, com verificação clássica),
mínimo sobre todos os geradores G e todos os m em [0, r):

    r = 5  (t=4): Pr[sucesso] mín. 0.7999 (m=2), média 0.918
    r = 7  (t=4): Pr[sucesso] mín. 0.8489 (m=2), média 0.907
    r = 11 (t=5): Pr[sucesso] mín. 0.8854 (m=2), média 0.915
    r = 13 (t=5): Pr[sucesso] mín. 0.8900 (m=8), média 0.916

O adaptador de curvas elípticas (:class:`EllipticGroup`) é testado de ponta a ponta com um
``point_add`` de REFERÊNCIA (tabela verdade sobre todos os pontos da curva, injetado em
``sys.modules``); os testes com o ``point_add.window_point_add`` real são pulados enquanto
o módulo não existir.

Limiar usado: 0.79.  Ruído de amostragem esperado da TVD (Z_5/Z_7, 256 resultados):
≈0.071–0.079 com 2000 shots e ≈0.036–0.040 com 8000; com 4000 shots o Aer dá ≈0.047,
enquanto o circuito SEM correções de fase dá TVD ≈0.66 (controle negativo).

Regras de memória: todo Aer passa por ``shor.make_aer_simulator`` (≤ 2 threads,
≤ 2048 MB, statevector só até 22 qubits — os circuitos de Z_r aqui têm 10–15 qubits; o da
curva com o point_add de referência tem 19 e usa MPS).  Em statevector o *shot
branching* deixa os testes ≈10× mais rápidos.

Regressões da revisão adversarial (seção no fim do arquivo):

* contagem de qubits com ``pool.lend`` (``LendingGroup``): ``ancillas`` = qubits criados,
  não ``pool.high_water``; ``qubits_semiclassical == qc.num_qubits``;
* adaptador de curvas: janelas toda-O puladas (m = 0), ``ValueError`` para P_i = O com
  i ≠ 0 (2^w > r) e para ordem não prima / < 5;
* ``make_aer_simulator``: statevector/'automatic' sem ``num_qubits``, opções de
  paralelismo e ``max_memory_mb=0``;
* ``exact_distribution``: and_c/and_u inválidas detectadas (``OracleCheckError``, sem
  ``assert``) e 2t = 20 em segundos (antes ≈250 s).
"""
from __future__ import annotations

import ast
import inspect
import math
import random
import sys
import time
import types

import numpy as np
import pytest
from qiskit import QuantumRegister
from qiskit.quantum_info import Operator

from ecdlp_opt import revsim, shor
from ecdlp_opt.classical import Curve
from ecdlp_opt.core import AncillaPool, RevBuilder
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.shor import (AER_MAX_MEMORY_MB, AER_MAX_THREADS, BRANCHING_MAX_MEASUREMENTS,
                            DENSE_METHOD_MAX_QUBITS, STATEVECTOR_MAX_QUBITS,
                            CyclicAdditiveGroup, EllipticGroup, OracleCheckError, as_group,
                            build_oracle, build_shor_circuit, counts_to_cd, discrete_log,
                            exact_distribution, exact_success_probability,
                            make_aer_simulator, postprocess, raw_candidate,
                            recovery_distribution, run_shor_aer, shor_aer, shor_metrics,
                            simulate_checked, total_variation_distance,
                            truth_table_window_adder, window_layout, window_table)

SUCCESS_THRESHOLD = 0.79


def _argmax(dist: dict):
    good = {k: v for k, v in dist.items() if k is not None}
    return max(good, key=good.get)


# ---------------------------------------------------------------------------
# Somador janelado de Z_r
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("r", [5, 7, 11, 13])
@pytest.mark.parametrize("w", [1, 2, 3])
def test_zr_adder_exhaustive(r, w):
    """|i>|x> -> |i>|x + T[i] mod r> para todo i e todo x < r; identidade para x >= r."""
    g = CyclicAdditiveGroup(r)
    rng = np.random.default_rng(r * 10 + w)
    table = [0] + [int(v) for v in rng.integers(0, r, size=(1 << w) - 1)]
    addr = list(QuantumRegister(w, "a"))
    work = [list(reg) for reg in g.make_registers()]
    pool = AncillaPool()
    b = RevBuilder()
    g.adder(b, addr, work, pool, table)
    qubits = addr + work[0] + pool.qubits
    nb = g.nbits
    ii = [i for i in range(1 << w) for _ in range(1 << nb)]
    xx = [x for _ in range(1 << w) for x in range(1 << nb)]
    sim = revsim.simulate(b, qubits, inputs=[(addr, ii), (work[0], xx)])
    assert not sim.dirty_cases(pool.qubits)
    assert sim.read(addr) == ii
    exp = [(x + table[i]) % r if x < r else x for i, x in zip(ii, xx)]
    assert sim.read(work[0]) == exp
    met = builder_metrics(b, qubits)
    assert met["toffoli"] == g.adder_toffoli(w, table)
    nz = sum(1 for v in table if v % r)
    assert met["toffoli"] == 2 * (w + nb - 1) * r * nz
    assert pool.high_water == nb + (w + nb - 1)
    names = set(met["gate_counts"])
    assert names <= {"x", "cx", "swap", "and_c", "and_u"}


def test_zr_adder_operator_matches_revsim():
    """A exportação ``to_qiskit`` do somador é a mesma permutação simulada pelo revsim."""

    r, w = 5, 1
    g = CyclicAdditiveGroup(r)
    areg = QuantumRegister(w, "a")
    wregs = g.make_registers()
    pool = AncillaPool()
    b = RevBuilder()
    g.adder(b, list(areg), [list(wregs[0])], pool, [0, 3])
    qc = b.to_qiskit([areg, *wregs], pool)
    U = Operator(qc).data
    nq = qc.num_qubits
    nin = w + g.nbits  # entradas com ancillas em 0 (índices baixos, ordem de qc.qubits)
    inputs = list(range(1 << nin))
    sim = revsim.simulate(qc, inputs=[(qc.qubits[:nin], inputs)])
    outs = sim.read(qc.qubits)
    for idx, out in zip(inputs, outs):
        assert abs(U[out, idx] - 1) < 1e-9
    assert U.shape == (1 << nq, 1 << nq)


# ---------------------------------------------------------------------------
# Janelas, tabelas e oráculo
# ---------------------------------------------------------------------------
def test_window_layout_and_tables():
    assert window_layout(4, 1) == [(0, 1), (1, 1), (2, 1), (3, 1)]
    assert window_layout(5, 2) == [(0, 2), (2, 2), (4, 1)]
    assert window_layout(4, 3) == [(0, 3), (3, 1)]
    g = CyclicAdditiveGroup(11)
    assert window_table(g, 3, 2, 2) == [0, 12 % 11, 24 % 11, 36 % 11]


@pytest.mark.parametrize("r,t,w", [(5, 4, 1), (7, 4, 2), (11, 5, 2), (13, 5, 3)])
def test_oracle_metrics(r, t, w):
    g = CyclicAdditiveGroup(r)
    G, H = 1, g.mul(3, 1)
    orc = build_oracle(g, G, H, t, w)
    assert orc.additions == 2 * math.ceil(t / w)
    expect = sum(g.adder_toffoli(width, window_table(g, base, lo, width))
                 for base in (G, H) for lo, width in window_layout(t, w))
    met = shor_metrics(g, G, H, t, w)
    assert met["toffoli"] == expect
    assert met["additions"] == orc.additions
    wmax = min(w, t)
    assert met["ancillas"] == g.nbits + (wmax + g.nbits - 1)
    assert met["qubits_oracle"] == met["qubits"] == 2 * t + g.nbits + met["ancillas"]
    assert met["qubits_semiclassical"] == wmax + g.nbits + met["ancillas"]


# ---------------------------------------------------------------------------
# Distribuição exata
# ---------------------------------------------------------------------------
CASES = [(G, m) for G, m in ((1, 2), (3, 1), (2, 0), (1, 4))]


@pytest.mark.parametrize("r", [5, 7, 11, 13])
@pytest.mark.parametrize("w", [1, 2])
@pytest.mark.parametrize("G,m", CASES)
def test_exact_distribution_recovers_m(r, w, G, m):
    g = CyclicAdditiveGroup(r)
    m %= r
    H = g.mul(m, G)
    dist = exact_distribution(g, G, H, w=w)  # confere ancillas e acumulador internamente
    assert dist.t == r.bit_length() + 1
    assert dist.m == m
    assert abs(dist.probs.sum() - 1) < 1e-9
    # voto ponderado pelos candidatos validados ([m']G == H)
    val = recovery_distribution(g, G, H, dist)
    assert _argmax(val) == m
    # voto pelos candidatos crus (sem verificação): a informação está de fato em (c, d)
    raw = recovery_distribution(g, G, H, dist, validated=False)
    assert _argmax(raw) == m
    assert exact_success_probability(g, G, H, dist) >= SUCCESS_THRESHOLD


# r -> (mínimo, média) de Pr[sucesso] sobre todos os G e m (documentado em shor.py)
DOCUMENTED_SUCCESS = {5: (0.7999, 0.9184), 7: (0.8489, 0.9072), 11: (0.8854, 0.9146),
                      13: (0.8900, 0.9157)}


@pytest.mark.parametrize("r", [5, 7, 11, 13])
def test_exact_success_probability_all_m(r):
    """Exaustivo em G e m: Pr[sucesso] >= 0.79 e igual aos valores documentados."""
    g = CyclicAdditiveGroup(r)
    probs = []
    for G in range(1, r):
        for m in range(r):
            H = g.mul(m, G)
            dist = exact_distribution(g, G, H)
            probs.append(exact_success_probability(g, G, H, dist))
    worst, mean = min(probs), sum(probs) / len(probs)
    assert worst >= SUCCESS_THRESHOLD
    exp_min, exp_mean = DOCUMENTED_SUCCESS[r]
    assert abs(worst - exp_min) < 1e-4 and abs(mean - exp_mean) < 1e-4, (worst, mean)


def test_exact_distribution_size_guard():
    """2t > 20 é recusado antes de construir qualquer coisa (regra de memória)."""
    with pytest.raises(ValueError):
        exact_distribution(CyclicAdditiveGroup(5), 1, 2, t=11)


def test_distribution_independent_of_window():
    g = CyclicAdditiveGroup(11)
    ref = exact_distribution(g, 2, g.mul(7, 2), w=1).probs
    for w in (2, 3, 5):
        assert np.allclose(exact_distribution(g, 2, g.mul(7, 2), w=w).probs, ref, atol=1e-12)


def test_raw_candidate_and_discrete_log():
    g = CyclicAdditiveGroup(7)
    assert discrete_log(g, 3, g.mul(5, 3)) == 5
    # pico ideal: c = -j·N/r, d = -j·m·N/r (mod N), aqui com N múltiplo "fictício" exato
    r, t, m, j = 7, 4, 5, 3
    N = 1 << t
    c = round(-j * N / r) % N
    d = round(-j * m * N / r) % N
    assert raw_candidate(c, d, r, t) == m


# ---------------------------------------------------------------------------
# Circuito dinâmico semiclássico
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("r,t,w", [(5, 4, 1), (7, 4, 2), (5, 5, 2)])
def test_semiclassical_circuit_structure(r, t, w):
    g = CyclicAdditiveGroup(r)
    G, H = 1, g.mul(2, 1)
    qc = build_shor_circuit(g, G, H, t=t, w=w)
    ops = qc.count_ops()
    met = shor_metrics(g, G, H, t, w)
    assert ops["measure"] == 2 * t
    assert ops["if_else"] == t * (t - 1) == met["phase_corrections"]
    assert ops["reset"] == 2 * t  # cada qubit de controle é reciclado após medido
    assert qc.num_qubits == met["qubits_semiclassical"]
    assert sum(ops.get(k, 0) for k in ("ccx", "cswap", "and_c")) == met["toffoli"]
    assert [cr.name for cr in qc.cregs] == ["c", "d"]
    assert qc.metadata["t"] == t and qc.metadata["r"] == r


def test_counts_to_cd_parsing():
    from qiskit import ClassicalRegister, QuantumCircuit

    qc = QuantumCircuit(ClassicalRegister(3, "c"), ClassicalRegister(3, "d"),
                        ClassicalRegister(2, "mbu0"))
    qc.metadata = {"c_reg": "c", "d_reg": "d"}
    raw = {"01 101 011": 5, "00 101 011": 2, "11 000 111": 1}  # "mbu0 d c"
    assert counts_to_cd(raw, qc) == {(3, 5): 7, (7, 0): 1}
    raw2 = {"01101011": 4}
    assert counts_to_cd(raw2, qc) == {(3, 5): 4}


@pytest.mark.parametrize("r,t,w", [(5, None, 1), (7, None, 1), (5, None, 2), (7, None, 2),
                                   (5, 5, 2)])
def test_aer_semiclassical_matches_exact(r, t, w):
    """Aer (statevector) do circuito dinâmico ≈ distribuição exata e recupera m."""
    g = CyclicAdditiveGroup(r)
    G, m = 1, 2
    H = g.mul(m, G)
    dist = exact_distribution(g, G, H, t=t, w=w)
    qc = build_shor_circuit(g, G, H, t=t, w=w)
    shots = 4000
    counts = run_shor_aer(qc, shots=shots, method="statevector", seed=1234)
    assert sum(counts.values()) == shots
    tvd = total_variation_distance(counts, dist.probs)
    assert tvd < 0.08, tvd
    res = postprocess(counts, g, G, H, dist.t, m_true=m)
    assert res.m == m
    p = exact_success_probability(g, G, H, dist)
    assert abs(res.success_rate - p) < 4 * math.sqrt(p * (1 - p) / shots) + 1e-3


def test_aer_negative_control_without_phase_corrections():
    """Sem as correções de fase (approx_degree=0) a distribuição fica muito diferente."""
    g = CyclicAdditiveGroup(5)
    G, H = 1, 2
    dist = exact_distribution(g, G, H)
    qc = build_shor_circuit(g, G, H, approx_degree=0)
    counts = run_shor_aer(qc, shots=4000, method="statevector", seed=1234)
    assert total_variation_distance(counts, dist.probs) > 0.3


def test_postprocess_raw_counts_with_circuit():
    g = CyclicAdditiveGroup(7)
    G, m = 3, 4
    H = g.mul(m, G)
    qc = build_shor_circuit(g, G, H)
    from qiskit import transpile

    sim = make_aer_simulator("statevector", qc.num_qubits)
    raw = sim.run(transpile(qc, sim), shots=500, seed_simulator=5).result().get_counts()
    res = postprocess(raw, g, G, H, qc.metadata["t"], circuit=qc)
    assert res.m == m and res.shots == 500


def test_aer_simulator_respects_memory_rules():
    """Threads <= 2, memória <= 2048 MB, statevector só até 22 qubits."""
    sim = make_aer_simulator("statevector", 12)
    assert sim.options.max_parallel_threads == AER_MAX_THREADS == 2
    assert sim.options.max_memory_mb == AER_MAX_MEMORY_MB == 2048
    assert sim.options.shot_branching_enable is True
    big = make_aer_simulator("matrix_product_state", 40, max_parallel_threads=16,
                             max_memory_mb=10**5)
    assert big.options.max_parallel_threads == 2 and big.options.max_memory_mb == 2048
    assert big.options.method == "matrix_product_state"
    assert not big.options.shot_branching_enable
    # muitas medições (modo 'dynamic', MBU): branching desligado por padrão
    many = make_aer_simulator("statevector", 12, num_measurements=BRANCHING_MAX_MEASUREMENTS + 1)
    assert not many.options.shot_branching_enable
    with pytest.raises(ValueError):
        make_aer_simulator("statevector", STATEVECTOR_MAX_QUBITS + 1)
    assert make_aer_simulator("auto", STATEVECTOR_MAX_QUBITS).options.method == "statevector"
    assert (make_aer_simulator("auto", STATEVECTOR_MAX_QUBITS + 1).options.method
            == "matrix_product_state")


@pytest.mark.parametrize("w", [1, 2])
def test_shor_aer_pipeline(w):
    """Pipeline completo (circuito -> Aer -> voto majoritário) em Z_7."""
    g = CyclicAdditiveGroup(7)
    G, m = 3, 6
    H = g.mul(m, G)
    res = shor_aer(g, G, H, w=w, shots=400, method="auto", seed=11, m_true=m)
    assert res.m == m and res.shots == 400 and res.t == 4
    assert res.success_rate > 0.7
    met = res.metrics
    assert met["measure"] == 2 * res.t and met["reset"] == 2 * res.t
    assert met["if_else"] == res.t * (res.t - 1)
    assert met["qubits"] == shor_metrics(g, G, H, w=w)["qubits_semiclassical"]


@pytest.mark.slow
def test_aer_mps_matches_exact():
    """Método padrão (MPS), 2000 shots: TVD < 0.1."""
    g = CyclicAdditiveGroup(5)
    G, m = 1, 3
    H = g.mul(m, G)
    dist = exact_distribution(g, G, H)
    qc = build_shor_circuit(g, G, H)
    counts = run_shor_aer(qc, shots=2000, seed=99)
    assert total_variation_distance(counts, dist.probs) < 0.1
    assert postprocess(counts, g, G, H, dist.t).m == m


@pytest.mark.slow
@pytest.mark.parametrize("r,w", [(5, 1), (7, 2)])
def test_aer_dynamic_mbu_mode(r, w):
    """``mode='dynamic'``: and_u vira medição + correção (MBU real) e o resultado é o mesmo."""
    g = CyclicAdditiveGroup(r)
    G, m = 1, 2
    H = g.mul(m, G)
    dist = exact_distribution(g, G, H, w=w)
    qc = build_shor_circuit(g, G, H, w=w, mode="dynamic")
    assert any(cr.name.startswith("mbu") for cr in qc.cregs)
    # centenas de medições MBU aleatórias: shot branching desligado (1 shot por vez), por
    # isso 2000 shots (ruído esperado da TVD ≈0.075)
    counts = run_shor_aer(qc, shots=2000, method="statevector", seed=7)
    assert total_variation_distance(counts, dist.probs) < 0.11
    assert postprocess(counts, g, G, H, dist.t).m == m


@pytest.mark.slow
def test_aer_z11_w2():
    g = CyclicAdditiveGroup(11)
    G, m = 2, 9
    H = g.mul(m, G)
    dist = exact_distribution(g, G, H, w=2)
    qc = build_shor_circuit(g, G, H, w=2)
    shots = 1500
    counts = run_shor_aer(qc, shots=shots, method="statevector", seed=3)
    # 1024 resultados: ruído esperado ≈0.130 (99,9%: 0.153) com 1500 shots
    assert total_variation_distance(counts, dist.probs) < 0.18
    res = postprocess(counts, g, G, H, dist.t, m_true=m)
    assert res.m == m
    p = exact_success_probability(g, G, H, dist)
    assert abs(res.success_rate - p) < 4 * math.sqrt(p * (1 - p) / shots)


# ---------------------------------------------------------------------------
# Curvas elípticas (dependem de ecdlp_opt.point_add, escrito separadamente)
# ---------------------------------------------------------------------------
EC_CURVE = Curve(2, 1, 5)   # y^2 = x^3 + 2x + 1 mod 5, P = (0, 1) de ordem prima 7
EC_P = (0, 1)


def test_elliptic_group_classical_adapter():
    g = as_group(EC_CURVE)
    assert isinstance(g, EllipticGroup)
    assert g.order_of(EC_P) == 7
    assert g.default_t(7) == EC_CURVE.n + 1 == 4
    Q = g.mul(3, EC_P)
    assert g.decode(g.encode(Q)) == Q
    assert g.identity() == (0, 0) and g.op(EC_P, g.identity()) == EC_P
    assert discrete_log(g, EC_P, Q) == 3
    assert g.register_sizes == (3, 3)


def _need_point_add():
    mod = pytest.importorskip("ecdlp_opt.point_add")
    if not hasattr(mod, "window_point_add"):
        pytest.skip("point_add.window_point_add ainda não existe")


@pytest.mark.parametrize("w", [1, 2])  # w = 3 > log2(r = 7): recusado pelo adaptador
@pytest.mark.parametrize("m", [3, 0])  # m = 0: janelas de H (toda O) são puladas
def test_elliptic_exact_distribution(w, m):
    """point_add REAL: and_c/and_u válidas, ancillas limpas e acumulador exato em todas as
    2^{2t} entradas (verificado por exact_distribution/simulate_checked)."""
    _need_point_add()
    Q = EC_CURVE.mul(m, EC_P)
    dist = exact_distribution(EC_CURVE, EC_P, Q, w=w)  # aceita Curve diretamente
    assert dist.r == 7 and dist.t == 4 and dist.m == m
    assert abs(dist.probs.sum() - 1) < 1e-9
    assert _argmax(recovery_distribution(EC_CURVE, EC_P, Q, dist, validated=False)) == m
    # a distribuição só depende de (r, m): deve coincidir com a de Z_7
    ref = exact_distribution(CyclicAdditiveGroup(7), 1, m, t=4, w=w).probs
    assert np.allclose(dist.probs, ref, atol=1e-12)
    assert exact_success_probability(EC_CURVE, EC_P, Q, dist) >= SUCCESS_THRESHOLD


@pytest.mark.slow
def test_elliptic_aer_semiclassical():
    _need_point_add()
    m = 5
    Q = EC_CURVE.mul(m, EC_P)
    qc = build_shor_circuit(EC_CURVE, EC_P, Q, w=1)
    counts = run_shor_aer(qc, shots=200, method="matrix_product_state", seed=1)
    res = postprocess(counts, EC_CURVE, EC_P, Q, qc.metadata["t"])
    assert res.m == m


# ---------------------------------------------------------------------------
# Adaptador de curvas com um point_add de REFERÊNCIA (tabela verdade)
# ---------------------------------------------------------------------------
@pytest.fixture
def reference_point_add(monkeypatch):
    """Injeta ``ecdlp_opt.point_add`` com ``window_point_add`` por tabela verdade.

    Mesma assinatura do módulo real: ``window_point_add(b, addr, X, Y, points, curve, pool,
    L=None)``; exato para todo R na curva (inclusive O = (0, 0)).  O ``monkeypatch``
    restaura ``sys.modules`` ao final (o módulo real, se existir, não é afetado).
    """
    mod = types.ModuleType("ecdlp_opt.point_add")

    def window_point_add(b, addr, X, Y, points, curve, pool, L=None):
        assert points[0] == (0, 0) and len(points) == 1 << len(addr)
        truth_table_window_adder(b, addr, [X, Y], pool, points, EllipticGroup(curve),
                                 curve.points())

    mod.window_point_add = window_point_add
    monkeypatch.setitem(sys.modules, "ecdlp_opt.point_add", mod)
    return mod


@pytest.mark.parametrize("w", [1, 2])  # w = 3 viola 2^w <= r = 7 (ver regressões abaixo)
@pytest.mark.parametrize("m", [3, 0])
def test_elliptic_adapter_exact_reference(reference_point_add, w, m):
    Q = EC_CURVE.mul(m, EC_P)
    dist = exact_distribution(EC_CURVE, EC_P, Q, w=w)  # Curve -> EllipticGroup
    assert (dist.r, dist.t, dist.m) == (7, 4, m)
    ref = exact_distribution(CyclicAdditiveGroup(7), 1, m, t=4, w=w).probs
    assert np.allclose(dist.probs, ref, atol=1e-12)
    assert _argmax(recovery_distribution(EC_CURVE, EC_P, Q, dist, validated=False)) == m
    assert exact_success_probability(EC_CURVE, EC_P, Q, dist) >= SUCCESS_THRESHOLD


def test_elliptic_adapter_aer_reference(reference_point_add):
    """Circuito semiclássico na curva (19 qubits, MPS, 200 shots) recupera m."""
    m = 3
    Q = EC_CURVE.mul(m, EC_P)
    qc = build_shor_circuit(EC_CURVE, EC_P, Q, w=1)
    assert [r.name for r in qc.qregs][:3] == ["ctl", "X", "Y"]
    counts = run_shor_aer(qc, shots=200, method="matrix_product_state", seed=1)
    res = postprocess(counts, EC_CURVE, EC_P, Q, qc.metadata["t"], m_true=m)
    assert res.m == m and res.success_rate > 0.7


# ===========================================================================
# Regressões da revisão adversarial
# ===========================================================================
class LendingGroup(CyclicAdditiveGroup):
    """Z_r cujo somador EMPRESTA (``pool.lend``) um registrador extra de trabalho em |0>,
    como ``inplace_mul`` faz com x durante Bézout.  Os qubits emprestados ficam no topo da
    pilha do pool e viram parte do registrador y do somador por tabela verdade, logo o pool
    cria menos qubits do que o seu ``high_water`` (que conta os emprestados)."""

    def __init__(self, r: int, spare: int = 2):
        super().__init__(r)
        self.register_sizes = (self.nbits, spare)
        self.register_names = ("acc", "spare")

    def encode(self, a: int) -> tuple[int, int]:
        return (a % self.r, 0)

    def adder(self, b, addr, work, pool, table) -> None:
        pool.lend(work[1])
        truth_table_window_adder(b, addr, [work[0]], pool, [int(v) % self.r for v in table],
                                 CyclicAdditiveGroup(self.r), range(self.r))
        pool.reclaim(work[1])


@pytest.mark.parametrize("r,t,w", [(5, 4, 1), (7, 4, 2)])
def test_qubit_counts_with_lent_qubits(r, t, w):
    """ancillas = qubits criados (não high_water); contagens == circuitos reais."""
    g = LendingGroup(r)
    G, m = 1, 2
    H = g.mul(m, G)
    orc = build_oracle(g, G, H, t, w)
    created = len(orc.pool.qubits)
    assert orc.pool.high_water == created + 2  # o cenário de fato dispara o problema
    assert orc.ancillas == created
    met = shor_metrics(g, G, H, t, w)
    assert met["ancillas"] == created
    assert met["qubits_oracle"] == met["qubits"] == len(orc.qubits) == 2 * t + g.nbits + 2 + created
    qc = build_shor_circuit(g, G, H, t=t, w=w)
    assert met["qubits_semiclassical"] == qc.num_qubits == min(w, t) + g.nbits + 2 + created
    assert qc.metadata["ancillas"] == created
    assert {r_.name for r_ in qc.qregs} == {"ctl", "acc", "spare", "anc"}
    # distribuição exata: qubits emprestados voltam a 0, and_u válidas, mesmo resultado de Z_r
    dist = exact_distribution(g, G, H, t=t, w=w)
    assert dist.oracle_metrics["ancillas"] == created
    ref = exact_distribution(CyclicAdditiveGroup(r), G, H, t=t, w=w).probs
    assert np.allclose(dist.probs, ref, atol=1e-12)


def test_shor_aer_metrics_with_lent_qubits():
    g = LendingGroup(5)
    G, m = 1, 3
    res = shor_aer(g, G, g.mul(m, G), shots=300, method="statevector", seed=4, m_true=m)
    met = shor_metrics(g, G, g.mul(m, G))
    assert res.m == m
    assert res.metrics["ancillas"] == met["ancillas"]
    assert res.metrics["qubits"] == met["qubits_semiclassical"]


# -- adaptador de curvas: P_i = O ---------------------------------------------
@pytest.fixture
def spy_point_add(reference_point_add):
    """``point_add`` de referência que registra as tabelas recebidas."""
    calls = []
    inner = reference_point_add.window_point_add

    def window_point_add(b, addr, X, Y, points, curve, pool, L=None):
        calls.append(list(points))
        inner(b, addr, X, Y, points, curve, pool, L=L)

    reference_point_add.window_point_add = window_point_add
    return calls


@pytest.mark.parametrize("w", [1, 2])
def test_elliptic_adapter_skips_identity_windows(spy_point_add, w):
    """m = 0 (H = O): as janelas de H são toda O e não chegam ao window_point_add."""
    t = EC_CURVE.n + 1
    orc = build_oracle(EC_CURVE, EC_P, (0, 0), t, w)
    nwin = math.ceil(t / w)
    assert orc.additions == 2 * nwin
    assert len(spy_point_add) == nwin  # só as janelas de G
    for pts in spy_point_add:
        assert pts[0] == (0, 0) and all(P != (0, 0) for P in pts[1:])
    spy_point_add.clear()
    qc = build_shor_circuit(EC_CURVE, EC_P, (0, 0), t=t, w=w)
    assert len(spy_point_add) == nwin
    assert qc.count_ops()["measure"] == 2 * t
    # sem nenhuma porta: o adaptador sozinho (sem point_add) é a identidade
    b = RevBuilder()
    g = EllipticGroup(EC_CURVE)
    X, Y = [list(r_) for r_ in g.make_registers()]
    spy_point_add.clear()
    g.adder(b, list(QuantumRegister(w, "a")), [X, Y], AncillaPool(), [(0, 0)] * (1 << w))
    assert b.ops == [] and spy_point_add == []


def test_elliptic_adapter_rejects_window_too_wide(spy_point_add):
    """r = 7 e w = 3: [7]P = O na tabela -> ValueError antes de emitir a janela."""
    with pytest.raises(ValueError, match="2\\^w <= r"):
        build_oracle(EC_CURVE, EC_P, EC_CURVE.mul(3, EC_P), 4, 3)
    with pytest.raises(ValueError, match="2\\^w <= r"):
        build_shor_circuit(EC_CURVE, EC_P, EC_CURVE.mul(3, EC_P), w=3)
    assert all(all(P != (0, 0) for P in pts[1:]) for pts in spy_point_add)


@pytest.mark.parametrize("curve,P,order", [(Curve(1, 1, 5), (0, 1), 9),   # composta
                                           (Curve(0, 1, 5), (0, 1), 3)])  # primo < 5
def test_elliptic_adapter_rejects_bad_order(curve, P, order):
    g = EllipticGroup(curve)
    assert g.order_of(P) == order
    with pytest.raises(ValueError, match="ordem prima"):
        g.check_window_points([(0, 0), P])
    with pytest.raises(ValueError):
        g.check_window_points([P, P])  # points[0] != O
    assert g.check_window_points([(0, 0), (0, 0)]) is False
    ge = EllipticGroup(EC_CURVE)  # r = 7 primo, 2^2 <= 7: válida
    assert ge.check_window_points(window_table(ge, EC_P, 0, 2)) is True


# -- make_aer_simulator --------------------------------------------------------
def test_aer_simulator_no_bypass():
    for method in ("statevector", "automatic", "auto", "density_matrix", "unitary"):
        with pytest.raises(ValueError, match="num_qubits"):
            make_aer_simulator(method)
    assert make_aer_simulator("automatic", STATEVECTOR_MAX_QUBITS).options.method == "statevector"
    assert (make_aer_simulator("automatic", STATEVECTOR_MAX_QUBITS + 1).options.method
            == "matrix_product_state")
    with pytest.raises(ValueError):
        make_aer_simulator("density_matrix", DENSE_METHOD_MAX_QUBITS["density_matrix"] + 1)
    with pytest.raises(ValueError, match="não permitido"):
        make_aer_simulator("extended_stabilizer", 5)
    s = make_aer_simulator("matrix_product_state", 30, max_parallel_shots=16,
                           max_parallel_experiments=8, mps_omp_threads=16)
    assert (s.options.max_parallel_shots, s.options.max_parallel_experiments,
            s.options.mps_omp_threads) == (2, 2, 2)
    z = make_aer_simulator("statevector", 5, max_memory_mb=0, max_parallel_threads=0,
                           mps_omp_threads=0, max_parallel_shots=0)
    assert z.options.max_memory_mb == AER_MAX_MEMORY_MB  # 0 = "toda a memória" no Aer
    assert z.options.max_parallel_threads == AER_MAX_THREADS  # 0 = "todos os núcleos"
    assert z.options.mps_omp_threads == 1
    assert z.options.max_parallel_shots == 0  # 0 = "até max_parallel_threads" (<= 2)
    # uso de scripts/baseline_metrics.py: MPS sem num_qubits continua aceito
    mps = make_aer_simulator(method="matrix_product_state",
                             matrix_product_state_max_bond_dimension=4)
    assert mps.options.method == "matrix_product_state" and mps.options.max_memory_mb == 2048


# -- exact_distribution / simulate_checked ------------------------------------
class _BrokenGroup(CyclicAdditiveGroup):
    """Z_r com uma porta MBU inválida extra que é a identidade na semântica CCX."""

    def __init__(self, r: int, kind: str):
        super().__init__(r)
        self.kind = kind

    def adder(self, b, addr, work, pool, table) -> None:
        super().adder(b, addr, work, pool, table)
        a = pool.get1()
        x0, k0 = work[0][0], addr[0]
        if self.kind == "and_u":      # alvo 0 quando k0∧x0 = 1 -> inválida; CCX desfaz
            b.and_u(k0, x0, a)
            b.ccx(k0, x0, a)
        elif self.kind == "and_c":    # alvo = k0 (sujo) quando k0 = 1 -> inválida
            b.cx(k0, a)
            b.and_c(k0, x0, a)
            b.ccx(k0, x0, a)
            b.cx(k0, a)
        elif self.kind == "dirty":    # ancilla termina suja
            b.cx(k0, a)
        elif self.kind == "wrong":    # acumulador errado (x0 ^= k0)
            b.cx(k0, x0)
        pool.put([a])


@pytest.mark.parametrize("kind", ["and_u", "and_c", "dirty", "wrong"])
def test_exact_distribution_detects_invalid_oracles(kind):
    g = _BrokenGroup(5, kind)
    if kind in ("and_u", "and_c"):  # na semântica CCX (revsim) o oráculo parece correto
        orc = build_oracle(g, 1, 2, 3, 1)
        N = 8
        ks = [j // N for j in range(N * N)]
        ls = [j % N for j in range(N * N)]
        sim = revsim.simulate(orc.builder, orc.qubits, inputs=[(orc.k, ks), (orc.l, ls)])
        assert not sim.dirty_cases(orc.pool.qubits)
        assert sim.read(orc.work[0]) == [(k + 2 * l) % 5 for k, l in zip(ks, ls)]
    with pytest.raises(OracleCheckError) as exc:
        exact_distribution(g, 1, 2, t=3)
    assert isinstance(exc.value, AssertionError)  # compatível com o comportamento antigo
    if kind in ("and_u", "and_c"):
        assert kind in str(exc.value)


def test_shor_module_has_no_assert_statements():
    """Verificações com ``raise`` explícito (``python -O`` não as remove)."""
    tree = ast.parse(inspect.getsource(shor))
    assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]


def test_simulate_checked_matches_revsim():
    """Mesmo estado final que o revsim em circuitos aleatórios válidos (com swap/cswap)."""
    rng = random.Random(7)
    reg = list(QuantumRegister(6, "q"))
    anc = list(QuantumRegister(3, "a"))
    for _ in range(20):
        b = RevBuilder()
        for _ in range(40):
            kind = rng.choice(["x", "cx", "ccx", "swap", "cswap", "and"])
            qs = rng.sample(reg, 3)
            if kind == "x":
                b.x(qs[0])
            elif kind == "cx":
                b.cx(qs[0], qs[1])
            elif kind == "ccx":
                b.ccx(*qs)
            elif kind == "swap":
                b.swap(qs[0], qs[1])
            elif kind == "cswap":
                b.cswap(*qs)
            else:  # par válido and_c/and_u em uma ancilla limpa
                a = rng.choice(anc)
                b.and_c(qs[0], qs[1], a)
                b.cx(a, qs[2])
                b.and_u(qs[0], qs[1], a)
        vals = list(range(64))
        ref = revsim.simulate(b, reg + anc, inputs=[(reg, vals)])
        got = simulate_checked(b, reg + anc, inputs=[(reg, vals)])
        assert got.state == ref.state
        assert got.values(reg).tolist() == ref.read(reg)
        assert got.dirty_cases(anc).size == 0
    b = RevBuilder()
    b.and_u(reg[0], reg[1], anc[0])
    with pytest.raises(OracleCheckError, match="and_u #0"):
        simulate_checked(b, reg + anc, inputs=[(reg, [3])])
    simulate_checked(b, reg + anc, inputs=[(reg, [1, 2, 0])])  # AND = 0: válida


def test_exact_distribution_max_size_is_fast():
    """2t = 20 (limite documentado) em Z_5: antes ≈250 s (revsim.read O(lote²))."""
    t0 = time.perf_counter()
    dist = exact_distribution(CyclicAdditiveGroup(5), 1, 2, t=10)
    assert time.perf_counter() - t0 < 60
    assert abs(dist.probs.sum() - 1) < 1e-9
    assert _argmax(recovery_distribution(CyclicAdditiveGroup(5), 1, 2, dist)) == 2
