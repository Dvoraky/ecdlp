"""Teste de integração: algoritmo de Shor COMPLETO para o ECDLP.

``ecdlp_opt.shor`` (adaptador :class:`~ecdlp_opt.shor.EllipticGroup`) + o
``ecdlp_opt.point_add.window_point_add`` REAL (``adder='lean'``), sem nenhum somador de
referência.  Instâncias:

* curva do notebook y² = x³ + 3x + 2 mod 5, P = (1, 1), r = 5, n = 3, t = n + 1 = 4;
* y² = x³ + x + 6 mod 11, P = (2, 7), r = 13, n = 4, t = 5.

Rápidos
-------
* distribuição exata (``shor.exact_distribution``: TODAS as 2^{2t} entradas (k, ℓ) num lote,
  cada ``and_c``/``and_u`` conferida, ancillas limpas, acumulador = [k]P + [ℓ]Q) para p = 5,
  t ∈ {3, 4}, m ∈ {1, 3}: argmax (com e sem verificação clássica) == m, probabilidade exata
  de sucesso, igualdade com a distribuição de Z_5;
* Toffolis do oráculo == Σ ``cost_point_add`` das janelas; ancillas == maior pico
  (``pool.num_created``); estrutura do circuito dinâmico (qubits, medições, ``if_else``,
  ``reset``; no modo ``'dynamic'`` cada ``and_u`` vira medição + ``if_else``);
* estatística de ``scripts/run_shor_ec.py`` (Clopper–Pearson e p-valor binomial contra o
  SciPy; TVD com distribuição nula) e pós-processamento/voto majoritário sobre amostras da
  distribuição exata, com controle negativo (amostras de outro m são rejeitadas);
* coerência de ``resultados/shor_ec.json`` (pulado se o arquivo não existir).

Lentos (``@pytest.mark.slow``)
------------------------------
* distribuição exata para TODOS os m ∈ 1..4 com w = 1 e w = 2 (p = 5) e para p = 11
  (m ∈ {1, 5, 12}, w = 1; m = 5 também com w = 2);
* Qiskit Aer REAL (MPS via ``shor.make_aer_simulator``) do circuito semiclássico
  (``shor.shor_aer``) para p = 5, m = 3, w = 1 nos modos ``'unitary'`` e ``'dynamic'``
  (MBU real), e m = 2, w = 2: m estimado == m, taxa de sucesso por shot compatível com a
  probabilidade exata (p-valor binomial), TVD compatível com o ruído de amostragem
  (p-valor contra a distribuição nula) e controle negativo.

Probabilidades exatas de sucesso de UMA medida (raio 1 + verificação; entre parênteses o
candidato cru, raio 0 sem verificação) — iguais às de Z_r, pois só dependem de (r, m, t):

    p = 5,  t = 4 (w = 1 e 2): m = 1, 4: 0.9960 (0.688);  m = 2, 3: 0.7999 (0.686)
    p = 5,  t = 3:             m = 1, 4: 0.9769;          m = 2, 3: 0.7998
    p = 11, t = 5:             m = 1, 12: 0.9684;  m = 5: 0.8900  (mín. sobre m: 0.8900)

Recursos (oráculo com ``adder='lean'``; circuito semiclássico; ver resultados/shor_ec.json):

    p = 5,  w = 1: 19 qubits, 3328 Toffolis, prof. Toffoli 3240, 8 medições, 12 if_else, 8 reset
    p = 5,  w = 2: 20 qubits, 1788 Toffolis, prof. Toffoli 1745
    p = 11, w = 1: 27 qubits, ≈8536–8539 Toffolis (depende das tabelas)

Aer (scripts/run_shor_ec.py, MPS): p = 5, m = 3, 1000 shots: 'unitary' taxa 0.780 (IC 99 %
[0.745, 0.813] ∋ 0.7999), TVD 0.097 (nula: média 0.099, p = 0.56), 139 s; 'dynamic' taxa
0.809, TVD 0.088 (p = 0.89), 165 s; p = 5, m = 1, 400 shots: taxa 0.995 (exata 0.996);
p = 5, m = 2, w = 2, 'dynamic', 400 shots: taxa 0.820 (exata 0.7999); p = 11, m = 5, 60 shots:
taxa 0.817 (IC 99 % [0.657, 0.924] ∋ 0.890), TVD 0.412 (nula 0.418, p = 0.55), 310 s.  m
recuperado por voto majoritário em todas as execuções.

Tempos: suíte rápida ≈ 3 s; lenta ≈ 2 min (Aer: 43 + 51 + 22 s).

Regras de memória: rode via ``scripts/py`` (um processo por vez); o Aer passa por
``shor.make_aer_simulator`` (≤ 2 threads, ≤ 2048 MB).
"""
from __future__ import annotations

import importlib.util
import json
import os

import numpy as np
import pytest

from ecdlp_opt import shor
from ecdlp_opt.classical import Curve

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location(
    "run_shor_ec", os.path.join(_ROOT, "scripts", "run_shor_ec.py"))
rse = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rse)

C5, P5 = Curve(3, 2, 5), (1, 1)        # curva do notebook, r = 5
C11, P11 = Curve(1, 6, 11), (2, 7)     # r = 13

#: Pr[sucesso] exata (raio 1 + verificação), arredondada a 4 casas: (p, t) -> {m: valor}.
PROB_SUCESSO = {
    (5, 4): {1: 0.9960, 2: 0.7999, 3: 0.7999, 4: 0.9960},
    (5, 3): {1: 0.9769, 2: 0.7998, 3: 0.7998, 4: 0.9769},
    (11, 5): {1: 0.9684, 5: 0.8900, 12: 0.9684},
}
#: Pr[sucesso] do candidato cru (raio 0, sem verificação), p = 5, t = 4.
PROB_CRU_P5_T4 = {1: 0.6883, 2: 0.6855, 3: 0.6855, 4: 0.6877}
#: p-valor mínimo aceito nos testes estatísticos (sementes fixas: determinístico).
P_MIN = 1e-3
#: Portas permitidas no circuito semiclássico exportado.
PORTAS_UNITARY = {"x", "cx", "ccx", "swap", "cswap", "and_c", "and_u", "h", "measure",
                  "reset", "if_else"}


def _argmax(dist_m: dict):
    bons = {m: v for m, v in dist_m.items() if m is not None}
    return max(bons, key=bons.get)


def _confere_exata(C: Curve, P, r: int, t: int, w: int, m: int):
    """Distribuição exata com o point_add real + todas as conferências de integração."""
    Q = C.mul(m, P)
    dist = shor.exact_distribution(C, P, Q, t=t, w=w)  # levanta OracleCheckError se falhar
    assert (dist.r, dist.t, dist.w, dist.m) == (r, t, w, m)
    assert abs(dist.probs.sum() - 1) < 1e-9
    om = dist.oracle_metrics
    assert om["gate_counts"].get("and_u", 0) > 0          # verificação MBU não vazia
    assert om["additions"] == 2 * len(shor.window_layout(t, w))
    assert om["ancillas"] == rse.custo_por_janelas(C, P, Q, t, w)["pico_ancillas"]
    val = shor.recovery_distribution(C, P, Q, dist, validated=True)
    cru = shor.recovery_distribution(C, P, Q, dist, validated=False)
    assert _argmax(val) == m and _argmax(cru) == m
    ps = shor.exact_success_probability(C, P, Q, dist)
    assert ps == pytest.approx(val[m])
    # a distribuição só depende de (r, m, t): igual à do grupo aditivo Z_r
    ref = shor.exact_distribution(shor.CyclicAdditiveGroup(r), 1, m, t=t, w=w).probs
    assert np.allclose(dist.probs, ref, atol=1e-12)
    return dist, ps, cru[m]


# ===========================================================================
# Rápidos
# ===========================================================================
@pytest.mark.parametrize("t", [3, 4])
@pytest.mark.parametrize("m", [1, 3])
def test_exata_p5_recupera_m(t, m):
    dist, ps, p_cru = _confere_exata(C5, P5, 5, t, 1, m)
    assert ps == pytest.approx(PROB_SUCESSO[(5, t)][m], abs=1e-4)
    if t == 4:
        assert p_cru == pytest.approx(PROB_CRU_P5_T4[m], abs=1e-4)


@pytest.mark.parametrize("w,qubits,toffoli", [(1, 19, 3328), (2, 20, 1788)])
def test_custos_e_estrutura_do_circuito_p5(w, qubits, toffoli):
    """shor_metrics × circuito dinâmico × cost_point_add (soma exata das janelas)."""
    rec = rse.registro_metricas(5, 4, w, 3)
    assert all(rec["conferencias"].values()), rec["conferencias"]
    sm = rec["shor_metrics"]
    assert sm["qubits_semiclassical"] == qubits == w + 2 * C5.n + sm["ancillas"]
    assert sm["ancillas"] == 12
    assert sm["toffoli"] == toffoli == rec["custo_point_add"]["toffoli"]
    assert sm["qubits_oracle"] == 2 * 4 + 2 * C5.n + 12
    cu, cd = rec["circuito"]["unitary"], rec["circuito"]["dynamic"]
    assert (cu["medicoes"], cu["if_else"], cu["reset"]) == (8, 12, 8)
    assert (cd["medicoes"], cd["if_else"]) == (8 + rec["and_u"], 12 + rec["and_u"])
    assert set(cu["count_ops"]) <= PORTAS_UNITARY
    assert set(cd["count_ops"]) <= PORTAS_UNITARY - {"and_u"}
    assert cu["count_ops"]["and_u"] == rec["and_u"] > 0


def test_custos_p11_conferem():
    rec = rse.registro_metricas(11, 5, 1, 5)
    assert all(rec["conferencias"].values()), rec["conferencias"]
    assert rec["shor_metrics"]["qubits_semiclassical"] == 27
    assert rec["circuito"]["unitary"]["medicoes"] == 10


def test_estatistica_contra_scipy():
    st = pytest.importorskip("scipy.stats")
    for k, n, p in [(780, 1000, 0.7999), (398, 400, 0.996), (0, 30, 0.1), (30, 30, 0.9),
                    (55, 60, 0.89), (3, 17, 0.5)]:
        bt = st.binomtest(k, n, p)
        ci = bt.proportion_ci(confidence_level=0.99, method="exact")
        lo, hi = rse.clopper_pearson(k, n, 0.01)
        assert lo == pytest.approx(ci.low, abs=1e-9) and hi == pytest.approx(ci.high, abs=1e-9)
        assert rse.binom_pvalue(k, n, p) == pytest.approx(bt.pvalue, rel=1e-6, abs=1e-12)
    with pytest.raises(ValueError):
        rse.clopper_pearson(5, 4)


def test_tvd_nula_basica():
    probs = np.array([[0.5, 0.0], [0.25, 0.25]])
    nula = rse.tvd_nula(probs, 100, reps=500, seed=1)
    assert nula.shape == (500,) and (nula >= 0).all() and (nula <= 1).all()
    assert 0.03 < nula.mean() < 0.08  # ≈ ½ Σ sqrt(2p(1−p)/(πn)) ≈ 0.055
    # mais shots => menos ruído
    assert rse.tvd_nula(probs, 10000, reps=500, seed=1).mean() < nula.mean() / 5


@pytest.mark.parametrize("m", [1, 3])
def test_postprocessamento_amostras_exatas_p5(m):
    """Shor "ideal" (amostras da distribuição exata): voto majoritário, binomial e TVD;
    amostras de outro m são rejeitadas (o teste estatístico tem poder)."""
    Q = C5.mul(m, P5)
    dist = shor.exact_distribution(C5, P5, Q, t=4, w=1)
    counts = rse.amostrar_exata(dist.probs, 400, seed=100 + m)
    est = rse.analise_amostras(counts, dist, C5, P5, Q, m, reps=500, seed=m)
    assert est["m_estimado"] == m and est["m_estimado_cru"] == m
    assert est["sucesso"]["p_valor"] >= P_MIN and est["sucesso_cru"]["p_valor"] >= P_MIN
    assert est["p_valor_tvd"] >= P_MIN
    assert est["controle_negativo"]["separa"]
    # controle negativo: amostras de m' = m + 1 analisadas como se fossem de m
    m2 = m % 4 + 1
    d2 = shor.exact_distribution(C5, P5, C5.mul(m2, P5), t=4, w=1)
    ruim = rse.analise_amostras(rse.amostrar_exata(d2.probs, 400, seed=7), dist, C5, P5, Q,
                                m, reps=500, seed=m, controle_negativo=False)
    # nenhuma das 500 TVDs nulas chega à observada: p-valor mínimo possível 1/501
    assert ruim["p_valor_tvd"] == pytest.approx(1 / 501)
    assert ruim["tvd"] > 3 * ruim["tvd_nula"]["q999"]
    assert ruim["m_estimado_cru"] == m2 != m  # o candidato cru não usa Q: aponta para m'


def test_resultados_json_coerente():
    if not os.path.exists(rse.SAIDA):
        pytest.skip("rode scripts/run_shor_ec.py (exata, metricas, aer)")
    with open(rse.SAIDA, encoding="utf-8") as fh:
        dados = json.load(fh)
    assert dados["resumo"]["tudo_ok"]
    feitos = {(r["p"], r["t"], r["w"], r["m"]) for r in dados.get("exata", [])}
    pedidos = ({(5, 4, w, m) for w in (1, 2) for m in range(1, 5)}
               | {(11, 5, 1, m) for m in (1, 5, 12)})
    assert pedidos <= feitos
    for r in dados["exata"]:
        assert r["recupera_m"] and r["custo_confere"]
        assert r["entradas_verificadas"] == 1 << (2 * r["t"])
        if (r["p"], r["t"]) in PROB_SUCESSO and r["m"] in PROB_SUCESSO[(r["p"], r["t"])]:
            assert r["prob_sucesso"] == pytest.approx(
                PROB_SUCESSO[(r["p"], r["t"])][r["m"]], abs=1e-4)
    aer = dados.get("aer", {})
    assert any(r["p"] == 5 and r["m"] == 3 and r["w"] == 1 and r["modo"] == "unitary"
               for r in aer.values())
    for r in aer.values():
        assert r["m_correto"] and r["estatistica"]["m_estimado"] == r["m"]
        assert sum(n for *_, n in r["contagens"]) == r["shots"]


# ===========================================================================
# Lentos
# ===========================================================================
@pytest.mark.slow
@pytest.mark.parametrize("w", [1, 2])
@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_exata_p5_todos_m(w, m):
    _, ps, p_cru = _confere_exata(C5, P5, 5, 4, w, m)
    assert ps == pytest.approx(PROB_SUCESSO[(5, 4)][m], abs=1e-4)
    assert p_cru == pytest.approx(PROB_CRU_P5_T4[m], abs=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("w,m", [(1, 1), (1, 5), (1, 12), (2, 5)])
def test_exata_p11(w, m):
    _, ps, _ = _confere_exata(C11, P11, 13, 5, w, m)
    assert ps == pytest.approx(PROB_SUCESSO[(11, 5)][m], abs=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("p,m,w,modo,shots,seed", [
    (5, 3, 1, "unitary", 300, 21),
    (5, 3, 1, "dynamic", 300, 22),   # MBU real: and_u = H + medição + correção
    (5, 2, 2, "unitary", 200, 23),   # outro m e janela w = 2
])
def test_aer_mps_semiclassico(p, m, w, modo, shots, seed):
    """Execução REAL no Aer (MPS) do circuito dinâmico + comparação com a distribuição exata."""
    C, P, r = rse.instancia(p)
    Q = C.mul(m, P)
    t = C.n + 1
    res = shor.shor_aer(C, P, Q, t=t, w=w, shots=shots, method="matrix_product_state",
                        seed=seed, mode=modo, m_true=m)
    assert res.m == m and res.t == t and res.shots == shots
    met = res.metrics
    sm = shor.shor_metrics(C, P, Q, t=t, w=w)
    assert met["qubits"] == sm["qubits_semiclassical"] == w + 2 * C.n + sm["ancillas"]
    n_and_u = sm["gate_counts"]["and_u"] if modo == "dynamic" else 0
    assert met["measure"] == 2 * t + n_and_u
    assert met["if_else"] == t * (t - 1) + n_and_u
    assert met["reset"] == 2 * t
    dist = shor.exact_distribution(C, P, Q, t=t, w=w)
    est = rse.analise_amostras(res.counts, dist, C, P, Q, m, reps=1000, seed=seed)
    assert est["m_estimado"] == m and est["m_estimado_cru"] == m
    assert est["sucesso"]["taxa"] == pytest.approx(res.success_rate)
    assert est["sucesso"]["p_valor"] >= P_MIN, est["sucesso"]
    assert est["sucesso_cru"]["p_valor"] >= P_MIN, est["sucesso_cru"]
    assert est["p_valor_tvd"] >= P_MIN, (est["tvd"], est["tvd_nula"])
    assert est["controle_negativo"]["separa"], est["controle_negativo"]
