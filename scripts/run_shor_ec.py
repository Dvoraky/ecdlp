"""Teste de integração: algoritmo de Shor COMPLETO para o ECDLP com o point_add real.

Usa ``ecdlp_opt.shor`` (adaptador :class:`~ecdlp_opt.shor.EllipticGroup`, que chama
``point_add.window_point_add`` com ``adder='lean'``) e grava ``resultados/shor_ec.json``.

Instâncias
----------
* p = 5 (curva do notebook): y² = x³ + 3x + 2 mod 5, P = (1, 1), r = 5, n = 3, t = n + 1 = 4.
* p = 11: y² = x³ + x + 6 mod 11, P = (2, 7), r = 13, n = 4, t = 5.

Seções do JSON
--------------
``exata``
    :func:`ecdlp_opt.shor.exact_distribution` — oráculo completo (2·⌈t/w⌉ adições janeladas)
    simulado em TODAS as 2^{2t} entradas (k, ℓ) num lote, conferindo cada ``and_c`` (alvo 0)
    e cada ``and_u`` (alvo = AND), ancillas limpas, k/ℓ preservados e acumulador
    = [k]P + [ℓ]Q; depois FFT 2D => Pr[c, d] exata.  Para cada (p, t, w, m): probabilidade
    exata de sucesso de UMA medida (candidatos de raio 1 + verificação [m]P == Q,
    :func:`ecdlp_opt.shor.exact_success_probability`), a do candidato "cru" (raio 0, sem
    verificação — mede a informação contida em (c, d)), o argmax de cada distribuição de m
    recuperado, a diferença máxima para a distribuição do grupo Z_r (deve ser 0: a
    distribuição só depende de (r, m, t)) e a contagem de Toffolis/ancillas do oráculo
    conferida contra a soma de ``point_add.cost_point_add`` janela a janela.
``metricas``
    :func:`ecdlp_opt.shor.shor_metrics` (qubits, Toffolis, profundidades do oráculo
    reversível) + o circuito dinâmico semiclássico de :func:`ecdlp_opt.shor.build_shor_circuit`
    nos modos ``'unitary'`` (``and_u`` como CCX) e ``'dynamic'`` (MBU real: H + medição +
    correção): qubits, bits clássicos, medições, ``if_else``, ``reset``, profundidade Qiskit.
``aer``
    Execuções REAIS no Qiskit Aer (``matrix_product_state`` via
    :func:`ecdlp_opt.shor.make_aer_simulator`, por :func:`ecdlp_opt.shor.shor_aer`) do
    circuito dinâmico semiclássico.  Para cada execução: m estimado por voto majoritário,
    taxa de sucesso por shot × probabilidade exata (intervalo de Clopper–Pearson e p-valor
    binomial exato bilateral, com e sem verificação clássica), distância de variação total
    (TVD) contra a distribuição exata com a distribuição NULA da TVD (amostras multinomiais
    da distribuição exata com o mesmo número de shots) e controle negativo (TVD contra as
    distribuições exatas dos m' ≠ m).

Uso (SEMPRE via ``scripts/py``, um processo por vez, a partir da raiz do projeto)::

    MEM=2G scripts/py scripts/run_shor_ec.py exata          # ≈ 10 s
    MEM=2G scripts/py scripts/run_shor_ec.py metricas       # ≈ 10 s
    MEM=3G scripts/py scripts/run_shor_ec.py aer --p 5 --m 3 --w 1 --modo unitary --shots 1000 --seed 11
    MEM=3G scripts/py scripts/run_shor_ec.py aer --indice 0  # i-ésima execução de AER_PADRAO
    MEM=1G scripts/py scripts/run_shor_ec.py resumo         # tabela no terminal

Cada subcomando atualiza só a sua seção (escrita atômica) e recalcula ``resumo``.
Tempos medidos (MPS, 2 threads): ``exata`` e ``metricas`` ≈ 5 s cada; Aer p = 5 ≈ 0,14 s/shot
(``unitary``, 19 qubits) e ≈ 0,17 s/shot (``dynamic``); p = 11 ≈ 5,2 s/shot (27 qubits; a
dimensão de ligação do MPS cresce).  :data:`AER_PADRAO` inteiro: ≈ 12 min (139 + 165 + 56 +
51 + 310 s), pico de memória ≈ 300 MB por processo.

Resultados (2026-10-04): todas as execuções no Aer recuperaram m por voto majoritário, com
taxa de sucesso por shot dentro do IC 99 % da probabilidade exata e TVD compatível com o
ruído de amostragem (p-valores 0,55–0,98); ver ``resumo`` no JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
try:  # Windows não tem o módulo POSIX `resource`: o pico de RAM sai como None
    import resource
except ImportError:
    resource = None
import sys
import time
from datetime import datetime
from typing import Mapping

import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ecdlp_opt import shor  # noqa: E402
from ecdlp_opt.classical import Curve  # noqa: E402
from ecdlp_opt.point_add import cost_point_add  # noqa: E402

SAIDA = os.path.join(_ROOT, "resultados", "shor_ec.json")

#: p -> (a, b, P): curvas y² = x³ + ax + b mod p e gerador P de ordem prima r.
CURVAS = {
    5: (3, 2, (1, 1)),    # curva do notebook, r = 5
    11: (1, 6, (2, 7)),   # r = 13
}

#: Configurações da seção ``exata``: (p, t, w, lista de m, pedida na tarefa?).
EXATA_CONFIGS = [
    (5, 4, 1, [1, 2, 3, 4], True),
    (5, 4, 2, [1, 2, 3, 4], True),
    (11, 5, 1, list(range(1, 13)), True),   # pedido: m ∈ {1, 5, 12}; aqui todos
    (11, 5, 2, [1, 5, 12], False),
    (11, 5, 3, [1, 5, 12], False),
    (5, 3, 1, [1, 2, 3, 4], False),         # sensibilidade a t
    (5, 5, 1, [1, 2, 3, 4], False),
]

#: Configurações da seção ``metricas``: (p, t, w, m).
METRICAS_CONFIGS = [(5, 4, 1, 3), (5, 4, 2, 3), (11, 5, 1, 5), (11, 5, 2, 5)]

#: Execuções padrão no Aer: (p, m, w, modo, shots, seed).  Tempo total ≈ 12 min.
AER_PADRAO = [
    (5, 3, 1, "unitary", 1000, 11),
    (5, 3, 1, "dynamic", 1000, 12),
    (5, 1, 1, "unitary", 400, 13),
    (5, 2, 2, "dynamic", 400, 14),
    (11, 5, 1, "unitary", 60, 15),
]

#: Nível de significância dos intervalos/p-valores reportados (99 %).
ALPHA = 0.01
#: Repetições da distribuição nula da TVD.
TVD_REPS = 2000


# ===========================================================================
# Instâncias
# ===========================================================================
def instancia(p: int) -> tuple[Curve, tuple[int, int], int]:
    """(curva, P, r) da instância de primo ``p`` (ver :data:`CURVAS`)."""
    a, b, P = CURVAS[p]
    C = Curve(a, b, p)
    return C, P, C.order(P)


def descricao_curva(C: Curve) -> str:
    return f"y^2 = x^3 + {C.a}x + {C.b} mod {C.p}"


# ===========================================================================
# Estatística (Python puro: sem dependências novas)
# ===========================================================================
def _binom_logpmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_cdf(k: int, n: int, p: float) -> float:
    """Pr[X <= k], X ~ Bin(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, math.fsum(math.exp(_binom_logpmf(i, n, p)) for i in range(k + 1)))


def binom_sf(k: int, n: int, p: float) -> float:
    """Pr[X >= k], X ~ Bin(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, math.fsum(math.exp(_binom_logpmf(i, n, p)) for i in range(k, n + 1)))


def _bisseccao(f, lo: float = 0.0, hi: float = 1.0, it: int = 100) -> float:
    """Raiz de f crescente em [lo, hi] (f(lo) <= 0 <= f(hi))."""
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Intervalo exato (Clopper–Pearson) de confiança 1 − alpha para a proporção k/n."""
    if not 0 <= k <= n or n <= 0:
        raise ValueError("exige 0 <= k <= n, n > 0")
    lo = 0.0 if k == 0 else _bisseccao(lambda p: binom_sf(k, n, p) - alpha / 2)
    hi = 1.0 if k == n else _bisseccao(lambda p: alpha / 2 - binom_cdf(k, n, p))
    return lo, hi


def binom_pvalue(k: int, n: int, p: float) -> float:
    """p-valor binomial exato bilateral (soma das massas <= massa observada; como o SciPy)."""
    ref = _binom_logpmf(k, n, p)
    tol = math.log1p(1e-7)
    tot = math.fsum(math.exp(lp) for lp in (_binom_logpmf(i, n, p) for i in range(n + 1))
                    if lp <= ref + tol)
    return min(1.0, tot)


def tvd_nula(probs: np.ndarray, shots: int, reps: int = TVD_REPS, seed: int = 0) -> np.ndarray:
    """Distribuição nula da TVD: ``reps`` amostras multinomiais de ``shots`` da própria
    distribuição exata, cada uma comparada com ela (ruído de amostragem puro)."""
    p = np.clip(np.asarray(probs, dtype=float).ravel(), 0.0, None)
    p /= p.sum()
    rng = np.random.default_rng(seed)
    amostras = rng.multinomial(shots, p, size=reps)
    return 0.5 * np.abs(amostras / shots - p).sum(axis=1)


def amostrar_exata(probs: np.ndarray, shots: int, seed: int = 0) -> dict:
    """Contagens {(c, d): n} sorteadas da distribuição exata (Shor "ideal" sem circuito)."""
    p = np.clip(np.asarray(probs, dtype=float), 0.0, None)
    p = p / p.sum()
    N = p.shape[0]
    rng = np.random.default_rng(seed)
    cont = rng.multinomial(shots, p.ravel())
    return {(int(i) // N, int(i) % N): int(v) for i, v in enumerate(cont) if v}


# ===========================================================================
# Distribuição exata
# ===========================================================================
def _argmax_m(dist_m: Mapping) -> int | None:
    bons = {m: v for m, v in dist_m.items() if m is not None}
    return max(bons, key=bons.get) if bons else None


def custo_por_janelas(C: Curve, P, Q, t: int, w: int) -> dict:
    """Soma de ``cost_point_add`` (exato, sem construir) sobre as janelas do oráculo.

    Janelas cuja tabela é toda O são puladas pelo adaptador (identidade) e não custam nada.
    ``pico_ancillas`` = máximo dos picos (o pool é compartilhado e cada adição devolve as
    suas ancillas limpas, logo os qubits criados = maior pico de uma adição).
    """
    g = shor.EllipticGroup(C)
    tof, picos, puladas = 0, [], 0
    for base in (P, Q):
        for lo, width in reversed(shor.window_layout(t, w)):
            tab = shor.window_table(g, base, lo, width)
            if not g.check_window_points(tab):
                puladas += 1
                continue
            c = cost_point_add(C, width, points=tab)
            tof += c["toffoli"]
            picos.append(c["qubits_peak_ancilla"])
    return {"toffoli": tof, "pico_ancillas": max(picos, default=0),
            "janelas_emitidas": len(picos), "janelas_identidade": puladas}


def registro_exato(p: int, t: int, w: int, m: int, pedido: bool = False) -> dict:
    """Distribuição exata (todas as 2^{2t} entradas verificadas) e recuperação de m."""
    C, P, r = instancia(p)
    Q = C.mul(m, P)
    t0 = time.perf_counter()
    dist = shor.exact_distribution(C, P, Q, t=t, w=w)
    dt = time.perf_counter() - t0
    val = shor.recovery_distribution(C, P, Q, dist, validated=True)
    cru = shor.recovery_distribution(C, P, Q, dist, validated=False)
    ref = shor.exact_distribution(shor.CyclicAdditiveGroup(r), 1, m, t=t, w=w).probs
    om = dist.oracle_metrics
    custo = custo_por_janelas(C, P, Q, t, w)
    return {
        "p": p, "curva": descricao_curva(C), "P": list(P), "r": r, "n": C.n, "t": t, "w": w,
        "m": m, "Q": list(Q), "pedido": pedido,
        "entradas_verificadas": 1 << (2 * t),
        "and_u_verificadas_por_entrada": om["gate_counts"].get("and_u", 0),
        "soma_probs": float(dist.probs.sum()),
        "prob_sucesso": shor.exact_success_probability(C, P, Q, dist),
        "prob_sucesso_cru": float(cru.get(m, 0.0)),
        "prob_falha_validada": float(val.get(None, 0.0)),
        "argmax_validado": _argmax_m(val),
        "argmax_cru": _argmax_m(cru),
        "recupera_m": _argmax_m(val) == m and _argmax_m(cru) == m,
        "dist_m_validada": {str(k): round(v, 6) for k, v in sorted(val.items(), key=str)},
        "max_dif_Zr": float(np.abs(dist.probs - ref).max()),
        "oraculo": {k: om[k] for k in ("qubits", "toffoli", "toffoli_unitary", "toffoli_depth",
                                         "depth", "gates", "ancillas", "additions")},
        "custo_point_add": custo,
        "custo_confere": (custo["toffoli"] == om["toffoli"]
                          and custo["pico_ancillas"] == om["ancillas"]),
        "tempo_s": round(dt, 3),
    }


def cmd_exata() -> list[dict]:
    out = []
    for p, t, w, ms, pedido in EXATA_CONFIGS:
        for m in ms:
            rec = registro_exato(p, t, w, m, pedido)
            out.append(rec)
            print(f"p={p} t={t} w={w} m={m}: Pr[sucesso]={rec['prob_sucesso']:.4f} "
                  f"(cru {rec['prob_sucesso_cru']:.4f}) argmax={rec['argmax_validado']}/"
                  f"{rec['argmax_cru']} Toffolis={rec['oraculo']['toffoli']} "
                  f"custo_ok={rec['custo_confere']} |Δ Z_r|={rec['max_dif_Zr']:.1e} "
                  f"({rec['tempo_s']} s)", flush=True)
    return out


# ===========================================================================
# Métricas do circuito
# ===========================================================================
def metricas_circuito(qc) -> dict:
    """Contagens do circuito dinâmico (``count_ops`` e profundidade do Qiskit)."""
    ops = dict(qc.count_ops())
    return {"qubits": qc.num_qubits, "clbits": qc.num_clbits,
            "profundidade_qiskit": qc.depth(),
            "medicoes": ops.get("measure", 0), "if_else": ops.get("if_else", 0),
            "reset": ops.get("reset", 0), "count_ops": ops}


def registro_metricas(p: int, t: int, w: int, m: int) -> dict:
    """``shor_metrics`` + circuito semiclássico nos dois modos + conferências."""
    C, P, r = instancia(p)
    Q = C.mul(m, P)
    sm = shor.shor_metrics(C, P, Q, t=t, w=w)
    circ = {modo: metricas_circuito(shor.build_shor_circuit(C, P, Q, t=t, w=w, mode=modo))
            for modo in ("unitary", "dynamic")}
    n_and_u = sm["gate_counts"].get("and_u", 0)
    custo = custo_por_janelas(C, P, Q, t, w)
    conf = {
        "toffoli_igual_soma_cost_point_add": sm["toffoli"] == custo["toffoli"],
        "ancillas_igual_pico_cost_point_add": sm["ancillas"] == custo["pico_ancillas"],
        "qubits_semiclassico_igual_circuito": all(
            c["qubits"] == sm["qubits_semiclassical"] for c in circ.values()),
        "qubits_formula": sm["qubits_semiclassical"] == w + 2 * C.n + sm["ancillas"],
        "medicoes_unitary_2t": circ["unitary"]["medicoes"] == sm["measurements"] == 2 * t,
        "if_else_unitary_t(t-1)": circ["unitary"]["if_else"] == sm["phase_corrections"],
        "reset_2t": all(c["reset"] == 2 * t for c in circ.values()),
        "dynamic_medicoes_2t_mais_and_u": circ["dynamic"]["medicoes"] == 2 * t + n_and_u,
        "dynamic_if_else_mais_and_u": (circ["dynamic"]["if_else"]
                                       == sm["phase_corrections"] + n_and_u),
    }
    keep = ("toffoli", "toffoli_unitary", "toffoli_depth", "depth", "gates", "gate_counts",
            "ancillas", "additions", "work_qubits", "qubits_oracle", "qubits_semiclassical",
            "measurements", "phase_corrections")
    return {"p": p, "curva": descricao_curva(C), "r": r, "n": C.n, "t": t, "w": w, "m": m,
            "shor_metrics": {k: sm[k] for k in keep}, "and_u": n_and_u,
            "circuito": circ, "custo_point_add": custo, "conferencias": conf}


def cmd_metricas() -> list[dict]:
    out = []
    for p, t, w, m in METRICAS_CONFIGS:
        rec = registro_metricas(p, t, w, m)
        out.append(rec)
        sm, cu, cd = rec["shor_metrics"], rec["circuito"]["unitary"], rec["circuito"]["dynamic"]
        print(f"p={p} t={t} w={w}: qubits={sm['qubits_semiclassical']} Toffolis={sm['toffoli']} "
              f"prof.Toffoli={sm['toffoli_depth']} prof.={sm['depth']} | unitary: med="
              f"{cu['medicoes']} if_else={cu['if_else']} reset={cu['reset']} prof={cu['profundidade_qiskit']}"
              f" | dynamic: med={cd['medicoes']} if_else={cd['if_else']} | "
              f"ok={all(rec['conferencias'].values())}", flush=True)
    return out


# ===========================================================================
# Execução no Aer e análise estatística das amostras
# ===========================================================================
def analise_amostras(counts: Mapping, dist: shor.ExactDistribution, C: Curve, P, Q, m: int,
                     alpha: float = ALPHA, reps: int = TVD_REPS, seed: int = 0,
                     controle_negativo: bool = True) -> dict:
    """Compara amostras (c, d) com a distribuição exata.

    * sucesso por shot (com verificação, raio 1 — o mesmo critério de
      ``exact_success_probability``) e "cru" (raio 0, sem verificação): contagem k,
      taxa k/n, intervalo de Clopper–Pearson 1 − alpha e p-valor binomial exato bilateral
      contra a probabilidade exata;
    * voto majoritário com e sem verificação;
    * TVD observada × distribuição nula (``reps`` multinomiais da distribuição exata com o
      mesmo número de shots): média, quantis 95/99/99,9 % e p-valor (fração da nula >= TVD
      observada, com correção +1);
    * controle negativo: TVD das amostras contra a distribuição exata de cada m' ≠ m (o
      menor valor deve ficar muito acima da nula — o teste tem poder para separar os m).
    """
    shots = int(sum(counts.values()))
    res = shor.postprocess(counts, C, P, Q, dist.t, r=dist.r, m_true=m)
    k = int(res.votes.get(m, 0))
    p_ex = shor.exact_success_probability(C, P, Q, dist)
    cru_dist = shor.recovery_distribution(C, P, Q, dist, validated=False)
    p_cru = float(cru_dist.get(m, 0.0))
    votos_cru: dict = {}
    for (c, d), n in counts.items():
        mc = shor.raw_candidate(c, d, dist.r, dist.t)
        votos_cru[mc] = votos_cru.get(mc, 0) + n
    k_cru = int(votos_cru.get(m, 0))

    def binom(kk: int, pp: float) -> dict:
        lo, hi = clopper_pearson(kk, shots, alpha)
        return {"acertos": kk, "taxa": kk / shots, "prob_exata": pp,
                "ic": [lo, hi], "nivel_ic": 1 - alpha, "dentro_ic": lo <= pp <= hi,
                "p_valor": binom_pvalue(kk, shots, pp)}

    tvd = shor.total_variation_distance(counts, dist.probs)
    nula = tvd_nula(dist.probs, shots, reps, seed)
    p_tvd = (1 + int(np.count_nonzero(nula >= tvd - 1e-15))) / (reps + 1)
    out = {
        "shots": shots,
        "m_verdadeiro": m,
        "m_estimado": res.m,
        "m_estimado_cru": _argmax_m(votos_cru),
        "votos": {str(a): v for a, v in sorted(res.votes.items(), key=lambda kv: str(kv[0]))},
        "votos_cru": {str(a): v for a, v in sorted(votos_cru.items(), key=lambda kv: str(kv[0]))},
        "sucesso": binom(k, p_ex),
        "sucesso_cru": binom(k_cru, p_cru),
        "tvd": tvd,
        "tvd_nula": {"reps": reps, "media": float(nula.mean()), "dp": float(nula.std()),
                     "q95": float(np.quantile(nula, 0.95)),
                     "q99": float(np.quantile(nula, 0.99)),
                     "q999": float(np.quantile(nula, 0.999))},
        "p_valor_tvd": p_tvd,
        "resultados_distintos": len(counts),
        "suporte_exato": int(np.count_nonzero(dist.probs > 1e-12)),
    }
    if controle_negativo:
        tv = {}
        tv_ex = {}
        for m2 in range(dist.r):
            if m2 == m:
                continue
            d2 = shor.exact_distribution(C, P, C.mul(m2, P), t=dist.t, w=dist.w)
            tv[m2] = shor.total_variation_distance(counts, d2.probs)
            tv_ex[m2] = 0.5 * float(np.abs(d2.probs - dist.probs).sum())
        m_prox = min(tv, key=tv.get)
        out["controle_negativo"] = {
            "tvd_por_m_errado": {str(a): v for a, v in tv.items()},
            "m_errado_mais_proximo": m_prox,
            "tvd_min_m_errado": tv[m_prox],
            "tvd_exata_min_entre_distribuicoes": min(tv_ex.values()),
            "separa": tv[m_prox] > out["tvd_nula"]["q999"],
        }
    return out


def chave_aer(p: int, m: int, w: int, modo: str, shots: int, seed: int) -> str:
    return f"p{p}_m{m}_w{w}_{modo}_s{shots}_seed{seed}"


def rodar_aer(p: int, m: int, w: int, modo: str, shots: int, seed: int,
              t: int | None = None, reps: int = TVD_REPS) -> dict:
    """Uma execução real no Aer (MPS) do circuito semiclássico + análise estatística."""
    C, P, r = instancia(p)
    Q = C.mul(m, P)
    if t is None:
        t = C.n + 1
    qc = shor.build_shor_circuit(C, P, Q, t=t, w=w, mode=modo)  # (mesmo circuito do shor_aer)
    circ = metricas_circuito(qc)
    t0 = time.perf_counter()
    res = shor.shor_aer(C, P, Q, t=t, w=w, shots=shots, method="matrix_product_state",
                        seed=seed, mode=modo, m_true=m)
    dt = time.perf_counter() - t0
    dist = shor.exact_distribution(C, P, Q, t=t, w=w)
    est = analise_amostras(res.counts, dist, C, P, Q, m, reps=reps, seed=seed)
    sm = shor.shor_metrics(C, P, Q, t=t, w=w)
    return {
        "p": p, "curva": descricao_curva(C), "P": list(P), "r": r, "n": C.n, "t": t, "w": w,
        "m": m, "Q": list(Q), "modo": modo, "metodo": "matrix_product_state",
        "shots": shots, "seed": seed,
        "tempo_s": round(dt, 2), "s_por_shot": round(dt / shots, 4),
        "rss_max_mb": (round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
                       if resource else None),
        "m_correto": res.m == m,
        "taxa_sucesso_shor_aer": res.success_rate,
        "estatistica": est,
        "metricas": {
            "qubits": circ["qubits"], "clbits": circ["clbits"],
            "toffoli": sm["toffoli"], "toffoli_unitary": sm["toffoli_unitary"],
            "toffoli_depth": sm["toffoli_depth"], "depth_oraculo": sm["depth"],
            "profundidade_qiskit": circ["profundidade_qiskit"],
            "medicoes": circ["medicoes"], "if_else": circ["if_else"], "reset": circ["reset"],
            "ancillas": sm["ancillas"], "additions": sm["additions"],
            "shor_aer_metrics": {k: v for k, v in res.metrics.items() if k != "count_ops"},
        },
        "contagens": sorted([c, d, n] for (c, d), n in res.counts.items()),
    }


# ===========================================================================
# JSON (seções independentes, escrita atômica) e resumo
# ===========================================================================
def _ambiente() -> dict:
    import qiskit
    import qiskit_aer

    return {"python": platform.python_version(), "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__, "numpy": np.__version__,
            "aer_max_threads": shor.AER_MAX_THREADS, "aer_max_memory_mb": shor.AER_MAX_MEMORY_MB}


def carregar(path: str = SAIDA) -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def salvar(dados: dict, path: str = SAIDA) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(dados, fh, ensure_ascii=False, indent=1, default=_json_default)
    os.replace(tmp, path)


def resumo(dados: dict) -> dict:
    """Resumo das seções presentes (recalculado a cada gravação)."""
    out: dict = {}
    ex = dados.get("exata", [])
    if ex:
        grupos: dict = {}
        for rec in ex:
            key = f"p{rec['p']}_t{rec['t']}_w{rec['w']}"
            g = grupos.setdefault(key, {"p": rec["p"], "r": rec["r"], "t": rec["t"],
                                        "w": rec["w"], "pedido": rec["pedido"],
                                        "prob_sucesso": {}, "prob_sucesso_cru": {},
                                        "toffoli_oraculo": {}, "todos_recuperam_m": True,
                                        "custos_conferem": True, "max_dif_Zr": 0.0})
            g["prob_sucesso"][str(rec["m"])] = round(rec["prob_sucesso"], 4)
            g["prob_sucesso_cru"][str(rec["m"])] = round(rec["prob_sucesso_cru"], 4)
            g["toffoli_oraculo"][str(rec["m"])] = rec["oraculo"]["toffoli"]
            g["todos_recuperam_m"] &= rec["recupera_m"]
            g["custos_conferem"] &= rec["custo_confere"]
            g["max_dif_Zr"] = max(g["max_dif_Zr"], rec["max_dif_Zr"])
        out["exata"] = list(grupos.values())
    if dados.get("metricas"):
        out["metricas"] = [{
            "p": rec["p"], "t": rec["t"], "w": rec["w"],
            "qubits": rec["shor_metrics"]["qubits_semiclassical"],
            "toffoli": rec["shor_metrics"]["toffoli"],
            "toffoli_depth": rec["shor_metrics"]["toffoli_depth"],
            "depth_oraculo": rec["shor_metrics"]["depth"],
            "profundidade_qiskit_unitary": rec["circuito"]["unitary"]["profundidade_qiskit"],
            "medicoes_unitary": rec["circuito"]["unitary"]["medicoes"],
            "medicoes_dynamic": rec["circuito"]["dynamic"]["medicoes"],
            "if_else_unitary": rec["circuito"]["unitary"]["if_else"],
            "if_else_dynamic": rec["circuito"]["dynamic"]["if_else"],
            "reset": rec["circuito"]["unitary"]["reset"],
            "conferencias_ok": all(rec["conferencias"].values()),
        } for rec in dados["metricas"]]
    if dados.get("aer"):
        out["aer"] = [{
            "execucao": key, "m": rec["m"], "m_estimado": rec["estatistica"]["m_estimado"],
            "m_correto": rec["m_correto"], "shots": rec["shots"],
            "taxa_sucesso": round(rec["estatistica"]["sucesso"]["taxa"], 4),
            "prob_exata": round(rec["estatistica"]["sucesso"]["prob_exata"], 4),
            "ic99": [round(v, 4) for v in rec["estatistica"]["sucesso"]["ic"]],
            "dentro_ic": rec["estatistica"]["sucesso"]["dentro_ic"],
            "taxa_cru": round(rec["estatistica"]["sucesso_cru"]["taxa"], 4),
            "prob_exata_cru": round(rec["estatistica"]["sucesso_cru"]["prob_exata"], 4),
            "dentro_ic_cru": rec["estatistica"]["sucesso_cru"]["dentro_ic"],
            "tvd": round(rec["estatistica"]["tvd"], 4),
            "tvd_nula_media": round(rec["estatistica"]["tvd_nula"]["media"], 4),
            "tvd_nula_q99": round(rec["estatistica"]["tvd_nula"]["q99"], 4),
            "p_valor_tvd": round(rec["estatistica"]["p_valor_tvd"], 4),
            "tvd_min_m_errado": round(rec["estatistica"]["controle_negativo"]["tvd_min_m_errado"], 4),
            "tempo_s": rec["tempo_s"],
        } for key, rec in dados["aer"].items()]
    oks = []
    oks += [g["todos_recuperam_m"] and g["custos_conferem"] and g["max_dif_Zr"] < 1e-12
            for g in out.get("exata", [])]
    oks += [m["conferencias_ok"] for m in out.get("metricas", [])]
    oks += [a["m_correto"] and a["dentro_ic"] and a["p_valor_tvd"] >= 0.01
            for a in out.get("aer", [])]
    out["tudo_ok"] = bool(oks) and all(oks)
    return out


def atualizar(secao: str, valor, path: str = SAIDA) -> dict:
    dados = carregar(path)
    dados["descricao"] = ("Integração: algoritmo de Shor completo para o ECDLP "
                          "(ecdlp_opt.shor.EllipticGroup + ecdlp_opt.point_add, adder='lean').")
    dados["definicoes"] = {
        "prob_sucesso": "Pr[uma medida (c, d) devolve m]: candidatos de raio 1 + verificação "
                        "[m]P == Q (shor.exact_success_probability)",
        "prob_sucesso_cru": "idem com o candidato cru (raio 0, sem verificação)",
        "toffoli": "and_c + ccx + cswap do oráculo (and_u = 0); toffoli_unitary conta and_u "
                   "como CCX (modo 'unitary' do Aer)",
        "toffoli_depth/depth": "metrics.builder_metrics do oráculo reversível",
        "profundidade_qiskit": "QuantumCircuit.depth() do circuito dinâmico (if_else = 1)",
        "ic": "Clopper–Pearson exato, nível 99 %",
        "p_valor_tvd": "fração da distribuição nula (multinomial da distribuição exata, mesmos "
                       "shots) com TVD >= observada (+1 de correção)",
        "qubits": "qubits do circuito semiclássico = w + 2n + ancillas criadas "
                  "(pool.num_created)",
    }
    dados["comandos"] = [
        "MEM=2G scripts/py scripts/run_shor_ec.py exata",
        "MEM=2G scripts/py scripts/run_shor_ec.py metricas",
        "MEM=3G scripts/py scripts/run_shor_ec.py aer --indice I   # I = 0..%d" % (
            len(AER_PADRAO) - 1),
    ]
    dados["ambiente"] = _ambiente()
    if secao == "aer":
        dados.setdefault("aer", {}).update(valor)
    else:
        dados[secao] = valor
    dados["gerado_em"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dados["resumo"] = resumo(dados)
    # ordem estável das chaves
    ordem = ["descricao", "gerado_em", "ambiente", "definicoes", "comandos", "resumo",
             "exata", "metricas", "aer"]
    dados = {k: dados[k] for k in ordem if k in dados} | {
        k: v for k, v in dados.items() if k not in ordem}
    salvar(dados, path)
    return dados


def imprimir_resumo(dados: dict) -> None:
    print(json.dumps(dados.get("resumo", {}), ensure_ascii=False, indent=1,
                     default=_json_default))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("exata")
    sub.add_parser("metricas")
    pa = sub.add_parser("aer")
    pa.add_argument("--indice", type=int, default=None, help="execução i de AER_PADRAO")
    pa.add_argument("--p", type=int, default=5)
    pa.add_argument("--m", type=int, default=3)
    pa.add_argument("--w", type=int, default=1)
    pa.add_argument("--modo", choices=("unitary", "dynamic"), default="unitary")
    pa.add_argument("--shots", type=int, default=400)
    pa.add_argument("--seed", type=int, default=11)
    sub.add_parser("resumo")
    args = ap.parse_args(argv)

    if args.cmd == "exata":
        dados = atualizar("exata", cmd_exata())
    elif args.cmd == "metricas":
        dados = atualizar("metricas", cmd_metricas())
    elif args.cmd == "aer":
        if args.indice is not None:
            p, m, w, modo, shots, seed = AER_PADRAO[args.indice]
        else:
            p, m, w, modo, shots, seed = args.p, args.m, args.w, args.modo, args.shots, args.seed
        print(f"Aer MPS: p={p} m={m} w={w} modo={modo} shots={shots} seed={seed}", flush=True)
        rec = rodar_aer(p, m, w, modo, shots, seed)
        est = rec["estatistica"]
        print(f"  m estimado = {est['m_estimado']} (verdadeiro {m}); taxa {est['sucesso']['taxa']:.4f}"
              f" vs exata {est['sucesso']['prob_exata']:.4f} IC99 "
              f"[{est['sucesso']['ic'][0]:.4f}, {est['sucesso']['ic'][1]:.4f}]; TVD "
              f"{est['tvd']:.4f} (nula média {est['tvd_nula']['media']:.4f}, q99 "
              f"{est['tvd_nula']['q99']:.4f}, p={est['p_valor_tvd']:.3f}); m' errado mais "
              f"próximo TVD {est['controle_negativo']['tvd_min_m_errado']:.4f}; "
              f"{rec['tempo_s']} s", flush=True)
        dados = atualizar("aer", {chave_aer(p, m, w, modo, shots, seed): rec})
    else:
        dados = carregar()
    imprimir_resumo(dados)
    return 0


if __name__ == "__main__":
    sys.exit(main())
