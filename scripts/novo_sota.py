#!/usr/bin/env python3
"""Novo SOTA: adição de pontos com inversão por *divsteps* para secp256k1 (n = 256).

Gera ``resultados/novo_sota.json`` com:

* **principal** — adição de pontos CONTROLADA (w = 1, |c⟩|R⟩ → |c⟩|R + c·G⟩, casos
  excepcionais exatos), plano orçamentado de ``resultados/divsteps_params_secp256k1.json``
  e ``SparseBackend`` orçamentado (W = 58, K = 27): qubits de pico (com decomposição),
  Toffolis (total, por etapa e por categoria: 4 caminhadas, multiplicações, halvings,
  quadrado, lookups/classificação), profundidade Toffoli, profundidade total, medições —
  tudo medido por ``stream.CountingBuilder`` (streaming: nenhuma lista de portas guardada) e
  conferido contra a fórmula exata (``point_add.cost_point_add``);
* **variantes** medidas (aritmética exata × orçamentada, ``block=16``, janelada w = 4) e
  **janelas** w = 1..8 (fórmula; adições e Toffolis por execução de Shor);
* **falha** — tabela de união por componente, por adição de pontos (2 inversões): limites
  da caminhada (amostragem de ``divsteps_params``) + truncamentos do back-end
  (``ModBackend.failure_estimate``), comparada com a Tabela S4 de Gu et al.;
* **tradeoffs** — as 12 configurações (T, jstore) do JSON de parâmetros (qubits, Toffolis,
  falha), para documentar o compromisso qubits × Toffolis × falha;
* **validacao** — simulação ``stream.StreamSimBuilder`` (conferência estrita de and_c/and_u e
  mbu/zfix) da adição de pontos COMPLETA em n = 256 com ≥ 64 pontos aleatórios, casos com
  ctrl = 0 e casos excepcionais; sucessos/falhas reportados (e previstos pelo modelo);
* **comparacao** com nosso Euclides (cdkm/lean), Schrottenloher 2026, Gu et al. 2026
  (Tabela S3) e Roetteler et al. 2017.

Uso (memória: ≈ 100 MB; tempo ≈ 2–3 min)::

    MEM=3G scripts/py scripts/novo_sota.py            # completo
    MEM=3G scripts/py scripts/novo_sota.py --casos 64 --sem-exata
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import re
try:  # Windows não tem o módulo POSIX `resource`: o pico de RAM sai como None
    import resource
except ImportError:
    resource = None
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qiskit.circuit import Qubit  # noqa: E402

from ecdlp_opt import point_add as pa  # noqa: E402
from ecdlp_opt.classical import Curve  # noqa: E402
from ecdlp_opt.core import AncillaPool  # noqa: E402
from ecdlp_opt.divsteps import (FOLD_WINDOW, DivstepsPlan, _walk_lows,  # noqa: E402
                                cost_fold, decoder_program, fold_spec, qubit_layout)
from ecdlp_opt.divsteps_model import SECP256K1_P, walk_failures  # noqa: E402
from ecdlp_opt.modbackend import SparseBackend  # noqa: E402
from ecdlp_opt.shor import OracleCheckError  # noqa: E402
from ecdlp_opt.stream import CountingBuilder, StreamSimBuilder  # noqa: E402

OUT = os.path.join(ROOT, "resultados", "novo_sota.json")
PARAMS = os.path.join(ROOT, "resultados", "divsteps_params_secp256k1.json")

P = SECP256K1_P
N_BITS = 256
CURVE = Curve(0, 7, P)
G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
     0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)
ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
O = pa.O
T_SHOR = N_BITS + 1          # bits de cada expoente no circuito de Shor (shor.default_t)
BUDGET = 2e-4                # orçamento de falha por adição de pontos (Gu et al., Tabela S4)

#: Referências (valores transcritos; ver scripts/benchmark.py e docs/DIVSTEPS.md).
REFERENCIAS = [
    {"trabalho": "Gu et al. 2026 (arXiv:2610.22367), Tabela S3 — divsteps com decodificação",
     "qubits": 935, "toffoli": 4.0e6, "nota": "adição de pontos não controlada; TQ 3,7·10⁹"},
    {"trabalho": "Gu et al. 2026, Tabela S3 — Euclides especializado (SI II.2)",
     "qubits": 843, "toffoli": 2.1e7, "nota": "TQ 1,7·10¹⁰"},
    {"trabalho": "Gu et al. 2026, Tabela S3 — Luo et al. (caminhada de Euclides empacotada)",
     "qubits": 838, "toffoli": 7.0e7, "nota": "TQ 5,8·10¹⁰"},
    {"trabalho": "Schrottenloher 2026 (arXiv:2606.02235) — espaço-otimizado, secp256k1",
     "qubits": 1192, "toffoli": 2 ** 21.19, "nota": "Tabela 1 (sem a janela); 2^21,19"},
    {"trabalho": "Schrottenloher 2026 — portas-otimizado, secp256k1",
     "qubits": 1446, "toffoli": 2 ** 20.83, "nota": "Tabela 1; Gu et al. S3: 1,9·10⁶ / 1446"},
    {"trabalho": "Roetteler et al. 2017 (ASIACRYPT) — adição controlada, n = 256",
     "qubits": 2330, "toffoli": 1.26e11 / (2 * N_BITS),
     "nota": "Tabela 2: 1,26·10¹¹ Toffolis no Shor completo ÷ 2n adições"},
]
#: Tabela S4 de Gu et al. (por adição de pontos, 2 inversões).
PAPER_S4 = {"multiplicadores (carry/comparação)": 7.07e-5,
            "tempo de parada e tamanho dos inteiros": 7.56e-5,
            "parada antecipada e registrador z": 6.18e-6,
            "pilha de histórico": 6.8e-6,
            "carry do quadrado fundido": 6e-7,
            "uniao": 1.599e-4}


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Configurações
# ---------------------------------------------------------------------------
def load_params() -> dict:
    with open(PARAMS, encoding="utf-8") as fh:
        return json.load(fh)


def backend(variant: str) -> SparseBackend:
    if variant == "orcamentada":
        return SparseBackend.secp256k1(budget=True)
    if variant == "exata":
        return SparseBackend.secp256k1(budget=False)
    if variant == "orcamentada_B16":
        return SparseBackend.secp256k1(budget=True, block=16)
    raise ValueError(variant)


def window_points(w: int, lo: int = 0) -> list:
    """Tabela [i·2^lo]G, i < 2^w (por somas sucessivas)."""
    base = CURVE.mul(1 << lo, G)
    pts, R = [O], O
    for _ in range((1 << w) - 1):
        R = CURVE.add(R, base)
        pts.append(R)
    return pts


# ---------------------------------------------------------------------------
# Contagem (CountingBuilder)
# ---------------------------------------------------------------------------
def count_point_add(w: int, be, plan: DivstepsPlan) -> dict:
    """Constrói a adição de pontos (w = 1: controlada) num CountingBuilder; confere a fórmula."""
    pts = window_points(w)
    addr = [Qubit() for _ in range(w)]
    X = [Qubit() for _ in range(N_BITS)]
    Y = [Qubit() for _ in range(N_BITS)]
    pool = AncillaPool()
    b = CountingBuilder()
    stats: dict = {}
    full: dict = {}
    t0 = time.perf_counter()
    pa.window_point_add(b, addr, X, Y, pts, CURVE, pool, stats=stats, inversion="divsteps",
                        backend=be, dv_plan=plan, stage_metrics=full)
    secs = time.perf_counter() - t0
    m = b.metrics(addr + X + Y + pool.qubits)
    cost = pa.cost_point_add(CURVE, w, pts, inversion="divsteps", backend=be, dv_plan=plan)
    qubits = 2 * N_BITS + w + pool.num_created
    checks = {
        "qubits_medidos_igual_formula": qubits == cost["qubits"],
        "toffoli_medido_igual_formula": m["toffoli"] == cost["toffoli"],
        "etapas_medidas_igual_formula": {k: stats.get(k, 0) for k in pa.STAGES_DV}
        == cost["toffoli_breakdown"],
        "mbu_igual_zfix_igual_2(T+n)": m["measurements"] == m["phase_fixes"]
        == 2 * (plan.T + N_BITS),
        "pool_limpo_ao_fim": pool.in_use == 0,
    }
    if not all(checks.values()):
        raise AssertionError(f"contagem ≠ fórmula: {checks}")
    return {"w": w, "qubits": qubits, "metrics": m, "stats": stats, "full": full,
            "cost": cost, "checks": checks, "segundos": round(secs, 2)}


def categories(full: dict, cost: dict, be, plan: DivstepsPlan) -> dict:
    """Toffolis por categoria (medidos), com o produto escalado separado pela fórmula."""
    def t(key: str) -> int:
        return full.get(key, {}).get("toffoli", 0)

    # produto escalado = Horner LSB-first (m termos + T metades embutidas, sem dobras) + mod_neg
    halve = be.cost_mod_halve().toffoli * plan.T
    fs = fold_spec(be, N_BITS, plan.Wv[plan.T])
    fold = 2 * cost_fold(fs)[0] if fs else 0       # dobra + desdobra de fv, uma vez por bloco
    m_eff = N_BITS if fs else plan.Wv[plan.T]
    signed = be.cost_mod_mul_scaled_signed(m_eff, plan.T, spare=0).toffoli - halve
    neg = be.cost_mod_neg(ctrl=True).toffoli
    scaled = signed + neg + halve
    # n×n com o somador híbrido (``spare`` automático de divsteps; L em ``mul_low``)
    mul_d = cost["divsteps"]["div"]["formula"]["mul"]
    mul_m = cost["divsteps"]["mul"]["formula"]["mul"]
    zero1 = N_BITS - 1                                    # is_zero com escada and_c
    # D: acc = 1 produto escalado; phase = 2 multiplicações; zero/end = truque w = 0
    # M: zero = truque + 1 multiplicação; acc = 2 produtos escalados (direto + inverso)
    if t("divsteps_div:acc") != scaled + fold or t("divsteps_mul:acc") != 2 * scaled + fold:
        raise AssertionError("fase acc ≠ produto escalado da fórmula")
    if t("divsteps_div:phase") != 2 * mul_d or t("divsteps_mul:zero") != mul_m + zero1:
        raise AssertionError("multiplicações ≠ fórmula")
    walks = {"D.F (direta, inversão de λ)": t("divsteps_div:F"),
             "D.R (reversa)": t("divsteps_div:R"),
             "M.F (direta, apaga λ)": t("divsteps_mul:F"),
             "M.R (reversa)": t("divsteps_mul:R")}
    dec = cost["divsteps"]["div"]["formula"]["decoders"] + cost["divsteps"]["mul"]["formula"][
        "decoders"]
    cat = {
        "caminhadas": {**walks, "total": sum(walks.values()),
                       "decodificadores (incluídos em R)": dec},
        "multiplicacoes": {
            "produto a·fv (Horner LSB-first; fv dobrado: n termos, 3×)": 3 * signed,
            "dobra/desdobra de fv (2×)": 2 * fold,
            "mod_mul_add n×n (fase de D 2×, T' de M 1×)": 2 * mul_d + mul_m,
            "total": 3 * signed + 2 * fold + 2 * mul_d + mul_m},
        "halvings (3 × T mod_halve, embutidas no Horner LSB-first)": 3 * halve,
        "mod_neg do sinal σ (3×)": 3 * neg,
        "quadrado (mod_square_sub controlado)": t("mod_square_sub"),
        "lookups_classificacao": {k: t(k) for k in ("c", "classificacao", "lookups",
                                                    "transicoes", "descomputacao")},
        "mod_add_sub (5 somas/subtrações modulares)": t("mod_add_sub"),
        "mod_neg (passo f)": t("mod_neg"),
        "truque w = 0 (4 is_zero)": 4 * zero1,
    }
    cat["lookups_classificacao"]["total"] = sum(cat["lookups_classificacao"].values())
    total = (cat["caminhadas"]["total"] + cat["multiplicacoes"]["total"]
             + cat["halvings (3 × T mod_halve, embutidas no Horner LSB-first)"]
             + cat["mod_neg do sinal σ (3×)"]
             + cat["quadrado (mod_square_sub controlado)"] + cat["lookups_classificacao"]["total"]
             + cat["mod_add_sub (5 somas/subtrações modulares)"] + cat["mod_neg (passo f)"]
             + cat["truque w = 0 (4 is_zero)"])
    if total != cost["toffoli"]:
        raise AssertionError(f"categorias somam {total} ≠ {cost['toffoli']}")
    cat["total"] = total
    return cat


def phase_table(full: dict) -> dict:
    keep = ("toffoli", "toffoli_depth", "depth", "measurements", "phase_fixes", "gates")
    return {k: {kk: v.get(kk) for kk in keep} for k, v in full.items()}


# ---------------------------------------------------------------------------
# Decomposição do pico de qubits
# ---------------------------------------------------------------------------
def walk_peak(plan: DivstepsPlan, kind: str, be) -> dict:
    """Pico DENTRO das caminhadas (mesmas fórmulas de ``divsteps.qubit_layout``), rotulado."""
    n, K, Wz, J = plan.n, plan.K, plan.Wz, plan.J
    base = {"Y": n, "zf ([w = 0])": 1, "z": Wz, "pilha K": K}
    nb = sum(base.values())
    inc = max(Wz - 2, 0)
    need_chain = K > 0 or plan.jstore > 2
    lows = _walk_lows(plan.p, kind, be, plan, "auto")
    best = None
    for k in range(plan.T):
        A, B = plan.layout(k)
        A1, B1 = plan.layout(k + 1)
        fk, fk1 = 2 * (A + B), 2 * (A1 + B1)
        Lk = lows[k] if lows else 0
        if fk + 2 + Lk >= fk1:
            core = (f"U_{k}: núcleo (b, s, extensões de sinal, somadores híbridos)", fk + 2,
                    {"b, s": 2, "carries do somador híbrido (L_k)": Lk})
        else:
            core = (f"U_{k}: núcleo (b, s, extensões de sinal)", fk1, {"b, s": 2})
        dd = 0
        if need_chain:
            dd = max((decoder_program(plan.p, j, A1, B1, B1).depth for j in plan.depths),
                     default=0)
        cands = [
            (f"F_{k}: início (b, s)", fk, {"b, s": 2}),
            core,
            (f"F_{k}: empilhamento (b, cadeia P)", fk1, {"b": 1, "cadeia P (J)": J if K else 0}),
            (f"F/R_{k}: z ± 1 (escada)", fk1, {"escada do incremento": inc}),
            (f"R_{k}: decodificação (b, cadeia P, trie)", fk1,
             {"b": 1, "cadeia P (J)": J if need_chain else 0, "trie do decodificador": dd}),
        ]
        for label, fields, extra in cands:
            tot = nb + fields + sum(extra.values())
            if best is None or tot > best[0]:
                best = (tot, label, fields, extra, (A, B, A1, B1))
    tot, label, fields, extra, lay = best
    expect = qubit_layout(plan.p, kind, be, plan)["walk_step_peak"]
    if tot != expect:
        raise AssertionError(f"pico da caminhada {tot} ≠ qubit_layout {expect}")
    return {"total_bloco": tot, "onde": label, "layout (Wfg, Wv) antes/depois": lay,
            "decomposicao": {**base, "RA/RB (campos g, fv | f, gv)": fields, **extra},
            "formula": "2R + n + K + O(log n)", "2R + n + K": 2 * plan.R + n + K}


def scaled_peak(plan: DivstepsPlan, kind: str, be) -> dict:
    """Pico no produto escalado (fase 'acc' de D/M), rotulado."""
    n = plan.n
    mT = plan.Wv[plan.T]
    fs = fold_spec(be, n, mT)
    sp = max(be.cost_mod_mul_scaled_signed(n if fs else mT, plan.T, spare=0).peak,
             be.cost_mod_neg(ctrl=True).peak)
    dec = {"Y": n, "zf ([w = 0])": 1, "z": plan.Wz, "pilha K": plan.K,
           "fv (coeficiente final, Wv(T))": mT, "σ (sinal de f)": 1, "acc": n,
           "aritmética (ancillas do Horner/halving)": sp}
    return {"total_bloco": sum(dec.values()), "decomposicao": dec}


def peak_report(res: dict, be, plan: DivstepsPlan) -> dict:
    cost = res["cost"]
    w = res["w"]
    n = N_BITS
    kind = {"divsteps_div": "div", "divsteps_mul": "mul"}[cost["peak_phase"]]
    lay = cost["divsteps"][kind]["layout"]
    extra = {"controle/endereço": w, "cg (caso geral)": 1}
    sc = scaled_peak(plan, kind, be)
    wk = walk_peak(plan, kind, be)
    out = {
        "total": res["qubits"],
        "fisico": {"X": n, "Y": n, "controle/endereço": w,
                   "ancillas do pool (inclui cg)": res["qubits"] - 2 * n - w},
        "fase_do_pico": f"{cost['peak_phase']} (bloco {kind.upper()}): "
                        + ("produto escalado" if lay["peak"] == lay["acc"] and
                           lay["acc"] > lay["F"] else "caminhada"),
        "pico_por_fase_do_bloco": {k: lay[k] for k in ("zero", "F", "acc", "R", "phase", "end")},
        "pico_global (produto escalado)": {
            "total": sc["total_bloco"] + sum(extra.values()),
            "decomposicao": {**sc["decomposicao"], **extra},
            "nota": "os qubits físicos de X são emprestados ao pool durante D/M e reaparecem "
                    "aqui como fv/acc/ancillas; RA/RB já foram zerados (f = ±1, gv = ±p)"},
        "pico_da_caminhada": {**wk, "total": wk["total_bloco"] + sum(extra.values()),
                              "decomposicao": {**wk["decomposicao"], **extra}},
        "registradores_caminhada_2R+K+Wz": 2 * plan.R + plan.K + plan.Wz,
        "pico_por_etapa_ancillas": cost["peak_by_phase"],
    }
    if out["pico_global (produto escalado)"]["total"] != res["qubits"] and \
            out["pico_da_caminhada"]["total"] != res["qubits"]:
        raise AssertionError("decomposição não fecha com o pico medido")
    return out


# ---------------------------------------------------------------------------
# Falha (união por componente, por adição de pontos)
# ---------------------------------------------------------------------------
def arith_failures(be, plan: DivstepsPlan) -> dict:
    """Falha da aritmética truncada por adição de pontos (união por uso; 0 no modo exato)."""
    fe = be.failure_estimate
    mT = plan.Wv[plan.T]
    fs = fold_spec(be, N_BITS, mT)
    scaled = be.failure_estimate_scaled(N_BITS if fs else mT, plan.T) + fe("mod_neg")
    if fs:                                          # 2·|termos| somas truncadas por dobra
        scaled += 2 * len(fs[2]) * 2.0 ** -FOLD_WINDOW
    mul = fe("mod_mul_add", m=N_BITS, acc_zero=True)
    return {
        "produto escalado (D 1×, M 1× direto; o inverso é exato)": 2 * scaled,
        "mod_mul_add n×n (D: T' da correção de fase; M: T' ← λ·e)": 2 * mul,
        "quadrado (mod_square_sub controlado)": fe("mod_square_sub"),
        "mod_add/mod_sub do caminho geral (5×)": 5 * fe("mod_add"),
        "mod_neg (passo f)": fe("mod_neg"),
    }


def failure_table(be, plan_cfg: dict, plan: DivstepsPlan) -> dict:
    """União por componente: 2 caminhadas (amostragem) + aritmética do back-end (analítica)."""
    ft = plan_cfg["failure_test"]
    walk = {}
    for comp, label in (("nonterminating", "não termina em T passos"),
                        ("width_overflow", "estouro de largura (Wfg/Wv)"),
                        ("stack_overflow", "estouro da pilha (K)"),
                        ("z_overflow", "estouro de z (Wz)")):
        c = ft[comp]
        walk[comp] = {"descricao": label, "por_inversao": c["rate"],
                      "por_inversao_upper95": c["upper"], "contagem": c["count"], "N": c["N"],
                      "por_adicao": 2 * c["rate"], "por_adicao_upper95": 2 * c["upper"]}
    tot = ft["total"]
    walk_total = {"por_inversao": tot["rate"], "por_inversao_upper95": tot["upper"],
                  "por_adicao": 2 * tot["rate"], "por_adicao_upper95": 2 * tot["upper"],
                  "contagem": tot["count"], "N": tot["N"]}
    fe = be.failure_estimate
    arith = arith_failures(be, plan)
    arith_total = sum(arith.values())
    union = walk_total["por_adicao"] + arith_total
    union_up = walk_total["por_adicao_upper95"] + arith_total
    return {
        "hipotese": "entradas uniformes (w = x2 − x1 e x1 − x3 pseudoaleatórios); entradas "
                    "estruturadas falham deterministicamente (ver divsteps_params, "
                    "structured_inputs); w = 0 usa w* conferido",
        "caminhadas_por_componente": walk,
        "caminhadas_total": walk_total,
        "aritmetica_por_componente": arith,
        "aritmetica_total": arith_total,
        "uniao_por_adicao": union,
        "uniao_por_adicao_upper95": union_up,
        "orcamento_por_adicao": BUDGET,
        "dentro_do_orcamento": union_up <= BUDGET,
        "por_execucao_de_shor_w1 (2(n+1) adições, união)": min(1.0, 2 * T_SHOR * union),
        "por_execucao_de_shor_w1_upper95": min(1.0, 2 * T_SHOR * union_up),
        "gu_et_al_tabela_S4": PAPER_S4,
        "correspondencia_S4": {
            "multiplicadores (carry/comparação)": arith_total - fe("mod_square_sub"),
            "tempo de parada e tamanho dos inteiros": walk["nonterminating"]["por_adicao"]
            + walk["width_overflow"]["por_adicao"],
            "parada antecipada e registrador z": walk["z_overflow"]["por_adicao"],
            "pilha de histórico": walk["stack_overflow"]["por_adicao"],
            "carry do quadrado fundido": fe("mod_square_sub"),
        },
    }


# ---------------------------------------------------------------------------
# Validação por simulação streaming (n = 256)
# ---------------------------------------------------------------------------
def validation_cases(n_rand: int, n_ctrl0: int, seed: int) -> list[tuple[str, tuple, int]]:
    rng = random.Random(seed)
    cases = [("aleatorio", CURVE.mul(rng.randrange(1, ORDER), G), 1) for _ in range(n_rand)]
    cases += [("ctrl=0", CURVE.mul(rng.randrange(1, ORDER), G), 0) for _ in range(n_ctrl0)]
    G2 = CURVE.add(G, G)
    cases += [("R=O, c=1", O, 1), ("R=O, c=0", O, 0), ("R=G (dobro), c=1", G, 1),
              ("R=−G, c=1", CURVE.neg(G), 1), ("R=−2G, c=1", CURVE.neg(G2), 1),
              ("R=G, c=0", G, 0), ("R=2G, c=1", G2, 1)]
    return cases


def predicted_walk_failures(R, c, plan: DivstepsPlan) -> list[str]:
    """Modos de falha das duas caminhadas segundo o modelo (w de D e de M)."""
    cfg = plan.as_config()
    x2 = R[0]
    general = c == 1 and R not in (O, G, CURVE.neg(G), CURVE.neg(CURVE.add(G, G)))
    if general:
        S = CURVE.add(R, G)
        wD, wM = (x2 - G[0]) % P, (G[0] - S[0]) % P
    else:
        wD = wM = x2
    out = []
    for name, w in (("D", wD), ("M", wM)):
        w = w if w else plan.wstar
        out += [f"{name}:{m}" for m in walk_failures(P, w, cfg)]
    return out


def simulate_cases(cases, be, plan: DivstepsPlan, max_retries: int = 8) -> dict:
    """StreamSimBuilder da adição controlada completa; falhas detectadas (OracleCheckError)
    são isoladas pelo 1º caso inválido e o lote é refeito sem ele."""
    remaining = list(range(len(cases)))
    detected: list[dict] = []
    t0 = time.perf_counter()
    while True:
        ctrl = Qubit()
        X = [Qubit() for _ in range(N_BITS)]
        Y = [Qubit() for _ in range(N_BITS)]
        b = StreamSimBuilder()
        b.set_inputs([ctrl], [cases[j][2] for j in remaining])
        b.set_inputs(X, [cases[j][1][0] for j in remaining])
        b.set_inputs(Y, [cases[j][1][1] for j in remaining])
        pool = AncillaPool()
        try:
            pa.controlled_point_add(b, ctrl, X, Y, G, CURVE, pool, inversion="divsteps",
                                    backend=be, dv_plan=plan)
            b.check_all_keys_fixed()
        except OracleCheckError as exc:
            m = re.search(r"1º caso: (\d+)", str(exc))
            if not m or len(detected) >= max_retries:
                raise
            j = remaining.pop(int(m.group(1)))
            detected.append({"caso": j, "rotulo": cases[j][0], "erro": str(exc)[:160]})
            log(f"   falha detectada no caso {j} ({cases[j][0]}): {str(exc)[:100]}")
            continue
        break
    xs, ys = b.read(X), b.read(Y)
    dirty = set(b.dirty(pool.qubits))
    silent = []
    ok = 0
    for pos, j in enumerate(remaining):
        label, R, c = cases[j]
        exp = CURVE.add(R, G) if c else R
        if (xs[pos], ys[pos]) == exp and pos not in dirty and b.read([ctrl])[pos] == c:
            ok += 1
        else:
            silent.append({"caso": j, "rotulo": label})
    return {"sucessos": ok, "falhas_detectadas": detected, "falhas_silenciosas": silent,
            "qubits": 2 * N_BITS + 1 + pool.num_created,
            "segundos": round(time.perf_counter() - t0, 1)}


def validation(be, plan: DivstepsPlan, n_rand: int, n_ctrl0: int, seed: int, nome: str) -> dict:
    cases = validation_cases(n_rand, n_ctrl0, seed)
    pred = [predicted_walk_failures(R, c, plan) for _, R, c in cases]
    log(f"[validação {nome}] {len(cases)} casos ({n_rand} aleatórios c=1, {n_ctrl0} c=0, "
        f"{len(cases) - n_rand - n_ctrl0} especiais); modelo prevê "
        f"{sum(1 for p_ in pred if p_)} falha(s) de caminhada")
    sim = simulate_cases(cases, be, plan)
    falhas = len(sim["falhas_detectadas"]) + len(sim["falhas_silenciosas"])
    out = {
        "variante": nome, "backend": repr(be), "semente": seed, "casos": len(cases),
        "aleatorios_ctrl1": n_rand, "ctrl0": n_ctrl0 + sum(1 for _, _, c in cases[n_rand +
                                                                              n_ctrl0:] if not c),
        "especiais": [lab for lab, _, _ in cases[n_rand + n_ctrl0:]],
        "sucessos": sim["sucessos"], "falhas": falhas,
        "falhas_detectadas": sim["falhas_detectadas"],
        "falhas_silenciosas": sim["falhas_silenciosas"],
        "falhas_previstas_pelo_modelo_de_caminhada": [
            {"caso": j, "modos": p_} for j, p_ in enumerate(pred) if p_],
        "qubits_simulados": sim["qubits"], "segundos": sim["segundos"],
        "verificacoes": "StreamSimBuilder: and_c com alvo 0, and_u com alvo = AND, mbu registra "
                        "e zera, zfix exige o valor medido em TODOS os casos, todas as chaves "
                        "fechadas; saída == Curve.add; ancillas limpas; controle preservado",
    }
    log(f"   sucessos {out['sucessos']}/{out['casos']}, falhas {falhas} "
        f"({sim['segundos']} s)")
    return out


def small_x_points(k: int) -> list[tuple[int, int]]:
    """Os k pontos de secp256k1 com menor x ≥ 1 (cofator 1: todos estão em ⟨G⟩)."""
    out, x = [], 1
    while len(out) < k:
        r = (x ** 3 + 7) % P
        if pow(r, (P - 1) // 2, P) == 1:
            out.append((x, pow(r, (P + 1) // 4, P)))         # p ≡ 3 (mod 4)
        x += 1
    return out


def negative_control(be, plan: DivstepsPlan, seed: int) -> dict:
    """Controle negativo: entradas ESTRUTURADAS (x pequeno com c = 0 ⇒ D e M caminham sobre
    w = x) que o modelo reprova têm de ser DETECTADAS pela simulação estrita; os casos
    aleatórios do mesmo lote continuam corretos."""
    rng = random.Random(seed)
    sx = small_x_points(2)
    cases = [(f"estruturado x = {sx[0][0]}, c = 0", sx[0], 0),
             ("aleatorio", CURVE.mul(rng.randrange(1, ORDER), G), 1),
             (f"estruturado x = {sx[1][0]}, c = 0", sx[1], 0),
             ("aleatorio, c = 0", CURVE.mul(rng.randrange(1, ORDER), G), 0)]
    pred = [predicted_walk_failures(R, c, plan) for _, R, c in cases]
    sim = simulate_cases(cases, be, plan)
    det = sorted(d["caso"] for d in sim["falhas_detectadas"])
    exp = sorted(j for j, p_ in enumerate(pred) if p_)
    out = {"casos": [lab for lab, _, _ in cases], "previstas_pelo_modelo": exp,
           "previsoes": pred, "detectadas": det, "sucessos": sim["sucessos"],
           "falhas_silenciosas": sim["falhas_silenciosas"],
           "erros": [d["erro"] for d in sim["falhas_detectadas"]],
           "ok": det == exp and not sim["falhas_silenciosas"]
           and sim["sucessos"] == len(cases) - len(exp),
           "segundos": sim["segundos"]}
    log(f"[controle negativo] previstas {exp}, detectadas {det}, sucessos {sim['sucessos']}")
    return out


# ---------------------------------------------------------------------------
# Trade-offs e janelas (fórmula)
# ---------------------------------------------------------------------------
def tradeoffs(params: dict, be) -> list[dict]:
    wstar = int(params["chosen"]["zero_substitute"]["w_hex"], 16)
    out = []
    for cfg in params["configs_full"]:
        plan = DivstepsPlan.from_config(P, cfg, wstar=wstar, mode="budgeted")
        fe = sum(arith_failures(be, plan).values())
        c = pa.cost_point_add(CURVE, 1, [O, G], inversion="divsteps", backend=be, dv_plan=plan)
        tot = cfg["failure_test"]["total"]
        chosen = (cfg["T"], cfg["jstore"]) == (params["chosen"]["T"], params["chosen"]["jstore"])
        out.append({
            "T": cfg["T"], "jstore": cfg["jstore"], "R": plan.R, "K": plan.K, "Wz": plan.Wz,
            "qubits": c["qubits"], "toffoli": c["toffoli"],
            "toffoli_caminhadas": 2 * (c["divsteps"]["div"]["formula"]["F"]
                                       + c["divsteps"]["div"]["formula"]["R"]),
            "falha_caminhada_por_inversao": tot["rate"],
            "falha_caminhada_por_inversao_upper95": tot["upper"],
            "falha_aritmetica_por_adicao": fe,
            "falha_por_adicao_upper95": 2 * tot["upper"] + fe,
            "dentro_do_orcamento": 2 * tot["upper"] + fe <= BUDGET,
            "escolhida": chosen,
        })
    return out


def windows(be, plan: DivstepsPlan, union: float, ws=(1, 2, 3, 4, 5, 6, 7, 8)) -> list[dict]:
    out = []
    for w in ws:
        pts = window_points(w)
        c = pa.cost_point_add(CURVE, w, pts, inversion="divsteps", backend=be, dv_plan=plan)
        adds = 2 * math.ceil(T_SHOR / w)
        out.append({"w": w, "qubits": c["qubits"], "toffoli_por_adicao": c["toffoli"],
                    "toffoli_lookups_classificacao": sum(
                        c["toffoli_breakdown"][k] for k in ("c", "classificacao", "lookups",
                                                            "transicoes", "descomputacao")),
                    "adicoes_por_shor": adds, "toffoli_por_shor": adds * c["toffoli"],
                    "falha_por_shor_uniao": min(1.0, adds * union),
                    "nota": "tabela da 1ª janela ([i]G); as demais janelas têm o mesmo custo a "
                            "menos de poucos Toffolis de lookup"})
    return out


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------
def summarize_count(res: dict, be, plan: DivstepsPlan, nome: str) -> dict:
    m = res["metrics"]
    return {"variante": nome, "w": res["w"], "backend": repr(be), "qubits": res["qubits"],
            "toffoli": m["toffoli"], "toffoli_depth": m["toffoli_depth"], "depth": m["depth"],
            "gates": m["gates"], "medicoes_mbu": m["measurements"],
            "correcoes_zfix": m["phase_fixes"],
            "and_u (descomputações por medição)": m["gate_counts"].get("and_u", 0),
            "TQ": m["toffoli"] * res["qubits"], "checks": res["checks"],
            "segundos_contagem": res["segundos"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--casos", type=int, default=64, help="pontos aleatórios com c = 1")
    ap.add_argument("--ctrl0", type=int, default=24, help="pontos aleatórios com c = 0")
    ap.add_argument("--semente", type=int, default=2610_22367)
    ap.add_argument("--sem-validacao", action="store_true")
    ap.add_argument("--sem-exata", action="store_true",
                    help="não valida por simulação a variante de aritmética exata")
    ap.add_argument("--saida", default=OUT)
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    params = load_params()
    plan = DivstepsPlan.secp256k1()
    be = backend("orcamentada")
    log(f"secp256k1: plano T = {plan.T}, jstore = {plan.jstore}, R = {plan.R}, K = {plan.K}, "
        f"Wz = {plan.Wz}; back-end {be!r}")

    # 1. principal (controlada, w = 1, orçamentada)
    main_res = count_point_add(1, be, plan)
    principal = summarize_count(main_res, be, plan, "orcamentada")
    principal.update({
        "toffoli_formula": main_res["cost"]["toffoli"],
        "qubits_formula": main_res["cost"]["qubits"],
        "toffoli_por_etapa": main_res["stats"],
        "toffoli_por_categoria": categories(main_res["full"], main_res["cost"], be, plan),
        "fases_por_etapa": phase_table(main_res["full"]),
        "gate_counts": main_res["metrics"]["gate_counts"],
        "pico": peak_report(main_res, be, plan),
    })
    log(f"[principal] {principal['qubits']} qubits, {principal['toffoli']} Toffolis, prof. "
        f"Toffoli {principal['toffoli_depth']}, prof. {principal['depth']}, "
        f"{principal['medicoes_mbu']} mbu ({main_res['segundos']} s)")

    # 2. variantes medidas
    variantes = [principal | {"pico": None, "fases_por_etapa": None,
                              "toffoli_por_categoria": None, "toffoli_por_etapa": None,
                              "gate_counts": None}]
    variantes = [{k: v for k, v in variantes[0].items() if v is not None}]
    for nome, w in (("exata", 1), ("orcamentada_B16", 1), ("orcamentada", 4)):
        bk = backend(nome)
        r = count_point_add(w, bk, plan)
        s = summarize_count(r, bk, plan, nome if w == 1 else f"{nome} janelada w={w}")
        s["toffoli_por_etapa"] = r["stats"]
        variantes.append(s)
        log(f"[variante {s['variante']}] {s['qubits']} qubits, {s['toffoli']} Toffolis, "
            f"prof. Toffoli {s['toffoli_depth']} ({r['segundos']} s)")

    # 3. falha
    falha = failure_table(be, params["chosen"], plan)
    for v in variantes:
        if v["variante"].startswith("exata"):
            v["falha_por_adicao_upper95"] = falha["caminhadas_total"]["por_adicao_upper95"]
        else:
            v["falha_por_adicao_upper95"] = falha["uniao_por_adicao_upper95"]
    log(f"[falha] união por adição {falha['uniao_por_adicao']:.3g} (upper95 "
        f"{falha['uniao_por_adicao_upper95']:.3g}; orçamento {BUDGET:g})")

    # 4. trade-offs e janelas
    trade = tradeoffs(params, be)
    trade_b16 = tradeoffs(params, backend("orcamentada_B16"))
    for row, rb in zip(trade, trade_b16):
        row["qubits_B16"], row["toffoli_B16"] = rb["qubits"], rb["toffoli"]
    jan = windows(be, plan, falha["uniao_por_adicao_upper95"])

    # 5. validação
    val = []
    neg = None
    if not args.sem_validacao:
        val.append(validation(be, plan, args.casos, args.ctrl0, args.semente, "orcamentada"))
        if not args.sem_exata:
            val.append(validation(backend("exata"), plan, args.casos, args.ctrl0,
                                  args.semente, "exata (aritmética)"))
        neg = negative_control(be, plan, args.semente + 1)

    # 6. comparação
    eu_cdkm = pa.cost_point_add(CURVE, 1, [O, G], adder="cdkm")
    eu_lean = pa.cost_point_add(CURVE, 1, [O, G], adder="lean")
    comp = [{"trabalho": "ESTE TRABALHO — divsteps (controlada, casos excepcionais exatos)",
             "qubits": principal["qubits"], "toffoli": principal["toffoli"],
             "toffoli_depth": principal["toffoli_depth"],
             "TQ": principal["TQ"], "nota": "orçamentada (W 58, K 27; T 533, jstore 7)"},
            {"trabalho": "nosso Euclides (Schrottenloher Alg. 1), cdkm",
             "qubits": eu_cdkm["qubits"], "toffoli": eu_cdkm["toffoli"],
             "TQ": eu_cdkm["qubits"] * eu_cdkm["toffoli"], "nota": "exato"},
            {"trabalho": "nosso Euclides, lean", "qubits": eu_lean["qubits"],
             "toffoli": eu_lean["toffoli"], "TQ": eu_lean["qubits"] * eu_lean["toffoli"],
             "nota": "exato"}]
    for ref in REFERENCIAS:
        comp.append({**ref, "TQ": ref["qubits"] * ref["toffoli"]})
    ours = principal["qubits"]
    for row in comp:
        row["razao_qubits_vs_este"] = round(row["qubits"] / ours, 3)
        row["razao_toffoli_vs_este"] = round(row["toffoli"] / principal["toffoli"], 3)

    out = {
        "descricao": "Adição de pontos secp256k1 com inversão por divsteps (novo SOTA de "
                     "qubits): contagens medidas por CountingBuilder, falha por união e "
                     "validação por StreamSimBuilder",
        "fonte": "scripts/novo_sota.py; ecdlp_opt/point_add.py (inversion='divsteps'), "
                 "ecdlp_opt/divsteps.py, resultados/divsteps_params_secp256k1.json",
        "gerado_em": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "curva": {"nome": "secp256k1", "p": hex(P), "n": N_BITS, "a": 0, "b": 7,
                  "G": [hex(G[0]), hex(G[1])], "ordem": hex(ORDER)},
        "plano_divsteps": {"T": plan.T, "jstore": plan.jstore, "R": plan.R, "K": plan.K,
                           "Wz": plan.Wz, "mode": plan.mode, "wstar": hex(plan.wstar),
                           "registradores_2R+K+Wz": 2 * plan.R + plan.K + plan.Wz},
        "backends": {"orcamentada": repr(be), "exata": repr(backend("exata")),
                     "orcamentada_B16": repr(backend("orcamentada_B16"))},
        "convencoes": {"toffoli": "ccx + cswap + and_c (and_u = 0: descomputação por medição)",
                       "qubits": "pico físico = 2n + w + pool.num_created (não high_water)",
                       "medicoes": "mbu (medição na base X + reset, corrigida por zfix)",
                       "profundidade": "ASAP por qubit (metrics.builder_metrics)"},
        "principal": principal,
        "variantes": variantes,
        "falha": falha,
        "tradeoffs": trade,
        "janelas": jan,
        "validacao": val,
        "controle_negativo": neg,
        "comparacao": comp,
        "meta": {"qubits_lt_1000": ours < 1000, "faixa_alvo": [843, 935],
                 "dentro_da_faixa": 843 <= ours <= 935,
                 "nota": "abaixo dos 935 qubits do circuito de divsteps de Gu et al. "
                         "(Tabela S3) com a adição CONTROLADA e os casos excepcionais exatos; "
                         "Toffolis ≈ " + f"{principal['toffoli'] / 4.0e6:.2f}".replace(".", ",")
                         + "× os do artigo (4,0·10⁶)"},
        "segundos_total": None,
        "pico_rss_mb": None,
    }
    out["segundos_total"] = round(time.perf_counter() - t_start, 1)
    out["pico_rss_mb"] = (round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
                          if resource else None)
    os.makedirs(os.path.dirname(args.saida), exist_ok=True)
    with open(args.saida, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    log(f"gravado {args.saida} ({out['segundos_total']} s, {out['pico_rss_mb']} MB)")
    bad = [v for v in val if v["falhas"]] + ([neg] if neg is not None and not neg["ok"] else [])
    return 1 if bad or not out["meta"]["qubits_lt_1000"] else 0


if __name__ == "__main__":
    sys.exit(main())
