#!/usr/bin/env python
"""Parâmetros da caminhada de divsteps SEM congelamento para secp256k1 (n = 256).

Gera ``resultados/divsteps_params_secp256k1.json`` com a configuração escolhida
(T, jstore, Wfg[k], Wv[k], Wz, K, R), a tabela de alternativas T ∈ {533, 545, 560, 590} ×
jstore ∈ {5, 6, 7}, as falhas estimadas por componente (contagens + cotas de
Clopper–Pearson a 95 %), N e sementes.  Metodologia: ``ecdlp_opt.divsteps_model.explore_params``
(três amostras independentes de w uniforme em [1, p): ajuste, sintonia e teste).

Uso (da raiz do projeto, sempre via ``scripts/py``)::

    MEM=3G scripts/py scripts/divsteps_params.py                 # padrão (≈ 5 min, pico ≈ 0,8 GB)
    MEM=3G scripts/py scripts/divsteps_params.py --rapido        # 3 × 5000 caminhadas (≈ 20 s;
                                                                 # sem --out grava no tmp do sistema)
    MEM=3G scripts/py scripts/divsteps_params.py --n-fit 100000 --n-tune 300000 --n-test 300000

Critério padrão: falha TOTAL da caminhada (não terminar até T ∪ estouro de largura ∪ estouro
da pilha ∪ estouro de z) com cota superior de Clopper–Pearson (95 %, amostra de sintonia)
≤ 5·10⁻⁵ por caminhada; minimiza ``2R + K + Wz``.  A estimativa honesta reportada é a da
amostra de TESTE (independente da escolha).  As falhas valem para w UNIFORME: o JSON traz
também ``chosen.zero_substitute`` (constante w* para o ramo w = 0, conferida em todas as
configurações), a auditoria de entradas estruturadas (``structured_inputs``,
``low_entropy_scan``) e o orçamento itemizado de qubits (``chosen.qubit_budget``).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
try:  # Windows não tem o módulo POSIX `resource`: o pico de RAM sai como None
    import resource
except ImportError:
    resource = None
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from ecdlp_opt.divsteps_model import (SECP256K1_P, audit_inputs,  # noqa: E402
                                      decoder_term_counts, explore_params, structured_inputs,
                                      walk_failures, walk_qubit_budget)

OUT = os.path.join(ROOT, "resultados", "divsteps_params_secp256k1.json")
OUT_RAPIDO = os.path.join(tempfile.gettempdir(), "divsteps_params_secp256k1_rapido.json")

INPUT_ASSUMPTION = (
    "As taxas de falha (failure_test/failure_tune) valem para w UNIFORME em [1, p); não são "
    "cotas de pior caso.  Entradas de baixa entropia falham DETERMINISTICAMENTE em todos os "
    "layouts deste arquivo (ver structured_inputs: w = 1, k, p − k, 2^e, 2^e ± 1, ±1/k, "
    "(p ± 1)/2); low_entropy_scan dá a fração de falha para |w| ou |p − w| ≈ 2^b (sempre "
    "para b ≤ 104, 0 para b ≥ 128) e v2(w) = e (≈ 1 % em e = 20, sempre para e ≥ 36).  Sob w "
    "uniforme essas classes têm probabilidade ≲ 10⁻⁸, já contida na amostragem.  "
    "O ramo w = 0 do circuito NÃO pode usar o "
    "truque X(w[0]) (w = 1 falha): use cx_const(z, X, w*) com w* = chosen.zero_substitute, "
    "conferido exatamente (constante) em todas as configurações; D(0, a) = a·w*⁻¹, "
    "M(0, λ) = λ·w*, M∘D = id com o mesmo X (caminho geral com cg = 0).")

NOTES = [
    "Estado (z, f, g, fv, gv), início (0, p, w, 0, 1); T passos fixos SEM congelamento "
    "(após g = 0 os passos seguem a regra de g par).",
    "Wfg[k], Wv[k] (k = 0..T): larguras com sinal (complemento de dois) dos campos f/g e fv/gv "
    "no estado ANTES do passo k (k = T é o estado final); layout simétrico RA = [g | fv], "
    "RB = [f | gv]; R = max_k (Wfg[k] + Wv[k]) (sem o +1 bit de sinal transitório de cada "
    "um dos 4 campos durante o passo, +4 qubits).",
    "Wz: largura com sinal de z cobrindo os estados e o transitório z' − 1 (¬z na troca).",
    "K: tamanho da pilha de histórico (decisões ambíguas com profundidade j ≥ jstore "
    "empilhadas ao longo dos T passos, incluindo os pós-término).",
    "qubits_walk = 2R + K + Wz (só os registradores da caminhada); o circuito acrescenta o "
    "operando de n qubits, os 4 transitórios de extensão de sinal (f, g, fv, gv), b, s, amb, "
    "cond, flags de profundidade e temporários — ver chosen.qubit_budget.",
    "Falhas por caminhada (uma caminhada direta + a reversa sobre o mesmo w por inversão): "
    "componentes medidos isoladamente (podem se sobrepor); 'total' = união.  'upper' = cota "
    "superior unilateral de Clopper–Pearson (95 %); contagem 0 ⇒ ≈ 3/N.",
    "Seleção na amostra de sintonia; estimativas honestas na amostra de teste (independente).",
    "Larguras: divisão de R por passo que minimiza estouros no ajuste, com a folga distribuída "
    "como margem e as cotas determinísticas Wfg[k] ≤ n + 1 e Wv[k] ≤ k + 2 (margin = None).",
    "R0_fit = menor R sem estouro no ajuste; R0_fit_if_frozen = o mesmo supondo congelamento "
    "em g = 0 (só para comparação: custo do não congelamento ≈ T − t_stop mínimo).",
    "decoder_cost.nonconst_terms: termos não constantes das regras de profundidade 2..jstore−1 "
    "(menor entre as formas 'f' e 'gv'); proxy de Toffolis por passo reverso.",
    "qubit_budget (walk_qubit_budget): cota INFERIOR itemizada = registradores 2R + K + Wz + "
    "4 de extensão de sinal (f, g, fv, gv) + b, s + amb, cond + (jstore − 2) flags de "
    "profundidade + d + flag [w = 0]; sem temporários da aritmética nem o operando de n qubits.",
    INPUT_ASSUMPTION,
]


def low_entropy_scan(cfg: dict, seed: int = 3, n: int = 100) -> dict:
    """Fração de falha no layout ``cfg`` para w ≈ 2^b, p − w ≈ 2^b e v2(w) = e (n cada)."""
    rng = random.Random(seed)
    P = SECP256K1_P
    out = {"N_each": n, "magnitude_bits": {}, "p_minus_magnitude_bits": {}, "v2": {}}
    for b in (64, 96, 104, 112, 120, 128, 144):
        ws = [rng.getrandbits(b) | (1 << (b - 1)) for _ in range(n)]
        out["magnitude_bits"][str(b)] = sum(bool(walk_failures(P, w, cfg)) for w in ws)
        out["p_minus_magnitude_bits"][str(b)] = sum(bool(walk_failures(P, P - w, cfg))
                                                    for w in ws)
    for e in (16, 20, 24, 28, 32, 36, 40):
        ws = [((rng.getrandbits(256 - e - 1) | 1) << e) % P for _ in range(n)]
        out["v2"][str(e)] = sum(bool(walk_failures(P, w, cfg)) for w in ws)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n-fit", type=int, default=200_000)
    ap.add_argument("--n-tune", type=int, default=500_000)
    ap.add_argument("--n-test", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=2610_22367)
    ap.add_argument("--target", type=float, default=5e-5)
    ap.add_argument("--criterion", choices=("upper95", "point"), default="upper95")
    ap.add_argument("--stack-margin", type=int, default=None,
                    help="capacidade da pilha por passo: máx. do ajuste + margem (None: K − 1)")
    ap.add_argument("--margin", type=int, default=None,
                    help="limite de margem por campo (bits); padrão: toda a folga até R")
    ap.add_argument("--Ts", type=str, default="533,545,560,590")
    ap.add_argument("--jstores", type=str, default="5,6,7")
    ap.add_argument("--rapido", action="store_true", help="3 × 5000 caminhadas (teste do script)")
    ap.add_argument("--out", type=str, default=OUT)
    args = ap.parse_args(argv)
    if args.rapido:
        args.n_fit = args.n_tune = args.n_test = 5000
        if args.out == OUT:
            args.out = OUT_RAPIDO          # fora do repositório (só testa o script)
    Ts = [int(x) for x in args.Ts.split(",")]
    jstores = [int(x) for x in args.jstores.split(",")]

    t0 = time.time()
    res = explore_params(SECP256K1_P, Ts, jstores, N_fit=args.n_fit, N_tune=args.n_tune,
                         N_test=args.n_test, seed=args.seed, target=args.target,
                         criterion=args.criterion, margin=args.margin,
                         log=lambda m: print(m, flush=True), stack_margin=args.stack_margin)
    best = res["best"]
    feas_cfgs = [c for c in res["configs"] if c.get("feasible")]
    wstar = res["zero_substitute"]
    chosen = None
    if best is not None:
        chosen = {k: best[k] for k in ("T", "jstore", "R", "K", "Wz", "qubits_walk", "Wfg", "Wv",
                                       "R0_fit", "R0_fit_if_frozen", "R_range_searched",
                                       "sum_widths", "decoder_cost", "failure_test",
                                       "failure_tune", "width_fail_first_step_test",
                                       "meets_target_test_upper", "meets_target_test_point")}
        if best.get("Kcap"):
            chosen["Kcap"] = best["Kcap"]
            chosen["stack_margin"] = best.get("stack_margin")
        chosen["qubit_budget"] = walk_qubit_budget(best)
        chosen["zero_substitute"] = None if wstar is None else {
            "w_hex": hex(wstar), "popcount": bin(wstar).count("1"),
            "checked_configs": [[c["T"], c["jstore"]] for c in feas_cfgs],
            "walk_failures_w1_chosen": walk_failures(SECP256K1_P, 1, best),
            "uso": "z = [X == 0]; cx_const(z, X, w*) em vez de X(w[0]) em D e M; desfazer "
                   "com o mesmo cx_const antes de descomputar z",
        }
    print("auditoria de entradas estruturadas / baixa entropia", flush=True)
    sinp = structured_inputs(SECP256K1_P)
    audit = audit_inputs(SECP256K1_P, feas_cfgs, sinp) if feas_cfgs else []
    scan = low_entropy_scan(best) if best is not None else None
    alt_keys = ("T", "jstore", "feasible", "R", "R0_fit", "R0_fit_if_frozen", "K", "Wz",
                "qubits_walk", "extra_steps_vs_min_T", "sum_widths", "decoder_cost",
                "meets_target_test_upper", "meets_target_test_point")
    alternatives = []
    for c in res["configs"]:
        a = {k: c[k] for k in alt_keys if k in c}
        if c.get("feasible"):
            a["failure_test_total"] = c["failure_test"]["total"]
            a["failure_tune_total"] = c["failure_tune"]["total"]
            a["failure_test"] = {k: v["count"] for k, v in c["failure_test"].items()}
        alternatives.append(a)
    out = {
        "descricao": "Parâmetros da caminhada de divsteps sem congelamento (secp256k1)",
        "fonte": "ecdlp_opt/divsteps_model.py (explore_params); docs/DIVSTEPS.md §1–§4, §8",
        "p": hex(SECP256K1_P), "n": 256,
        "criterio": {"target_per_walk": args.target, "criterion": args.criterion,
                     "conf": res["conf"], "margin": args.margin},
        "N": {"fit": res["N_fit"], "tune": res["N_tune"], "test": res["N_test"]},
        "seeds": res["seeds"],
        "hipotese_entrada": INPUT_ASSUMPTION,
        "chosen": chosen,
        "alternatives": alternatives,
        "configs_full": res["configs"],
        "decoder_terms": {"f": decoder_term_counts(SECP256K1_P, 8, "f"),
                          "gv": decoder_term_counts(SECP256K1_P, 8, "gv")},
        "structured_inputs": {"N": len(sinp), "kmax": 64,
                              "descricao": "k, p−k (k ≤ 64), 2^e e 2^e ± 1, p − (2^e, 2^e ± 1), "
                                           "1/k, −1/k (k ≤ 64), (p ± 1)/2",
                              "por_config": audit},
        "low_entropy_scan": scan,
        "stop_time": res["stop_time"],
        "stack": res["stack"],
        "z": res["z"],
        "R0_fit_by_T": res["R0_fit_by_T"],
        "runtime_s": round(time.time() - t0, 1),
        "peak_rss_mb": (round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
                        if resource else None),
        "python": platform.python_version(),
        "notas": NOTES,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(f"escrito {args.out} ({out['runtime_s']} s)")
    if best is not None:
        ft = best["failure_test"]
        print(f"escolhido: T={best['T']} jstore={best['jstore']} R={best['R']} K={best['K']} "
              f"Wz={best['Wz']} qubits_walk={best['qubits_walk']}  falha teste total "
              f"{ft['total']['count']}/{ft['total']['N']} (cota {ft['total']['upper']:.2e})")
        print(f"orçamento (cota inferior): {chosen['qubit_budget']}")
        print(f"w* (ramo w = 0): {None if wstar is None else hex(wstar)}; "
              f"w = 1 no escolhido: {walk_failures(SECP256K1_P, 1, best)}")
        for a in audit:
            print(f"  estruturadas T={a['T']} js={a['jstore']}: {a['failures']}/{a['N']} falham")
        print("alternativas:")
        for a in alternatives:
            if a.get("feasible"):
                print(f"  T={a['T']} js={a['jstore']}: R={a['R']} K={a['K']} Wz={a['Wz']} "
                      f"q={a['qubits_walk']} falhas teste={a['failure_test']}")
            else:
                print(f"  T={a['T']} js={a['jstore']}: inviável")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
