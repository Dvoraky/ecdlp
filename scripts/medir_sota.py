#!/usr/bin/env python3
"""Medição rápida para o loop de otimização: adição de pontos CONTROLADA em secp256k1 (n = 256).

Constrói a adição de pontos (w = 1, inversão por divsteps, plano de
``resultados/divsteps_params_secp256k1.json`` e ``SparseBackend`` orçamentado) num
``stream.CountingBuilder`` e imprime UMA linha JSON com qubits de pico, Toffolis, T·Q, Toffolis
por etapa, falha por união (por adição de pontos) e, opcionalmente, uma validação por simulação
streaming (``StreamSimBuilder``: conferência estrita de and_c/and_u e mbu/zfix, saída ==
``Curve.add``, ancillas limpas) em pontos aleatórios + casos excepcionais.

``count_point_add`` (de ``scripts/novo_sota.py``) aborta se a contagem medida diferir da fórmula
exata (``point_add.cost_point_add``) — o loop exige fórmulas de custo sempre conferidas.

Uso (≈ 15 s sem validação, ≈ 100–200 MB)::

    MEM=3G scripts/py scripts/medir_sota.py
    MEM=3G scripts/py scripts/medir_sota.py --validar 32 --ctrl0 8
"""
from __future__ import annotations

import argparse
import json
import os
try:  # Windows não tem o módulo POSIX `resource`: o pico de RAM sai como None
    import resource
except ImportError:
    resource = None
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import novo_sota as ns  # noqa: E402

#: Pontos de referência (Gu et al. 2026, Tabela S3).
GU_DIVSTEPS = {"qubits": 935, "toffoli": 4.0e6}
GU_EUCLIDES = {"qubits": 843, "toffoli": 2.1e7}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--validar", type=int, default=0,
                    help="nº de pontos aleatórios com c = 1 a simular (0 = sem validação)")
    ap.add_argument("--ctrl0", type=int, default=8, help="pontos aleatórios com c = 0")
    ap.add_argument("--semente", type=int, default=2610_22367)
    ap.add_argument("--saida", default=None, help="grava o JSON também neste arquivo")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    params = ns.load_params()
    plan = ns.DivstepsPlan.secp256k1()
    be = ns.backend("orcamentada")
    r = ns.count_point_add(1, be, plan)
    m = r["metrics"]
    fal = ns.failure_table(be, params["chosen"], plan)
    q, t = r["qubits"], m["toffoli"]
    out = {
        "qubits": q, "toffoli": t, "TQ": q * t, "toffoli_depth": m["toffoli_depth"],
        "mbu": m["measurements"], "zfix": m["phase_fixes"],
        "etapas": r["stats"],
        "plano": {"T": plan.T, "jstore": plan.jstore, "R": plan.R, "K": plan.K, "Wz": plan.Wz,
                  "soma_larguras": int(sum(a + b for a, b in zip(plan.Wfg[:plan.T],
                                                                 plan.Wv[:plan.T])))},
        "backend": repr(be),
        "falha_por_adicao": fal["uniao_por_adicao"],
        "falha_por_adicao_upper95": fal["uniao_por_adicao_upper95"],
        "dentro_do_orcamento_2e-4": fal["dentro_do_orcamento"],
        "domina_gu_divsteps": q <= GU_DIVSTEPS["qubits"] and t <= GU_DIVSTEPS["toffoli"],
        "TQ_menor_que_gu_divsteps": q * t < GU_DIVSTEPS["qubits"] * GU_DIVSTEPS["toffoli"],
        "checks": r["checks"],
        "segundos_contagem": r["segundos"],
    }
    if args.validar:
        v = ns.validation(be, plan, args.validar, args.ctrl0, args.semente, "orcamentada")
        out["validacao"] = {k: v[k] for k in (
            "casos", "sucessos", "falhas", "falhas_detectadas", "falhas_silenciosas",
            "falhas_previstas_pelo_modelo_de_caminhada", "segundos")}
    out["segundos_total"] = round(time.perf_counter() - t0, 1)
    out["pico_rss_mb"] = (round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
                          if resource else None)
    line = json.dumps(out, ensure_ascii=False)
    print(line, flush=True)
    if args.saida:
        with open(args.saida, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
    ok = all(v for k, v in r["checks"].items())
    if args.validar:
        ok = ok and out["validacao"]["falhas"] == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
