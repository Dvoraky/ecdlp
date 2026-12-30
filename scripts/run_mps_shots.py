"""Fases sob superposição: blocos D e M (divsteps, plano exato) no simulador MPS do Aer.

Mesmo protocolo de ``tests/test_divsteps.py::aer_zero_shots``: prepara uma superposição
aleatória ψ sobre todas as entradas válidas (x, y) ∈ [0, p)², aplica o bloco exportado em
``mode='dynamic'`` (MBU/ZFIX e ``and_u`` com medições no meio do circuito), depois o inverso
da permutação ideal e o inverso da preparação. Um bloco exato (fases incluídas) mede 0…0 em
todo shot. O controle negativo remove o ZFIX da chave cujo MBU age em Y[0].

Uma configuração por processo (rodar via ``scripts/py`` com limite de memória):

    MEM=3G PY=.venv/bin/python scripts/py scripts/run_mps_shots.py --p 5 --kind div \\
        --shots 32 --out resultados/mps_shots_pequenas.jsonl [--drop-zfix]

Cada execução acrescenta uma linha JSON em ``--out``.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np


def expected(kind, q, x, y, wstar=1):
    w = x if x else wstar
    return y * pow(w, -1, q) % q if kind == "div" else y * w % q


def run(q: int, kind: str, shots: int, drop_zfix: bool, seed_psi: int, seed_sim: int) -> dict:
    import qiskit
    import qiskit_aer
    from qiskit import QuantumCircuit, QuantumRegister, transpile
    from qiskit.circuit.library import StatePreparation, UnitaryGate

    from ecdlp_opt.core import AncillaPool, RevBuilder, op_key
    from ecdlp_opt.divsteps import inplace_div, inplace_mul_dv
    from ecdlp_opt.shor import make_aer_simulator

    blocks = {"div": inplace_div, "mul": inplace_mul_dv}
    t0 = time.perf_counter()
    n = q.bit_length()
    xr, yr = QuantumRegister(n, "x"), QuantumRegister(n, "y")
    X, Y = list(xr), list(yr)
    pool = AncillaPool()
    b = RevBuilder()
    blocks[kind](b, X, Y, q, pool)
    names = [nm for nm, _ in b.ops]
    n_mbu_keys = sum(nm.startswith("mbu:") for nm in names)
    n_zfix = sum(nm.startswith("zfix:") for nm in names)
    n_and_u = sum(nm == "and_u" for nm in names)
    dropped = None
    if drop_zfix:
        key = next(op_key(nm) for nm, qs in b.ops if nm.startswith("mbu:") and qs[0] is Y[0])
        b.ops = [op for op in b.ops if op[0] != f"zfix:{key}"]
        dropped = f"zfix:{key}"
    dyn = b.to_qiskit([xr, yr], pool, mode="dynamic")
    N = 1 << (2 * n)
    valid = [x + (y << n) for x in range(q) for y in range(q)]
    rng = np.random.default_rng(seed_psi)
    psi = np.zeros(N, complex)
    psi[valid] = rng.normal(size=len(valid)) + 1j * rng.normal(size=len(valid))
    psi /= np.linalg.norm(psi)
    perm = {x + (y << n): x + (expected(kind, q, x, y) << n) for x in range(q) for y in range(q)}
    images = set(perm.values())
    rest = iter(j for j in range(N) if j not in images)
    U = np.zeros((N, N))
    for i in range(N):
        U[perm[i] if i in perm else next(rest), i] = 1
    qc = QuantumCircuit(*dyn.qregs, *dyn.cregs)
    qc.append(StatePreparation(psi), X + Y)
    qc.compose(dyn, inplace=True)
    qc.append(UnitaryGate(U.T), X + Y)
    qc.append(StatePreparation(psi).inverse(), X + Y)
    qc.measure_all()
    t_build = time.perf_counter() - t0
    sim = make_aer_simulator("matrix_product_state")
    tqc = transpile(qc, sim, optimization_level=0)
    t1 = time.perf_counter()
    res = sim.run(tqc, shots=shots, seed_simulator=seed_sim).result()
    t_sim = time.perf_counter() - t1
    zero = sum(v for k, v in res.get_counts().items() if k.split()[0] == "0" * qc.num_qubits)
    return {
        "p": q, "n": n, "bloco": {"div": "D", "mul": "M"}[kind],
        "controle_negativo": drop_zfix, "zfix_removido": dropped,
        "qubits": qc.num_qubits, "ops_bloco": len(names), "pares_mbu_zfix": n_mbu_keys,
        "zfix_no_bloco": n_zfix, "and_u_medidos": n_and_u,
        "portas_circuito_dinamico": dyn.size(), "portas_transpilado": tqc.size(),
        "shots": shots, "shots_zero": zero,
        "seed_psi": seed_psi, "seed_simulator": seed_sim,
        "s_construcao": round(t_build, 3), "s_simulacao": round(t_sim, 3),
        "s_total": round(time.perf_counter() - t0, 3),
        "pico_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__,
        "python": platform.python_version(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--kind", choices=["div", "mul"], required=True)
    ap.add_argument("--shots", type=int, default=48)
    ap.add_argument("--drop-zfix", action="store_true")
    ap.add_argument("--seed-psi", type=int, default=7)
    ap.add_argument("--seed-sim", type=int, default=11)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = run(a.p, a.kind, a.shots, a.drop_zfix, a.seed_psi, a.seed_sim)
    r["gerado_em"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with a.out.open("a") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
