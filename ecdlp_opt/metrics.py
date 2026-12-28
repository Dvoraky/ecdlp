"""Métricas de recursos: qubits, contagem de Toffolis, profundidade Toffoli e profundidade total.

Definições (usadas em todo o relatório):

* **Toffolis**: ``ccx``, ``cswap`` (1 Toffoli + 2 CX) e ``and_c`` contam 1;
  ``and_u`` (descomputação por medição) conta 0.  Uma ``mcx`` com m controles conta
  ``2m-3`` Toffolis (m >= 3; escada de Nielsen–Chuang com m-2 ancillas limpas), 1 se
  m = 2 e 0 se m <= 1.  Uma ``swap`` com m controles conta como ``mcx`` com m+1
  controles.  Para o código original isso dá uma contagem *Toffoli-equivalente*
  (limite inferior otimista: supõe ancillas limpas disponíveis para as mcx).
* **Profundidade Toffoli**: caminho crítico (ASAP) em que cada porta pesa a sua
  contagem Toffoli (portas Clifford pesam 0 mas propagam dependências).
* **Profundidade total**: caminho crítico com peso 1 por porta primitiva da rede
  (x, cx, ccx, swap, cswap, mcx...).
* **Medições com chave** (``mbu:<chave>``/``zfix:<chave>`` do ``RevBuilder``): 0 Toffoli;
  entram na profundidade total como portas de 1 qubit (peso 1; peso 0 na profundidade
  Toffoli) e são contadas em ``measurements`` (nº de ``mbu``) e ``phase_fixes`` (nº de
  ``zfix``); em ``gate_counts`` aparecem agregadas sob ``'mbu'`` e ``'zfix'``.  As
  descomputações ``and_u`` (também medidas no modo dinâmico) continuam só em
  ``gate_counts['and_u']``.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Qubit

from .core import op_kind
from .revsim import FlatOp, flatten_builder_ops, flatten_circuit


def toffoli_cost_mcx(m: int) -> int:
    if m <= 1:
        return 0
    if m == 2:
        return 1
    return 2 * m - 3


def _builder_metrics(ops, qubits: Sequence[Qubit]) -> dict:
    index = {q: i for i, q in enumerate(qubits)}
    names = Counter(op_kind(nm) for nm, _ in ops)
    tof_w = {"ccx": 1, "cswap": 1, "and_c": 1, "and_u": 0}
    toffoli = sum(names[k] * w for k, w in tof_w.items())
    t_tof = [0] * len(qubits)
    t_all = [0] * len(qubits)
    for nm, qs in ops:
        ii = [index[q] for q in qs]
        w = tof_w.get(nm, 0)
        m1 = max(t_tof[i] for i in ii) + w
        m2 = max(t_all[i] for i in ii) + 1
        for i in ii:
            t_tof[i] = m1
            t_all[i] = m2
    return {
        "qubits": len(qubits),
        "toffoli": toffoli,
        "toffoli_unitary": toffoli + names["and_u"],
        "toffoli_depth": max(t_tof, default=0),
        "depth": max(t_all, default=0),
        "gates": sum(names.values()),
        "gate_counts": dict(names),
        "cx_like": names["cx"] + 3 * names["swap"] + 2 * names["cswap"],
        "measurements": names["mbu"],
        "phase_fixes": names["zfix"],
    }


def builder_metrics(builder, qubits: Sequence[Qubit]) -> dict:
    """Métricas de um :class:`~ecdlp_opt.core.RevBuilder` sobre o universo ``qubits``.

    Chaves: ``qubits`` (= ``len(qubits)``), ``toffoli``, ``toffoli_unitary`` (and_u como
    CCX), ``toffoli_depth``, ``depth``, ``gates``, ``gate_counts``, ``cx_like``,
    ``measurements`` (mbu) e ``phase_fixes`` (zfix).  Para circuitos grandes demais para
    guardar a lista de portas use ``stream.CountingBuilder`` (mesmas definições); um
    ``CountingBuilder`` passado aqui devolve ``builder.metrics(qubits)``.  Outros
    construtores *streaming* (sem portas gravadas) levantam ``ValueError``.
    """
    if getattr(builder, "streaming", False):
        if hasattr(builder, "metrics"):
            return builder.metrics(qubits)
        raise ValueError("construtor streaming sem contagem: use stream.CountingBuilder")
    ops = builder.ops if hasattr(builder, "ops") else builder
    return _builder_metrics(ops, qubits)


def flat_metrics(flat: Sequence[FlatOp], nqubits: int) -> dict:
    """Métricas de uma lista achatada mcx/mcswap (ex.: código original)."""
    hist: Counter = Counter()
    toffoli = 0
    t_tof = [0] * nqubits
    t_all = [0] * nqubits
    for kind, ctrls, tg in flat:
        m = len(ctrls) + (1 if kind == "mcswap" else 0)
        hist[(kind, len(ctrls))] += 1
        w = toffoli_cost_mcx(m)
        toffoli += w
        ii = [c for c, _ in ctrls] + list(tg)
        m1 = max(t_tof[i] for i in ii) + w
        m2 = max(t_all[i] for i in ii) + 1
        for i in ii:
            t_tof[i] = m1
            t_all[i] = m2
    return {
        "qubits": nqubits,
        "toffoli": toffoli,
        "toffoli_depth": max(t_tof, default=0),
        "depth": max(t_all, default=0),
        "gates": len(flat),
        "histogram": {f"{k}[{c}]": v for (k, c), v in sorted(hist.items())},
    }


def circuit_toffoli_metrics(qc: QuantumCircuit) -> dict:
    """Métricas Toffoli-equivalentes de um ``QuantumCircuit`` (propagando controles)."""
    flat = flatten_circuit(qc)
    return flat_metrics(flat, qc.num_qubits)


def transpiled_metrics(qc: QuantumCircuit, basis=("u", "cx"), optimization_level: int = 1,
                       **kw) -> dict:
    """Métricas após ``transpile`` para a base {u, cx} (mesmo critério do notebook original)."""
    tq = transpile(qc, basis_gates=list(basis), optimization_level=optimization_level, **kw)
    ops = dict(tq.count_ops())
    return {"size": tq.size(), "depth": tq.depth(), "cx": ops.get("cx", 0),
            "count_ops": ops}
