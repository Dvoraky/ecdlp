"""Simulador clássico *bit-sliced* para redes Toffoli.

Cada qubit é representado por um inteiro Python cujo bit ``j`` é o valor do qubit no
caso de teste ``j``.  Uma única passada pelo circuito simula simultaneamente milhares de
entradas da base computacional (ex.: todas as 2^k entradas de um bloco pequeno), o que
permite testes exaustivos rápidos de circuitos com centenas de qubits.

Também simula ``QuantumCircuit`` arbitrários do Qiskit compostos de portas da família
X (``x, cx, ccx, mcx``, portas controladas genéricas cuja base é X/SWAP, ``swap, cswap``
e portas customizadas com ``definition``).  Portas controladas genéricas (``.control()``)
são expandidas *propagando os controles* para a definição da porta-base, ou seja,
simula-se a semântica pretendida pelo autor do circuito e não a decomposição Clifford+T
que o Qiskit gera internamente.
"""
from __future__ import annotations

from typing import Iterable, Sequence

from qiskit import QuantumCircuit
from qiskit.circuit import ControlledGate, Qubit

# Formato interno de operação: (kind, ctrls, targets)
#   kind = 'mcx'    -> targets = (t,)      t ^= AND(ctrls)
#   kind = 'mcswap' -> targets = (a, b)    swap(a,b) se AND(ctrls)
#   kind = 'reset'  -> targets = (t,)      t <- 0 (``mbu:<chave>`` do RevBuilder; ctrls = ())
#   ctrls = tuple de (indice, estado)
# ``zfix:<chave>`` (correção de fase) não altera o estado clássico: não gera FlatOp.
FlatOp = tuple[str, tuple[tuple[int, int], ...], tuple[int, ...]]

_X_NAMES = {"x", "cx", "ccx", "and_c", "and_u"}


# ---------------------------------------------------------------------------
# Achatamento
# ---------------------------------------------------------------------------
def flatten_builder_ops(ops, index: dict[Qubit, int]) -> list[FlatOp]:
    """Converte ops de :class:`~ecdlp_opt.core.RevBuilder` para o formato interno.

    ``mbu:<chave>`` (medição na base X + reset) vira ``('reset', (), (t,))`` e
    ``zfix:<chave>`` é omitido (no-op clássico).  Este modelo NÃO confere a consistência
    das chaves nem dos ANDs (use ``shor.simulate_checked`` ou ``stream.StreamSimBuilder``).
    """
    out: list[FlatOp] = []
    for name, qs in ops:
        ii = tuple(index[q] for q in qs)
        if name == "x":
            out.append(("mcx", (), ii))
        elif name == "cx":
            out.append(("mcx", ((ii[0], 1),), (ii[1],)))
        elif name in ("ccx", "and_c", "and_u"):
            out.append(("mcx", ((ii[0], 1), (ii[1], 1)), (ii[2],)))
        elif name == "swap":
            out.append(("mcswap", (), ii))
        elif name == "cswap":
            out.append(("mcswap", ((ii[0], 1),), ii[1:]))
        elif name.startswith("mbu:"):
            out.append(("reset", (), ii))
        elif name.startswith("zfix:"):
            continue
        else:
            raise ValueError(f"porta desconhecida {name}")
    return out


def _ctrl_bits(op: ControlledGate) -> list[int]:
    k = op.num_ctrl_qubits
    st = op.ctrl_state
    return [(st >> i) & 1 for i in range(k)]


def flatten_circuit(qc: QuantumCircuit, index: dict[Qubit, int] | None = None,
                    extra: tuple[tuple[int, int], ...] = (),
                    out: list[FlatOp] | None = None,
                    qubit_map: Sequence[int] | None = None) -> list[FlatOp]:
    """Achata um ``QuantumCircuit`` em operações mcx/mcswap, propagando controles."""
    if out is None:
        out = []
    if qubit_map is None:
        if index is None:
            index = {q: i for i, q in enumerate(qc.qubits)}
        qubit_map = [index[q] for q in qc.qubits]
    loc = {q: qubit_map[i] for i, q in enumerate(qc.qubits)}
    for inst in qc.data:
        op = inst.operation
        qs = [loc[q] for q in inst.qubits]
        _flatten_op(op, qs, extra, out)
    return out


def _flatten_op(op, qs: list[int], extra, out: list[FlatOp]) -> None:
    name = op.name
    if name in ("barrier", "delay"):
        return
    if name == "id":
        return
    if name == "x":
        out.append(("mcx", tuple(extra), (qs[0],)))
        return
    if name == "swap":
        out.append(("mcswap", tuple(extra), (qs[0], qs[1])))
        return
    if name in ("and_c", "and_u"):
        out.append(("mcx", tuple(extra) + ((qs[0], 1), (qs[1], 1)), (qs[2],)))
        return
    if isinstance(op, ControlledGate):
        k = op.num_ctrl_qubits
        cbits = _ctrl_bits(op)
        ctrls = tuple(extra) + tuple((qs[i], cbits[i]) for i in range(k))
        base = op.base_gate
        _flatten_op(base, qs[k:], ctrls, out)
        return
    if op.definition is None:
        raise ValueError(f"porta não-clássica ou sem definição: {name}")
    sub = op.definition
    flatten_circuit(sub, extra=extra, out=out, qubit_map=qs)


# ---------------------------------------------------------------------------
# Simulação
# ---------------------------------------------------------------------------
class SimResult:
    def __init__(self, state: list[int], index: dict[Qubit, int], batch: int):
        self.state = state
        self.index = index
        self.batch = batch
        self.mask = (1 << batch) - 1

    def read(self, reg: Sequence[Qubit]) -> list[int]:
        """Valor inteiro (little-endian) de ``reg`` em cada caso de teste."""
        cols = [self.state[self.index[q]] for q in reg]
        vals = []
        for j in range(self.batch):
            v = 0
            for i, c in enumerate(cols):
                if (c >> j) & 1:
                    v |= 1 << i
            vals.append(v)
        return vals

    def read_bit(self, q: Qubit) -> list[int]:
        c = self.state[self.index[q]]
        return [(c >> j) & 1 for j in range(self.batch)]

    def dirty_cases(self, qubits: Iterable[Qubit]) -> list[int]:
        """Casos de teste em que algum dos ``qubits`` NÃO terminou em |0>."""
        acc = 0
        for q in qubits:
            acc |= self.state[self.index[q]]
        return [j for j in range(self.batch) if (acc >> j) & 1]


def _pack(values: Sequence[int], nbits: int) -> list[int]:
    cols = [0] * nbits
    for j, v in enumerate(values):
        if v < 0 or v >> nbits:
            raise ValueError(f"valor {v} não cabe em {nbits} bits")
        i = 0
        while v:
            if v & 1:
                cols[i] |= 1 << j
            v >>= 1
            i += 1
    return cols


def run_flat(flat: Sequence[FlatOp], nqubits: int, batch: int,
             init: dict[int, int] | None = None) -> list[int]:
    mask = (1 << batch) - 1
    s = [0] * nqubits
    if init:
        for i, v in init.items():
            s[i] = v & mask
    for kind, ctrls, tg in flat:
        if kind == "mcx":
            t = tg[0]
            nc = len(ctrls)
            if nc == 0:
                s[t] ^= mask
            elif nc == 1:
                c, v = ctrls[0]
                s[t] ^= s[c] if v else (~s[c] & mask)
            elif nc == 2 and ctrls[0][1] and ctrls[1][1]:
                s[t] ^= s[ctrls[0][0]] & s[ctrls[1][0]]
            else:
                cond = mask
                for c, v in ctrls:
                    cond &= s[c] if v else ~s[c]
                s[t] ^= cond & mask
        elif kind == "mcswap":
            a, b = tg
            cond = mask
            for c, v in ctrls:
                cond &= s[c] if v else ~s[c]
            d = (s[a] ^ s[b]) & cond & mask
            s[a] ^= d
            s[b] ^= d
        elif kind == "reset":
            s[tg[0]] = 0
        else:
            raise ValueError(f"operação interna desconhecida {kind}")
    return s


def simulate(ops_or_circuit, qubits: Sequence[Qubit] | None = None,
             inputs: Sequence[tuple[Sequence[Qubit], Sequence[int]]] = (),
             batch: int | None = None) -> SimResult:
    """Simula ops de ``RevBuilder`` (ou um ``QuantumCircuit``) sobre um lote de entradas.

    ``inputs``: lista de pares (registrador, lista de valores por caso).  Qubits não
    listados começam em 0.  ``qubits``: universo de qubits (obrigatório para ops de
    ``RevBuilder``; para ``QuantumCircuit`` usa ``qc.qubits``).
    """
    if isinstance(ops_or_circuit, QuantumCircuit):
        qc = ops_or_circuit
        qubits = list(qc.qubits)
        index = {q: i for i, q in enumerate(qubits)}
        flat = flatten_circuit(qc, index)
    else:
        if qubits is None:
            raise ValueError("forneça o universo de qubits")
        qubits = list(qubits)
        index = {q: i for i, q in enumerate(qubits)}
        ops = ops_or_circuit.ops if hasattr(ops_or_circuit, "ops") else ops_or_circuit
        flat = flatten_builder_ops(ops, index)
    if batch is None:
        batch = max((len(v) for _, v in inputs), default=1)
    init: dict[int, int] = {}
    for reg, vals in inputs:
        if len(vals) != batch:
            raise ValueError("todas as listas de entrada devem ter o tamanho do lote")
        for q, col in zip(reg, _pack(vals, len(reg))):
            init[index[q]] = init.get(index[q], 0) ^ col
    state = run_flat(flat, len(qubits), batch, init)
    return SimResult(state, index, batch)
