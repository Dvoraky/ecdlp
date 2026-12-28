# -*- coding: utf-8 -*-
"""Testes do simulador clássico de estados de base (pytest)."""
import cmath
import math
import random

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.circuit.library import (
    CDKMRippleCarryAdder, DraperQFTAdder, HRSCumulativeMultiplier, MCXGate, UnitaryGate, XGate,
)
from qiskit.quantum_info import Statevector

from simulador_classico import (
    InstrucaoNaoSuportada, SimuladorClassico, SuperposicaoError, simular,
)


# ---------------------------------------------------------------- utilidades
def referencia_statevector(qc, j):
    """(saida, fase) pelo vetor de estado; exige que a saída seja estado de base."""
    sv = Statevector.from_int(j, 2 ** qc.num_qubits).evolve(qc).data
    nz = np.flatnonzero(np.abs(sv) > 1e-9)
    assert len(nz) == 1, "a referência não é um estado de base"
    return int(nz[0]), cmath.phase(sv[nz[0]])


def porta_aleatoria(qc, rng, qubits, profundidade=0, anotadas=True):
    n = len(qubits)
    pool = ["x", "cx", "ccx", "swap", "cswap", "mcx", "y", "z", "s", "t", "sdg", "tdg", "cz", "cp", "p",
            "rz", "ccz", "rxpi", "rypi", "cy", "crz", "cu", "rccx", "gphase", "id", "unit"]
    if profundidade == 0:
        pool.append("barrier")  # barrier não pode entrar em to_gate()
    if profundidade < 2 and n >= 3:
        pool += ["sub", "sub_ctrl", "sub_inv", "hzh"] * 2
        if anotadas:  # Gate.control() do Qiskit não desenrola AnnotatedOperation aninhada
            pool += ["anot_ctrl", "anot_inv", "anot_pow"] * 2
    while True:
        g = rng.choice(pool)
        k = {"x": 1, "y": 1, "z": 1, "s": 1, "t": 1, "sdg": 1, "tdg": 1, "p": 1, "rz": 1, "rxpi": 1, "rypi": 1,
             "id": 1, "hzh": 1, "gphase": 0, "barrier": 0,
             "cx": 2, "swap": 2, "cz": 2, "cp": 2, "cy": 2, "crz": 2, "cu": 2, "unit": 2,
             "ccx": 3, "cswap": 3, "ccz": 3, "rccx": 3}.get(g)
        if g == "mcx":
            k = rng.randint(2, min(n, 5))
        if g in ("sub", "sub_inv", "anot_inv", "anot_pow"):
            k = rng.randint(2, min(n, 4))
        if g in ("sub_ctrl", "anot_ctrl"):
            k = rng.randint(3, min(n, 5))
        if k <= n:
            break
    q = rng.sample(qubits, k)
    th = rng.uniform(-3, 3)
    if g == "x": qc.x(q[0])
    elif g == "y": qc.y(q[0])
    elif g == "z": qc.z(q[0])
    elif g == "s": qc.s(q[0])
    elif g == "t": qc.t(q[0])
    elif g == "sdg": qc.sdg(q[0])
    elif g == "tdg": qc.tdg(q[0])
    elif g == "p": qc.p(th, q[0])
    elif g == "rz": qc.rz(th, q[0])
    elif g == "rxpi": qc.rx(math.pi, q[0])
    elif g == "rypi": qc.ry(-math.pi, q[0])
    elif g == "id": qc.id(q[0])
    elif g == "gphase": qc.global_phase += th
    elif g == "barrier": qc.barrier()
    elif g == "cx": qc.cx(*q)
    elif g == "swap": qc.swap(*q)
    elif g == "cz": qc.cz(*q)
    elif g == "cp": qc.cp(th, *q)
    elif g == "cy": qc.cy(*q)
    elif g == "crz": qc.crz(th, *q)
    elif g == "cu": qc.cu(math.pi, th, 0.3, 0.7, *q)
    elif g == "unit":
        perm = list(range(4)); rng.shuffle(perm)
        u = np.zeros((4, 4), complex)
        for a, b in enumerate(perm):
            u[b, a] = cmath.exp(1j * rng.uniform(-3, 3))
        qc.append(UnitaryGate(u), q)
    elif g == "ccx": qc.ccx(*q)
    elif g == "cswap": qc.cswap(*q)
    elif g == "ccz": qc.ccz(*q)
    elif g == "rccx": qc.rccx(*q)
    elif g == "mcx":
        qc.append(MCXGate(k - 1, ctrl_state=rng.randrange(2 ** (k - 1))), q)
    elif g == "hzh":  # definição passa por superposição, efeito total é X
        sub = QuantumCircuit(1, name="hzh"); sub.h(0); sub.z(0); sub.h(0)
        qc.append(sub.to_gate(), q)
    else:
        kk = k - 1 if g in ("sub_ctrl", "anot_ctrl") else k
        sub = QuantumCircuit(kk, name=f"sub{profundidade}")
        sub.global_phase = rng.uniform(-1, 1)
        for _ in range(rng.randint(1, 6)):
            porta_aleatoria(sub, rng, list(range(kk)), profundidade + 1, anotadas and g != "sub_ctrl")
        gate = sub.to_gate()
        if g == "sub": qc.append(gate, q)
        elif g == "sub_inv": qc.append(gate.inverse(), q)
        elif g == "sub_ctrl": qc.append(gate.control(1, ctrl_state=rng.randrange(2)), q)
        elif g == "anot_ctrl": qc.append(gate.control(1, annotated=True), q)
        elif g == "anot_inv": qc.append(gate.inverse(annotated=True), q)
        elif g == "anot_pow": qc.append(gate.power(rng.choice([2, 3, -1, -2]), annotated=True), q)


# ------------------------------------------------- validação contra Statevector
@pytest.mark.parametrize("semente", range(300))
def test_aleatorio_contra_statevector(semente):
    rng = random.Random(semente)
    n = rng.randint(3, 8)
    qc = QuantumCircuit(n)
    for _ in range(rng.randint(5, 40)):
        porta_aleatoria(qc, rng, list(range(n)))
    sim = SimuladorClassico(qc)
    for j in {0, 2 ** n - 1, *(rng.randrange(2 ** n) for _ in range(4))}:
        r = sim.executar(j)
        saida, fase = referencia_statevector(qc, j)
        assert r.inteiro() == saida
        assert abs(cmath.exp(1j * r.fase) - cmath.exp(1j * fase)) < 1e-7


# ---------------------------------------------------- aritmética em larga escala
def test_somador_cdkm_2000_qubits():
    n = 999
    qc = CDKMRippleCarryAdder(n, kind="full")
    assert qc.num_qubits == 2000
    sim = SimuladorClassico(qc)
    rng = random.Random(1)
    casos = [(0, 0, 0), (2 ** n - 1, 2 ** n - 1, 1), (2 ** n - 1, 1, 0)]
    casos += [(rng.getrandbits(n), rng.getrandbits(n), rng.getrandbits(1)) for _ in range(5)]
    for a, b, cin in casos:
        r = sim.executar({"a": a, "b": b, "cin": cin})
        total = a + b + cin
        assert r.registrador("a") == a and r.registrador("cin") == cin
        assert r.registrador("b") | (r.registrador("cout") << n) == total
        assert r.fase == 0.0
        assert r.bits.shape == (2000,) and r.bits.dtype == np.uint8


@pytest.mark.parametrize("n", [4, 16, 64])
def test_multiplicador_hrs(n):
    qc = HRSCumulativeMultiplier(n)
    sim = SimuladorClassico(qc)
    rng = random.Random(n)
    for _ in range(3):
        a, b = rng.getrandbits(n), rng.getrandbits(n)
        r = sim.executar({"a": a, "b": b})
        assert r.registrador("out") == a * b
        assert r.registrador("a") == a and r.registrador("b") == b


def test_circuito_plano_grande_contra_referencia_independente():
    n, portas = 2000, 100_000
    rng = random.Random(7)
    qc = QuantumCircuit(n)
    for _ in range(portas):
        t = rng.random()
        if t < 0.2: qc.x(rng.randrange(n))
        elif t < 0.6: qc.cx(*rng.sample(range(n), 2))
        else: qc.ccx(*rng.sample(range(n), 3))
    entrada = [rng.getrandbits(1) for _ in range(n)]
    ref = list(entrada)
    for inst in qc.data:  # referência escrita de forma independente
        q = [qc.find_bit(x).index for x in inst.qubits]
        if all(ref[c] for c in q[:-1]):
            ref[q[-1]] ^= 1
    r = SimuladorClassico(qc).executar(entrada)
    assert r.bits.tolist() == ref
    assert sum(r.contagem.values()) == portas and r.contagem == dict(qc.count_ops())


# --------------------------------------------------------------- superposição
def test_h_levanta_erro_com_caminho():
    sub = QuantumCircuit(2, name="interno"); sub.cx(0, 1); sub.h(1)
    qc = QuantumCircuit(3); qc.x(0); qc.append(sub.to_instruction(), [2, 1])
    with pytest.raises(SuperposicaoError) as e:
        simular(qc, max_qubits_matriz=0)
    assert e.value.nome == "h" and e.value.qubits == [1]
    assert e.value.caminho == [(1, "interno"), (1, "h")]


def test_somador_qft_e_rejeitado():
    with pytest.raises(SuperposicaoError):
        simular(DraperQFTAdder(20), 5)


def test_controlada_com_controle_desligado_e_identidade():
    qc = QuantumCircuit(2); qc.ch(0, 1)
    assert simular(qc, "10").tolist() == [0, 1]
    with pytest.raises(SuperposicaoError):
        simular(qc, "01")


def test_definicao_com_superposicao_cai_para_matriz():
    sub = QuantumCircuit(1, name="hzh"); sub.h(0); sub.z(0); sub.h(0)
    qc = QuantumCircuit(2); qc.append(sub.to_gate(), [1]); qc.append(sub.to_gate().control(1), [1, 0])
    r = SimuladorClassico(qc).executar(0)
    assert r.bits.tolist() == [1, 1] and r.contagem == {"hzh": 1, "chzh": 1}


# ------------------------------------------------------- portas com auxiliares
def test_mcx_com_estado_de_controle_e_sem_auxiliar():
    for st in range(8):
        qc = QuantumCircuit(4); qc.append(MCXGate(3, ctrl_state=st), [0, 1, 2, 3])
        for j in range(16):
            esperado = j ^ (8 if (j & 7) == st else 0)
            assert SimuladorClassico(qc).executar(j).inteiro() == esperado


def test_porta_controlada_grande_composta():
    n = 40
    somador = CDKMRippleCarryAdder(n, kind="fixed").to_gate()
    qc = QuantumCircuit(1 + somador.num_qubits)
    qc.append(somador.control(1), range(qc.num_qubits))
    a, b = 2 ** n - 3, 12345
    for c in (0, 1):
        ent = c | (a << 1) | (b << (1 + n))
        r = simular(qc, ent)
        saida = int("".join(map(str, r[::-1])), 2)
        assert (saida >> (1 + n)) & (2 ** n - 1) == (b + c * a) % 2 ** n


# ------------------------------------------- medida, reset e fluxo de controle
def test_measure_reset_if_else():
    q = QuantumRegister(3, "q"); c = ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c)
    qc.measure(0, 0)
    with qc.if_test((c[0], 1)) as senao:
        qc.x(1)
    with senao:
        qc.x(2)
    qc.reset(0); qc.measure(1, 1)
    r = SimuladorClassico(qc).executar("001")
    assert r.bitstring() == "010" and r.bitstring_classica() == "11" and r.registrador_classico("c") == 3
    r = SimuladorClassico(qc).executar("000")
    assert r.bitstring() == "100" and r.bitstring_classica() == "00"


def test_for_while_switch_expr():
    from qiskit.circuit.classical import expr
    q = QuantumRegister(6, "q"); c = ClassicalRegister(3, "c")
    qc = QuantumCircuit(q, c)
    th = Parameter("i")
    with qc.for_loop(range(3), th) as i:      # corpo parametrizado: rx(i*pi) alterna identidade/flip
        qc.rx(i * 2 * math.pi, 0)
        qc.x(1)
    qc.measure([1, 2, 3], [0, 1, 2])          # c = 0b001 + bits de entrada
    with qc.switch(c) as caso:
        with caso(1): qc.x(4)
        with caso(caso.DEFAULT): qc.x(5)
    with qc.while_loop(expr.logic_and(expr.equal(c, 1), expr.lift(c[0]))):
        qc.x(1); qc.measure(1, 0)             # zera c[0] e sai
    r = SimuladorClassico(qc).executar(0)
    assert r.bitstring() == "010000" and r.bitstring_classica() == "000"
    r = SimuladorClassico(qc).executar({2: 1})
    assert r.bits.tolist() == [0, 1, 1, 0, 0, 1]


def test_initialize_e_prepare_state():
    qc = QuantumCircuit(4); qc.x([0, 1, 2, 3]); qc.initialize("10", [0, 1]); qc.reset(2); qc.prepare_state(1, [2])
    assert simular(qc).tolist() == [0, 1, 1, 1]


# --------------------------------------------------------- formatos de entrada
def test_formatos_de_entrada_equivalentes():
    a = QuantumRegister(3, "a"); b = QuantumRegister(2, "b")
    qc = QuantumCircuit(a, b); qc.cx(a[0], b[1])
    sim = SimuladorClassico(qc)
    esperado = [1, 0, 1, 1, 1]
    for ent in (0b01101, "01 101", [1, 0, 1, 1, 0], np.array([1, 0, 1, 1, 0]), {"a": 5, "b": 1},
                {a: [1, 0, 1], b[0]: 1}, {0: 1, 2: 1, 3: 1}):
        assert sim.simular(ent).tolist() == esperado
    assert sim.executar(0b01101).registradores() == {"a": 5, "b": 3}
    for ruim in (32, -1, "0101", [1, 0, 2, 0, 0], {"a": 8}, {"z": 1}):
        with pytest.raises((ValueError, KeyError)):
            sim.simular(ruim)


def test_parametro_livre_e_instrucao_opaca():
    qc = QuantumCircuit(1); qc.rx(Parameter("t"), 0)
    with pytest.raises(ValueError):
        SimuladorClassico(qc)
    from qiskit.circuit import Instruction
    qc = QuantumCircuit(12); qc.append(Instruction("opaca", 12, 0, []), range(12))
    with pytest.raises(InstrucaoNaoSuportada):
        SimuladorClassico(qc)
