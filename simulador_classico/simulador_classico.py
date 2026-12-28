# -*- coding: utf-8 -*-
"""
simulador_classico.py
=====================

Simulador clássico de ESTADOS DE BASE para circuitos do Qiskit.

Recebe um ``QuantumCircuit`` qualquer e UMA entrada (uma cadeia de bits) e
devolve a cadeia de bits de saída.  Não há vetor de estado: a memória é de
1 byte por qubit e o tempo é linear no número de portas, de modo que
circuitos com milhares de qubits são simulados sem dificuldade.

Regra geral de aceitação
------------------------
Uma instrução é aceita se, PARA O ESTADO DE BASE ATUAL, ela produz outro
estado de base (possivelmente com uma fase).  Isso cobre:

* portas de permutação: x, cx, ccx, mcx (qualquer ``ctrl_state``), swap,
  cswap, y, ...;
* portas diagonais (z, s, t, p, rz, cz, cp, ccz, ...): não mudam os bits,
  só a fase, que é acumulada em ``resultado.fase``;
* portas controladas cujo controle NÃO está satisfeito (por exemplo ``ch``
  com controle 0): identidade;
* portas compostas (``to_gate``, ``to_instruction``, biblioteca): são
  expandidas recursivamente por ``definition``;
* qualquer porta pequena cuja matriz, na coluna da entrada atual, tenha uma
  única amplitude não nula (por exemplo ``rx(pi)`` ou um ``UnitaryGate`` de
  permutação);
* measure (copia o bit para o clbit), reset, barrier, delay, id;
* fluxo de controle clássico: if_else, while_loop, for_loop, switch_case, box.

Se uma instrução levaria o estado de base a uma superposição (``h`` etc.),
é levantada ``SuperposicaoError`` com o caminho até a instrução.

Convenção de bits
-----------------
``bits[i]`` é o valor do qubit de índice ``i`` em ``circuito.qubits`` (a mesma
ordem little-endian do Qiskit).  Em cadeias de caracteres, o qubit 0 fica à
DIREITA, como nas chaves de ``counts`` e em ``Statevector.from_label``.

Uso
---
>>> bits = simular(circuito, entrada)              # numpy.ndarray de 0/1
>>> sim = SimuladorClassico(circuito)              # compila uma vez
>>> r = sim.executar({"a": 12345, "b": 678})       # várias entradas
>>> r.bits, r.registrador("b"), r.fase, r.contagem
"""
from __future__ import annotations

import math
import operator
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from qiskit.circuit import (
    CASE_DEFAULT,
    AnnotatedOperation,
    BoxOp,
    BreakLoopOp,
    ClassicalRegister,
    Clbit,
    ContinueLoopOp,
    ControlFlowOp,
    ControlledGate,
    ControlModifier,
    ForLoopOp,
    IfElseOp,
    InverseModifier,
    PowerModifier,
    QuantumCircuit,
    QuantumRegister,
    Qubit,
    SwitchCaseOp,
    WhileLoopOp,
)
from qiskit.circuit.classical import expr
from qiskit.circuit.library import SwapGate, UnitaryGate, XGate
from qiskit.quantum_info import Operator

__all__ = [
    "simular",
    "SimuladorClassico",
    "ResultadoSimulacao",
    "SuperposicaoError",
    "InstrucaoNaoSuportada",
]


# --------------------------------------------------------------------------
# Exceções
# --------------------------------------------------------------------------
class SuperposicaoError(RuntimeError):
    """A instrução levaria o estado de base atual a uma superposição."""

    def __init__(self, nome, qubits, entrada_local):
        self.nome = nome
        self.qubits = list(qubits)
        self.entrada_local = entrada_local
        self.caminho = []  # [(indice_em_data, nome), ...] do nível externo ao interno
        super().__init__(nome)

    def __str__(self):
        rota = " -> ".join(f"[{i}] {n!r}" for i, n in self.caminho) or "?"
        k = len(self.qubits)
        return (
            f"a instrução {self.nome!r} nos qubits {self.qubits} levaria o estado de base "
            f"|{self.entrada_local:0{k}b}> (bits locais, qubit 0 à direita) a uma superposição; "
            f"este simulador só propaga estados de base. Caminho (índice em .data, nome): {rota}"
        )


class InstrucaoNaoSuportada(NotImplementedError):
    """Instrução sem definição, sem matriz e sem regra clássica conhecida."""


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


# --------------------------------------------------------------------------
# Programa compilado
# --------------------------------------------------------------------------
# Folhas (contadas em ``contagem``): códigos < _NOP.
_X, _CX, _CCX, _MCX, _SWAP, _CSWAP, _MAT, _CTRL, _MED, _RST = range(10)
_NOP, _CALL, _FASE, _FLUXO, _BREAK, _CONT = range(10, 16)
_SEMPRE_SEGURO = {_X, _CX, _CCX, _MCX, _SWAP, _CSWAP, _MED, _RST, _NOP, _FASE}
_IGNORADAS = frozenset({"barrier", "delay", "id"})


class _Prog:
    """Lista de instruções em índices locais + fase global do circuito."""

    __slots__ = ("ins", "fase", "seguro")

    def __init__(self, ins, fase):
        self.ins = ins
        self.fase = fase
        self.seguro = all(_seguro(i) for i in ins)


class _Matriz:
    """Porta pequena tratada pela coluna da matriz (calculada sob demanda)."""

    __slots__ = ("op", "nome", "mat", "tab", "total")

    def __init__(self, op, nome):
        self.op = op
        self.nome = nome
        self.mat = None
        self.tab = {}       # entrada local -> (saida local, fase) | False (superposição)
        self.total = False  # True se TODAS as colunas são de estado de base

    def _matriz(self):
        if self.mat is None:
            try:
                m = self.op.to_matrix()
            except Exception:
                try:
                    m = Operator(self.op).data
                except Exception as exc:
                    raise InstrucaoNaoSuportada(
                        f"não foi possível obter a matriz da instrução {self.nome!r}: {exc}"
                    ) from exc
            self.mat = np.asarray(m, dtype=complex)
        return self.mat

    def resolver(self, j, tol):
        col = self._matriz()[:, j]
        mod = np.abs(col)
        nz = np.flatnonzero(mod > tol)
        if len(nz) == 1 and abs(mod[nz[0]] - 1.0) <= tol:
            f = float(np.angle(col[nz[0]]))
            r = (int(nz[0]), 0.0 if abs(f) <= tol else f)
        else:
            r = False
        self.tab[j] = r
        return r

    def resolver_tudo(self, tol):
        dim = self._matriz().shape[0]
        self.total = all(self.resolver(j, tol) is not False for j in range(dim))


class _Composta:
    """Porta com ``definition``; pode cair para a matriz se a definição falhar."""

    __slots__ = ("op", "nome", "prog", "matriz", "pode_matriz")

    def __init__(self, op, nome, prog, pode_matriz):
        self.op = op
        self.nome = nome
        self.prog = prog
        self.matriz = None
        self.pode_matriz = pode_matriz


def _seguro(ins):
    """True se a instrução compilada nunca pode levantar SuperposicaoError."""
    k = ins[0]
    if k in _SEMPRE_SEGURO:
        return True
    if k == _MAT:
        return ins[2].total
    if k == _CALL:
        return ins[2].prog.seguro
    if k == _CTRL:
        return all(_seguro(i) for i in ins[4])
    return False


_BINARIOS = {
    "BIT_AND": operator.and_, "BIT_OR": operator.or_, "BIT_XOR": operator.xor,
    "LOGIC_AND": lambda a, b: bool(a) and bool(b), "LOGIC_OR": lambda a, b: bool(a) or bool(b),
    "EQUAL": operator.eq, "NOT_EQUAL": operator.ne, "LESS": operator.lt, "LESS_EQUAL": operator.le,
    "GREATER": operator.gt, "GREATER_EQUAL": operator.ge,
    "SHIFT_LEFT": operator.lshift, "SHIFT_RIGHT": operator.rshift,
    "ADD": operator.add, "SUB": operator.sub, "MUL": operator.mul, "DIV": operator.floordiv,
}


# --------------------------------------------------------------------------
# Resultado
# --------------------------------------------------------------------------
@dataclass
class ResultadoSimulacao:
    """Saída de uma execução.

    Atributos
    ---------
    bits : numpy.ndarray (uint8)
        ``bits[i]`` = valor final do qubit ``i`` de ``circuito.qubits``.
    clbits : numpy.ndarray (uint8)
        Bits clássicos finais (preenchidos por ``measure``).
    fase : float
        Fase acumulada em radianos, em (-pi, pi]: o estado final é
        ``exp(1j*fase) |bits>``.  Para um circuito que deve ser uma função
        clássica reversível "limpa", espera-se fase 0 em toda entrada.
    contagem : dict
        Número de instruções-folha visitadas, por nome.  Portas compostas são
        contadas pelos componentes de sua ``definition``; uma porta controlada
        genérica conta uma vez, com o próprio nome.
    """

    bits: np.ndarray
    clbits: np.ndarray
    fase: float
    contagem: dict
    circuito: QuantumCircuit = field(repr=False)

    # -- leitura dos qubits -------------------------------------------------
    def inteiro(self) -> int:
        """Inteiro little-endian: qubit 0 é o bit menos significativo."""
        return _bits_para_int(self.bits)

    def bitstring(self) -> str:
        """Cadeia no padrão do Qiskit (qubit 0 à direita)."""
        return "".join("1" if b else "0" for b in self.bits[::-1])

    def bits_de(self, registrador) -> np.ndarray:
        """Bits de um registrador quântico (nome ou objeto), do menos significativo ao mais."""
        reg = _achar_registrador(self.circuito.qregs, registrador, "quântico")
        idx = [self.circuito.find_bit(q).index for q in reg]
        return self.bits[idx]

    def registrador(self, registrador) -> int:
        """Valor inteiro (little-endian) de um registrador quântico."""
        return _bits_para_int(self.bits_de(registrador))

    def registradores(self) -> dict:
        """{nome: inteiro} para todos os registradores quânticos."""
        return {r.name: self.registrador(r) for r in self.circuito.qregs}

    # -- leitura dos clbits -------------------------------------------------
    def registrador_classico(self, registrador) -> int:
        reg = _achar_registrador(self.circuito.cregs, registrador, "clássico")
        idx = [self.circuito.find_bit(c).index for c in reg]
        return _bits_para_int(self.clbits[idx])

    def bitstring_classica(self) -> str:
        return "".join("1" if b else "0" for b in self.clbits[::-1])


def _bits_para_int(bits) -> int:
    if len(bits) == 0:
        return 0
    return int("".join("1" if b else "0" for b in bits[::-1]), 2)


def _achar_registrador(regs, chave, tipo):
    for r in regs:
        if r is chave or r == chave or r.name == chave:
            return r
    raise KeyError(f"registrador {tipo} {chave!r} não existe; disponíveis: {[r.name for r in regs]}")


# --------------------------------------------------------------------------
# Simulador
# --------------------------------------------------------------------------
class SimuladorClassico:
    """Simulador de estados de base para um ``QuantumCircuit``.

    Parâmetros
    ----------
    circuito : QuantumCircuit
        Circuito a simular (sem parâmetros livres).
    max_qubits_matriz : int
        Tamanho máximo (em qubits) de uma porta para a qual se aceita calcular
        a matriz densa como último recurso (porta opaca, ou porta composta cuja
        definição passa por superposição mas cujo efeito total é clássico).
    tol : float
        Tolerância numérica ao decidir se uma coluna da matriz é estado de base.
    ignorar : iterável de str
        Nomes de instruções adicionais a tratar como no-op.
    max_iteracoes : int
        Limite de iterações de um ``while_loop`` (proteção contra laço infinito).
    """

    def __init__(self, circuito, *, max_qubits_matriz=10, tol=1e-9, ignorar=(), max_iteracoes=10**6):
        if not isinstance(circuito, QuantumCircuit):
            raise TypeError("circuito deve ser um qiskit.QuantumCircuit")
        livres = set(circuito.parameters) - _parametros_de_laco(circuito)
        if livres:
            raise ValueError(
                f"o circuito tem parâmetros livres {sorted(p.name for p in livres)}; "
                "use assign_parameters antes de simular"
            )
        self.circuito = circuito
        self.num_qubits = circuito.num_qubits
        self.num_clbits = circuito.num_clbits
        self.max_qubits_matriz = int(max_qubits_matriz)
        self.tol = float(tol)
        self.max_iteracoes = int(max_iteracoes)
        self._ignoradas = _IGNORADAS | frozenset(ignorar)
        self._qidx = {q: i for i, q in enumerate(circuito.qubits)}
        self._progs = {}      # id(circuito) -> (circuito, _Prog)
        self._compostas = {}  # id(op) -> (op, _Composta)
        self._matrizes = {}   # chave -> _Matriz
        self._descarte = defaultdict(int)
        self._s = bytearray()
        self._c = bytearray()
        self._fase = 0.0
        self._prog = self._compilar_circuito(circuito)

    # ------------------------------------------------------------------ API
    def executar(self, entrada=None, clbits=None) -> ResultadoSimulacao:
        """Propaga ``entrada`` pelo circuito e devolve um ``ResultadoSimulacao``.

        ``entrada`` pode ser:

        * ``None``: todos os qubits em 0;
        * ``int``: little-endian (bit i do inteiro -> qubit i);
        * ``str``: cadeia de '0'/'1' com o qubit 0 à direita (padrão Qiskit);
          espaços e '_' são ignorados;
        * sequência de 0/1 (lista, numpy, bytearray): posição i -> qubit i;
        * ``dict``: {registrador (nome ou objeto) | Qubit | índice: valor};
          o valor é um inteiro (little-endian no registrador) ou uma sequência
          de bits; qubits não citados ficam em 0.

        ``clbits`` (opcional) dá o valor inicial dos bits clássicos, nos mesmos
        formatos de inteiro, cadeia ou sequência.
        """
        self._s = self._preparar(entrada, self.num_qubits, quantico=True)
        self._c = self._preparar(clbits, self.num_clbits, quantico=False)
        self._fase = self._prog.fase
        cnt = defaultdict(int)
        try:
            self._run(self._prog.ins, range(self.num_qubits), range(self.num_clbits), cnt)
        except (_Break, _Continue):
            raise InstrucaoNaoSuportada("break_loop/continue_loop fora de um laço") from None
        fase = math.remainder(self._fase, math.tau)
        if fase <= -math.pi + 1e-12:
            fase = math.pi
        if abs(fase) < 1e-9:
            fase = 0.0
        return ResultadoSimulacao(
            bits=np.frombuffer(bytes(self._s), dtype=np.uint8).copy(),
            clbits=np.frombuffer(bytes(self._c), dtype=np.uint8).copy(),
            fase=fase,
            contagem=dict(sorted(cnt.items(), key=lambda kv: -kv[1])),
            circuito=self.circuito,
        )

    def simular(self, entrada=None, clbits=None) -> np.ndarray:
        """Atalho: devolve só o array de bits final."""
        return self.executar(entrada, clbits).bits

    # ----------------------------------------------------- preparo da entrada
    def _preparar(self, entrada, n, quantico):
        s = bytearray(n)
        if entrada is None:
            return s
        if isinstance(entrada, (bool, np.bool_)):
            raise TypeError("entrada booleana é ambígua; use int, str, sequência ou dict")
        if isinstance(entrada, (int, np.integer)):
            self._gravar_int(s, range(n), int(entrada), "entrada")
            return s
        if isinstance(entrada, str):
            self._gravar_seq(s, range(n), _str_para_bits(entrada), "entrada")
            return s
        if isinstance(entrada, Mapping):
            if not quantico:
                raise TypeError("clbits iniciais: use int, str ou sequência de bits")
            for chave, valor in entrada.items():
                idx = self._indices(chave)
                if isinstance(valor, (int, np.integer)) and not isinstance(valor, (bool, np.bool_)):
                    self._gravar_int(s, idx, int(valor), repr(chave))
                elif isinstance(valor, str):
                    self._gravar_seq(s, idx, _str_para_bits(valor), repr(chave))
                else:
                    self._gravar_seq(s, idx, valor, repr(chave))
            return s
        self._gravar_seq(s, range(n), entrada, "entrada")
        return s

    def _indices(self, chave):
        if isinstance(chave, Qubit):
            return [self._qidx[chave]]
        if isinstance(chave, (int, np.integer)):
            if not 0 <= chave < self.num_qubits:
                raise IndexError(f"índice de qubit {chave} fora de [0, {self.num_qubits})")
            return [int(chave)]
        if isinstance(chave, (str, QuantumRegister)):
            reg = _achar_registrador(self.circuito.qregs, chave, "quântico")
            return [self._qidx[q] for q in reg]
        return [self._qidx[q] for q in chave]  # iterável de Qubit

    @staticmethod
    def _gravar_int(s, idx, valor, rotulo):
        k = len(idx)
        if valor < 0 or valor >> k:
            raise ValueError(f"{rotulo}: o inteiro não cabe em {k} bit(s)")
        for pos, q in enumerate(idx):
            s[q] = (valor >> pos) & 1

    @staticmethod
    def _gravar_seq(s, idx, seq, rotulo):
        seq = list(seq)
        if len(seq) != len(idx):
            raise ValueError(f"{rotulo}: esperados {len(idx)} bit(s), recebidos {len(seq)}")
        for q, b in zip(idx, seq):
            b = int(b)
            if b not in (0, 1):
                raise ValueError(f"{rotulo}: valor {b!r} não é um bit")
            s[q] = b

    # ----------------------------------------------------------- compilação
    def _compilar_circuito(self, circ, cache=True):
        achado = self._progs.get(id(circ))
        if achado is not None:
            return achado[1]
        qi = {q: i for i, q in enumerate(circ.qubits)}
        ci = {c: i for i, c in enumerate(circ.clbits)}
        try:
            fase = float(circ.global_phase)
        except TypeError as exc:
            raise ValueError("fase global com parâmetro livre") from exc
        comp = self._compilar_op
        ins = [
            comp(inst.operation, tuple([qi[q] for q in inst.qubits]), tuple([ci[c] for c in inst.clbits]), ci)
            for inst in circ.data
        ]
        prog = _Prog(ins, fase)
        if cache:
            self._progs[id(circ)] = (circ, prog)  # guarda a referência: o id não é reutilizado
        return prog

    def _compilar_op(self, op, qs, cs, ci):
        """Traduz UMA instrução em uma tupla (código, nome, ...), em índices locais."""
        nome = op.name
        if nome in self._ignoradas:
            return (_NOP, nome)
        if nome == "measure":
            return (_MED, nome, qs[0], cs[0])
        if nome == "reset":
            return (_RST, nome, qs[0])
        if nome == "global_phase":
            return (_FASE, nome, float(op.params[0]))
        if isinstance(op, ControlFlowOp):
            return (_FLUXO, nome, self._compilar_fluxo(op, qs, cs, ci))
        if isinstance(op, BreakLoopOp):
            return (_BREAK, nome)
        if isinstance(op, ContinueLoopOp):
            return (_CONT, nome)
        if isinstance(op, XGate):
            return (_X, nome, qs[0])
        if isinstance(op, SwapGate):
            return (_SWAP, nome, qs[0], qs[1])

        if isinstance(op, ControlledGate):
            nc = op.num_ctrl_qubits
            base = op.base_gate
            # Só usa a semântica "controles + porta base" se não houver qubits auxiliares.
            if base is not None and op.num_qubits == nc + base.num_qubits:
                st = op.ctrl_state
                todos = st == (1 << nc) - 1
                if isinstance(base, XGate):
                    if todos and nc == 1:
                        return (_CX, nome, qs[0], qs[1])
                    if todos and nc == 2:
                        return (_CCX, nome, qs[0], qs[1], qs[2])
                    return (_MCX, nome, qs[:nc], tuple([(st >> i) & 1 for i in range(nc)]), qs[nc])
                if isinstance(base, SwapGate) and todos and nc == 1:
                    return (_CSWAP, nome, qs[0], qs[1], qs[2])
                if getattr(op, "_standard_gate", None) is not None:
                    return (_MAT, nome, self._matriz_padrao(op), qs)
                sub = [self._compilar_op(base, qs[nc:], (), ci)]
                return (_CTRL, nome, qs[:nc], tuple([(st >> i) & 1 for i in range(nc)]), sub)

        if isinstance(op, AnnotatedOperation):
            return self._compilar_anotada(op, qs, cs, ci)

        if getattr(op, "_standard_gate", None) is not None:
            return (_MAT, nome, self._matriz_padrao(op), qs)
        if isinstance(op, UnitaryGate) and op.num_qubits <= self.max_qubits_matriz:
            return (_MAT, nome, self._matriz_de_objeto(op), qs)

        defn = getattr(op, "definition", None)
        if defn is not None:
            achado = self._compostas.get(id(op))
            if achado is None:
                prog = self._compilar_circuito(defn)
                pode = op.num_qubits <= self.max_qubits_matriz and op.num_clbits == 0
                achado = (op, _Composta(op, nome, prog, pode))
                self._compostas[id(op)] = achado
            return (_CALL, nome, achado[1], qs, cs)

        if op.num_qubits <= self.max_qubits_matriz and not cs:
            return (_MAT, nome, self._matriz_de_objeto(op), qs)
        raise InstrucaoNaoSuportada(
            f"instrução {nome!r} ({type(op).__name__}, {op.num_qubits} qubits) não tem definição, "
            f"regra clássica nem matriz calculável (max_qubits_matriz={self.max_qubits_matriz})"
        )

    def _matriz_padrao(self, op):
        try:
            chave = (op.name, tuple([float(p) for p in op.params]), getattr(op, "ctrl_state", None))
        except TypeError as exc:
            raise ValueError(f"a porta {op.name!r} tem parâmetro livre") from exc
        m = self._matrizes.get(chave)
        if m is None:
            m = _Matriz(op, op.name)
            m.resolver_tudo(self.tol)
            self._matrizes[chave] = m
        return m

    def _matriz_de_objeto(self, op):
        chave = id(op)
        m = self._matrizes.get(chave)
        if m is None:
            m = _Matriz(op, op.name)  # guarda a referência a op
            if op.num_qubits <= 4:
                m.resolver_tudo(self.tol)
            self._matrizes[chave] = m
        return m

    def _compilar_anotada(self, op, qs, cs, ci):
        base = op.base_op
        ctrls, vals = [], []
        resto = qs
        inverso, potencia = False, 1
        for mod in reversed(op.modifiers):  # o último modificador é o mais externo
            if isinstance(mod, ControlModifier):
                nc = mod.num_ctrl_qubits
                st = (1 << nc) - 1 if mod.ctrl_state is None else int(mod.ctrl_state)
                ctrls.extend(resto[:nc])
                vals.extend((st >> i) & 1 for i in range(nc))
                resto = resto[nc:]
            elif isinstance(mod, InverseModifier):
                inverso = not inverso
            elif isinstance(mod, PowerModifier):
                potencia = potencia * mod.power
            else:
                raise InstrucaoNaoSuportada(f"modificador {type(mod).__name__} não suportado")
        if inverso:
            potencia = -potencia
        if float(potencia).is_integer():
            k = int(potencia)
            alvo = base if k >= 0 else base.inverse()
            corpo = [self._compilar_op(alvo, resto, cs, ci)] * abs(k)
        else:
            corpo = [self._compilar_op(base.power(potencia), resto, cs, ci)]
        return (_CTRL, op.name, tuple(ctrls), tuple(vals), corpo)

    # ----------------------------------------------------- fluxo de controle
    def _leitor(self, alvo, ci):
        if isinstance(alvo, Clbit):
            i = ci[alvo]
            return lambda cm: self._c[cm[i]]
        if isinstance(alvo, ClassicalRegister):
            idx = [ci[b] for b in alvo]
            return lambda cm: sum(self._c[cm[i]] << k for k, i in enumerate(idx))
        if isinstance(alvo, expr.Expr):
            return lambda cm: self._avaliar(alvo, ci, cm)
        raise InstrucaoNaoSuportada(f"alvo clássico {alvo!r} não suportado")

    def _condicao(self, cond, ci):
        if isinstance(cond, expr.Expr):
            f = self._leitor(cond, ci)
            return lambda cm: bool(f(cm))
        alvo, valor = cond
        f = self._leitor(alvo, ci)
        valor = int(valor)
        return lambda cm: f(cm) == valor

    def _avaliar(self, no, ci, cm):
        if isinstance(no, expr.Value):
            return no.value
        if isinstance(no, expr.Var):
            v = no.var
            if isinstance(v, Clbit):
                return bool(self._c[cm[ci[v]]])
            if isinstance(v, ClassicalRegister):
                return sum(self._c[cm[ci[b]]] << k for k, b in enumerate(v))
            raise InstrucaoNaoSuportada("variáveis clássicas autônomas (Var/store) não são suportadas")
        largura = getattr(no.type, "width", None)
        if isinstance(no, expr.Cast):
            v = self._avaliar(no.operand, ci, cm)
            return bool(v) if largura is None else int(v) & ((1 << largura) - 1)
        if isinstance(no, expr.Unary):
            v = self._avaliar(no.operand, ci, cm)
            if no.op.name == "LOGIC_NOT" or (no.op.name == "BIT_NOT" and largura is None):
                return not v
            if no.op.name == "BIT_NOT":
                return ~int(v) & ((1 << largura) - 1)
            raise InstrucaoNaoSuportada(f"operador unário {no.op.name} não suportado")
        if isinstance(no, expr.Binary):
            a = self._avaliar(no.left, ci, cm)
            b = self._avaliar(no.right, ci, cm)
            r = _BINARIOS[no.op.name](a, b)
            if largura is not None and not isinstance(r, bool):
                r &= (1 << largura) - 1
            return r
        if isinstance(no, expr.Index):
            return bool((int(self._avaliar(no.target, ci, cm)) >> int(self._avaliar(no.index, ci, cm))) & 1)
        raise InstrucaoNaoSuportada(f"expressão clássica {type(no).__name__} não suportada")

    def _bloco(self, bloco, qs, cs, cache=True):
        prog = self._compilar_circuito(bloco, cache=cache)

        def rodar(m, cm, cnt):
            self._fase += prog.fase
            self._run(prog.ins, [m[q] for q in qs], [cm[c] for c in cs], cnt)

        return rodar

    def _compilar_fluxo(self, op, qs, cs, ci):
        if isinstance(op, IfElseOp):
            cond = self._condicao(op.condition, ci)
            sim = self._bloco(op.blocks[0], qs, cs)
            nao = self._bloco(op.blocks[1], qs, cs) if len(op.blocks) > 1 and op.blocks[1] is not None else None

            def se(m, cm, cnt):
                if cond(cm):
                    sim(m, cm, cnt)
                elif nao is not None:
                    nao(m, cm, cnt)

            return se

        if isinstance(op, WhileLoopOp):
            cond = self._condicao(op.condition, ci)
            corpo = self._bloco(op.blocks[0], qs, cs)

            def enquanto(m, cm, cnt):
                voltas = 0
                while cond(cm):
                    voltas += 1
                    if voltas > self.max_iteracoes:
                        raise RuntimeError(f"while_loop excedeu max_iteracoes={self.max_iteracoes}")
                    try:
                        corpo(m, cm, cnt)
                    except _Break:
                        break
                    except _Continue:
                        continue

            return enquanto

        if isinstance(op, ForLoopOp):
            indices, parametro, corpo_circ = op.params
            usa_param = parametro is not None and parametro in corpo_circ.parameters
            fixo = None if usa_param else self._bloco(corpo_circ, qs, cs)

            def para(m, cm, cnt):
                for v in indices:
                    corpo = fixo
                    if corpo is None:
                        corpo = self._bloco(corpo_circ.assign_parameters({parametro: v}), qs, cs, cache=False)
                    try:
                        corpo(m, cm, cnt)
                    except _Break:
                        break
                    except _Continue:
                        continue

            return para

        if isinstance(op, SwitchCaseOp):
            alvo = self._leitor(op.target, ci)
            casos = [(vals, self._bloco(b, qs, cs)) for vals, b in op.cases_specifier()]

            def escolha(m, cm, cnt):
                v = int(alvo(cm))
                for vals, bloco in casos:
                    if v in vals or CASE_DEFAULT in vals:
                        bloco(m, cm, cnt)
                        return

            return escolha

        if isinstance(op, BoxOp):
            return self._bloco(op.blocks[0], qs, cs)
        raise InstrucaoNaoSuportada(f"fluxo de controle {op.name!r} não suportado")

    # -------------------------------------------------------------- execução
    def _run(self, ins_list, m, cm, cnt):
        """Aplica uma lista de instruções; ``m``/``cm`` levam índice local -> global."""
        s = self._s
        i = 0
        try:
            for i, ins in enumerate(ins_list):
                k = ins[0]
                if k < _NOP:
                    cnt[ins[1]] += 1
                    if k == _CCX:
                        if s[m[ins[2]]] and s[m[ins[3]]]:
                            s[m[ins[4]]] ^= 1
                    elif k == _CX:
                        if s[m[ins[2]]]:
                            s[m[ins[3]]] ^= 1
                    elif k == _X:
                        s[m[ins[2]]] ^= 1
                    elif k == _SWAP:
                        a = m[ins[2]]
                        b = m[ins[3]]
                        s[a], s[b] = s[b], s[a]
                    elif k == _CSWAP:
                        if s[m[ins[2]]]:
                            a = m[ins[3]]
                            b = m[ins[4]]
                            s[a], s[b] = s[b], s[a]
                    elif k == _MCX:
                        for q, v in zip(ins[2], ins[3]):
                            if s[m[q]] != v:
                                break
                        else:
                            s[m[ins[4]]] ^= 1
                    elif k == _MAT:
                        self._aplicar_matriz(ins[2], [m[q] for q in ins[3]])
                    elif k == _CTRL:
                        for q, v in zip(ins[2], ins[3]):
                            if s[m[q]] != v:
                                break
                        else:
                            self._run(ins[4], m, cm, self._descarte)
                    elif k == _MED:
                        self._c[cm[ins[3]]] = s[m[ins[2]]]
                    else:  # _RST
                        s[m[ins[2]]] = 0
                elif k == _CALL:
                    self._chamar(ins[2], [m[q] for q in ins[3]], [cm[c] for c in ins[4]], cnt)
                elif k == _NOP:
                    pass
                elif k == _FASE:
                    self._fase += ins[2]
                elif k == _FLUXO:
                    ins[2](m, cm, cnt)
                elif k == _BREAK:
                    raise _Break
                else:
                    raise _Continue
        except SuperposicaoError as erro:
            erro.caminho.insert(0, (i, ins_list[i][1]))
            raise

    def _aplicar_matriz(self, ent, gq):
        s = self._s
        j = 0
        pos = 0
        for q in gq:
            j |= s[q] << pos
            pos += 1
        r = ent.tab.get(j)
        if r is None:
            r = ent.resolver(j, self.tol)
        if r is False:
            raise SuperposicaoError(ent.nome, gq, j)
        saida, fase = r
        if saida != j:
            pos = 0
            for q in gq:
                s[q] = (saida >> pos) & 1
                pos += 1
        if fase:
            self._fase += fase

    def _chamar(self, ent, gq, gc, cnt):
        if ent.matriz is not None:  # definição já falhou antes: usa a matriz da porta inteira
            cnt[ent.nome] += 1
            self._aplicar_matriz(ent.matriz, gq)
            return
        prog = ent.prog
        if prog.seguro or not ent.pode_matriz:
            if prog.fase:
                self._fase += prog.fase
            self._run(prog.ins, gq, gc, cnt)
            return
        # A definição pode passar por superposição (ex.: h-z-h = x).  Tenta a definição;
        # se falhar, desfaz e decide pela matriz da porta inteira.
        s = self._s
        salvo = [s[q] for q in gq]
        fase0 = self._fase
        tmp = defaultdict(int)
        try:
            self._fase += prog.fase
            self._run(prog.ins, gq, gc, tmp)
        except SuperposicaoError as original:
            for q, b in zip(gq, salvo):
                s[q] = b
            self._fase = fase0
            mz = _Matriz(ent.op, ent.nome)
            try:
                mz._matriz()
            except InstrucaoNaoSuportada:
                raise original from None
            ent.matriz = mz
            cnt[ent.nome] += 1
            self._aplicar_matriz(mz, gq)
            return
        for nome, v in tmp.items():
            cnt[nome] += v


def _parametros_de_laco(circ) -> set:
    """Variáveis de laço de ``for_loop`` (recursivo).

    No Qiskit 2.x elas aparecem em ``QuantumCircuit.parameters`` do circuito externo, mas
    são ligadas pelo próprio laço durante a execução: não são parâmetros livres.
    """
    achados = set()
    for inst in circ.data:
        op = inst.operation
        if isinstance(op, ForLoopOp) and op.params[1] is not None:
            achados.add(op.params[1])
        if isinstance(op, ControlFlowOp):
            for bloco in op.blocks:
                if bloco is not None:
                    achados |= _parametros_de_laco(bloco)
    return achados


def _str_para_bits(texto):
    limpo = texto.replace(" ", "").replace("_", "")
    if set(limpo) - {"0", "1"}:
        raise ValueError("cadeia de bits deve conter apenas '0' e '1'")
    return [1 if ch == "1" else 0 for ch in reversed(limpo)]


def simular(circuito, entrada=None, *, clbits=None, **opcoes) -> np.ndarray:
    """Simula ``circuito`` para UMA entrada de base e devolve o array de bits final.

    ``saida[i]`` é o valor final do qubit ``i``.  Veja ``SimuladorClassico.executar``
    para os formatos de ``entrada``; ``opcoes`` vai para ``SimuladorClassico``.
    Para fase, clbits, leitura por registrador e contagem de portas, use
    ``SimuladorClassico(circuito).executar(entrada)``.
    """
    return SimuladorClassico(circuito, **opcoes).executar(entrada, clbits).bits
