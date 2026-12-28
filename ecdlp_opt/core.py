"""Núcleo de construção de circuitos reversíveis (redes Toffoli) para o ECDLP otimizado.

Convenções (válidas para TODO o pacote ``ecdlp_opt``):

* Um *registrador* é uma lista Python de objetos ``qiskit.circuit.Qubit`` em ordem
  little-endian (índice 0 = bit menos significativo).
* Os blocos são emitidos em um :class:`RevBuilder`, que grava uma lista plana de portas
  primitivas.  Só existem as portas ``x, cx, ccx, swap, cswap`` (auto-inversas) e o par
  ``and_c``/``and_u`` (AND lógico de Gidney: computação com 1 Toffoli e descomputação
  por medição com 0 Toffoli).  Assim a contagem de Toffolis é exata e o inverso de
  qualquer bloco é simplesmente a lista invertida (trocando ``and_c`` <-> ``and_u``).
* Ancillas limpas (|0>) são obtidas de um :class:`AncillaPool` e devem ser devolvidas
  limpas.  O pool cresce sob demanda e reaproveita qubits em ordem LIFO, de modo que o
  número de qubits criados é exatamente o pico de uso (dimensionamento exato).
* :meth:`RevBuilder.to_qiskit` converte o resultado em um ``QuantumCircuit`` do Qiskit.

Primitivas de medição com chave (§6 de ``docs/DIVSTEPS.md``)
------------------------------------------------------------
Além das portas reversíveis há duas operações NÃO unitárias de 1 qubit, gravadas com o
nome ``'<tipo>:<chave>'`` (ex.: ``('mbu:17', (q,))``):

* ``mbu:<chave>`` (:meth:`RevBuilder.mbu`): mede o qubit na base X e o reseta para |0>
  (H, medição, X condicional).  Se o qubit vale b(x) no ramo x, sobra a fase pendente
  (-1)^{m·b(x)}, onde m é o bit medido (guardado num bit clássico dedicado à chave).
  0 Toffoli, 1 medição.
* ``zfix:<chave>`` (:meth:`RevBuilder.zfix`): Z no qubit condicionado ao bit medido da
  chave.  Aplicado a um qubit que vale EXATAMENTE o mesmo b(x) (p.ex. recomputado),
  cancela a fase pendente; o estado clássico não muda.  0 Toffoli.

Cada chave deve ser usada por exatamente um ``mbu`` seguido de um ``zfix``.  Modelo
clássico (``revsim``: ``mbu`` zera o qubit, ``zfix`` é no-op; ``shor.simulate_checked`` e
``stream.StreamSimBuilder``: além disso registram o valor medido por caso e exigem, no
``zfix``, o mesmo valor em TODOS os casos).  Blocos com ``mbu``/``zfix`` não têm inverso:
:meth:`RevBuilder.extend_inverse`/:meth:`RevBuilder.inverse_of` levantam ``ValueError``.
Chaves: :meth:`RevBuilder.new_key` (inteiros únicos no processo inteiro, de modo que
blocos gravados em builders temporários — ``record``, ``inverse_of``, ``RevBuilder()``
auxiliares — nunca colidem).
"""
from __future__ import annotations

import itertools
import numbers
from typing import Callable, Hashable, Iterable, Sequence

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate, Qubit

Register = list  # list[Qubit], little-endian

SELF_INVERSE = {"x", "cx", "ccx", "swap", "cswap"}
INVERSE_NAME = {"x": "x", "cx": "cx", "ccx": "ccx", "swap": "swap", "cswap": "cswap",
                "and_c": "and_u", "and_u": "and_c"}
GATE_ARITY = {"x": 1, "cx": 2, "ccx": 3, "swap": 2, "cswap": 3, "and_c": 3, "and_u": 3,
              "mbu": 1, "zfix": 1}

#: Prefixos dos nomes das operações de medição com chave (``'mbu:<chave>'``, ``'zfix:<chave>'``).
MBU_PREFIX = "mbu:"
ZFIX_PREFIX = "zfix:"
KEYED_KINDS = ("mbu", "zfix")
#: Contador GLOBAL de chaves (único entre todos os builders do processo).
_KEY_COUNTER = itertools.count()


def op_kind(name: str) -> str:
    """Tipo de uma operação gravada: ``'mbu:17'`` -> ``'mbu'``; demais nomes inalterados."""
    return name.partition(":")[0]


def op_key(name: str) -> str | None:
    """Chave (texto) de uma operação ``mbu``/``zfix``; ``None`` para as demais portas."""
    kind, sep, key = name.partition(":")
    return key if sep else None


def is_keyed(name: str) -> bool:
    """True para ``mbu:<chave>`` e ``zfix:<chave>`` (operações sem inverso)."""
    return name.startswith(MBU_PREFIX) or name.startswith(ZFIX_PREFIX)


def _key_text(key: Hashable) -> str:
    """Texto da chave no nome da operação (inteiro >= 0 ou texto sem espaços)."""
    if isinstance(key, numbers.Integral) and not isinstance(key, bool):
        if key < 0:
            raise ValueError("chave de medição deve ser >= 0")
        return str(int(key))
    if isinstance(key, str) and key and not any(c.isspace() for c in key):
        return key
    raise TypeError(f"chave de medição inválida: {key!r} (use RevBuilder.new_key())")


def check_invertible(ops: Iterable[tuple[str, tuple[Qubit, ...]]]) -> None:
    """``ValueError`` se ``ops`` contém ``mbu``/``zfix`` (medições) ou porta desconhecida."""
    for name, _ in ops:
        if name not in INVERSE_NAME:
            if is_keyed(name):
                raise ValueError(
                    f"bloco com {name!r}: mbu/zfix são medições sem inverso — "
                    "inverse_of/extend_inverse não se aplicam (escreva a descomputação "
                    "explicitamente)")
            raise ValueError(f"porta desconhecida {name!r}")


def inverted_ops(ops: Sequence[tuple[str, tuple[Qubit, ...]]]) -> list:
    """Lista de portas do inverso de ``ops`` (ordem invertida, ``and_c`` <-> ``and_u``).

    Levanta ``ValueError`` (sem efeito colateral) se houver ``mbu``/``zfix``.
    """
    check_invertible(ops)
    return [(INVERSE_NAME[name], qs) for name, qs in reversed(ops)]


# ---------------------------------------------------------------------------
# Portas AND lógico (Gidney 2018) como portas Qiskit customizadas
# ---------------------------------------------------------------------------
class AndComputeGate(Gate):
    """AND lógico: |a,b,0> -> |a,b,a·b>.  Custo: 1 Toffoli (4 T).  Exige alvo em |0>."""

    def __init__(self, label=None):
        super().__init__("and_c", 3, [], label=label)

    def _define(self):
        qc = QuantumCircuit(3, name="and_c")
        qc.ccx(0, 1, 2)
        self.definition = qc

    def inverse(self, annotated: bool = False):
        return AndUncomputeGate()


class AndUncomputeGate(Gate):
    """Descomputação de AND por medição (MBU): |a,b,a·b> -> |a,b,0>.  Custo: 0 Toffoli.

    Semântica unitária idêntica a uma Toffoli (no subespaço válido).  Em
    :meth:`RevBuilder.to_qiskit` com ``mode='dynamic'`` vira H + medição + CZ condicional.
    """

    def __init__(self, label=None):
        super().__init__("and_u", 3, [], label=label)

    def _define(self):
        qc = QuantumCircuit(3, name="and_u")
        qc.ccx(0, 1, 2)
        self.definition = qc

    def inverse(self, annotated: bool = False):
        return AndComputeGate()


# ---------------------------------------------------------------------------
# Pool de ancillas
# ---------------------------------------------------------------------------
class AncillaPool:
    """Gerencia qubits auxiliares limpos (|0>), criando novos sob demanda.

    ``get(k)`` devolve k qubits limpos; ``put(qs)`` os devolve (o chamador garante que
    estão em |0>).  ``lend(qs)`` empresta temporariamente qubits de outro registrador que
    estão comprovadamente em |0>; ``reclaim(qs)`` os retira de volta.  Empréstimos podem
    ser aninhados (um bloco pode reemprestar qubits que obteve de um pool que já os tinha
    recebido emprestados): a contabilidade é feita por multiconjunto.

    Atenção: ``high_water`` conta também qubits emprestados em uso; o número de qubits
    *físicos* exigidos pelo pool é ``num_created`` (= ``len(pool.qubits)``).
    """

    def __init__(self, name: str = "anc"):
        self.name = name
        self._created: list[Qubit] = []
        self._free: list[Qubit] = []
        self._lent: dict[Qubit, int] = {}
        self.in_use = 0
        self.high_water = 0

    # -- alocação ---------------------------------------------------------
    def get(self, k: int = 1) -> Register:
        if k < 0:
            raise ValueError("k < 0")
        while len(self._free) < k:
            q = Qubit()
            self._created.append(q)
            self._free.insert(0, q)  # novos qubits ficam no fundo da pilha
        out = [self._free.pop() for _ in range(k)]
        self.in_use += k
        self.high_water = max(self.high_water, self.in_use)
        return out

    def get1(self) -> Qubit:
        return self.get(1)[0]

    def put(self, qubits: Iterable[Qubit]) -> None:
        qs = list(qubits)
        for q in reversed(qs):
            if q in self._free:
                raise RuntimeError("qubit devolvido duas vezes ao pool")
            self._free.append(q)
        self.in_use -= len(qs)

    # -- empréstimo de qubits externos ----------------------------------
    def lend(self, qubits: Iterable[Qubit]) -> None:
        """Disponibiliza qubits externos (em |0>) como ancillas temporárias."""
        for q in qubits:
            if q in self._free:
                raise RuntimeError("qubit já está livre no pool")
            self._lent[q] = self._lent.get(q, 0) + 1
            self._free.append(q)

    def reclaim(self, qubits: Iterable[Qubit]) -> None:
        """Retira de volta qubits emprestados com :meth:`lend` (devem estar livres)."""
        for q in qubits:
            if self._lent.get(q, 0) <= 0:
                raise RuntimeError("qubit não foi emprestado ao pool")
            try:
                self._free.remove(q)
            except ValueError as exc:  # pragma: no cover - erro de programação
                raise RuntimeError("qubit emprestado ainda está em uso") from exc
            self._lent[q] -= 1
            if not self._lent[q]:
                del self._lent[q]

    @property
    def num_created(self) -> int:
        """Número de qubits físicos criados pelo pool (= exigência real de ancillas)."""
        return len(self._created)

    @property
    def qubits(self) -> Register:
        """Todos os qubits criados pelo pool (em ordem de criação)."""
        return list(self._created)

    def register(self) -> QuantumRegister | None:
        if not self._created:
            return None
        return QuantumRegister(name=self.name, bits=list(self._created))


# ---------------------------------------------------------------------------
# Construtor de circuitos reversíveis
# ---------------------------------------------------------------------------
class RevBuilder:
    """Grava uma lista plana de portas reversíveis primitivas sobre objetos ``Qubit``.

    ``ops``: lista de ``(nome, qubits)``; nomes ``x, cx, ccx, swap, cswap, and_c, and_u`` e
    ``mbu:<chave>``/``zfix:<chave>``.  Toda emissão passa por ``_add`` (portas individuais),
    ``extend`` e ``extend_inverse`` — os construtores *streaming* de
    :mod:`ecdlp_opt.stream` sobrescrevem só esses três pontos (e ``ops`` fica vazio neles).
    """

    def __init__(self):
        self.ops: list[tuple[str, tuple[Qubit, ...]]] = []

    # -- portas primitivas -------------------------------------------------
    def _add(self, name: str, *qs: Qubit) -> None:
        if len(set(qs)) != len(qs):
            raise ValueError(f"porta {name} com qubits repetidos: {qs}")
        self.ops.append((name, qs))

    def x(self, q: Qubit) -> None:
        self._add("x", q)

    def cx(self, c: Qubit, t: Qubit) -> None:
        self._add("cx", c, t)

    def ccx(self, a: Qubit, b: Qubit, t: Qubit) -> None:
        self._add("ccx", a, b, t)

    def swap(self, a: Qubit, b: Qubit) -> None:
        self._add("swap", a, b)

    def cswap(self, c: Qubit, a: Qubit, b: Qubit) -> None:
        self._add("cswap", c, a, b)

    def and_c(self, a: Qubit, b: Qubit, t: Qubit) -> None:
        """AND lógico (alvo deve estar em |0>): 1 Toffoli."""
        self._add("and_c", a, b, t)

    def and_u(self, a: Qubit, b: Qubit, t: Qubit) -> None:
        """Descomputação por medição de AND (alvo deve valer a·b): 0 Toffoli."""
        self._add("and_u", a, b, t)

    # -- medições com chave (MBU genérico + correção de fase) ---------------
    def new_key(self) -> int:
        """Nova chave de medição: inteiro único no PROCESSO (contador global).

        Global (e não por builder) porque blocos são gravados em builders temporários
        (``record``, ``inverse_of``, ``RevBuilder()`` auxiliares) e depois reemitidos.
        """
        return next(_KEY_COUNTER)

    def mbu(self, q: Qubit, key: Hashable | None = None):
        """Mede ``q`` na base X e o reseta para |0> (op ``'mbu:<chave>'``); devolve a chave.

        0 Toffoli; 1 medição.  Deixa a fase pendente (-1)^{m·q} (m = bit medido), que
        deve ser cancelada depois por :meth:`zfix` com a mesma chave sobre um qubit que
        valha exatamente o mesmo valor em todos os ramos.  ``key``: se omitida, usa
        :meth:`new_key`; chaves explícitas devem vir de :meth:`new_key` (inteiros) ou ser
        textos sem espaços que não colidam.
        """
        if key is None:
            key = self.new_key()
        self._add(MBU_PREFIX + _key_text(key), q)
        return key

    def zfix(self, q: Qubit, key: Hashable) -> None:
        """Z em ``q`` condicionado ao bit medido pelo :meth:`mbu` da chave (op ``'zfix:<chave>'``).

        Pré-condição: ``q`` vale, em todo ramo, o mesmo valor que o qubit medido tinha no
        ``mbu`` da chave (conferido por ``shor.simulate_checked`` e
        ``stream.StreamSimBuilder``).  0 Toffoli; estado clássico inalterado.
        """
        self._add(ZFIX_PREFIX + _key_text(key), q)

    # -- utilidades de registradores --------------------------------------
    def x_const(self, reg: Sequence[Qubit], value: int) -> None:
        """XOR de uma constante clássica em ``reg`` (portas X)."""
        if value >> len(reg):
            raise ValueError("constante não cabe no registrador")
        for i, q in enumerate(reg):
            if (value >> i) & 1:
                self.x(q)

    def cx_const(self, ctrl: Qubit, reg: Sequence[Qubit], value: int) -> None:
        """XOR controlado de uma constante clássica em ``reg`` (portas CX)."""
        if value >> len(reg):
            raise ValueError("constante não cabe no registrador")
        for i, q in enumerate(reg):
            if (value >> i) & 1:
                self.cx(ctrl, q)

    def copy(self, src: Sequence[Qubit], dst: Sequence[Qubit]) -> None:
        """dst ^= src (bit a bit)."""
        if len(src) != len(dst):
            raise ValueError("tamanhos diferentes")
        for a, b in zip(src, dst):
            self.cx(a, b)

    def swap_regs(self, a: Sequence[Qubit], b: Sequence[Qubit]) -> None:
        if len(a) != len(b):
            raise ValueError("tamanhos diferentes")
        for p, q in zip(a, b):
            self.swap(p, q)

    def cswap_regs(self, ctrl: Qubit, a: Sequence[Qubit], b: Sequence[Qubit]) -> None:
        if len(a) != len(b):
            raise ValueError("tamanhos diferentes")
        for p, q in zip(a, b):
            self.cswap(ctrl, p, q)

    # -- composição --------------------------------------------------------
    def extend(self, ops: Iterable[tuple[str, tuple[Qubit, ...]]]) -> None:
        self.ops.extend(ops)

    def extend_inverse(self, ops: Sequence[tuple[str, tuple[Qubit, ...]]]) -> None:
        """Emite o inverso de ``ops``; ``ValueError`` (nada emitido) se houver mbu/zfix."""
        check_invertible(ops)
        self.ops.extend((INVERSE_NAME[name], qs) for name, qs in reversed(ops))

    def inverse_of(self, fn: Callable, *args, **kwargs):
        """Emite o INVERSO do bloco ``fn(builder, *args, **kwargs)``; devolve o retorno de fn.

        ``ValueError`` se o bloco contiver ``mbu``/``zfix`` (medições não têm inverso).
        """
        tmp = RevBuilder()
        ret = fn(tmp, *args, **kwargs)
        self.extend_inverse(tmp.ops)
        return ret

    def record(self, fn: Callable, *args, **kwargs):
        """Executa ``fn`` em um builder temporário; devolve (ops, retorno) sem emitir."""
        tmp = RevBuilder()
        ret = fn(tmp, *args, **kwargs)
        return tmp.ops, ret

    def qubits_used(self) -> list[Qubit]:
        seen: dict[Qubit, None] = {}
        for _, qs in self.ops:
            for q in qs:
                seen.setdefault(q, None)
        return list(seen)

    # -- exportação para Qiskit -------------------------------------------
    def to_qiskit(self, registers: Sequence[QuantumRegister], pool: AncillaPool | None = None,
                  name: str | None = None, mode: str = "unitary") -> QuantumCircuit:
        """Converte para ``QuantumCircuit``.

        ``mode='unitary'``: ``and_c``/``and_u`` viram as portas customizadas
        :class:`AndComputeGate`/:class:`AndUncomputeGate` (definidas por CCX).  Blocos com
        ``mbu``/``zfix`` (não unitários) levantam ``ValueError`` neste modo.
        ``mode='dynamic'``: ``and_u`` vira H + medição + CZ/X condicionais (MBU real), num
        registrador clássico ``mbu`` (um bit por ``and_u``); ``mbu:<chave>`` vira H +
        medição num bit clássico dedicado à chave (registrador ``mbuk``, um bit por chave,
        na ordem do primeiro ``mbu``) + ``if_test(bit, 1): X``; ``zfix:<chave>`` vira
        ``if_test(bit, 1): Z`` (o ``mbu`` da chave tem de vir ANTES no mesmo bloco, e cada
        chave tem um único ``mbu`` — senão ``ValueError``).  Com chaves,
        ``qc.metadata['mbu_key_clbits']`` = {chave: índice do bit em ``mbuk``}.
        """
        if mode not in ("unitary", "dynamic"):
            raise ValueError(f"mode deve ser 'unitary' ou 'dynamic', não {mode!r}")
        regs = list(registers)
        if pool is not None and pool.register() is not None:
            regs.append(pool.register())
        qc = QuantumCircuit(*regs, name=name)
        known = set(qc.qubits)
        for _, qs in self.ops:
            for q in qs:
                if q not in known:
                    raise ValueError("porta usa qubit fora dos registradores fornecidos")
        key_index: dict[str, int] = {}
        for nm, _ in self.ops:
            if is_keyed(nm):
                if mode != "dynamic":
                    raise ValueError(f"operação não unitária {nm!r}: use mode='dynamic'")
                if nm.startswith(MBU_PREFIX):
                    key = op_key(nm)
                    if key in key_index:
                        raise ValueError(f"chave de medição {key!r} com mais de um mbu")
                    key_index[key] = len(key_index)
        mbu_creg = None
        key_creg = None
        if mode == "dynamic":
            n_mbu = sum(1 for nm, _ in self.ops if nm == "and_u")
            if n_mbu:
                mbu_creg = ClassicalRegister(n_mbu, "mbu")
                qc.add_register(mbu_creg)
            if key_index:
                key_creg = ClassicalRegister(len(key_index), "mbuk")
                qc.add_register(key_creg)
                qc.metadata = {**(qc.metadata or {}), "mbu_key_clbits": dict(key_index)}
        measured: set[str] = set()
        k = 0
        for nm, qs in self.ops:
            if nm == "x":
                qc.x(qs[0])
            elif nm == "cx":
                qc.cx(*qs)
            elif nm == "ccx":
                qc.ccx(*qs)
            elif nm == "swap":
                qc.swap(*qs)
            elif nm == "cswap":
                qc.cswap(*qs)
            elif nm == "and_c":
                qc.append(AndComputeGate(), list(qs))
            elif nm == "and_u":
                if mode == "dynamic":
                    a, b, t = qs
                    qc.h(t)
                    qc.measure(t, mbu_creg[k])
                    with qc.if_test((mbu_creg[k], 1)):
                        qc.cz(a, b)
                        qc.x(t)
                    k += 1
                else:
                    qc.append(AndUncomputeGate(), list(qs))
            elif nm.startswith(MBU_PREFIX):
                key = op_key(nm)
                bit = key_creg[key_index[key]]
                qc.h(qs[0])
                qc.measure(qs[0], bit)
                with qc.if_test((bit, 1)):
                    qc.x(qs[0])
                measured.add(key)
            elif nm.startswith(ZFIX_PREFIX):
                key = op_key(nm)
                if key not in measured:
                    raise ValueError(f"zfix da chave {key!r} sem mbu anterior no mesmo bloco "
                                     "(o bit clássico da chave tem de existir antes)")
                with qc.if_test((key_creg[key_index[key]], 1)):
                    qc.z(qs[0])
            else:  # pragma: no cover
                raise ValueError(nm)
        return qc


# ---------------------------------------------------------------------------
# Porta multi-controlada decomposta em Toffolis com ancillas limpas
# ---------------------------------------------------------------------------
def mcx(b: RevBuilder, controls: Sequence[Qubit], target: Qubit, pool: AncillaPool,
        ctrl_state: Sequence[int] | int | None = None, mbu: bool = False) -> None:
    """target ^= AND_i [controls[i] == ctrl_state[i]].

    Decomposição em escada (Nielsen–Chuang) com k-2 ancillas limpas do pool:
    2k-3 Toffolis (k >= 3).  Com ``mbu=True`` a escada é computada com ``and_c`` e
    descomputada com ``and_u``: k-1 Toffolis.  ``ctrl_state`` pode ser lista de bits
    (um por controle) ou inteiro (bit i = estado do controle i); padrão = todos 1.
    """
    k = len(controls)
    if ctrl_state is None:
        states = [1] * k
    elif isinstance(ctrl_state, int):
        states = [(ctrl_state >> i) & 1 for i in range(k)]
    else:
        states = list(ctrl_state)
    if len(states) != k:
        raise ValueError("ctrl_state com tamanho errado")
    flips = [c for c, s in zip(controls, states) if s == 0]
    for c in flips:
        b.x(c)
    if k == 0:
        b.x(target)
    elif k == 1:
        b.cx(controls[0], target)
    elif k == 2:
        b.ccx(controls[0], controls[1], target)
    else:
        anc = pool.get(k - 2)
        ladder = RevBuilder()
        comp = ladder.and_c if mbu else ladder.ccx
        comp(controls[0], controls[1], anc[0])
        for i in range(2, k - 1):
            comp(controls[i], anc[i - 2], anc[i - 1])
        b.extend(ladder.ops)
        b.ccx(controls[k - 1], anc[k - 3], target)
        b.extend_inverse(ladder.ops)
        pool.put(anc)
    for c in flips:
        b.x(c)


def new_register(n: int, name: str) -> QuantumRegister:
    return QuantumRegister(n, name)


def bits_of(value: int, n: int) -> list[int]:
    return [(value >> i) & 1 for i in range(n)]
