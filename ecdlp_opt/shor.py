"""Algoritmo de Shor para o ECDLP (Seção 6 da ARQUITETURA) — genérico no grupo.

Visão geral
-----------
Dado um gerador ``G`` de ordem ``r`` e ``H = [m]G``, o algoritmo prepara

    (1/2^t) Σ_{k,ℓ < 2^t} |k>|ℓ>|[k]G + [ℓ]H>

somando ao acumulador (que começa no elemento neutro) as janelas pré-computadas
``T_j[i] = [i·2^{jw}]G`` (e depois ``[i·2^{jw}]H``) controladas pelos w bits da janela,
aplica a transformada de Fourier nos dois registradores de expoente e mede (c, d).

Tudo aqui é independente do grupo: o somador janelado é fornecido por um objeto
:class:`WindowedGroup`.  Há duas implementações:

* :class:`CyclicAdditiveGroup` — grupo aditivo Z_r com elementos codificados como inteiros
  em ``ceil(log2 r)`` qubits e somador janelado sintetizado diretamente como permutação
  (tabela verdade com ANDs lógicos).  Só serve para r pequeno, mas permite validar todo o
  pipeline de Shor (oráculo, Fourier semiclássico, pós-processamento) sem depender da
  aritmética modular nem da adição de pontos.
* :class:`EllipticGroup` — adaptador para curvas elípticas que usa
  ``point_add.window_point_add`` (importado de forma preguiçosa).

Convenção de sinal da transformada de Fourier (usada em TODO o módulo)
---------------------------------------------------------------------
Usamos a transformada no sentido da estimação de fase (QFT†):

    |k>  ->  2^{-t/2} Σ_c exp(-2πi·c·k/2^t) |c>,

aplicada aos dois registradores.  Assim

    Pr[c, d] = Σ_y | 2^{-2t} Σ_{k,ℓ : [k]G+[ℓ]H = y} exp(-2πi(ck + dℓ)/2^t) |²,

que em numpy é ``Σ_y |fft2(1[f == y])|² / 2^{4t}`` (``numpy.fft`` usa o expoente
negativo).  Os picos ficam em c ≈ -j·2^t/r e d ≈ -j·m·2^t/r (mod 2^t); como o sinal é o
mesmo nos dois registradores, ``classical.shor_candidates`` (m = (jm)·j⁻¹ mod r) funciona
sem alteração.  Trocar a convenção para QFT (expoente +) apenas reflete c -> -c, d -> -d.

Circuito semiclássico (Griffiths–Niu)
-------------------------------------
Para o bit k_b (peso 2^b) do expoente, o bit medido é c_s com s = t-1-b (o bit mais
significativo de k produz c_0).  Antes do H/medição de k_b aplica-se a fase
``P(-π·2^{i-s})`` para cada bit já medido ``c_i = 1`` (i < s), condicionada por
``if_test``.  As janelas são processadas da mais significativa para a menos significativa e,
dentro da janela, do qubit mais significativo para o menos significativo; os w qubits de
controle são reciclados com ``reset``.  O registrador clássico ``c`` (``d``) recebe
``c[s] = c_s``, de modo que o seu valor inteiro (little-endian) é exatamente o ``c``
(``d``) de :func:`exact_distribution`.

Probabilidade exata de sucesso (uma única medida)
-------------------------------------------------
Calculada por :func:`exact_success_probability` (t padrão = bits(r) + 1, QFT exata,
candidatos de ``classical.shor_candidates`` com raio 1 e verificação [m]G == H), mínimo e
média sobre TODOS os geradores G e todos os m em [0, r) do grupo Z_r (conferido em
``tests/test_shor_pipeline.py``):

    r = 5  (t=4): mín. 0.7999 (G=1, m=2), média 0.9184
    r = 7  (t=4): mín. 0.8489 (G=1, m=2), média 0.9072
    r = 11 (t=5): mín. 0.8854 (G=1, m=2), média 0.9146
    r = 13 (t=5): mín. 0.8900 (G=1, m=8), média 0.9157

Sem verificação clássica (candidato "cru" de raio 0, :func:`raw_candidate`) a média cai
para ≈0.70–0.78.  A distribuição só depende de (r, m, t) — não da codificação do grupo
nem de w —, logo os mesmos números valem para uma curva com ⟨P⟩ de ordem r.

Simulação no Aer (regras de memória)
------------------------------------
:func:`make_aer_simulator` cria SEMPRE o ``AerSimulator`` com
``max_parallel_threads <= 2`` e ``max_memory_mb <= 2048`` (valores maiores — e os valores
``<= 0``, que no Aer significam "automático" = todos os núcleos / toda a memória — são
trocados pelo teto); as opções de paralelismo ``max_parallel_shots``,
``max_parallel_experiments``, ``mps_omp_threads`` e ``num_threads_per_device`` também são
limitadas a 2.  Os métodos densos (``statevector``, ``density_matrix``, ``unitary``,
``superop``) EXIGEM ``num_qubits`` e são recusados acima de
:data:`DENSE_METHOD_MAX_QUBITS` (statevector: :data:`STATEVECTOR_MAX_QUBITS`); ``'auto'`` e
``'automatic'`` (nome do Aer) escolhem statevector/MPS pela mesma regra; métodos fora da
lista são recusados.  Em *statevector* ativa-se ``shot_branching_enable`` quando o
circuito tem poucas medições (≤ :data:`BRANCHING_MAX_MEASUREMENTS`; ≈10× mais rápido no
modo ``'unitary'``, mesma distribuição).  No modo ``mode='dynamic'`` cada ``and_u`` é uma
medição aleatória e o *branching* degeneraria em um ramo por shot (≈20× mais lento), por
isso fica desligado.

Contagem de qubits
------------------
O número de ancillas é ``len(pool.qubits)`` — os qubits efetivamente CRIADOS pelo
``AncillaPool`` — e não ``pool.high_water``: este também conta os qubits emprestados com
``pool.lend`` (p.ex. ``x`` durante Bézout em ``inplace_mul``), que já pertencem a
registradores de trabalho e seriam contados duas vezes.  Assim ``qubits_semiclassical``
== ``build_shor_circuit(...).num_qubits`` e ``qubits_oracle`` == ``qubits`` sempre.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from math import gcd
from typing import Any, Hashable, Mapping, Sequence

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit

from .classical import Curve, shor_candidates, shor_recover
from .core import AncillaPool, RevBuilder
from .metrics import builder_metrics

Elem = Hashable

#: Limites de recursos do Aer (regras de memória do projeto).
AER_MAX_THREADS = 2
AER_MAX_MEMORY_MB = 2048
#: Maior circuito simulado por vetor de estado (2^22 amplitudes = 64 MiB por ramo).
STATEVECTOR_MAX_QUBITS = 22
#: Teto de qubits dos métodos densos do Aer (memória 2^{k·qubits}); exigem ``num_qubits``.
DENSE_METHOD_MAX_QUBITS = {"statevector": STATEVECTOR_MAX_QUBITS,
                           "density_matrix": STATEVECTOR_MAX_QUBITS // 2,
                           "unitary": STATEVECTOR_MAX_QUBITS // 2,
                           "superop": STATEVECTOR_MAX_QUBITS // 4}
#: Métodos do Aer aceitos sem ``num_qubits`` (memória não exponencial no nº de qubits).
NONDENSE_METHODS = frozenset({"matrix_product_state", "stabilizer"})
#: Opções de paralelismo do Aer limitadas a :data:`AER_MAX_THREADS` (valor -> semântica de 0).
#: ``None``: 0 significa "automático limitado por max_parallel_threads" (mantido);
#: inteiro: valor que substitui 0/negativos.
AER_PARALLEL_OPTIONS = {"max_parallel_experiments": None, "max_parallel_shots": None,
                        "mps_omp_threads": 1, "num_threads_per_device": 1}
#: Acima deste número de medições o *shot branching* do Aer fica desligado por padrão.
BRANCHING_MAX_MEASUREMENTS = 64
#: Teto de 2t em :func:`exact_distribution` (2^{2t} entradas simuladas num único lote).
EXACT_MAX_LOG2_INPUTS = 20


# ===========================================================================
# Abstração: grupo cíclico com somador janelado reversível
# ===========================================================================
class WindowedGroup:
    """Grupo abeliano com codificação em qubits e somador janelado reversível.

    Subclasses devem definir:

    * ``register_sizes`` / ``register_names``: tamanhos (bits) e nomes dos registradores de
      trabalho que guardam um elemento;
    * :meth:`encode` / :meth:`decode`: elemento <-> tupla de inteiros (um por registrador);
    * :meth:`identity`, :meth:`op` (operação do grupo, clássica);
    * :meth:`adder`: o bloco reversível ``|addr>|R> -> |addr>|R + table[addr]>``.

    O resto (multiplicação escalar, ordem, recuperação de m) tem implementação padrão.
    """

    register_sizes: tuple[int, ...] = ()
    register_names: tuple[str, ...] = ()

    # -- operações clássicas ------------------------------------------------
    def identity(self) -> Elem:
        raise NotImplementedError

    def op(self, a: Elem, b: Elem) -> Elem:
        raise NotImplementedError

    def mul(self, k: int, a: Elem) -> Elem:
        """[k]a por dobra-e-soma (k >= 0)."""
        if k < 0:
            raise ValueError("k deve ser >= 0")
        R, A = self.identity(), a
        while k:
            if k & 1:
                R = self.op(R, A)
            A = self.op(A, A)
            k >>= 1
        return R

    def order_of(self, a: Elem) -> int:
        """Ordem de ``a`` (força bruta; grupos pequenos)."""
        e = self.identity()
        k, R = 1, a
        while R != e:
            R = self.op(R, a)
            k += 1
        return k

    def default_t(self, r: int) -> int:
        """Número padrão de bits de cada expoente: bits(r) + 1."""
        return r.bit_length() + 1

    # -- codificação ----------------------------------------------------------
    def encode(self, a: Elem) -> tuple[int, ...]:
        raise NotImplementedError

    def decode(self, values: Sequence[int]) -> Elem:
        raise NotImplementedError

    def make_registers(self, prefix: str = "") -> list[QuantumRegister]:
        """Cria registradores de trabalho novos (um por componente do elemento)."""
        return [QuantumRegister(n, prefix + nm)
                for n, nm in zip(self.register_sizes, self.register_names)]

    # -- bloco reversível -----------------------------------------------------
    def adder(self, b: RevBuilder, addr: Sequence[Qubit], work: Sequence[Sequence[Qubit]],
              pool: AncillaPool, table: Sequence[Elem]) -> None:
        """Emite ``|addr>|R> -> |addr>|R + table[addr]>`` (exato; ancillas limpas)."""
        raise NotImplementedError

    def adder_toffoli(self, w: int, table: Sequence[Elem]) -> int | None:
        """Custo Toffoli exato do somador (se conhecido em forma fechada) ou None."""
        return None

    # -- pós-processamento ----------------------------------------------------
    def recover(self, G: Elem, H: Elem, r: int, c: int, d: int, t: int,
                radius: int = 1) -> int | None:
        """m com [m]G == H a partir de (c, d) (``classical.shor_candidates`` + verificação)."""
        for m in shor_candidates(c, d, r, t, radius):
            if self.mul(m, G) == H:
                return m
        return None


class CyclicAdditiveGroup(WindowedGroup):
    """Grupo aditivo Z_r: elemento = inteiro em [0, r) em ``ceil(log2 r)`` qubits.

    O somador janelado é sintetizado diretamente como permutação (válido só para r
    pequeno) — ver :meth:`adder`.  Serve para testar o pipeline de Shor.
    """

    def __init__(self, r: int):
        if r < 2:
            raise ValueError("r deve ser >= 2")
        self.r = r
        self.nbits = max(1, (r - 1).bit_length())
        self.register_sizes = (self.nbits,)
        self.register_names = ("acc",)

    def __repr__(self) -> str:
        return f"CyclicAdditiveGroup(Z_{self.r})"

    def identity(self) -> int:
        return 0

    def op(self, a: int, b: int) -> int:
        return (a + b) % self.r

    def mul(self, k: int, a: int) -> int:
        return (k * a) % self.r

    def order_of(self, a: int) -> int:
        return self.r // gcd(a % self.r, self.r)

    def encode(self, a: int) -> tuple[int]:
        return (a % self.r,)

    def decode(self, values: Sequence[int]) -> int:
        return int(values[0])

    def adder(self, b: RevBuilder, addr: Sequence[Qubit], work: Sequence[Sequence[Qubit]],
              pool: AncillaPool, table: Sequence[int]) -> None:
        """x <- x + table[addr] mod r (x = ``work[0]``), exato para TODO x de nb bits.

        Usa :func:`truth_table_window_adder` (permutação f_i(x) = x + T[i] mod r para
        x < r, identidade para x >= r).  Ancillas: nb + (m-1), m = w + nb.
        Toffolis: ``2·(m-1)·r·#{i : T[i] ≠ 0}`` (ver :meth:`adder_toffoli`).
        """
        truth_table_window_adder(b, addr, work, pool, [int(v) % self.r for v in table],
                                 self, range(self.r))

    def adder_toffoli(self, w: int, table: Sequence[int]) -> int:
        m = w + self.nbits
        nz = sum(1 for v in table if int(v) % self.r)
        return 2 * (m - 1) * self.r * nz if m >= 2 else 0


class EllipticGroup(WindowedGroup):
    """Adaptador para o grupo de pontos de uma curva elíptica (O codificado como (0, 0)).

    Registradores de trabalho X, Y (n qubits cada).  O somador é
    ``point_add.window_point_add(b, addr, X, Y, points, curve, pool, L)``, importado de forma
    preguiçosa (o módulo é escrito separadamente).

    Pré-condições do ``window_point_add`` (Seção 5 da ARQUITETURA), conferidas em
    :meth:`adder` antes de qualquer porta ser emitida:

    * ``points[0] == O`` e ``points[i] != O`` para todo i != 0 (a classificação
      In_k(P_i) ∈ {O, P_i, −P_i, −2P_i} degenera quando P_i = O);
    * os P_i estão num subgrupo de ordem PRIMA r >= 5 (ordem de ``points[1]``).

    Para uma janela de largura w e G de ordem prima r, ``[i·2^lo]G = O`` com 0 < i < 2^w
    exige r | i, logo a condição equivale a **2^w <= r** (p.ex. a curva de teste com r = 7
    aceita w <= 2, não w = 3) — violações levantam ``ValueError``.  Exceção: uma janela
    cuja tabela é TODA O (p.ex. H = O, isto é, m = 0) é a identidade exata e é pulada
    (nenhuma porta, nenhuma chamada a ``window_point_add``).  H deve estar em ⟨G⟩
    (instância de ECDLP), senão R sai de ⟨P_i⟩ ∪ {O}.
    """

    def __init__(self, curve: Curve, L: int | None = None):
        self.curve = curve
        self.L = L
        self.register_sizes = (curve.n, curve.n)
        self.register_names = ("X", "Y")
        self._order_cache: dict = {}

    def __repr__(self) -> str:
        return f"EllipticGroup({self.curve!r})"

    def identity(self):
        return (0, 0)

    def op(self, a, b):
        return self.curve.add(a, b)

    def mul(self, k: int, a):
        return self.curve.mul(k, a)

    def order_of(self, a) -> int:
        return self.curve.order(a)

    def default_t(self, r: int) -> int:
        """t = n + 1 (Hasse: r <= p + 1 + 2√p < 2^{n+1})."""
        return self.curve.n + 1

    def encode(self, a) -> tuple[int, int]:
        return (int(a[0]), int(a[1]))

    def decode(self, values: Sequence[int]):
        return (int(values[0]), int(values[1]))

    def check_window_points(self, points: Sequence) -> bool:
        """Confere as pré-condições de ``window_point_add`` para a tabela ``points``.

        Devolve False se a tabela é toda O (janela identidade: nada a emitir), True se a
        chamada é válida; levanta ``ValueError`` caso contrário (ver docstring da classe).
        """
        O = self.identity()
        points = list(points)
        if not points or len(points) & (len(points) - 1):
            raise ValueError("a tabela deve ter 2^w entradas")
        if points[0] != O:
            raise ValueError(f"points[0] deve ser O = {O}, recebido {points[0]}")
        if all(P == O for P in points):
            return False
        bad = [i for i, P in enumerate(points) if i and P == O]
        if bad:
            raise ValueError(
                f"points[{bad[0]}] = O com i != 0 ({len(bad)} entrada(s)): window_point_add "
                "exige P_i != O para i != 0, isto é, 2^w <= r (ordem prima do subgrupo); "
                "use uma janela w menor")
        r = self._order(points[1])
        if r < 5 or any(r % d == 0 for d in range(2, math.isqrt(r) + 1)):
            raise ValueError(f"window_point_add exige subgrupo de ordem prima r >= 5 "
                             f"(ordem de {points[1]} = {r})")
        return True

    def _order(self, P) -> int:
        if P not in self._order_cache:
            self._order_cache[P] = self.curve.order(P)
        return self._order_cache[P]

    def adder(self, b, addr, work, pool, table) -> None:
        """``window_point_add`` (exato) após :meth:`check_window_points`.

        Janela com tabela toda O: identidade exata, nada é emitido (nem importado).
        """
        table = list(table)
        if len(table) != 1 << len(addr):
            raise ValueError("tabela deve ter 2^w entradas")
        if not self.check_window_points(table):
            return
        from .point_add import window_point_add  # importação preguiçosa

        X, Y = list(work[0]), list(work[1])
        window_point_add(b, list(addr), X, Y, table, self.curve, pool, L=self.L)

    def recover(self, G, H, r, c, d, t, radius=1):
        return shor_recover(self.curve, G, H, r, c, d, t, radius)


def as_group(obj: Any) -> WindowedGroup:
    """Aceita um :class:`WindowedGroup` ou uma :class:`~ecdlp_opt.classical.Curve`."""
    if isinstance(obj, WindowedGroup):
        return obj
    if isinstance(obj, Curve):
        return EllipticGroup(obj)
    raise TypeError(f"não sei tratar {obj!r} como grupo")


# ---------------------------------------------------------------------------
# Somador janelado por tabela verdade (qualquer grupo pequeno)
# ---------------------------------------------------------------------------
def truth_table_window_adder(b: RevBuilder, addr: Sequence[Qubit],
                             work: Sequence[Sequence[Qubit]], pool: AncillaPool,
                             table: Sequence[Elem], group: WindowedGroup,
                             elements: Sequence[Elem]) -> None:
    """|i>|R> -> |i>|R + table[i]> para todo R em ``elements``; identidade nos demais códigos.

    Síntese direta da permutação (só para grupos pequenos; serve de referência e para
    testar o pipeline de Shor independentemente da aritmética).  O elemento é o código
    concatenado dos registradores de ``work`` (``group.encode``).  Construção "fora do
    lugar e limpa", com y = ancilla do tamanho de R e f_i(R) = R + T[i]:

    1. ``y <- R`` (CX);
    2. ``y ^= f_i(R) XOR R`` (tabela verdade sobre os controles addr‖R) => y = f_i(R);
    3. ``R ^= y`` (CX);
    4. ``R ^= f_i^{-1}(y) XOR y`` (tabela sobre addr‖y) => R = 0;
    5. ``swap(R, y)``; y (= 0) volta ao pool.

    Cada tabela emite, para cada padrão com valor não nulo, uma escada de ``and_c`` com
    m-1 Toffolis (m = w + bits(R)), CX do valor e descomputação por ``and_u`` (0 Toffoli);
    padrões com f_i(R) = R não custam nada.  Ancillas: bits(R) + (m-1).
    Toffolis: ``2·(m-1)·#{(i, R) : f_i(R) ≠ R}``.
    """
    regs = [list(reg) for reg in work]
    R = [q for reg in regs for q in reg]
    offs, acc = [], 0
    for reg in regs:
        offs.append(acc)
        acc += len(reg)

    def code(e) -> int:
        return sum(int(v) << o for v, o in zip(group.encode(e), offs))

    w = len(addr)
    if len(table) != 1 << w:
        raise ValueError("tabela deve ter 2^w entradas")
    addr = list(addr)
    ent1, ent2 = [], []
    for i, Ti in enumerate(table):
        for e in elements:
            ce, cf = code(e), code(group.op(e, Ti))
            ent1.append((i | (ce << w), cf ^ ce))  # chaveado por (i, R)
            ent2.append((i | (cf << w), cf ^ ce))  # chaveado por (i, y = f_i(R))
    y = pool.get(len(R))
    b.copy(R, y)
    _truth_table_xor(b, addr + R, ent1, y, pool)
    b.copy(y, R)
    _truth_table_xor(b, addr + y, ent2, R, pool)
    b.swap_regs(R, y)
    pool.put(y)


def _truth_table_xor(b: RevBuilder, controls: Sequence[Qubit],
                     entries: Sequence[tuple[int, int]], targets: Sequence[Qubit],
                     pool: AncillaPool) -> None:
    """targets ^= valor[p] quando o padrão dos ``controls`` (little-endian) vale p.

    ``entries``: pares (p, valor); valores nulos são ignorados.  Para cada padrão: X nos
    controles cujo bit é 0 (só as diferenças em relação ao padrão anterior), escada de
    ``and_c`` (m-1 Toffolis, m-1 ancillas), CX do valor e descomputação por ``and_u``.
    """
    m = len(controls)
    todo = sorted((p, v) for p, v in entries if v)
    if not todo:
        return
    anc = pool.get(m - 1) if m >= 2 else []
    flipped = [False] * m
    for p, v in todo:
        for i in range(m):
            want = not ((p >> i) & 1)
            if flipped[i] != want:
                b.x(controls[i])
                flipped[i] = want
        if m == 0:
            b.x_const(targets, v)
        elif m == 1:
            b.cx_const(controls[0], targets, v)
        else:
            ladder = RevBuilder()
            ladder.and_c(controls[0], controls[1], anc[0])
            for i in range(2, m):
                ladder.and_c(controls[i], anc[i - 2], anc[i - 1])
            b.extend(ladder.ops)
            b.cx_const(anc[m - 2], targets, v)
            b.extend_inverse(ladder.ops)
    for i in range(m):
        if flipped[i]:
            b.x(controls[i])
    pool.put(anc)


# ===========================================================================
# Janelas e oráculo reversível
# ===========================================================================
def window_layout(t: int, w: int) -> list[tuple[int, int]]:
    """Janelas (lo, largura) de um expoente de t bits, da menos para a mais significativa."""
    if t < 1 or w < 1:
        raise ValueError("t e w devem ser >= 1")
    return [(lo, min(w, t - lo)) for lo in range(0, t, w)]


def window_table(group: WindowedGroup, base: Elem, lo: int, width: int) -> list[Elem]:
    """T[i] = [i·2^lo]·base para i em [0, 2^width)."""
    step = group.mul(1 << lo, base)
    out = [group.identity()]
    for _ in range(1, 1 << width):
        out.append(group.op(out[-1], step))
    return out


@dataclass
class ShorOracle:
    """Oráculo reversível |k>|ℓ>|0> -> |k>|ℓ>|[k]G + [ℓ]H> (todas as janelas, 2t endereços)."""

    builder: RevBuilder
    k: list[Qubit]
    l: list[Qubit]
    work: list[list[Qubit]]
    work_regs: list[QuantumRegister]
    pool: AncillaPool
    t: int
    w: int
    layout: list[tuple[int, int]]
    additions: int

    @property
    def qubits(self) -> list[Qubit]:
        """Universo de qubits: k, ℓ, trabalho e ancillas (nesta ordem)."""
        out = list(self.k) + list(self.l)
        for reg in self.work:
            out += list(reg)
        return out + self.pool.qubits

    @property
    def ancillas(self) -> int:
        """Ancillas efetivamente criadas pelo pool (``len(pool.qubits)``).

        Não use ``pool.high_water``: ele também conta qubits emprestados com ``pool.lend``
        (que já são registradores de trabalho) e superestima o total de qubits.
        """
        return len(self.pool.qubits)


def build_oracle(group: WindowedGroup | Curve, G: Elem, H: Elem, t: int,
                 w: int = 1) -> ShorOracle:
    """Constrói o oráculo reversível completo (sem Fourier) com 2t qubits de endereço.

    Começa preparando o neutro no acumulador (``x_const``) e aplica, para k e depois ℓ,
    as janelas da mais significativa para a menos (mesma ordem do circuito semiclássico).
    Número de adições janeladas: ``2·ceil(t/w)``.
    """
    group = as_group(group)
    kreg = list(QuantumRegister(t, "k"))
    lreg = list(QuantumRegister(t, "l"))
    work_regs = group.make_registers()
    work = [list(r) for r in work_regs]
    pool = AncillaPool("anc")
    b = RevBuilder()
    for reg, val in zip(work, group.encode(group.identity())):
        b.x_const(reg, val)
    layout = window_layout(t, w)
    adds = 0
    for addr_reg, base in ((kreg, G), (lreg, H)):
        for lo, width in reversed(layout):
            table = window_table(group, base, lo, width)
            group.adder(b, addr_reg[lo:lo + width], work, pool, table)
            adds += 1
    return ShorOracle(b, kreg, lreg, work, work_regs, pool, t, w, layout, adds)


# ===========================================================================
# Simulação bit-sliced com verificação MBU (and_c / and_u)
# ===========================================================================
class OracleCheckError(AssertionError):
    """Falha de verificação do oráculo/bloco reversível.

    Levantada EXPLICITAMENTE (``raise``), portanto não desaparece com ``python -O``.
    Subclasse de ``AssertionError`` por compatibilidade com o comportamento anterior.
    """


def _bits_to_col(bits: np.ndarray) -> int:
    """Vetor de bits (caso j = bit j) -> coluna bit-sliced (inteiro Python)."""
    packed = np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little")
    return int.from_bytes(packed.tobytes(), "little")


def _col_to_bits(col: int, batch: int) -> np.ndarray:
    """Coluna bit-sliced -> vetor uint8 com ``batch`` bits (O(batch), via numpy)."""
    raw = np.frombuffer(col.to_bytes((batch + 7) // 8, "little"), dtype=np.uint8)
    return np.unpackbits(raw, bitorder="little")[:batch]


@dataclass
class CheckedSimulation:
    """Estado final de :func:`simulate_checked` (uma coluna bit-sliced por qubit).

    ``measured``: {chave (texto): coluna bit-sliced do valor medido por ``mbu:<chave>``}.
    """

    state: list[int]
    index: dict
    batch: int
    measured: dict = field(default_factory=dict)

    def values(self, reg: Sequence[Qubit]) -> np.ndarray:
        """Valor inteiro (little-endian) de ``reg`` em cada caso (``int64``, O(batch·|reg|))."""
        if len(reg) > 62:
            raise ValueError("registrador grande demais para int64")
        out = np.zeros(self.batch, dtype=np.int64)
        for i, q in enumerate(reg):
            out |= _col_to_bits(self.state[self.index[q]], self.batch).astype(np.int64) << i
        return out

    def dirty_cases(self, qubits: Sequence[Qubit]) -> np.ndarray:
        """Índices dos casos em que algum dos ``qubits`` NÃO terminou em |0>."""
        acc = 0
        for q in qubits:
            acc |= self.state[self.index[q]]
        return np.flatnonzero(_col_to_bits(acc, self.batch))


def simulate_checked(ops, qubits: Sequence[Qubit],
                     inputs: Sequence[tuple[Sequence[Qubit], Sequence[int]]] = (),
                     batch: int | None = None, *,
                     require_fixed: bool = True) -> CheckedSimulation:
    """Simulação bit-sliced (mesmo modelo de ``revsim``) que CONFERE cada porta MBU.

    ``ops``: lista de portas de ``RevBuilder`` (ou o próprio builder); portas aceitas:
    ``x, cx, ccx, swap, cswap, and_c, and_u, mbu:<chave>, zfix:<chave>``.  Em cada
    ``and_c`` o alvo deve valer 0 e em cada ``and_u`` o alvo deve valer o AND dos
    controles, em TODOS os casos do lote — caso contrário levanta
    :class:`OracleCheckError` (índice da porta e 1º caso inválido).  Fora isso a
    semântica é a do ``revsim`` (and_c/and_u = CCX).

    Medições com chave: ``mbu:<chave>`` registra o valor do qubit em cada caso sob a chave
    e zera o qubit (erro se a chave já teve ``mbu``); ``zfix:<chave>`` exige que o qubit
    valha EXATAMENTE o valor registrado em todos os casos (erro se diferente, se a chave
    não teve ``mbu`` antes ou se já teve ``zfix``) e não altera o estado.  Ao final, com
    ``require_fixed=True`` (padrão), é erro alguma chave ter ficado sem ``zfix`` (use
    ``False`` só para simular um trecho parcial).  Os valores medidos ficam em
    ``CheckedSimulation.measured``.

    ``inputs``: pares (registrador, valores por caso); demais qubits começam em 0.  O
    empacotamento e a leitura usam numpy (O(batch) por qubit), ao contrário de
    ``revsim.SimResult.read``.
    """
    ops = ops.ops if hasattr(ops, "ops") else ops
    qubits = list(qubits)
    index = {q: i for i, q in enumerate(qubits)}
    if batch is None:
        batch = max((len(v) for _, v in inputs), default=1)
    mask = (1 << batch) - 1
    s = [0] * len(qubits)
    for reg, vals in inputs:
        vals = np.asarray(vals, dtype=np.int64)
        if vals.shape != (batch,):
            raise ValueError("todas as listas de entrada devem ter o tamanho do lote")
        if vals.size and (vals.min() < 0 or int(vals.max()) >> len(reg)):
            raise ValueError("valor de entrada não cabe no registrador")
        for i, q in enumerate(reg):
            s[index[q]] ^= _bits_to_col((vals >> i) & 1)

    def first_case(col: int) -> int:
        return (col & -col).bit_length() - 1

    measured: dict[str, int] = {}
    fixed: set[str] = set()
    for pos, (nm, qs) in enumerate(ops):
        ii = [index[q] for q in qs]
        if nm == "x":
            s[ii[0]] ^= mask
        elif nm == "cx":
            s[ii[1]] ^= s[ii[0]]
        elif nm in ("ccx", "and_c", "and_u"):
            prod = s[ii[0]] & s[ii[1]]
            if nm == "and_c" and s[ii[2]]:
                bad = s[ii[2]]
                raise OracleCheckError(
                    f"and_c #{pos} com alvo != 0 em {bad.bit_count()} caso(s) "
                    f"(1º caso: {first_case(bad)})")
            if nm == "and_u" and s[ii[2]] != prod:
                bad = s[ii[2]] ^ prod
                raise OracleCheckError(
                    f"and_u #{pos} com alvo != AND dos controles em {bad.bit_count()} "
                    f"caso(s) (1º caso: {first_case(bad)})")
            s[ii[2]] ^= prod
        elif nm == "swap":
            s[ii[0]], s[ii[1]] = s[ii[1]], s[ii[0]]
        elif nm == "cswap":
            d = (s[ii[1]] ^ s[ii[2]]) & s[ii[0]]
            s[ii[1]] ^= d
            s[ii[2]] ^= d
        elif nm.startswith("mbu:"):
            key = nm[4:]
            if key in measured:
                raise OracleCheckError(f"mbu #{pos}: chave {key!r} medida duas vezes")
            measured[key] = s[ii[0]]
            s[ii[0]] = 0
        elif nm.startswith("zfix:"):
            key = nm[5:]
            if key not in measured:
                raise OracleCheckError(f"zfix #{pos}: chave {key!r} sem mbu anterior")
            if key in fixed:
                raise OracleCheckError(f"zfix #{pos}: chave {key!r} corrigida duas vezes")
            if s[ii[0]] != measured[key]:
                bad = s[ii[0]] ^ measured[key]
                raise OracleCheckError(
                    f"zfix #{pos} (chave {key!r}): qubit != valor medido no mbu em "
                    f"{bad.bit_count()} caso(s) (1º caso: {first_case(bad)})")
            fixed.add(key)
        else:
            raise ValueError(f"porta não suportada: {nm}")
    if require_fixed and len(fixed) != len(measured):
        pending = sorted(k for k in measured if k not in fixed)
        raise OracleCheckError(f"{len(pending)} chave(s) de mbu sem zfix: {pending[:5]}")
    return CheckedSimulation(s, index, batch, measured)


# ===========================================================================
# Distribuição exata
# ===========================================================================
@dataclass
class ExactDistribution:
    """Resultado de :func:`exact_distribution`.

    ``probs[c, d]`` = Pr[medir (c, d)] (convenção QFT†, ver docstring do módulo).
    """

    probs: np.ndarray
    t: int
    w: int
    r: int
    m: int | None
    oracle_metrics: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return 1 << self.t


def discrete_log(group: WindowedGroup, G: Elem, H: Elem, r: int | None = None) -> int | None:
    """m em [0, r) com [m]G == H (força bruta; só para grupos pequenos)."""
    if r is None:
        r = group.order_of(G)
    R = group.identity()
    for m in range(r):
        if R == H:
            return m
        R = group.op(R, G)
    return None


def exact_distribution(group: WindowedGroup | Curve, G: Elem, H: Elem, t: int | None = None,
                       w: int = 1) -> ExactDistribution:
    """Distribuição exata de (c, d) do algoritmo de Shor via simulação reversível.

    1. Constrói o oráculo com 2t qubits de endereço (:func:`build_oracle`).
    2. Simula TODAS as 2^{2t} entradas (k, ℓ) num único lote com
       :func:`simulate_checked` (bit-sliced como o ``revsim``), que confere em todos os
       casos que cada ``and_c`` encontra alvo 0 e cada ``and_u`` alvo = AND dos controles.
    3. Confere: ancillas limpas em todos os casos, registradores k, ℓ preservados e
       acumulador = [k]G + [ℓ]H (inclusive qubits emprestados com ``pool.lend``, que
       pertencem aos registradores de trabalho).  Falhas levantam
       :class:`OracleCheckError` explicitamente (não somem com ``python -O``).
    4. Agrupa por elemento de saída y e calcula Pr[c, d] = Σ_y |fft2(1[f=y])|² / N⁴.

    Memória/tempo: o lote tem 2^{2t} casos (um bit por caso em cada qubit); recusa-se
    2t > :data:`EXACT_MAX_LOG2_INPUTS` (ValueError).  Leitura, comparação e rótulos são
    vetorizados (numpy), logo o custo é O(#portas·2^{2t}/64 + #elementos·N² log N): Z_5 com
    2t = 20 leva poucos segundos (o ``revsim.SimResult.read`` é O(lote²) e levava ≈250 s).
    ``oracle_metrics['ancillas']`` = ancillas criadas (``len(pool.qubits)``).
    """
    group = as_group(group)
    r = group.order_of(G)
    if t is None:
        t = group.default_t(r)
    if 2 * t > EXACT_MAX_LOG2_INPUTS:
        raise ValueError(f"2t = {2 * t} > {EXACT_MAX_LOG2_INPUTS}: lote grande demais")
    N = 1 << t
    orc = build_oracle(group, G, H, t, w)
    jj = np.arange(N * N, dtype=np.int64)
    ks, ls = jj >> t, jj & (N - 1)  # caso j = k·N + ℓ
    sim = simulate_checked(orc.builder, orc.qubits, inputs=[(orc.k, ks), (orc.l, ls)],
                           batch=N * N)
    dirty = sim.dirty_cases(orc.pool.qubits)
    if dirty.size:
        j0 = int(dirty[0])
        raise OracleCheckError(f"ancillas sujas em {dirty.size} casos "
                               f"(ex.: k={j0 >> t}, l={j0 & (N - 1)})")
    if not (np.array_equal(sim.values(orc.k), ks) and np.array_equal(sim.values(orc.l), ls)):
        raise OracleCheckError("registradores de expoente alterados")
    # código inteiro de um elemento = concatenação dos registradores de trabalho
    offs, acc = [], 0
    for reg in orc.work:
        offs.append(acc)
        acc += len(reg)

    def code(e) -> int:
        return sum(int(v) << o for v, o in zip(group.encode(e), offs))

    def element(cd: int):
        return group.decode([(cd >> o) & ((1 << len(reg)) - 1)
                             for o, reg in zip(offs, orc.work)])

    # valores esperados [k]G + [ℓ]H: só dependem das classes de [k]G e [ℓ]H
    def classes(base):
        ids, elems, seen, e = [], [], {}, group.identity()
        for _ in range(N):
            ids.append(seen.setdefault(e, len(seen)))
            if ids[-1] == len(elems):
                elems.append(e)
            e = group.op(e, base)
        return np.asarray(ids, dtype=np.int64), elems

    idk, elG = classes(G)
    idl, elH = classes(H)
    pair = np.array([[code(group.op(a, c)) for c in elH] for a in elG], dtype=np.int64)
    expected = pair[idk[ks], idl[ls]]
    got = sim.values([q for reg in orc.work for q in reg])
    wrong = np.flatnonzero(got != expected)
    if wrong.size:
        j0 = int(wrong[0])
        raise OracleCheckError(
            f"acumulador errado em {wrong.size} casos (ex.: k={j0 >> t}, l={j0 & (N - 1)}: "
            f"{element(int(got[j0]))} != {element(int(expected[j0]))})")
    _, labels = np.unique(got, return_inverse=True)
    labels = labels.reshape(N, N)
    probs = np.zeros((N, N))
    for y in range(int(labels.max()) + 1):
        amp = np.fft.fft2((labels == y).astype(float))
        probs += amp.real ** 2 + amp.imag ** 2
    probs /= float(N) ** 4
    met = builder_metrics(orc.builder, orc.qubits)
    met["ancillas"] = orc.ancillas
    met["additions"] = orc.additions
    return ExactDistribution(probs, t, w, r, discrete_log(group, G, H, r), met)


# ===========================================================================
# Pós-processamento
# ===========================================================================
def raw_candidate(c: int, d: int, r: int, t: int) -> int | None:
    """Candidato "cru" (raio 0, sem verificação): round(d·r/N)·round(c·r/N)^{-1} mod r."""
    cand = shor_candidates(c, d, r, t, radius=0)
    return cand[0] if cand else None


def recovery_distribution(group: WindowedGroup | Curve, G: Elem, H: Elem,
                          dist: ExactDistribution, radius: int = 1,
                          validated: bool = True, eps: float = 1e-12) -> dict:
    """Probabilidade de cada m recuperado (None = falha) segundo a distribuição exata.

    ``validated=True``: usa ``group.recover`` (candidatos com raio ``radius`` + verificação
    [m]G == H).  ``validated=False``: usa :func:`raw_candidate` (sem verificação), o que
    testa de fato a informação contida em (c, d).
    """
    group = as_group(group)
    out: dict = {}
    P = dist.probs
    for c, d in zip(*np.nonzero(P > eps)):
        c, d = int(c), int(d)
        if validated:
            m = group.recover(G, H, dist.r, c, d, dist.t, radius)
        else:
            m = raw_candidate(c, d, dist.r, dist.t)
        out[m] = out.get(m, 0.0) + float(P[c, d])
    return out


def exact_success_probability(group, G, H, dist: ExactDistribution, radius: int = 1) -> float:
    """Pr[uma única medida (c, d) devolve o m correto] (com verificação clássica)."""
    if dist.m is None:
        raise ValueError("H não está no subgrupo gerado por G")
    return recovery_distribution(group, G, H, dist, radius).get(dist.m, 0.0)


@dataclass
class ShorResult:
    """Resultado do pós-processamento de amostras (c, d)."""

    m: int | None                 # estimativa por voto majoritário (None se nada recuperado)
    success_rate: float           # fração dos shots cujo m recuperado == m estimado/correto
    votes: dict                   # m recuperado (ou None) -> número de shots
    shots: int
    counts: dict                  # (c, d) -> número de shots
    t: int | None = None          # bits de cada expoente (preenchido por shor_aer)
    metrics: dict = field(default_factory=dict)  # recursos do circuito (shor_aer)


def postprocess(counts: Mapping, group: WindowedGroup | Curve, G: Elem, H: Elem, t: int,
                r: int | None = None, radius: int = 1, m_true: int | None = None,
                circuit: QuantumCircuit | None = None) -> ShorResult:
    """Recupera m de cada shot e faz voto majoritário.

    ``counts``: dicionário (c, d) -> n, ou contagens brutas do Qiskit (strings) quando
    ``circuit`` é fornecido (ver :func:`counts_to_cd`).  ``success_rate`` é a fração de
    shots que recuperam ``m_true`` (se dado) ou o m vencedor.
    """
    group = as_group(group)
    if circuit is not None:
        counts = counts_to_cd(counts, circuit)
    if r is None:
        r = group.order_of(G)
    votes: Counter = Counter()
    cache: dict = {}
    shots = 0
    for (c, d), n in counts.items():
        if (c, d) not in cache:
            cache[(c, d)] = group.recover(G, H, r, c, d, t, radius)
        votes[cache[(c, d)]] += n
        shots += n
    good = {m: v for m, v in votes.items() if m is not None}
    m_hat = max(good, key=good.get) if good else None
    ref = m_true if m_true is not None else m_hat
    rate = votes.get(ref, 0) / shots if shots and ref is not None else 0.0
    return ShorResult(m_hat, rate, dict(votes), shots, dict(counts))


def total_variation_distance(counts: Mapping[tuple[int, int], int], probs: np.ndarray) -> float:
    """TVD entre a distribuição empírica (contagens (c, d)) e ``probs[c, d]``."""
    shots = sum(counts.values())
    emp = np.zeros_like(probs)
    for (c, d), n in counts.items():
        emp[c, d] += n / shots
    return 0.5 * float(np.abs(emp - probs).sum())


# ===========================================================================
# Circuito dinâmico semiclássico
# ===========================================================================
def _compose_block(qc: QuantumCircuit, blk: QuantumCircuit, tag: str) -> None:
    """Anexa um bloco exportado por ``to_qiskit`` (mesmos objetos Qubit) ao circuito."""
    clbits = []
    if blk.num_clbits:
        creg = ClassicalRegister(blk.num_clbits, tag)
        qc.add_register(creg)
        clbits = list(creg)
    qc.compose(blk, qubits=list(blk.qubits), clbits=clbits, inplace=True)


def build_shor_circuit(group: WindowedGroup | Curve, G: Elem, H: Elem, t: int | None = None,
                       w: int = 1, mode: str = "unitary",
                       approx_degree: int | None = None) -> QuantumCircuit:
    """Circuito de Shor **dinâmico** semiclássico (Griffiths–Niu) com w qubits reciclados.

    Registradores: ``ctl`` (w qubits de controle), registradores de trabalho do grupo,
    ``anc`` (ancillas do pool), e os clássicos ``c`` (t bits, expoente de G) e ``d``
    (t bits, expoente de H); em ``mode='dynamic'`` também ``mbu<i>`` (medições das
    descomputações ``and_u``).  Para cada registrador (G e depois H) e cada janela, da mais
    significativa para a menos: ``H^w``; soma janelada de ``[i·2^{lo}]G`` (bloco reversível
    exportado por ``RevBuilder.to_qiskit``); para cada qubit da janela (do mais para o
    menos significativo, bit b = lo+q, índice medido s = t-1-b): fases
    ``P(-π·2^{i-s})`` condicionadas (``if_test``) aos bits já medidos ``c_i = 1``, ``H``,
    medição em ``c[s]``; por fim ``reset`` dos w qubits.

    ``approx_degree``: se dado, omite as correções com s - i > approx_degree (QFT
    aproximada); padrão: exata.  ``qc.metadata`` guarda t, w, r, os nomes dos clássicos,
    ``additions`` e ``ancillas`` (= ``len(pool.qubits)``, os qubits do registrador ``anc``;
    qubits emprestados com ``pool.lend`` já estão nos registradores de trabalho), de modo
    que ``qc.num_qubits == wmax + trabalho + ancillas``.
    """
    group = as_group(group)
    r = group.order_of(G)
    if t is None:
        t = group.default_t(r)
    layout = window_layout(t, w)
    wmax = max(width for _, width in layout)
    ctl = QuantumRegister(wmax, "ctl")
    work_regs = group.make_registers()
    work = [list(reg) for reg in work_regs]
    pool = AncillaPool("anc")

    # 1. grava todos os blocos reversíveis (compartilhando o mesmo pool)
    prep = RevBuilder()
    for reg, val in zip(work, group.encode(group.identity())):
        prep.x_const(reg, val)
    steps = []  # (nome do clássico, lo, largura, builder)
    for cname, base in (("c", G), ("d", H)):
        for lo, width in reversed(layout):
            blk = RevBuilder()
            group.adder(blk, list(ctl)[:width], work, pool, window_table(group, base, lo, width))
            steps.append((cname, lo, width, blk))

    # 2. monta o circuito
    creg_c = ClassicalRegister(t, "c")
    creg_d = ClassicalRegister(t, "d")
    regs = [ctl, *work_regs]
    anc_reg = pool.register()
    qc = QuantumCircuit(*regs, *([anc_reg] if anc_reg is not None else []), creg_c, creg_d,
                        name="shor_semiclassical")
    if prep.ops:
        _compose_block(qc, prep.to_qiskit(regs, pool), "prep")
    for idx, (cname, lo, width, blk) in enumerate(steps):
        creg = creg_c if cname == "c" else creg_d
        qc.h(ctl[:width])
        _compose_block(qc, blk.to_qiskit(regs, pool, mode=mode), f"mbu{idx}")
        for q in reversed(range(width)):
            s = t - 1 - (lo + q)
            for i in range(s):
                if approx_degree is not None and s - i > approx_degree:
                    continue
                with qc.if_test((creg[i], 1)):
                    qc.p(-math.pi * 2.0 ** (i - s), ctl[q])
            qc.h(ctl[q])
            qc.measure(ctl[q], creg[s])
        qc.reset(ctl[:width])
    qc.metadata = {"t": t, "w": w, "r": r, "c_reg": "c", "d_reg": "d",
                   "additions": len(steps), "ancillas": len(pool.qubits)}
    return qc


def counts_to_cd(raw_counts: Mapping[str, int], circuit: QuantumCircuit) -> dict:
    """Converte contagens do Qiskit (strings) em {(c, d): n} usando os registradores c e d.

    No Qiskit cada chave tem os registradores clássicos separados por espaço, na ordem
    inversa de ``circuit.cregs``, cada um em big-endian.
    """
    names = [cr.name for cr in circuit.cregs]
    md = circuit.metadata or {}
    ic, id_ = names.index(md.get("c_reg", "c")), names.index(md.get("d_reg", "d"))
    out: Counter = Counter()
    for key, n in raw_counts.items():
        parts = key.split()
        if len(parts) != len(names):  # chave sem espaços: corta pelos tamanhos
            flat, parts, pos = key.replace(" ", ""), [], 0
            for cr in reversed(circuit.cregs):
                parts.append(flat[pos:pos + cr.size])
                pos += cr.size
        parts = parts[::-1]  # agora na ordem de circuit.cregs
        out[(int(parts[ic], 2), int(parts[id_], 2))] += n
    return dict(out)


def make_aer_simulator(method: str = "matrix_product_state", num_qubits: int | None = None,
                       shot_branching: bool | None = None,
                       num_measurements: int | None = None, **options):
    """``AerSimulator`` dentro das regras de memória do projeto.

    * ``max_parallel_threads`` e ``max_memory_mb`` valem no máximo :data:`AER_MAX_THREADS`
      e :data:`AER_MAX_MEMORY_MB`: valores maiores são reduzidos e valores ``<= 0`` (no Aer,
      "automático" = todos os núcleos / toda a memória) viram o próprio teto;
    * opções de paralelismo de :data:`AER_PARALLEL_OPTIONS` (``max_parallel_shots``,
      ``max_parallel_experiments``, ``mps_omp_threads``, ``num_threads_per_device``), se
      passadas, ficam em no máximo :data:`AER_MAX_THREADS` (0 em ``max_parallel_shots``/
      ``max_parallel_experiments`` é mantido: no Aer significa "até max_parallel_threads");
    * ``method='auto'`` ou ``'automatic'`` (nome do Aer, que NÃO conhece as regras do
      projeto): exige ``num_qubits``; ``'statevector'`` se ``num_qubits <=
      STATEVECTOR_MAX_QUBITS``, senão ``'matrix_product_state'``;
    * métodos densos (:data:`DENSE_METHOD_MAX_QUBITS`: ``statevector``, ``density_matrix``,
      ``unitary``, ``superop``): ``num_qubits`` é OBRIGATÓRIO e limitado pelo teto do
      método (ValueError);
    * :data:`NONDENSE_METHODS` (``matrix_product_state``, ``stabilizer``) dispensam
      ``num_qubits``; qualquer outro método é recusado (ValueError);
    * ``shot_branching`` (padrão: ligado só em *statevector* e se ``num_measurements`` for
      None ou ≤ :data:`BRANCHING_MAX_MEASUREMENTS`): ``shot_branching_enable`` do Aer — os
      shots compartilham o estado até cada medição (o MPS ignora a opção).
    """
    from qiskit_aer import AerSimulator

    if method in ("auto", "automatic"):
        if num_qubits is None:
            raise ValueError(f"method={method!r} exige num_qubits")
        method = ("statevector" if num_qubits <= STATEVECTOR_MAX_QUBITS
                  else "matrix_product_state")
    if method in DENSE_METHOD_MAX_QUBITS:
        cap = DENSE_METHOD_MAX_QUBITS[method]
        if num_qubits is None:
            raise ValueError(f"method={method!r} exige num_qubits (teto {cap} qubits)")
        if num_qubits > cap:
            raise ValueError(f"{method} com {num_qubits} qubits > {cap}: "
                             "use method='matrix_product_state'")
    elif method not in NONDENSE_METHODS:
        raise ValueError(f"método do Aer não permitido: {method!r} (use 'matrix_product_state', "
                         f"'auto' ou um de {sorted(DENSE_METHOD_MAX_QUBITS)})")
    opts = dict(options)

    def capped(value, cap: int, nonpositive: int | None) -> int:
        """min(value, cap); valores <= 0 viram ``nonpositive`` (None: mantidos)."""
        v = int(cap if value is None else value)
        if v <= 0:
            return v if nonpositive is None else nonpositive
        return min(v, cap)

    opts["max_parallel_threads"] = capped(opts.get("max_parallel_threads"), AER_MAX_THREADS,
                                          AER_MAX_THREADS)
    opts["max_memory_mb"] = capped(opts.get("max_memory_mb"), AER_MAX_MEMORY_MB,
                                   AER_MAX_MEMORY_MB)
    for key, nonpositive in AER_PARALLEL_OPTIONS.items():
        if opts.get(key) is not None:
            opts[key] = capped(opts[key], AER_MAX_THREADS, nonpositive)
    if shot_branching is None:
        shot_branching = method == "statevector" and (
            num_measurements is None or num_measurements <= BRANCHING_MAX_MEASUREMENTS)
    if shot_branching:
        opts["shot_branching_enable"] = True
    return AerSimulator(method=method, **opts)


def run_shor_aer(circuit: QuantumCircuit, shots: int = 2000,
                 method: str = "matrix_product_state", seed: int | None = None,
                 shot_branching: bool | None = None, **options) -> dict:
    """Executa o circuito no ``AerSimulator`` e devolve {(c, d): n}.

    O simulador vem de :func:`make_aer_simulator` (≤ 2 threads, ≤ 2048 MB, statevector só
    até :data:`STATEVECTOR_MAX_QUBITS` qubits; ``method='auto'`` escolhe sozinho;
    *shot branching* por padrão só em statevector com ≤
    :data:`BRANCHING_MAX_MEASUREMENTS` medições).  O circuito é transpilado para o backend
    (as portas ``and_c``/``and_u`` viram CCX pela definição; no modo ``'dynamic'`` o
    ``and_u`` já é H + medição + correção).  Opções extras vão para o ``AerSimulator``.
    """
    from qiskit import transpile

    n_meas = circuit.count_ops().get("measure", 0)
    sim = make_aer_simulator(method, circuit.num_qubits, shot_branching, n_meas, **options)
    tqc = transpile(circuit, sim, optimization_level=0)
    res = sim.run(tqc, shots=shots, seed_simulator=seed).result()
    return counts_to_cd(res.get_counts(), circuit)


def shor_aer(group: WindowedGroup | Curve, G: Elem, H: Elem, t: int | None = None,
             w: int = 1, shots: int = 2000, method: str = "matrix_product_state",
             seed: int | None = None, mode: str = "unitary", radius: int = 1,
             m_true: int | None = None, **options) -> ShorResult:
    """Pipeline completo no Aer: circuito semiclássico -> amostras -> m por voto majoritário.

    Constrói :func:`build_shor_circuit`, executa com :func:`run_shor_aer` (MPS por padrão)
    e pós-processa com :func:`postprocess` (para curvas, ``classical.shor_recover``: cada
    shot gera candidatos com raio ``radius`` verificados por [m]P == Q; vence o m mais
    votado).  ``result.metrics`` traz qubits, contagem de operações, número de medições,
    ``if_else`` e ``reset`` do circuito dinâmico; ``result.t`` = bits de cada expoente.
    """
    group = as_group(group)
    qc = build_shor_circuit(group, G, H, t=t, w=w, mode=mode)
    t = qc.metadata["t"]
    counts = run_shor_aer(qc, shots=shots, method=method, seed=seed, **options)
    res = postprocess(counts, group, G, H, t, r=qc.metadata["r"], radius=radius,
                      m_true=m_true)
    ops = dict(qc.count_ops())
    res.t = t
    res.metrics = {"qubits": qc.num_qubits, "clbits": qc.num_clbits, "count_ops": ops,
                   "measure": ops.get("measure", 0), "if_else": ops.get("if_else", 0),
                   "reset": ops.get("reset", 0), "w": w, "r": qc.metadata["r"],
                   "additions": qc.metadata["additions"],
                   "ancillas": qc.metadata["ancillas"]}
    return res


# ===========================================================================
# Métricas
# ===========================================================================
def shor_metrics(group: WindowedGroup | Curve, G: Elem, H: Elem, t: int | None = None,
                 w: int = 1) -> dict:
    """Recursos do algoritmo completo de Shor.

    * ``toffoli``, ``toffoli_depth``, ``gates``...: ``metrics.builder_metrics`` do oráculo
      reversível (idênticos no circuito semiclássico, que usa os mesmos blocos);
    * ``additions`` = 2·ceil(t/w) adições janeladas (janelas identidade puladas pelo
      adaptador de curvas também contam);
    * ``ancillas`` = qubits CRIADOS pelo pool (``len(pool.qubits)``; não ``high_water``,
      que conta em dobro os qubits emprestados com ``pool.lend``);
    * ``qubits_oracle`` = 2t + trabalho + ancillas (versão com registradores completos)
      == ``qubits``;
    * ``qubits_semiclassical`` = min(w, t) + trabalho + ancillas (controles reciclados)
      == ``build_shor_circuit(...).num_qubits``;
    * ``measurements`` = 2t; ``phase_corrections`` = t(t-1) (QFT semiclássica exata).
    """
    group = as_group(group)
    r = group.order_of(G)
    if t is None:
        t = group.default_t(r)
    orc = build_oracle(group, G, H, t, w)
    met = builder_metrics(orc.builder, orc.qubits)
    work_q = sum(group.register_sizes)
    wmax = max(width for _, width in orc.layout)
    met.update({
        "t": t, "w": w, "r": r,
        "additions": orc.additions,
        "work_qubits": work_q,
        "ancillas": orc.ancillas,
        "qubits_oracle": 2 * t + work_q + orc.ancillas,
        "qubits_semiclassical": wmax + work_q + orc.ancillas,
        "measurements": 2 * t,
        "phase_corrections": t * (t - 1),
    })
    return met
