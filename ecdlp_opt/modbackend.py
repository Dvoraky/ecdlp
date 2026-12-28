"""Back-ends de aritmética modular selecionáveis (§7 de ``docs/DIVSTEPS.md``).

Os blocos de *divsteps* (D/M) e a adição de pontos recebem um objeto :class:`ModBackend`
em vez de chamar ``ecdlp_opt.arith`` diretamente.  Assim a mesma construção roda com:

* :class:`GenericBackend` — delega a ``ecdlp_opt.arith`` (``adder='cdkm'`` ou ``'gidney'``)
  ou às funções enxutas de ``ecdlp_opt.inplace_mul`` (``adder='lean'``).  Exato para
  qualquer q ímpar; pico de ancillas ~n+1 (registrador de constantes / carries).
* :class:`SparseBackend` — q = 2^n − c com c pequeno (secp256k1: c = 2^32 + 977), via
  :mod:`ecdlp_opt.sparse_arith`: reduções pela dobra 2^n ≡ c (soma de c nos bits baixos),
  constantes sem registrador e cadeias longas em blocos.  Modo EXATO (``carry_window=None``,
  ``cmp_bits=None``) ou ORÇAMENTADO (carry da dobra truncado em W bits e comparações nos K
  bits do topo, como no artigo: W = 58, K = 27), com taxas de falha estimadas
  (:meth:`ModBackend.failure_estimate`).

Interface (registradores little-endian de n = q.bit_length() qubits, valores em [0, q),
ancillas devolvidas limpas; ``ctrl=0`` ⇒ identidade EXATA para entradas válidas)
---------------------------------------------------------------------------------------
==================================================================  ==========================
método                                                              efeito
==================================================================  ==========================
``mod_add(b, x, y, pool, ctrl=None)``                               y ← y + ctrl·x mod q
``mod_sub(b, x, y, pool, ctrl=None)``                               y ← y − ctrl·x (inverso)
``mod_add_const(b, C, y, pool, ctrl=None)``                         y ← y + ctrl·C mod q
``mod_dbl(b, x, pool)`` / ``mod_halve``                             x ← 2x / x/2 mod q
``mod_neg(b, x, pool, ctrl=None)``                                  x ← −ctrl·x mod q (0 ↦ 0)
``mod_mul_add(b, a, y, acc, pool, ctrl, acc_zero, inverse)``        acc ← acc + ctrl·a·y
``mod_mul_add_signed(b, A_bits, y, acc, pool, ctrl, acc_zero, …)``  acc ← acc + ctrl·A·y, A em
                                                                    complemento de dois (último
                                                                    qubit = sinal, −2^{m−1})
``mod_square_sub(b, y, acc, pool, ctrl, acc_zero, inverse)``        acc ← acc − ctrl·y² mod q
==================================================================  ==========================

As multiplicações são Horner no acumulador (implementadas aqui, uma vez, sobre as
primitivas do back-end; plano de passos em :func:`horner_plan`): m−1 metades de acc
(omitidas com ``acc_zero=True`` quando acc = 0 na entrada) e, para i = m−1..0,
``acc ±= t_i·y`` (t_i = ctrl ∧ a_i numa ancilla; sem ctrl o próprio a_i controla) seguido de
``acc ← 2acc`` (i > 0).  ``inverse=True`` emite o circuito INVERSO exato (passo a passo, sem
gravar a multiplicação inteira: memória O(1 passo)) — útil para descomputar um produto
("desfaz acc") inclusive no modo orçamentado, onde o inverso literal desfaz exatamente o que
o circuito direto fez.

Acumulador estruturado no modo orçamentado e ``zero_safe``
----------------------------------------------------------
As primitivas orçamentadas falham deterministicamente em certos padrões ESTRUTURADOS (ver
:mod:`ecdlp_opt.sparse_arith`), em particular a *subtração de acumulador pequeno*:
``mod_sub(x, acc)`` com acc < x e acc mod 2^W < c — p.ex. acc = 0, em que o −c da dobra
inversa perde o *borrow* que sairia da janela: resultado q − x + 2^W, ancillas LIMPAS (falha
silenciosa).  Um Horner ingênuo cai nisso sempre que um termo negativo encontra acc = 0:
termo de sinal de ``mod_mul_add_signed`` com ``acc_zero`` e A < 0 (≈ metade das caminhadas
reais de *divsteps* têm fv < 0), ``mod_square_sub`` sobre acc = 0 (qualquer y ≠ 0) ou
``inverse=True`` como subtração sobre acc = 0.  O espelho também falha: ``mod_add`` cujo
resultado é 0 após redução (``mod_mul_add`` sobre acc ≡ −a·y).  Por isso, com
``zero_safe=True`` (PADRÃO nos back-ends orçamentados; ``False`` nos exatos, cujos planos e
custos ficam inalterados), o acumulador visto pelas primitivas é sempre DESLOCADO por uma
constante genérica (:func:`horner_plan`):

* sem ``acc_zero``: acc ← acc + ctrl·K antes (K = :func:`horner_offset`) e o circuito
  INVERSO de ``+ctrl·K`` depois — as m−1 metades e m−1 dobras levam acc + K de volta a
  (acc ± A·y) + K;
* com ``acc_zero``: acc ← ctrl·K₀ por portas X/CX (0 Toffoli; K₀ = K·2^{−(m−1)},
  :func:`horner_start`), as m−1 dobras levam K₀ a K, e o mesmo ``−ctrl·K`` no fim.

Custo extra: 1 ou 2 somas de constante controladas (579 Toffolis cada para secp256k1, pico
58 ≤ o do Horner; com ``block=16`` o pico do Horner sobe de 16 para 31, o mesmo de
``mod_neg``).  ``ctrl = 0`` continua a identidade exata (sem ``acc_zero``, para QUALQUER acc).
Robustez obtida (conferida com o modelo bit-exato em secp256k1, operandos genéricos): acc = 0
com ou sem promessa (inclusive termo de sinal com A < 0 e ``mod_square_sub``), descomputação
(resultado 0, pelo inverso ou somando −a·y), ``inverse=True`` como subtração sobre acc = 0 e
acc ímpar pequeno sob ``mod_halve`` — todos falhavam deterministicamente no plano simples.
NÃO cobre valores ≡ −pequeno no acumulador ou no resultado (em [q − 2^{n−K}, q), p.ex.
q − 1: a comparação dos K bits do topo de ±K erra) nem operandos estruturados (y ≡ ±1,
multiplicador pequeno): falhas de medida ≈ 2^{−K} para entradas uniformes, incluídas nas
estimativas de :meth:`ModBackend.failure_estimate`.

Custos exatos: ``cost_<op>(...)`` → :class:`~ecdlp_opt.sparse_arith.Cost` (Toffolis, pico de
ancillas), conferidos contra os circuitos em ``tests/test_modbackend.py``.

Comparação para n = 256 (secp256k1; Toffolis / pico de ancillas; "artigo" = W 58, K 27, com
``zero_safe`` padrão; valores exatos impressos por
``tests/test_modbackend.py::test_costs_n256_report``):

========================  =============  ============  ============  ===========  ===========  ============
operação                  generic cdkm   generic lean  sparse exato  artigo (zs)  B=16 (zs)    simples (*)
========================  =============  ============  ============  ===========  ===========  ============
mod_add                   2043 / 257     1022 / 256    2011 / 32     595 / 58     671 / 15     595 / 58
mod_add (ctrl)            2303 / 257     1280 / 257    2271 / 32     854 / 58     931 / 15     854 / 58
mod_dbl / halve           1021 / 257     510 / 256     989 / 32      57 / 58      107 / 15     57 / 58
mod_neg (ctrl)            1532 / 257     767 / 512     1455 / 31     1017 / 54    1067 / 31    1017 / 54
mul_add (ctrl)            1110790 / 258  588036 / 258  1086022 / 33  249108 / 59  294462 / 31  247950 / 59
mul_add (ctrl, acc=0)     850435 / 258   457986 / 258  833827 / 33   233994 / 59  266527 / 31  233415 / 59
signed m=290 (ctrl,0)     963519 / 258   518880 / 258  944701 / 33   265002 / 59  301853 / 31  264423 (*)
square_sub (ctrl)         1110790 / 258  588036 / 258  1086022 / 33  249108 / 59  294462 / 31  247950 / 59
square_sub (ctrl, acc=0)  850435 / 258   457986 / 258  833827 / 33   233994 / 59  266527 / 31  233415 (*)
========================  =============  ============  ============  ===========  ===========  ============

"artigo (zs)"/"B=16 (zs)": W 58, K 27 com ``zero_safe`` (padrão); "simples": o mesmo com
``zero_safe=False``.
(*) ``zero_safe=False`` no modo orçamentado: ERRADO deterministicamente com A < 0 (signed
com acc = 0) e para todo y ≠ 0 (square_sub com acc = 0) — só para comparação de custo.
Genérico e exato: plano simples (exatos).  Custo do ``zero_safe``: +579 Toffolis com
``acc_zero``, +1158 sem.

Falha (orçamentado, artigo, entradas uniformes): ≈ 1,1·10⁻⁸ por mod_add, 7,5·10⁻⁹ por
mod_dbl/mod_halve, 1,5·10⁻⁸ por mod_neg; ≤ 6,7·10⁻⁶ por multiplicação de 256 bits e
≤ 5,4·10⁻⁶ para signed m = 290 com acc_zero (união; ver :meth:`ModBackend.failure_estimate`).
"""
from __future__ import annotations

import copy
import dataclasses
from functools import lru_cache
from typing import Callable, Sequence

from qiskit.circuit import Qubit

from . import arith
from . import sparse_arith as sp
from .core import AncillaPool, RevBuilder
from .sparse_arith import Cost, SparseConfig

Reg = Sequence[Qubit]


def _distinct(*groups) -> None:
    qs: list = []
    for g in groups:
        if g is None:
            continue
        if isinstance(g, Qubit):
            qs.append(g)
        else:
            qs.extend(g)
    if len(set(qs)) != len(qs):
        raise ValueError("registradores/qubits sobrepostos")


# ---------------------------------------------------------------------------
# Plano do Horner (compartilhado por circuito, custos, falhas e modelo clássico)
# ---------------------------------------------------------------------------
def horner_offset(q: int) -> int:
    """Constante de deslocamento K do Horner ``zero_safe``.

    K = ⌊q·(√5 − 1)/2⌋ (razão áurea com 64 bits de precisão), 1 ≤ K < q: um valor "genérico"
    que tira o acumulador de padrões estruturados (0, valores pequenos, ≡ −pequeno).  O
    Horner percorre a órbita fixa v_i = K·2^{−i} mod q quando acc = 0 e os termos já
    processados são nulos; para secp256k1 com W = 58, para 0 ≤ i ≤ 1024, nenhum v_i é entrada
    de falha de ``mod_halve``/``mod_dbl`` e todos têm v_i mod 2^W ≥ c (subtração segura) —
    conferido em ``tests/test_modbackend.py``.
    """
    return (q * 0x9E3779B97F4A7C15) >> 64


def horner_start(q: int, m: int) -> int:
    """Valor inicial K·2^{−(m−1)} mod q do acumulador no plano ``zero_safe`` com ``acc_zero``
    (escrito por portas X/CX: 0 Toffoli); após as m−1 dobras do Horner ele vale K."""
    return horner_offset(q) * pow(2, -(m - 1), q) % q


@lru_cache(maxsize=None)
def horner_plan(m: int, signed: bool, sub: bool, acc_zero: bool,
                zero_safe: bool) -> tuple[tuple, ...]:
    """Sequência de passos do Horner de :meth:`ModBackend._horner` (circuito direto; o inverso
    percorre a sequência ao contrário, cada passo pelo seu circuito inverso).

    Passos: ``('halve',)``/``('dbl',)`` (acc ← acc/2 ou 2acc), ``('add', i)``/``('sub', i)``
    (acc ← acc ± t_i·y; o termo i é negativo se ``sub`` XOR (``signed`` e i = m−1)),
    ``('kset',)`` (acc ^= ctrl·K₀ por X/CX, K₀ = :func:`horner_start`; só com acc = 0),
    ``('kadd',)`` (acc ← acc + ctrl·K, K = :func:`horner_offset`) e ``('kinv',)`` (circuito
    INVERSO de ``kadd``: acc ← acc − ctrl·K).

    * ``zero_safe=False`` (plano simples): [m−1 metades se não ``acc_zero``] e, para
      i = m−1..0, o termo i seguido (i > 0) de uma dobra.
    * ``zero_safe``: o plano simples entre ``kset`` (com ``acc_zero``) ou ``kadd`` (sem) e
      ``kinv``.  As primitivas veem acc + K·2^{…} (genérico), nunca o acumulador estruturado;
      com ``acc_zero`` as dobras levam K₀ a K.  ``kinv`` está correto sempre que ``kadd``
      estaria correto sobre o resultado (inclusive resultado 0).
    """
    if m < 1:
        raise ValueError("multiplicador vazio")
    plan: list[tuple] = [] if acc_zero else [("halve",)] * (m - 1)
    for i in range(m - 1, -1, -1):
        plan.append(("sub" if sub ^ (signed and i == m - 1) else "add", i))
        if i > 0:
            plan.append(("dbl",))
    if zero_safe:
        plan = [("kset",) if acc_zero else ("kadd",)] + plan + [("kinv",)]
    return tuple(plan)


class ModBackend:
    """Interface de aritmética modular reversível para q ímpar (ver docstring do módulo).

    Subclasses implementam as primitivas ``mod_add``, ``mod_add_const``, ``mod_dbl``,
    ``mod_neg`` e os custos ``cost_mod_add``, ``cost_mod_add_const``, ``cost_mod_dbl``,
    ``cost_mod_neg``; ``mod_sub``/``mod_halve`` são os circuitos inversos e as
    multiplicações (Horner, :func:`horner_plan`) são implementadas aqui.

    Atributos: ``t_pair`` — portas que calculam/descomputam t = ctrl ∧ a_i no Horner
    (``('and_c', 'and_u')``: 1 Toffoli; ``('ccx', 'ccx')``: 2 Toffolis, rede Toffoli pura);
    ``budgeted`` — True se as primitivas são aproximadas (falhas raras); ``zero_safe`` —
    Horner protegido contra acumulador estruturado (ver docstring do módulo);
    ``hybrid_cadd`` — True se :meth:`with_cadd_low` oferece o somador controlado híbrido
    (usado por ``spare`` em :meth:`mod_mul_add`).
    """

    kind = "base"
    t_pair: tuple[str, str] = ("and_c", "and_u")
    budgeted = False
    hybrid_cadd = False

    def __init__(self, q: int, zero_safe: bool = False):
        if q < 3 or q % 2 == 0:
            raise ValueError("q deve ser ímpar e >= 3")
        self.q = q
        self.n = q.bit_length()
        self.zero_safe = bool(zero_safe)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(q={self.q})"

    # -- primitivas (subclasses) ------------------------------------------
    def mod_add(self, b: RevBuilder, x: Reg, y: Reg, pool: AncillaPool,
                ctrl: Qubit | None = None) -> None:
        """y ← y + ctrl·x mod q (x, y ∈ [0, q), registradores distintos); x preservado."""
        raise NotImplementedError

    def mod_sub(self, b: RevBuilder, x: Reg, y: Reg, pool: AncillaPool,
                ctrl: Qubit | None = None) -> None:
        """y ← y − ctrl·x mod q: circuito inverso de :meth:`mod_add` (mesmo custo).

        Orçamentado: falha (silenciosa) quando o MINUENDO y é pequeno — y < x e
        y mod 2^W < c, p.ex. y = 0 —; ver :mod:`ecdlp_opt.sparse_arith`.  Para y ← −x num
        registrador zerado use cópia (CX) + :meth:`mod_neg`; nas multiplicações o plano
        ``zero_safe`` já evita o caso.
        """
        b.inverse_of(self.mod_add, x, y, pool, ctrl=ctrl)

    def mod_add_const(self, b: RevBuilder, C: int, y: Reg, pool: AncillaPool,
                      ctrl: Qubit | None = None) -> None:
        """y ← y + ctrl·C mod q (C inteiro clássico qualquer, reduzido mod q)."""
        raise NotImplementedError

    def mod_sub_const(self, b: RevBuilder, C: int, y: Reg, pool: AncillaPool,
                      ctrl: Qubit | None = None) -> None:
        """y ← y − ctrl·C mod q (= :meth:`mod_add_const` com −C)."""
        self.mod_add_const(b, (-C) % self.q, y, pool, ctrl=ctrl)

    def mod_dbl(self, b: RevBuilder, x: Reg, pool: AncillaPool) -> None:
        """x ← 2x mod q no lugar."""
        raise NotImplementedError

    def mod_halve(self, b: RevBuilder, x: Reg, pool: AncillaPool) -> None:
        """x ← x/2 mod q: circuito inverso de :meth:`mod_dbl` (mesmo custo)."""
        b.inverse_of(self.mod_dbl, x, pool)

    def mod_neg(self, b: RevBuilder, x: Reg, pool: AncillaPool,
                ctrl: Qubit | None = None) -> None:
        """x ← −ctrl·x mod q (0 ↦ 0)."""
        raise NotImplementedError

    # -- custos das primitivas (subclasses) --------------------------------
    def cost_mod_add(self, ctrl: bool = False) -> Cost:
        raise NotImplementedError

    def cost_mod_sub(self, ctrl: bool = False) -> Cost:
        return self.cost_mod_add(ctrl)

    def cost_mod_add_const(self, C: int, ctrl: bool = False) -> Cost:
        raise NotImplementedError

    def cost_mod_dbl(self) -> Cost:
        raise NotImplementedError

    def cost_mod_halve(self) -> Cost:
        return self.cost_mod_dbl()

    def cost_mod_neg(self, ctrl: bool = False) -> Cost:
        raise NotImplementedError

    # -- falhas (modo orçamentado) ------------------------------------------
    def failure_estimates(self) -> dict[str, float]:
        """Probabilidades de falha por uso de cada primitiva (0 em back-ends exatos)."""
        return dict.fromkeys(("mod_add", "mod_dbl", "mod_halve", "mod_neg", "mod_add_const"),
                             0.0)

    def failure_estimate(self, op: str, m: int | None = None, acc_zero: bool = False) -> float:
        """Limitante (união) da probabilidade de falha de uma operação, entradas uniformes.

        ``op``: ``'mod_add'``, ``'mod_sub'``, ``'mod_dbl'``, ``'mod_halve'``, ``'mod_neg'``,
        ``'mod_add_const'``, ``'mod_mul_add'``, ``'mod_mul_add_signed'`` (m bits no
        multiplicador, padrão n; pior caso = todos os bits 1) ou ``'mod_square_sub'``.
        Para mod_sub usa-se a estimativa de mod_add (para (x, y) uniformes as duas taxas são
        IGUAIS: mod_sub falha em (x, y) ⇔ mod_add falha em (x, y − x mod q)).  As
        multiplicações somam as parcelas do plano (:func:`horner_plan`).  Com
        ``zero_safe=False`` num back-end orçamentado, um termo negativo que age sobre acc = 0
        (termo de sinal com ``acc_zero``, ou ``mod_square_sub`` com ``acc_zero``) falha
        deterministicamente: devolve 1.0.
        """
        f = self.failure_estimates()
        if op in ("mod_add", "mod_sub"):
            return f["mod_add"]
        if op in ("mod_dbl", "mod_halve", "mod_neg", "mod_add_const"):
            return f[op]
        if op == "mod_mul_scaled_signed":           # m termos + h metades + [kinv]
            raise ValueError("use failure_estimate_scaled(m, halvings)")
        if op in ("mod_mul_add", "mod_mul_add_signed", "mod_square_sub"):
            square = op == "mod_square_sub"
            m = self.n if (m is None or square) else m
            plan = horner_plan(m, op == "mod_mul_add_signed", square, acc_zero, self.zero_safe)
            if self.budgeted and acc_zero and not self.zero_safe:
                first = next(s for s in plan if s[0] in ("add", "sub"))
                if first[0] == "sub":
                    return 1.0
            per = {"halve": f["mod_halve"], "dbl": f["mod_dbl"], "add": f["mod_add"],
                   "sub": f["mod_add"], "kset": 0.0, "kadd": f["mod_add_const"],
                   "kinv": f["mod_add_const"]}
            return min(1.0, sum(per[s[0]] for s in plan))
        raise ValueError(f"operação desconhecida: {op}")

    def fold_constant(self) -> int | None:
        """c = 2^n mod q quando q = 2^n − c é esparso e o back-end é ORÇAMENTADO (a dobra de
        fv em ``divsteps`` só é usada nesse caso); None nos demais."""
        return None

    def failure_estimate_scaled(self, m: int, halvings: int) -> float:
        """Limitante (união) de :meth:`mod_mul_scaled_signed`: m somas/subtrações, h metades e
        o ``−K`` final (``zero_safe``); entradas uniformes."""
        f = self.failure_estimates()
        tot = m * f["mod_add"] + max(halvings, m) * f["mod_halve"] + max(m - halvings, 0) * \
            f["mod_dbl"]
        if self.zero_safe:
            tot += f["mod_add_const"]
        return min(1.0, tot)

    # -- multiplicações (Horner) -------------------------------------------
    def _check_reg(self, *regs: Reg) -> None:
        for r in regs:
            if len(r) != self.n:
                raise ValueError(f"registradores devem ter n = {self.n} qubits")

    def _horner(self, b: RevBuilder, A: Reg, y: Reg, acc: Reg, pool: AncillaPool,
                ctrl: Qubit | None, signed: bool, sub: bool, square: bool, acc_zero: bool,
                inverse: bool) -> None:
        """acc ← acc + (−1)^sub·ctrl·A·y mod q pelo plano :func:`horner_plan`.

        Cada passo é um bloco pequeno; com ``inverse`` os passos são emitidos em ordem
        reversa, cada um por ``b.inverse_of`` (circuito inverso exato, memória O(passo)).
        """
        m = len(A)
        if m == 0:
            raise ValueError("multiplicador vazio")
        self._check_reg(y, acc)
        if square:
            _distinct(y, acc, ctrl)
        else:
            _distinct(A, y, acc, ctrl)
        plan = horner_plan(m, signed, sub, acc_zero, self.zero_safe)
        K = horner_offset(self.q)
        K0 = horner_start(self.q, m)
        tc, tu = self.t_pair

        def term(i: int, fn: Callable) -> Callable[[RevBuilder], None]:
            def st(bb: RevBuilder) -> None:
                if ctrl is None and not square:
                    fn(bb, y, acc, pool, ctrl=A[i])
                    return
                # t ← ctrl ∧ a_i (o controle da soma não pode ser qubit do operando y)
                t = pool.get1()
                if ctrl is None:
                    bb.cx(A[i], t)
                else:
                    getattr(bb, tc)(ctrl, A[i], t)
                fn(bb, y, acc, pool, ctrl=t)
                if ctrl is None:
                    bb.cx(A[i], t)
                else:
                    getattr(bb, tu)(ctrl, A[i], t)
                pool.put([t])
            return st

        def kset(bb: RevBuilder) -> None:
            for j, qb in enumerate(acc):
                if (K0 >> j) & 1:
                    if ctrl is None:
                        bb.x(qb)
                    else:
                        bb.cx(ctrl, qb)

        steps: list[Callable[[RevBuilder], None]] = []
        for s in plan:
            k = s[0]
            if k == "halve":
                steps.append(lambda bb: self.mod_halve(bb, acc, pool))
            elif k == "dbl":
                steps.append(lambda bb: self.mod_dbl(bb, acc, pool))
            elif k == "add":
                steps.append(term(s[1], self.mod_add))
            elif k == "sub":
                steps.append(term(s[1], self.mod_sub))
            elif k == "kset":
                steps.append(kset)
            elif k == "kadd":
                steps.append(lambda bb: self.mod_add_const(bb, K, acc, pool, ctrl=ctrl))
            elif k == "kinv":
                steps.append(lambda bb: bb.inverse_of(self.mod_add_const, K, acc, pool,
                                                      ctrl=ctrl))
            else:  # pragma: no cover
                raise AssertionError(k)
        if inverse:
            for st in reversed(steps):
                b.inverse_of(st)
        else:
            for st in steps:
                st(b)

    def mod_mul_add(self, b: RevBuilder, a: Reg, y: Reg, acc: Reg, pool: AncillaPool,
                    ctrl: Qubit | None = None, acc_zero: bool = False,
                    inverse: bool = False, spare: int | None = None) -> None:
        """acc ← acc + ctrl·a·y mod q (a com m qubits quaisquer, sem sinal; y, acc ∈ [0, q)).

        a e y preservados (registradores distintos; para y² use :meth:`mod_square_sub`).
        ``acc_zero``: promessa acc = 0 na entrada (omite as m−1 metades iniciais); com
        ``inverse`` a promessa é sobre a SAÍDA.  ``inverse=True``: circuito inverso exato
        (acc ← acc − ctrl·a·y).  ``spare``: ancillas que o chamador ainda tem livres sob o
        seu pico; o Horner pode usar até ``spare`` a mais que o seu pico simples num somador
        controlado mais barato (:meth:`spare_low`; ``None`` = somador padrão).  A função
        calculada é a mesma.  Custo: :meth:`cost_mod_mul_add`.
        """
        be = self if spare is None else self.with_cadd_low(
            self.spare_low(len(a), ctrl is not None, acc_zero, spare))
        be._horner(b, a, y, acc, pool, ctrl, False, False, False, acc_zero, inverse)

    def mod_mul_add_signed(self, b: RevBuilder, A_bits: Reg, y: Reg, acc: Reg,
                           pool: AncillaPool, ctrl: Qubit | None = None,
                           acc_zero: bool = False, inverse: bool = False,
                           spare: int | None = None) -> None:
        """acc ← acc + ctrl·A·y mod q, A = −A_{m−1}·2^{m−1} + Σ_{i<m−1} A_i·2^i (complemento
        de dois, ``A_bits`` little-endian com o sinal por último; m qualquer, ex.: fv com
        mais de n bits).  O termo do bit de sinal é uma subtração modular (com ``zero_safe``
        ela age sobre acc + K₀, nunca sobre acc = 0 — no modo orçamentado a subtração de
        acc = 0 falharia sempre).  Demais parâmetros como em :meth:`mod_mul_add`.  Uso típico
        (blocos D/M): acc ← a·fv com ``A_bits = fv``, ``y = a``, ``acc_zero=True``.
        ``spare``: como em :meth:`mod_mul_add` (``spare=0`` já dá L = W − 1 sem subir o pico
        no orçamentado).  Custo: :meth:`cost_mod_mul_add_signed`.
        """
        be = self if spare is None else self.with_cadd_low(
            self.spare_low(len(A_bits), ctrl is not None, acc_zero, spare))
        be._horner(b, A_bits, y, acc, pool, ctrl, True, False, False, acc_zero, inverse)

    def mod_mul_scaled_signed(self, b: RevBuilder, A_bits: Reg, y: Reg, acc: Reg,
                              pool: AncillaPool, halvings: int, ctrl: Qubit | None = None,
                              inverse: bool = False, spare: int | None = None,
                              signed: bool = True) -> None:
        """acc ← ctrl·A·y·2^{−h} mod q com acc = 0 na entrada (``inverse``: o circuito inverso
        exato, com a promessa acc = 0 na SAÍDA); A em complemento de dois como em
        :meth:`mod_mul_add_signed`, h = ``halvings`` (se h < m = len(A_bits), m − h dobras no
        fim completam a escala).

        Horner LSB-first (estilo Montgomery): para i = 0..m−1, ``acc ±= t_i·y`` (o termo do
        bit de sinal é subtraído) seguido de ``acc ← acc/2``; depois h − m metades.  As metades
        fazem o papel das m − 1 dobras do Horner MSB-first e da escala 2^{−h} ao mesmo tempo:
        Toffolis = m·T_termo + h·T_halve (+ T_add_const com ``zero_safe``), SEM dobras.
        ``zero_safe``: o acumulador começa em ctrl·K·2^m (X/CX, 0 Toffoli) — depois dos m
        termos (cada um seguido de uma metade) ele vale ctrl·K + A·y·2^{−m} e o circuito
        inverso de ``+ctrl·K`` o remove ANTES das h − m metades restantes —, de modo que as
        somas nunca veem o acumulador estruturado (0) e as metades finais agem sobre o produto
        puro, como no Horner MSB-first seguido de metades (K tem longas sequências de bits
        iguais: (K + R)·2^j com R pequeno seria uma entrada estruturada das metades).  ``spare``: como em
        :meth:`mod_mul_add`.  ``signed=False``: A sem sinal (todos os termos somados).
        Custo: :meth:`cost_mod_mul_scaled_signed`.
        """
        be = self if spare is None else self.with_cadd_low(
            self.spare_low(len(A_bits), ctrl is not None, True, spare))
        be._horner_lsb(b, A_bits, y, acc, pool, ctrl, halvings, inverse, signed)

    def _horner_lsb(self, b: RevBuilder, A: Reg, y: Reg, acc: Reg, pool: AncillaPool,
                    ctrl: Qubit | None, halvings: int, inverse: bool,
                    signed: bool = True) -> None:
        m = len(A)
        if m == 0:
            raise ValueError("multiplicador vazio")
        if halvings < 0:
            raise ValueError("halvings deve ser >= 0")
        self._check_reg(y, acc)
        _distinct(A, y, acc, ctrl)
        K = horner_offset(self.q)
        O = K * pow(2, m, self.q) % self.q
        tc, tu = self.t_pair

        def term(i: int, fn: Callable) -> Callable[[RevBuilder], None]:
            def st(bb: RevBuilder) -> None:
                if ctrl is None:
                    fn(bb, y, acc, pool, ctrl=A[i])
                    return
                t = pool.get1()
                getattr(bb, tc)(ctrl, A[i], t)
                fn(bb, y, acc, pool, ctrl=t)
                getattr(bb, tu)(ctrl, A[i], t)
                pool.put([t])
            return st

        def kset(bb: RevBuilder) -> None:
            for j, qb in enumerate(acc):
                if (O >> j) & 1:
                    if ctrl is None:
                        bb.x(qb)
                    else:
                        bb.cx(ctrl, qb)

        def halve(bb: RevBuilder) -> None:
            self.mod_halve(bb, acc, pool)

        steps: list[Callable[[RevBuilder], None]] = []
        if self.zero_safe:
            steps.append(kset)
        for i in range(m):
            steps.append(term(i, self.mod_sub if (signed and i == m - 1) else self.mod_add))
            steps.append(halve)
        if self.zero_safe:
            steps.append(lambda bb: bb.inverse_of(self.mod_add_const, K, acc, pool, ctrl=ctrl))
        steps += [halve] * max(halvings - m, 0)
        steps += [lambda bb: self.mod_dbl(bb, acc, pool)] * max(m - halvings, 0)
        if inverse:
            for st in reversed(steps):
                b.inverse_of(st)
        else:
            for st in steps:
                st(b)

    def cost_mod_mul_scaled_signed(self, m: int, halvings: int, ctrl: bool = False,
                                   spare: int | None = None) -> Cost:
        """Custo exato de :meth:`mod_mul_scaled_signed` (o inverso custa o mesmo):
        m·(T_add(ctrl) + T_t) + h·T_halve + [zero_safe]·T_add_const(K, ctrl); pico =
        max(P_add(ctrl) + [ctrl], P_halve, P_add_const)."""
        be = self if spare is None else self.with_cadd_low(
            self.spare_low(m, ctrl, True, spare))
        t_tof = sum(1 for g in be.t_pair if g in ("ccx", "and_c")) if ctrl else 0
        a = be.cost_mod_add(ctrl=True)
        d = be.cost_mod_halve()
        tof = (m * (a.toffoli + t_tof) + max(halvings, m) * d.toffoli
               + max(m - halvings, 0) * be.cost_mod_dbl().toffoli)
        peak = max(a.peak + int(ctrl), d.peak)
        if be.zero_safe:
            kc = be.cost_mod_add_const(horner_offset(be.q), ctrl)
            tof += kc.toffoli
            peak = max(peak, kc.peak)
        return Cost(tof, peak)

    def mod_square_sub(self, b: RevBuilder, y: Reg, acc: Reg, pool: AncillaPool,
                       ctrl: Qubit | None = None, acc_zero: bool = False,
                       inverse: bool = False, spare: int | None = None) -> None:
        """acc ← acc − ctrl·y² mod q; y preservado (t_i = ctrl ∧ y_i, ou cópia CX de y_i).

        ``acc_zero``: promessa acc = 0 (com ``inverse``, na saída): omite as n−1 metades.  Com
        ``zero_safe`` (padrão orçamentado) acc = 0 sem promessa também é seguro.  Com
        ctrl = 0 é a identidade exata para QUALQUER acc (sem ``acc_zero``): os t_i são 0, ±K
        não agem e metades/dobras são pares inversos exatos.  ``spare``: como em
        :meth:`mod_mul_add` (somador controlado híbrido nas ancillas livres do chamador).
        Custo: :meth:`cost_mod_square_sub`.
        """
        be = self if spare is None else self.with_cadd_low(
            self.spare_low(self.n, ctrl is not None, acc_zero, spare, square=True))
        be._horner(b, y, y, acc, pool, ctrl, False, True, True, acc_zero, inverse)

    def _cost_horner(self, m: int, ctrl: bool, signed: bool, sub: bool, square: bool,
                     acc_zero: bool) -> Cost:
        plan = horner_plan(m, signed, sub, acc_zero, self.zero_safe)
        use_t = ctrl or square
        t_tof = sum(1 for g in self.t_pair if g in ("ccx", "and_c")) if ctrl else 0
        a = self.cost_mod_add(ctrl=True)
        d = self.cost_mod_dbl()
        term = Cost(a.toffoli + t_tof, a.peak + int(use_t))
        per: dict[str, Cost] = {"halve": d, "dbl": d, "add": term, "sub": term,
                                "kset": Cost(0, 0)}
        if self.zero_safe:
            per["kadd"] = per["kinv"] = self.cost_mod_add_const(horner_offset(self.q), ctrl)
        tof = peak = 0
        for s in plan:
            c = per[s[0]]
            tof += c.toffoli
            peak = max(peak, c.peak)
        return Cost(tof, peak)

    def cost_mod_mul_add(self, m: int | None = None, ctrl: bool = False,
                         acc_zero: bool = False, spare: int | None = None) -> Cost:
        """Custo exato de :meth:`mod_mul_add` (m = len(a); padrão n); o inverso custa o mesmo.

        Plano simples: Toffolis = [¬acc_zero]·(m−1)·T_halve + m·(T_add(ctrl) + T_t) +
        (m−1)·T_dbl, com T_t = Toffolis de calcular+descomputar t (0 sem ctrl); pico =
        max(P_add(ctrl) + [ctrl], P_dbl).  ``zero_safe``: + T_add_const(K, ctrl) por passo
        ±K de :func:`horner_plan` (2 sem ``acc_zero``, 1 com), pico ≥ P_add_const(K).
        ``spare``: como em :meth:`mod_mul_add` (somador híbrido de L = :meth:`spare_low`
        bits: −L Toffolis por termo).
        """
        m = self.n if m is None else m
        be = self if spare is None else self.with_cadd_low(
            self.spare_low(m, ctrl, acc_zero, spare))
        return be._cost_horner(m, ctrl, False, False, False, acc_zero)

    # -- somador controlado híbrido (ancillas sobrando) ---------------------
    def with_cadd_low(self, low: int) -> "ModBackend":
        """Este back-end com o somador CONTROLADO híbrido de ``low`` bits de Gidney
        (:func:`ecdlp_opt.sparse_arith.cadd_hybrid`).  Padrão: sem essa variante (``self``)."""
        return self

    def spare_low(self, m: int, ctrl: bool = False, acc_zero: bool = False,
                  spare: int | None = None, square: bool = False) -> int:
        """L do somador híbrido usado por :meth:`mod_mul_add` com ``spare`` (m bits em a).

        Maior L ∈ [0, n] cujo Horner tem pico ≤ (pico do Horner com o somador padrão) +
        ``spare`` (o pico cresce com L: busca binária).  O somador híbrido só ocupa as suas
        L ancillas durante a soma — fora dela (redução, comparação, dobra) elas estão livres —,
        logo há L > 0 "grátis" mesmo com ``spare = 0`` (secp256k1 orçamentado: L = W − 1 =
        57 sem subir o pico; L = 57 + spare em geral).  0 se ``spare`` é None ou o back-end não
        tem a variante (:attr:`hybrid_cadd`).
        """
        if spare is None or not self.hybrid_cadd:
            return 0
        if spare < 0:
            raise ValueError("spare deve ser >= 0")

        def peak(low: int) -> int:          # sinal/subtração não mudam o pico; o quadrado
            return self.with_cadd_low(low)._cost_horner(m, ctrl, False, square, square,
                                                        acc_zero).peak   # usa sempre t
        budget = peak(0) + spare
        lo, hi = 0, self.n
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if peak(mid) <= budget:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def cost_mod_mul_add_signed(self, m: int | None = None, ctrl: bool = False,
                                acc_zero: bool = False, spare: int | None = None) -> Cost:
        """Custo exato de :meth:`mod_mul_add_signed` (= :meth:`cost_mod_mul_add`: o termo de
        sinal é uma subtração, de mesmo custo que a soma; ``spare`` idem)."""
        m = self.n if m is None else m
        be = self if spare is None else self.with_cadd_low(
            self.spare_low(m, ctrl, acc_zero, spare))
        return be._cost_horner(m, ctrl, True, False, False, acc_zero)

    def cost_mod_square_sub(self, ctrl: bool = False, acc_zero: bool = False,
                            spare: int | None = None) -> Cost:
        """Custo exato de :meth:`mod_square_sub` (t sempre numa ancilla: pico P_add + 1;
        ``spare`` como em :meth:`mod_mul_add`)."""
        be = self if spare is None else self.with_cadd_low(
            self.spare_low(self.n, ctrl, acc_zero, spare, square=True))
        return be._cost_horner(self.n, ctrl, False, True, True, acc_zero)


class GenericBackend(ModBackend):
    """Delegação à aritmética genérica exata (qualquer q ímpar).

    ``adder``: ``'cdkm'`` (``arith`` com somadores TTK/CDKM; rede Toffoli pura, t do Horner
    por CCX/CCX), ``'gidney'`` (``arith`` com somadores de Gidney, ``and_c``/``and_u``) ou
    ``'lean'`` (``inplace_mul.mod_add_lean``/``mod_dbl_lean``, constantes sem registrador;
    ``mod_neg``/``mod_add_const`` de ``arith`` com ``'gidney'``).  Custos = fórmulas de
    ``arith.cost_*`` / ``inplace_mul.cost_*_lean``.  ``zero_safe`` (padrão False: o
    genérico é exato) só muda o plano do Horner.
    """

    kind = "generic"
    ADDERS = ("cdkm", "gidney", "lean")

    def __init__(self, q: int, adder: str = "cdkm", zero_safe: bool = False):
        super().__init__(q, zero_safe=zero_safe)
        if adder not in self.ADDERS:
            raise ValueError(f"adder deve ser um de {self.ADDERS}")
        self.adder = adder
        self.t_pair = ("ccx", "ccx") if adder == "cdkm" else ("and_c", "and_u")
        self._arith = "cdkm" if adder == "cdkm" else "gidney"

    def __repr__(self) -> str:
        zs = ", zero_safe=True" if self.zero_safe else ""
        return f"GenericBackend(q={self.q}, adder={self.adder!r}{zs})"

    def mod_add(self, b, x, y, pool, ctrl=None):
        self._check_reg(x, y)
        if self.adder == "lean":
            from .inplace_mul import mod_add_lean
            mod_add_lean(b, x, y, self.q, pool, ctrl=ctrl)
        else:
            arith.mod_add(b, x, y, self.q, pool, ctrl=ctrl, adder=self.adder)

    def mod_add_const(self, b, C, y, pool, ctrl=None):
        self._check_reg(y)
        arith.mod_add_const(b, C, y, self.q, pool, ctrl=ctrl, adder=self._arith)

    def mod_dbl(self, b, x, pool):
        self._check_reg(x)
        if self.adder == "lean":
            from .inplace_mul import mod_dbl_lean
            mod_dbl_lean(b, x, self.q, pool)
        else:
            arith.mod_dbl(b, x, self.q, pool, adder=self.adder)

    def mod_neg(self, b, x, pool, ctrl=None):
        self._check_reg(x)
        arith.mod_neg(b, x, self.q, pool, ctrl=ctrl, adder=self._arith)

    def cost_mod_add(self, ctrl=False):
        if self.adder == "lean":
            from .inplace_mul import cost_mod_add_lean
            return Cost(*cost_mod_add_lean(self.n, ctrl))
        return Cost(*arith.cost_mod_add(self.n, ctrl=ctrl, adder=self.adder))

    def cost_mod_add_const(self, C, ctrl=False):
        return Cost(*arith.cost_mod_add_const(self.n, self.q, C, adder=self._arith))

    def cost_mod_dbl(self):
        if self.adder == "lean":
            from .inplace_mul import cost_mod_dbl_lean
            return Cost(*cost_mod_dbl_lean(self.n))
        return Cost(*arith.cost_mod_dbl(self.n, adder=self.adder))

    def cost_mod_neg(self, ctrl=False):
        return Cost(*arith.cost_mod_neg(self.n, ctrl=ctrl, adder=self._arith))


class SparseBackend(ModBackend):
    """Aritmética esparsa para q = 2^n − c (ver :mod:`ecdlp_opt.sparse_arith`).

    ``carry_window`` (W) e ``cmp_bits`` (K): ``None`` = modo EXATO; inteiros = modo
    ORÇAMENTADO do artigo (dobra "+c" só em ``y[0:W]``, comparações nos K bits do topo).
    ``block`` (B) e ``cmp_impl``: ver :class:`~ecdlp_opt.sparse_arith.SparseConfig`
    (B padrão: ⌈√(n+1)⌉ no exato, max(⌈√(n+1)⌉, W) no orçamentado).  ``zero_safe``:
    ``None`` = True no modo orçamentado e False no exato (ver docstring do módulo).

    Pico de ancillas (exato, ver ``cost_*``): orçamentado em uma passada,
    1 + max(W−1, K+[ctrl]) em mod_add e W em mod_dbl; secp256k1 com W = 58, K = 27: 58
    (mod_add/dbl), 54 (mod_neg), 59 no Horner controlado; com ``block=16``: 15/31 e 31 no
    Horner com ``zero_safe`` (16 no plano simples).
    Modo exato (blocos ≈ √n): 32 (33 no Horner).  Nunca ~n como em ``arith``.

    Modo orçamentado: falhas raras para entradas aleatórias, mas concentradas em padrões
    estruturados (ex.: ``mod_halve(1)``, ``mod_dbl((q+1)/2)``, ``mod_sub`` de minuendo
    pequeno) — ver :mod:`ecdlp_opt.sparse_arith`; testes em n = 256 com valores pequenos
    devem usar o modo exato (``SparseBackend.secp256k1(budget=False)``).
    """

    kind = "sparse"
    hybrid_cadd = True

    def __init__(self, q: int, carry_window: int | None = None, cmp_bits: int | None = None,
                 block: int | None = None, cmp_impl: str | None = None,
                 zero_safe: bool | None = None):
        cfg = SparseConfig(q, window=carry_window, cmp_bits=cmp_bits, block=block,
                           cmp_impl=cmp_impl)
        super().__init__(q, zero_safe=(not cfg.exact) if zero_safe is None else zero_safe)
        self.cfg = cfg
        self.c = cfg.c

    @classmethod
    def secp256k1(cls, budget: bool = True, **kw) -> "SparseBackend":
        """p = 2^256 − 2^32 − 977; ``budget=True``: W = 58, K = 27 (artigo); senão exato."""
        if budget:
            kw.setdefault("carry_window", 58)
            kw.setdefault("cmp_bits", 27)
        return cls(2 ** 256 - 2 ** 32 - 977, **kw)

    @property
    def exact(self) -> bool:
        return self.cfg.exact

    @property
    def budgeted(self) -> bool:  # type: ignore[override]
        return not self.cfg.exact

    def __repr__(self) -> str:
        zs = ", zero_safe" if self.zero_safe else ""
        return f"SparseBackend({self.cfg.describe()}{zs})"

    def fold_constant(self) -> int | None:
        return self.cfg.c if self.budgeted else None

    def with_cadd_low(self, low: int) -> "SparseBackend":
        """Cópia com ``cfg.cadd_low = low`` (soma controlada de ``mod_add`` pelo somador
        híbrido :func:`ecdlp_opt.sparse_arith.cadd_hybrid`; 0 = TTK).  Mesma função, mesmos
        modelos e falhas; só Toffolis (−L por soma controlada) e pico mudam."""
        low = int(low)
        if low == self.cfg.cadd_low:
            return self
        be = copy.copy(self)
        be.cfg = dataclasses.replace(self.cfg, cadd_low=low)
        return be

    def mod_add(self, b, x, y, pool, ctrl=None):
        sp.mod_add(b, x, y, self.cfg, pool, ctrl=ctrl)

    def mod_add_const(self, b, C, y, pool, ctrl=None):
        sp.mod_add_const(b, C, y, self.cfg, pool, ctrl=ctrl)

    def mod_dbl(self, b, x, pool):
        sp.mod_dbl(b, x, self.cfg, pool)

    def mod_neg(self, b, x, pool, ctrl=None):
        sp.mod_neg(b, x, self.cfg, pool, ctrl=ctrl)

    def cost_mod_add(self, ctrl=False):
        return sp.cost_mod_add(self.cfg, ctrl)

    def cost_mod_add_const(self, C, ctrl=False):
        return sp.cost_mod_add_const(self.cfg, C, ctrl)

    def cost_mod_dbl(self):
        return sp.cost_mod_dbl(self.cfg)

    def cost_mod_neg(self, ctrl=False):
        return sp.cost_mod_neg(self.cfg, ctrl)

    def failure_estimates(self) -> dict[str, float]:
        """Estimativas analíticas por uso (:func:`ecdlp_opt.sparse_arith.failure_estimates`)."""
        return sp.failure_estimates(self.cfg)

    def model_mul_add(self, A: int, m: int, y: int, acc: int, ctrl: int = 1,
                      kind: str = "mul", acc_zero: bool = False,
                      inverse: bool = False) -> tuple[int, int]:
        """Modelo clássico bit-exato do Horner deste back-end (plano e ``zero_safe`` incluídos).

        ``kind``: ``'mul'``, ``'signed'`` ou ``'square'`` (A = y, m = n).  Devolve
        (acc', número de passos com ancilla suja — 0 em caso de sucesso); ver
        :func:`ecdlp_opt.sparse_arith.model_mul_add`.
        """
        if kind == "square":
            A, m = y, self.n
        return sp.model_mul_add(self.cfg, A, m, y, acc, ctrl=ctrl, signed=kind == "signed",
                                sub=kind == "square", acc_zero=acc_zero,
                                zero_safe=self.zero_safe, inverse=inverse)


def make_backend(kind: str, q: int, **kw) -> ModBackend:
    """Fábrica: ``kind`` = ``'generic'`` (kw: adder, zero_safe) ou ``'sparse'`` (kw:
    carry_window, cmp_bits, block, cmp_impl, zero_safe)."""
    if kind == "generic":
        return GenericBackend(q, **kw)
    if kind == "sparse":
        return SparseBackend(q, **kw)
    raise ValueError("kind deve ser 'generic' ou 'sparse'")


__all__ = ["Cost", "ModBackend", "GenericBackend", "SparseBackend", "make_backend",
           "horner_plan", "horner_offset", "horner_start"]
