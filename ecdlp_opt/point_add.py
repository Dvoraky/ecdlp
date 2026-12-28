"""Adição de pontos janelada e controlada (Seção 5 da ARQUITETURA) — Alg. 1 de Schrottenloher
(2026) com tratamento EXATO dos casos excepcionais.

    |i>|R>  ->  |i>|R + P_i>        (i ∈ [0, 2^w), P_0 = O = (0, 0), R ∈ ⟨P⟩ ∪ {O})

Pré-condições: todos os P_i (i ≠ 0) e R num subgrupo de ordem PRIMA r ≥ 5 de uma curva
y² = x³ + ax + b com b ≠ 0 (O é codificado como (0, 0), que não está na curva); q = p ímpar.
Ancillas do :class:`~ecdlp_opt.core.AncillaPool`, sempre devolvidas limpas; ``addr``
preservado.  Só portas ``x/cx/ccx/swap/cswap/and_c/and_u`` (com ``adder='cdkm'``: só CCX,
nenhum ``and_c``/``and_u`` — rede Toffoli pura, para comparação justa com Roetteler et al.).

O que é conferido (``ValueError`` antes de emitir qualquer porta): cada P_i (i ≠ 0) é ≠ O,
está na curva e tem coordenadas inteiras em [0, p) (inteiros numpy são aceitos e convertidos
para ``int``).  **Ordem**: para p < 2^32 a ordem de cada P_i é calculada exatamente (passos de
bebê/gigante no intervalo de Hasse, O(p^¼) somas, mais fatoração por divisão) e tem de ser um
primo ≥ 5 — isso rejeita, em particular, as ordens pares ≥ 4, que dariam resultado errado
silenciosamente (o teste reduzido [R == O] ⇔ [Y == 0] supõe ordem ímpar).  Para p ≥ 2^32
(só estimativas de custo na prática; ``shor.EllipticGroup`` calcula a ordem por força bruta)
rejeitam-se as ordens 2, 3, 4 e 6 (algum de P_i, 2P_i, 3P_i com y = 0); se x³ + ax + b não
tem raiz em F_p (#E ímpar, como em secp256k1 e P-256; teste barato por gcd(x^p − x, ·)),
nenhuma ordem par é possível; caso contrário ordens pares ≥ 8 não são detectáveis de forma
barata e emite-se um ``UserWarning`` (pré-condição a cargo de quem chama).  Que R ∈ ⟨P⟩ ∪ {O}
(estado de entrada) não é verificável aqui; em ``shor`` isso vale quando H ∈ ⟨G⟩ (ECDLP).

Caminho geral (Alg. 1 do artigo), controlado por ``cg`` = [i ≠ 0 e R não excepcional]
------------------------------------------------------------------------------------
Com R = (x2, y2), P_i = (x1, y1), λ = (y2 − y1)/(x2 − x1), x3 = λ² − x1 − x2,
y3 = λ(x1 − x3) − y1:

  a. lookup P_i em L (2n, ctrl=cg); ``X −= Lx``; ``Y −= Ly``; unlookup  ⇒ (X, Y) = (x2−x1, y2−y1)
  b. ``inverse_of(inplace_mul, X, Y)``                               ⇒ Y = λ
  c. lookup 3·x1 mod q (ctrl=cg); ``X += L``; unlookup              ⇒ X = x2 + 2x1
  d. ``mod_square_sub(Y, X, ctrl=cg)``                               ⇒ X = x2 + 2x1 − λ² = x1 − x3
  e. ``inplace_mul(X, Y)``                                           ⇒ Y = λ(x1 − x3) = y3 + y1
  f. ``mod_neg(X, ctrl=cg)``                                         ⇒ X = x3 − x1
  g. lookup P_i (ctrl=cg); ``Y −= Ly``; ``X += Lx``; unlookup        ⇒ (X, Y) = (x3, y3)

As somas/subtrações de a, c, g NÃO são controladas: o próprio registrador L vale 0 quando
cg = 0 (lookup controlado).

**Por que, com cg = 0, o caminho geral é a identidade exata.**  Os lookups controlados
carregam 0, logo a, c, g somam/subtraem 0 (identidade para X, Y ∈ [0, q)); d e f são
controlados por cg; b e e NÃO são controlados, mas entre eles X só é alterado por c e d
(identidades), de modo que e recebe o mesmo X que b e desfaz exatamente b
(Y·X⁻¹·X = Y se X ≠ 0; se X = 0 ambos deixam Y inalterado — semântica exata de
``inplace_mul`` para todo x, y ∈ [0, q)).  Todas as ancillas voltam a 0 e todo ``and_u``
continua válido, porque cada bloco é exato e válido em TODA entrada x, y ∈ [0, q).

**Por que o caminho geral é correto com cg = 1.**  b exige x2 − x1 ≠ 0 (R ≠ ±P_i) e e exige
x1 − x3 ≠ 0 (R + P_i ≠ ±P_i, isto é, R ∉ {O, −2P_i}); são exatamente os casos excluídos.

Casos excepcionais (In_k → Out_k), códigos de 2 bits
----------------------------------------------------
=====  ==========  ===========
código In_k(P_i)   Out_k(P_i)
=====  ==========  ===========
00     O           P_i
01     P_i         2P_i
10     −P_i        O
11     −2P_i       −P_i
=====  ==========  ===========

Como r ≥ 5 é primo, os 4 valores In são distintos e os 4 Out também.  **As saídas
especiais nunca colidem com as do caso geral**: se R + P_i ∈ Out(P_i) = {P_i, 2P_i, O, −P_i}
então R ∈ {O, P_i, −P_i, −2P_i} = In(P_i), isto é, R era excepcional.  Logo, depois do
caminho geral, "R' ∈ Out(P_i)" identifica exatamente os estados excepcionais.

Estrutura completa (só ``cg`` fica vivo durante as multiplicações)
------------------------------------------------------------------
1. ``c = [addr ≠ 0]`` (w = 1: o próprio addr[0]; w ≥ 2: 1 ancilla por escada AND).
2. **Classificação**: ``cg ← c``; para cada teste t de In: ``cg ^= c ∧ [R casa t]``
   ⇒ cg = c ∧ caso geral.  (w ≥ 2: c é descomputado antes do caminho geral e recomputado
   depois — 2w−3 Toffolis a mais, 1 qubit a menos no pico.)
3. Caminho geral a–g controlado por cg.
4. **Transições**: ``s ← c ∧ ¬cg`` (s = 1 ⇔ excepcional); o código f (2 qubits) é calculado
   SÓ AGORA, a partir do próprio R (que nos estados com s = 1 continua igual a In_k(P_i), pois
   o caminho geral foi a identidade): 3 testes baratos ``s ∧ [R|S == In_k(P_i)|S]`` (k ≠ 00),
   em que S é um conjunto pequeno de posições de bit que separa os 4 valores In(P_i) para todo
   i (escolhido classicamente, guloso); ``lookup_xor(addr‖f, Out ⊕ In, (X, Y), ctrl=s)``;
   descomputa f com 3 testes baratos sobre Out (conjunto S'); descomputa s.
   (Desvio documentado da especificação, que guardava f0, f1 desde a classificação: aqui
   f só existe nesta fase, o que tira 2 qubits do pico — as multiplicações — ao custo de 6
   testes de |S| ≈ 2–6 bits.)
5. **Descomputação** de cg pela saída: para cada teste t de Out: ``cg ^= c ∧ [R' casa t]``
   ⇒ cg = c em todos os ramos; ``CX(c → cg)``; descomputa c.

Testes de igualdade "reduzidos" (exatos para R ∈ ⟨P⟩ ∪ {O})
-----------------------------------------------------------
* ``[R == O] ⇔ [Y == 0]``: ⟨P⟩ tem ordem ímpar, logo nenhum ponto tem y = 0 (2-torção).
* ``[R ∈ {P_i, −P_i}] ⇔ [X == x(P_i)]`` se x(P_i) ≠ 0 (pontos válidos com o mesmo x são ±;
  O = (0, 0) só tem X = 0).  Como In e Out contêm P_i e −P_i, UM teste cobre os dois.
* ``[R == T] ⇔ [X == x_T] ∧ [Y_0 == y_T mod 2]`` (T = −2P_i na classificação, 2P_i na
  descomputação) se x_T ≠ 0 ou y_T ímpar: y_T e q − y_T têm paridades opostas (q ímpar,
  y_T ≠ 0) e O = (0, 0) é excluído.
Se alguma entrada da tabela violar a condição (algum ponto com x = 0), o teste afetado usa
igualdade completa em 2n bits (exata sempre).  Cada teste: XOR da tabela (restrita aos bits
testados) por lookup NÃO controlado, escada AND sobre (c, bits) e desfaz o XOR.

Entradas "don't care": no endereço 0 os testes, os lookups do caminho geral e as transições
estão desligados (c = cg = s = 0); o valor da tabela ali é escolhido para minimizar Toffolis
(0 ou cópia da entrada vizinha; com w = 1 isso torna TODOS os lookups gratuitos: só CX).

Modos (``adder``)
-----------------
* ``'lean'`` (padrão): ``inplace_mul(adder='lean')``; somas/subtrações modulares com
  ``inplace_mul.mod_add_lean`` (constante q sem registrador; 4n−2, pico n);
  :func:`mod_square_sub_lean` (Horner com ``mod_add_lean``/``mod_dbl_lean``);
  ``arith.mod_neg(adder='gidney')`` (3n−1; pico 2n, abaixo do pico das multiplicações);
  lookups e escadas com ``and_c``/``and_u``.
* ``'cdkm'``: rede Toffoli pura — ``inplace_mul(adder='cdkm', mbu=False)``, ``arith`` com
  ``adder='cdkm'``, lookups e escadas com ``and_c``/``and_u`` trocados por CCX.
* ``'hybrid'``: ``inplace_mul(adder='hybrid')`` + ``arith`` ``'cdkm'``; MBU nos lookups.
* ``'gidney'``: ``inplace_mul(adder='gidney')`` + ``arith`` ``'gidney'``.

Custos EXATOS: :func:`cost_point_add` (sem construir o circuito; funciona para n = 256).
Layout de qubits: :func:`point_add_layout` — qubits = 2n (acumulador) + w (endereço) +
ancillas criadas pelo pool (pico: as multiplicações in-place + 1 qubit, cg).

Números (w = 1, points = [O, P_1]; circuito construído, ``metrics.builder_metrics``; todas as
linhas conferidas em ``tests/test_point_add.py::test_docstring_table_w1``).  P_1 é o gerador
da curva de teste (``SPEC_CURVES``/``BIG_CURVES`` em ``tests/test_point_add.py``), exceto em
p = 251: lá o gerador (0, 2) de y² = x³ + x + 4 tem x = 0 e aciona os testes de igualdade
completos (2n bits), por isso a linha usa P_1 = 267·(0, 2) = (7, 75) (x ≠ 0), e a linha
"251*" dá o número com o próprio gerador (0, 2)::

     p     n  qubits  Toffolis lean / cdkm   prof. Toffoli lean / cdkm   prof. total lean / cdkm
     5     3    19         416 /   703            406 /   689               1558 /  1515
     11    4    27         853 /  1423            798 /  1365               3647 /  3038
     13    4    27         853 /  1423            796 /  1365               3717 /  3051
     31    5    34        1430 /  2367           1316 /  2271               7264 /  5003
     61    6    40        2065 /  3445           1891 /  3327              10190 /  7165
     127   7    47        2906 /  4829           2650 /  4665              15646 / 10023
     251   8    53        3853 /  6403           3502 /  6201              19951 / 13161
     251*  8    53        3904 /  6503           3552 /  6301              20041 / 13249
     509   9    59        4930 /  8195           4469 /  7951              26112 / 16782
     1021 10    66        6109 / 10173           5546 /  9903              32970 / 20773

secp256k1 (n = 256, w = 1, só ``cost_point_add``): 'lean' 4 780 705 Toffolis / 1879 qubits;
'cdkm' 7 921 731 / 1626 (para q ≥ 2^20 o ``inplace_mul`` 'lean' usa 253 ancillas a mais que o
'cdkm' no Euclides, cujas larguras não são podadas nesse regime).

Inversão por *divsteps* (``inversion='divsteps'``; docs/DIVSTEPS.md §5)
-----------------------------------------------------------------------
Mesma estrutura (classificação, transições e descomputação idênticas, sempre com
``and_c``/``and_u``), mas o caminho geral troca as multiplicações de Euclides pelos blocos de
:mod:`ecdlp_opt.divsteps` e TODA a aritmética modular passa por um back-end
(:class:`~ecdlp_opt.modbackend.ModBackend`):

  a. L ← cg·x1 (lookup de n qubits); ``X −= L``; L ^= cg·(x1 ⊕ y1) (L = cg·y1); ``Y −= L``;
     L ^= cg·y1 (L = 0)                                                ⇒ (x2 − x1, y2 − y1)
  b. ``inplace_div(X, Y)`` (D)                                         ⇒ Y = λ
  c. L ← cg·3x1; ``X += L``; unlookup                                  ⇒ X = x2 + 2x1
  d. ``backend.mod_square_sub(Y, X, ctrl=cg)``                         ⇒ X = x1 − x3
  e. ``inplace_mul_dv(X, Y)`` (M)                                      ⇒ Y = y3 + y1
  f. ``backend.mod_neg(X, ctrl=cg)``                                   ⇒ X = x3 − x1
  g. L ← cg·y1; ``Y −= L``; L ^= cg·(x1 ⊕ y1); ``X += L``; L ^= cg·x1  ⇒ (x3, y3)

As coordenadas são carregadas UMA de cada vez num registrador L de n qubits (não 2n); a troca
x1 → y1 → 0 é feita por XOR encadeado (uma consulta a menos por passo).  **Com cg = 0** os
lookups carregam 0, d e f são controlados e D e M recebem o MESMO X (= x2): M∘D = id
(:func:`~ecdlp_opt.divsteps.inplace_mul_dv` desfaz :func:`~ecdlp_opt.divsteps.inplace_div`;
X = 0 ⇒ ambos usam o mesmo w*), logo o caminho geral continua a identidade exata (planos e
back-ends exatos).  Os blocos D/M emitem ``mbu:<chave>``/``zfix:<chave>`` (T + n de cada por
bloco), todos fechados dentro do próprio bloco: o circuito não tem ``inverse_of``.

Padrões (:func:`_dv_config`): q = secp256k1 ⇒ ``DivstepsPlan.secp256k1()`` (orçamentado) e
``SparseBackend.secp256k1(budget=budgeted)`` (``budgeted=None`` ⇒ True; ``False`` ⇒
aritmética esparsa EXATA com o mesmo plano amostrado); outro q < 2^20 ⇒
``DivstepsPlan.exact(q)`` e ``GenericBackend(q, adder)`` (``adder`` ∈ lean/cdkm/gidney) —
exato para toda entrada.  ``backend``/``dv_plan`` explícitos têm precedência.

Etapas (:data:`STAGES_DV`): ``divsteps_div``/``divsteps_mul`` no lugar de
``inplace_mul_inv``/``inplace_mul``.  Custos exatos sem construir o circuito
(:func:`cost_point_add` com ``inversion='divsteps'``): Toffolis de
:func:`~ecdlp_opt.divsteps.cost_formula`, picos de :func:`~ecdlp_opt.divsteps.qubit_layout`
(+1 qubit, cg) e custos do back-end — conferidos contra o circuito em
``tests/test_point_add_divsteps.py``.  Os custos por etapa medidos (``stats``,
``stage_metrics``) usam ``snapshot()``/``delta()`` quando o construtor os tem
(``stream.CountingBuilder``, que não guarda portas) e fatias de ``b.ops`` no ``RevBuilder``.

secp256k1, w = 1 (plano orçamentado T = 533, jstore = 7; ``SparseBackend`` W = 58, K = 27):
**903 qubits** = 2n + 1 (controle) + 390 ancillas (cg + as 389 de D/M; pico no produto
escalado de D) e 3 960 191 Toffolis por adição controlada (profundidade Toffoli 3 953 685;
1578 ``mbu``) — abaixo dos 935 qubits / 4,0·10⁶ Toffolis do circuito de divsteps de Gu et al.
(Tabela S3); com ``block=16`` no back-end, 892 qubits e 4 316 825 Toffolis.  O quadrado do
passo d usa o somador controlado híbrido com as ancillas livres sob o pico de D/M
(:func:`_square_spare`; 183 572 Toffolis).  Números
completos (por etapa, decomposição do pico, tabela de falha por união ≈ 1,2·10⁻⁴ por adição,
validação por simulação streaming em 95 entradas de n = 256) em
``resultados/novo_sota.json`` (``scripts/novo_sota.py``).
"""
from __future__ import annotations

import operator
import random
import warnings
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import isqrt
from typing import Sequence

from qiskit.circuit import Qubit

from . import arith
from .classical import INF, Curve
from .core import AncillaPool, RevBuilder, op_kind
from .divsteps import (DivstepsPlan, as_plan, cost_formula, inplace_div, inplace_mul_dv,
                       qubit_layout)
from .divsteps_model import SECP256K1_P
from .inplace_mul import (cost_inplace_mul, cost_mod_add_lean, cost_mod_dbl_lean, inplace_mul,
                          mod_add_lean, mod_dbl_lean)
from .lookup import lookup_toffoli_count, lookup_xor
from .modbackend import GenericBackend, ModBackend, SparseBackend

O: tuple[int, int] = INF  # ponto no infinito, codificado como (0, 0)

#: Etapas do detalhamento de Toffolis (mesma ordem do circuito), inversão de Euclides.
STAGES = ("c", "classificacao", "lookups", "mod_add_sub", "inplace_mul_inv", "mod_square_sub",
          "inplace_mul", "mod_neg", "transicoes", "descomputacao")
#: Etapas com ``inversion='divsteps'`` (D e M no lugar das multiplicações de Euclides).
STAGES_DV = ("c", "classificacao", "lookups", "mod_add_sub", "divsteps_div", "mod_square_sub",
             "divsteps_mul", "mod_neg", "transicoes", "descomputacao")
#: Estratégias de inversão aceitas por :func:`window_point_add`.
INVERSIONS = ("euclid", "divsteps")
#: ``adder`` (modo 'divsteps', q genérico) -> ``GenericBackend(q, adder=...)``.
_DV_ADDERS = {"lean": "lean", "cdkm": "cdkm", "gidney": "gidney"}

_TOFFOLI_WEIGHT = {"ccx": 1, "cswap": 1, "and_c": 1}


def stages(inversion: str = "euclid") -> tuple[str, ...]:
    """Chaves do detalhamento por etapa (:data:`STAGES` ou :data:`STAGES_DV`)."""
    if inversion not in INVERSIONS:
        raise ValueError(f"inversion deve ser um de {INVERSIONS}")
    return STAGES if inversion == "euclid" else STAGES_DV


# ---------------------------------------------------------------------------
# Modos de aritmética
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Mode:
    adder: str
    mbu: bool         # and_c/and_u permitidos? (False: rede Toffoli pura)
    mul_adder: str    # adder do inplace_mul
    mul_mbu: bool
    arith: str        # 'lean' (funções lean) ou adder de ``arith`` para mod_add/mod_square_sub
    neg: str          # adder de ``arith.mod_neg``

    @property
    def mul_kw(self) -> dict:
        return {"adder": self.mul_adder, "mbu": self.mul_mbu}


_MODES = {
    "lean": _Mode("lean", True, "lean", True, "lean", "gidney"),
    "cdkm": _Mode("cdkm", False, "cdkm", False, "cdkm", "cdkm"),
    "hybrid": _Mode("hybrid", True, "hybrid", True, "cdkm", "cdkm"),
    "gidney": _Mode("gidney", True, "gidney", True, "gidney", "gidney"),
}
ADDERS = tuple(_MODES)


def _mode(adder: str) -> _Mode:
    if adder not in _MODES:
        raise ValueError(f"adder deve ser um de {ADDERS}")
    return _MODES[adder]


#: Modo das partes comuns (lookups, escadas AND) com ``inversion='divsteps'``: sempre MBU
#: (os blocos D/M já usam and_c/and_u e mbu/zfix; não há rede Toffoli pura nesse modo).
_DV_MODE = _Mode("divsteps", True, "divsteps", True, "backend", "backend")


@dataclass(frozen=True)
class _DV:
    """Configuração da inversão por divsteps: back-end modular e plano da caminhada."""

    backend: ModBackend
    plan: DivstepsPlan
    adder: str

    def describe(self) -> dict:
        p = self.plan
        return {"backend": repr(self.backend), "budgeted_backend": bool(self.backend.budgeted),
                "plan_mode": p.mode, "T": p.T, "jstore": p.jstore, "R": p.R, "K": p.K,
                "Wz": p.Wz, "wstar": p.wstar}


@lru_cache(maxsize=1)
def _secp_plan() -> DivstepsPlan:
    return DivstepsPlan.secp256k1()


@lru_cache(maxsize=4)
def _secp_backend(budget: bool) -> SparseBackend:
    return SparseBackend.secp256k1(budget=budget)


def _dv_config(q: int, adder: str, backend: ModBackend | None, dv_plan,
               budgeted: bool | None) -> _DV:
    """Back-end e plano padrão da inversão por divsteps (ver docstring do módulo).

    * q = secp256k1: plano ``DivstepsPlan.secp256k1()`` (orçamentado, do JSON) e
      ``SparseBackend.secp256k1(budget=budgeted)`` (``budgeted=None`` ⇒ True).
    * outro q: ``DivstepsPlan.exact(q)`` (q < 2^20) e ``GenericBackend(q, adder)``;
      ``budgeted=True`` sem back-end explícito é erro (não há modo orçamentado genérico).
    ``backend``/``dv_plan`` (DivstepsPlan ou dict, ver ``divsteps.as_plan``) explícitos têm
    precedência.
    """
    if adder not in _DV_ADDERS:
        raise ValueError(f"inversion='divsteps' aceita adder em {tuple(_DV_ADDERS)}")
    if backend is None:
        if q == SECP256K1_P:
            backend = _secp_backend(True if budgeted is None else bool(budgeted))
        else:
            if budgeted:
                raise ValueError("budgeted=True só se aplica ao SparseBackend de secp256k1; "
                                 "passe backend= explicitamente")
            backend = GenericBackend(q, adder=_DV_ADDERS[adder])
    elif not isinstance(backend, ModBackend):
        raise TypeError("backend deve ser um ModBackend")
    elif backend.q != q:
        raise ValueError("back-end de outro módulo")
    if dv_plan is None:
        if q == SECP256K1_P:
            plan = _secp_plan()
        elif q < 1 << 20:
            plan = DivstepsPlan.exact(q)
        else:
            raise ValueError("sem plano exato de divsteps para q >= 2^20: passe dv_plan")
    else:
        plan = as_plan(q, dv_plan)
    return _DV(backend, plan, adder)


# ---------------------------------------------------------------------------
# Aritmética modular auxiliar
# ---------------------------------------------------------------------------
def mod_square_sub_lean(b: RevBuilder, y: Sequence[Qubit], acc: Sequence[Qubit], q: int,
                        pool: AncillaPool, ctrl: Qubit | None = None) -> None:
    """acc ← acc − ctrl·y² mod q, y preservado — Horner de ``arith.mod_square_sub`` com a
    aritmética 'lean' de ``inplace_mul`` (constante q sem registrador K).

    n−1 metades de acc (inverso de ``mod_dbl_lean``); para i = n−1..0:
    ``t ← ctrl ∧ y_i`` (``and_c``; sem ctrl, CX), ``acc −= t·y`` (inverso de ``mod_add_lean``
    controlado por t), descomputa t (``and_u``) e, se i > 0, ``acc ← 2acc``.
    Identidade exata com ctrl = 0 para qualquer y (t ≡ 0; metades e dobras se cancelam).
    Toffolis: n(5n + [ctrl]) + 2(n−1)(2n−2); pico de ancillas n + 2.
    """
    n = len(acc)
    if len(y) != n:
        raise ValueError("tamanhos diferentes")
    if len(set(y) | set(acc) | ({ctrl} if ctrl is not None else set())) != 2 * n + (
            ctrl is not None):
        raise ValueError("registradores sobrepostos")
    for _ in range(n - 1):
        b.inverse_of(mod_dbl_lean, acc, q, pool)
    for i in range(n - 1, -1, -1):
        t = pool.get1()
        if ctrl is None:
            b.cx(y[i], t)
        else:
            b.and_c(ctrl, y[i], t)
        b.inverse_of(mod_add_lean, y, acc, q, pool, ctrl=t)
        if ctrl is None:
            b.cx(y[i], t)
        else:
            b.and_u(ctrl, y[i], t)
        pool.put([t])
        if i > 0:
            mod_dbl_lean(b, acc, q, pool)


def cost_mod_square_sub_lean(n: int, ctrl: bool = True) -> tuple[int, int]:
    """(Toffolis, pico) de :func:`mod_square_sub_lean`: n(5n+[ctrl]) + 2(n−1)(2n−2), n+2."""
    t_add, p_add = cost_mod_add_lean(n, True)
    t_dbl, p_dbl = cost_mod_dbl_lean(n)
    tof = n * (t_add + (1 if ctrl else 0)) + 2 * (n - 1) * t_dbl
    return tof, max(p_dbl, 1 + p_add)


def _madd(b: RevBuilder, x, y, q: int, pool: AncillaPool, mode: _Mode) -> None:
    """y ← y + x mod q (sem controle; x vem de um lookup controlado, logo é 0 se cg = 0)."""
    if mode.arith == "lean":
        mod_add_lean(b, x, y, q, pool)
    else:
        arith.mod_add(b, x, y, q, pool, adder=mode.arith)


def _msub(b: RevBuilder, x, y, q: int, pool: AncillaPool, mode: _Mode) -> None:
    """y ← y − x mod q (inverso exato de :func:`_madd`)."""
    b.inverse_of(_madd, x, y, q, pool, mode)


def _msq(b: RevBuilder, y, acc, q: int, pool: AncillaPool, ctrl: Qubit, mode: _Mode) -> None:
    if mode.arith == "lean":
        mod_square_sub_lean(b, y, acc, q, pool, ctrl=ctrl)
    else:
        arith.mod_square_sub(b, y, acc, q, pool, ctrl=ctrl, adder=mode.arith)


def _cost_madd(n: int, mode: _Mode) -> tuple[int, int]:
    if mode.arith == "lean":
        return cost_mod_add_lean(n, False)
    return arith.cost_mod_add(n, ctrl=False, adder=mode.arith)


def _cost_msq(n: int, mode: _Mode) -> tuple[int, int]:
    if mode.arith == "lean":
        return cost_mod_square_sub_lean(n, ctrl=True)
    return arith.cost_mod_square_sub(n, ctrl=True, adder=mode.arith)


# ---------------------------------------------------------------------------
# Portas AND multi-controladas e lookups (com ou sem MBU)
# ---------------------------------------------------------------------------
def _pure(ops):
    """Troca and_c/and_u por CCX (mesma semântica unitária): rede Toffoli pura."""
    return [("ccx" if nm in ("and_c", "and_u") else nm, qs) for nm, qs in ops]


def _lookup(b: RevBuilder, addr, table, targets, pool: AncillaPool, ctrl, mbu: bool) -> None:
    """``lookup.lookup_xor``; com ``mbu=False`` os and_c/and_u viram CCX."""
    if mbu:
        lookup_xor(b, addr, table, targets, pool, ctrl=ctrl)
    else:
        tmp = RevBuilder()
        lookup_xor(tmp, addr, table, targets, pool, ctrl=ctrl)
        b.extend(_pure(tmp.ops))


def _and_into(b: RevBuilder, controls: Sequence[Qubit], states: Sequence[int],
              targets: Sequence[Qubit], pool: AncillaPool, mbu: bool,
              final: str | None = None) -> None:
    """targets[j] ^= AND_i [controls[i] == states[i]] para todo j (controles restaurados).

    k = len(controls).  Escada (Nielsen–Chuang) sobre os k−1 primeiros controles em k−2
    ancillas (``and_c``/``and_u`` com MBU, CCX sem), e a porta final (topo, último) → alvo.
    Vários alvos: com MBU, uma ancilla e ← AND (``and_c``), CX(e → alvos), ``and_u``.
    ``final='compute'`` (alvo único limpo) usa ``and_c`` na porta final; ``'uncompute'``
    (alvo único = AND) usa ``and_u`` (0 Toffoli).  Custo: :func:`_and_cost`.
    """
    k = len(controls)
    flips = [c for c, s in zip(controls, states) if not s]
    for c in flips:
        b.x(c)
    if k == 0:
        for t in targets:
            b.x(t)
    elif k == 1:
        for t in targets:
            b.cx(controls[0], t)
    else:
        lad = RevBuilder()
        anc: list[Qubit] = []
        if k >= 3:
            anc = pool.get(k - 2)
            g = lad.and_c if mbu else lad.ccx
            g(controls[0], controls[1], anc[0])
            for i in range(2, k - 1):
                g(controls[i], anc[i - 2], anc[i - 1])
            top = anc[k - 3]
        else:
            top = controls[0]
        last = controls[k - 1]
        b.extend(lad.ops)
        if len(targets) == 1:
            t = targets[0]
            if mbu and final == "compute":
                b.and_c(top, last, t)
            elif mbu and final == "uncompute":
                b.and_u(top, last, t)
            else:
                b.ccx(top, last, t)
        elif mbu or len(targets) > 2:
            e = pool.get1()
            (b.and_c if mbu else b.ccx)(top, last, e)
            for t in targets:
                b.cx(e, t)
            (b.and_u if mbu else b.ccx)(top, last, e)
            pool.put([e])
        else:
            for t in targets:
                b.ccx(top, last, t)
        b.extend_inverse(lad.ops)
        if anc:
            pool.put(anc)
    for c in flips:
        b.x(c)


def _and_cost(k: int, ntargets: int, mbu: bool, final: str | None = None) -> tuple[int, int]:
    """(Toffolis, pico de ancillas) de :func:`_and_into`."""
    if k <= 1:
        return 0, 0
    lad = k - 2
    if mbu:
        tof = lad + (0 if (final == "uncompute" and ntargets == 1) else 1)
        e = 1 if ntargets >= 2 else 0
    else:
        tof = 2 * lad + min(ntargets, 2)
        e = 1 if ntargets > 2 else 0
    return tof, lad + e


def _c_flag(b: RevBuilder, addr, c: Qubit, pool: AncillaPool, mbu: bool, compute: bool) -> None:
    """c ^= [addr ≠ 0] (w ≥ 2): c ← [addr == 0] por escada AND sobre ¬addr, depois X(c).

    Cômputo (c limpo): w−1 Toffolis; descomputação (porta final ``and_u``): w−2.
    """
    w = len(addr)
    if compute:
        _and_into(b, addr, [0] * w, [c], pool, mbu, final="compute")
        b.x(c)
    else:
        b.x(c)
        _and_into(b, addr, [0] * w, [c], pool, mbu, final="uncompute")


# ---------------------------------------------------------------------------
# Plano clássico: tabelas, testes e conjuntos separadores
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Test:
    """Teste ``[R restrito a bits == tabela[addr] restrita a bits]`` (bits de X‖Y)."""

    bits: tuple[int, ...]
    table: tuple[int, ...]   # 2^w entradas (já com o "don't care" do endereço 0 preenchido)
    kind: str                # rótulo legível: 'O', '±P', '-2P', '2P', 'P', '-P' (completo)


@dataclass(frozen=True)
class _Plan:
    q: int
    n: int
    w: int
    mode: _Mode
    gen_P: tuple             # lookup controlado (x_i, y_i)
    gen_3x: tuple            # lookup controlado 3·x_i mod q
    cls_tests: tuple[_Test, ...]
    dec_tests: tuple[_Test, ...]
    S_in: tuple[int, ...]
    S_out: tuple[int, ...]
    fin_chain: tuple[tuple[int, ...], ...]   # 4 tabelas de XOR encadeadas (códigos 1, 2, 3)
    fout_chain: tuple[tuple[int, ...], ...]
    trans: tuple             # lookup controlado em addr‖f0‖f1: Out ⊕ In
    gen_x: tuple = ()        # (divsteps) lookups de n qubits: x_i, x_i ⊕ y_i, y_i
    gen_dxy: tuple = ()
    gen_y: tuple = ()


_CODE_TARGETS = {1: (0,), 2: (1,), 3: (0, 1)}   # código -> índices em f = [f0, f1]


def _zero_like(e):
    return tuple(0 for _ in e) if isinstance(e, tuple) else 0


def _fill_dontcare(entries: Sequence, controlled: bool) -> tuple:
    """Preenche as entradas None (don't care) minimizando os Toffolis do lookup.

    Candidatos: todas 0, ou cópia da entrada vizinha (índice ^ 1) quando esta é definida.
    """
    entries = list(entries)
    ref = next(e for e in entries if e is not None)
    zero = _zero_like(ref)
    cand_zero = tuple(zero if e is None else e for e in entries)
    cand_sib = tuple((entries[j ^ 1] if entries[j ^ 1] is not None else zero) if e is None else e
                     for j, e in enumerate(entries))
    best = cand_zero
    if cand_sib != cand_zero and (lookup_toffoli_count(cand_sib, controlled)
                                  < lookup_toffoli_count(cand_zero, controlled)):
        best = cand_sib
    return best


def _restrict(v: int, bits: Sequence[int]) -> int:
    return sum(((v >> j) & 1) << k for k, j in enumerate(bits))


def _separating_bits(groups: Sequence[Sequence[int]], nbits: int) -> tuple[int, ...]:
    """Conjunto guloso S de posições de bit tal que, em cada grupo, os valores restritos a S
    são distintos dois a dois (hitting set das diferenças XOR).  Determinístico."""
    rem = {a ^ c for g in groups for a, c in combinations(g, 2)}
    if 0 in rem:
        raise ValueError("valores repetidos num grupo: não há conjunto separador")
    S: list[int] = []
    while rem:
        best = max(range(nbits), key=lambda j: (sum((d >> j) & 1 for d in rem), -j))
        S.append(best)
        rem = {d for d in rem if not (d >> best) & 1}
    return tuple(sorted(S))


def _chain(tables: Sequence[Sequence[int | None]]) -> tuple[tuple[int, ...], ...]:
    """XORs encadeados T1, T1⊕T2, T2⊕T3, T3 (o total é 0 em todo endereço).

    O endereço 0 é don't care nas tabelas lógicas (s = 0 ali), mas o XOR total precisa ser 0
    também ali: preenche-se o valor "virtual" de cada T_k(0) (0 ou cópia de T_k(1)) e só
    então se encadeia; escolhe-se o preenchimento de menor custo.
    """
    cands = []
    for mode in ("zero", "sib"):
        Ts = [tuple((0 if mode == "zero" else t[1]) if v is None else v for v in t)
              for t in tables]
        ch = [Ts[0]] + [tuple(a ^ c for a, c in zip(Ts[j], Ts[j + 1]))
                        for j in range(len(Ts) - 1)] + [Ts[-1]]
        cost = sum(lookup_toffoli_count(t, False) for t in ch)
        cands.append((cost, tuple(ch)))
    return min(cands, key=lambda c: c[0])[1]


#: Abaixo deste p a ordem de cada P_i é calculada exatamente em :func:`_validate`.
_EXACT_ORDER_LIMIT = 1 << 32


def _as_point(P, i: int) -> tuple[int, int]:
    """P como par de ``int`` do Python (aceita inteiros numpy; rejeita não inteiros)."""
    try:
        x, y = P
        return operator.index(x), operator.index(y)
    except (TypeError, ValueError) as e:
        raise ValueError(f"points[{i}] = {P!r} não é um par de inteiros") from e


def _factor(m: int) -> dict[int, int]:
    """Fatoração por divisão (só usada com m < ~2^33: no máximo ~2^16 divisões)."""
    f: dict[int, int] = {}
    d = 2
    while d * d <= m:
        while m % d == 0:
            f[d] = f.get(d, 0) + 1
            m //= d
        d += 1 if d == 2 else 2
    if m > 1:
        f[m] = f.get(m, 0) + 1
    return f


@lru_cache(maxsize=4096)
def _point_order(a: int, b: int, p: int, P: tuple[int, int]) -> int:
    """Ordem exata de P ≠ O em y² = x³ + ax + b mod p (para p < :data:`_EXACT_ORDER_LIMIT`).

    Passos de bebê/gigante no intervalo de Hasse acham M ∈ [p+1−2√p, p+1+2√p] com [M]P = O
    (M é múltiplo da ordem, pois #E está nesse intervalo); depois tiram-se de M os fatores
    primos ℓ enquanto [M/ℓ]P = O.  Custo O(p^¼) somas + fatoração de M.
    """
    curve = Curve(a, b, p)
    s = isqrt(4 * p) + 1                      # > 2√p
    lo = max(1, p + 1 - s)
    m = isqrt(2 * s) + 1
    baby: dict = {}
    R = O
    for j in range(m):                         # −[j]P -> j
        baby.setdefault(curve.neg(R), j)
        R = curve.add(R, P)
    G = curve.mul(lo, P)                       # [lo + k·m]P
    for k in range(2 * s // m + 2):
        j = baby.get(G)
        if j is not None:
            M = lo + k * m + j                 # [M]P = O
            break
        G = curve.add(G, R)                    # R = [m]P
    else:                                      # impossível numa curva válida (Hasse)
        raise ValueError(f"ordem de {P} não encontrada no intervalo de Hasse")
    for ell in _factor(M):
        while M % ell == 0 and curve.mul(M // ell, P) == O:
            M //= ell
    return M


def _poly_mod(u: list[int], v: list[int], p: int) -> list[int]:
    """Resto de u por v em F_p[x] (coeficientes do grau 0 para cima; v sem zeros no topo)."""
    u = list(u)
    inv = pow(v[-1], -1, p)
    while len(u) >= len(v):
        c, sh = u[-1] * inv % p, len(u) - len(v)
        for k, vk in enumerate(v):
            u[sh + k] = (u[sh + k] - c * vk) % p
        while u and u[-1] == 0:
            u.pop()
    return u


@lru_cache(maxsize=256)
def _has_2_torsion(a: int, b: int, p: int) -> bool:
    """True se x³ + ax + b tem raiz em F_p (E(F_p) tem ponto de ordem 2 ⇔ #E par).

    gcd(x^p − x, f) com x^p mod f por quadrados sucessivos: O(log p) produtos de polinômios
    de grau ≤ 2 (barato também para p de 256 bits).
    """
    def mulmod(u, v):                          # produto mod f = x³ + ax + b
        d = [0] * 5
        for i, ui in enumerate(u):
            for j, vj in enumerate(v):
                d[i + j] += ui * vj
        d[2] -= a * d[4]                       # x⁴ ≡ −a x² − b x
        d[1] -= b * d[4] + a * d[3]            # x³ ≡ −a x − b
        d[0] -= b * d[3]
        return [d[0] % p, d[1] % p, d[2] % p]

    r, base, e = [1, 0, 0], [0, 1, 0], p
    while e:
        if e & 1:
            r = mulmod(r, base)
        base = mulmod(base, base)
        e >>= 1
    h = [r[0], (r[1] - 1) % p, r[2]]          # x^p − x mod f
    while h and h[-1] == 0:
        h.pop()
    u, v = [b % p, a % p, 0, 1], h
    while v:
        u, v = v, _poly_mod(u, v, p)
    return len(u) >= 2                         # gcd de grau ≥ 1


def _validate(curve: Curve, points: Sequence, w: int) -> list[tuple[int, int]]:
    """Confere as pré-condições (ver docstring do módulo) e devolve os pontos como pares de
    ``int``.  Levanta ``ValueError`` antes de qualquer porta ser emitida."""
    N = 1 << w
    if len(points) != N:
        raise ValueError(f"points deve ter 2^w = {N} entradas (tem {len(points)})")
    pts = [_as_point(P, i) for i, P in enumerate(points)]
    if pts[0] != O:
        raise ValueError(f"points[0] deve ser O = {O}")
    p = curve.p
    exact = p < _EXACT_ORDER_LIMIT
    r_known = None                             # ordem prima já confirmada (atalho [r]P = O)
    for i, P in enumerate(pts[1:], 1):
        if P == O:
            raise ValueError(f"points[{i}] = O: exige P_i != O para i != 0 (2^w <= r)")
        if not (0 <= P[0] < p and 0 <= P[1] < p) or not curve.on_curve(P):
            raise ValueError(f"points[{i}] = {P} não está na curva {curve}")
        if exact:
            if r_known is not None and curve.mul(r_known, P) == O:
                continue                       # P ≠ O e [r]P = O com r primo ⇒ ordem r
            r = _point_order(curve.a, curve.b, p, P)
            if r < 5 or _factor(r) != {r: 1}:
                raise ValueError(f"points[{i}] = {P} tem ordem {r}: exige ordem prima r >= 5 "
                                 "(subgrupo de ordem prima, como em shor.EllipticGroup)")
            r_known = r
        else:
            D = curve.add(P, P)
            T = curve.add(D, P)
            if P[1] == 0 or D[1] == 0 or T[1] == 0:   # [k]P ∈ E[2] (k ≤ 3) ⇔ ordem | 2k
                raise ValueError(f"points[{i}] = {P} tem ordem 2, 3, 4 ou 6: exige ordem "
                                 "prima r >= 5")
    if not exact and _has_2_torsion(curve.a, curve.b, p):
        warnings.warn(f"{curve} tem pontos de ordem 2 (#E par) e p >= 2^32: não se verificou "
                      "que os P_i têm ordem ímpar (só ordens 2, 3, 4, 6 foram excluídas); "
                      "window_point_add exige subgrupo de ordem prima r >= 5", stacklevel=4)
    return pts


def _curve_rows(curve: Curve, points: Sequence) -> list[tuple]:
    """Para i ≥ 1: (P_i, −P_i, 2P_i, −2P_i) (points já normalizados por :func:`_validate`)."""
    rows = []
    for P in points[1:]:
        D = curve.add(P, P)
        rows.append((P, curve.neg(P), D, curve.neg(D)))
    return rows


def _generic_rows(q: int, w: int) -> list[tuple]:
    """Tabela "genérica" sintética (estimativa sem pontos): coordenadas pseudoaleatórias em
    [1, q) com semente fixa, −P = (x, q − y), 2P independente com x(2P) ≠ x(P)."""
    rng = random.Random(f"point_add:{q}:{w}")
    rows = []
    for _ in range((1 << w) - 1):
        x, y = rng.randrange(1, q), rng.randrange(1, q)
        x2 = x
        while x2 == x:
            x2 = rng.randrange(1, q)
        y2 = rng.randrange(1, q)
        rows.append(((x, y), (x, q - y), (x2, y2), (x2, q - y2)))
    return rows


def _make_plan(q: int, n: int, w: int, rows: list[tuple], adder: str,
               mode: _Mode | None = None) -> _Plan:
    mode = _mode(adder) if mode is None else mode
    N = 1 << w
    XB = tuple(range(n))
    YB = tuple(range(n, 2 * n))
    FULL = XB + YB

    def V(pt) -> int:
        return pt[0] | (pt[1] << n)

    def test(bits, pts, kind) -> _Test:
        vals = [None] + [_restrict(V(T), bits) for T in pts]
        return _Test(tuple(bits), _fill_dontcare(vals, controlled=False), kind)

    def pm_tests(Ps) -> list[_Test]:          # R ∈ {P_i, −P_i}
        if all(P[0] != 0 for P in Ps):
            return [test(XB, Ps, "±P")]
        return [test(FULL, Ps, "P"), test(FULL, [(P[0], (q - P[1]) % q) for P in Ps], "-P")]

    def point_test(Ts, kind) -> _Test:        # R == T_i
        if all(T[0] != 0 or T[1] & 1 for T in Ts):
            return test(XB + (n,), Ts, kind)
        return test(FULL, Ts, kind)

    Ps = [r[0] for r in rows]
    nPs = [r[1] for r in rows]
    Ds = [r[2] for r in rows]
    nDs = [r[3] for r in rows]
    y_zero = test(YB, [O] * len(rows), "O")
    cls = tuple([y_zero] + pm_tests(Ps) + [point_test(nDs, "-2P")])
    dec = tuple([y_zero] + pm_tests(Ps) + [point_test(Ds, "2P")])

    gen_P = _fill_dontcare([None] + [(P[0], P[1]) for P in Ps], controlled=True)
    gen_3x = _fill_dontcare([None] + [(3 * P[0] % q,) for P in Ps], controlled=True)

    ins = [(O, P, nP, nD) for P, nP, nD in zip(Ps, nPs, nDs)]       # códigos 0..3
    outs = [(P, D, O, nP) for P, D, nP in zip(Ps, Ds, nPs)]
    S_in = _separating_bits([[V(t) for t in g] for g in ins], 2 * n)
    S_out = _separating_bits([[V(t) for t in g] for g in outs], 2 * n)
    fin = _chain([[None] + [_restrict(V(g[k]), S_in) for g in ins] for k in (1, 2, 3)])
    fout = _chain([[None] + [_restrict(V(g[k]), S_out) for g in outs] for k in (1, 2, 3)])

    trans: list = [None] * (4 * N)
    for i, (gi, go) in enumerate(zip(ins, outs), 1):
        for k in range(4):
            trans[i + N * k] = (gi[k][0] ^ go[k][0], gi[k][1] ^ go[k][1])
    trans_t = _fill_dontcare(trans, controlled=True)
    # divsteps: coordenadas uma de cada vez (n qubits); x → y por XOR encadeado.  O endereço
    # 0 é "don't care" em cada tabela independentemente (lookups controlados por cg = 0 ali).
    gen_x = _fill_dontcare([None] + [(P[0],) for P in Ps], controlled=True)
    gen_dxy = _fill_dontcare([None] + [(P[0] ^ P[1],) for P in Ps], controlled=True)
    gen_y = _fill_dontcare([None] + [(P[1],) for P in Ps], controlled=True)
    return _Plan(q, n, w, mode, gen_P, gen_3x, cls, dec, S_in, S_out, fin, fout, trans_t,
                 gen_x, gen_dxy, gen_y)


def _plan_for(curve: Curve, points: Sequence, adder: str, mode: _Mode | None = None) -> _Plan:
    w = (len(points) - 1).bit_length()
    pts = _validate(curve, points, w)
    return _make_plan(curve.p, curve.n, w, _curve_rows(curve, pts), adder, mode)


# ---------------------------------------------------------------------------
# Emissão das etapas
# ---------------------------------------------------------------------------
def _ops_delta(ops) -> dict:
    """Contagens aditivas de uma fatia de ``b.ops`` (mesmas chaves de ``CountingBuilder.delta``,
    sem profundidades)."""
    gc: dict[str, int] = {}
    for nm, _ in ops:
        k = op_kind(nm)
        gc[k] = gc.get(k, 0) + 1
    tof = sum(gc.get(k, 0) for k in _TOFFOLI_WEIGHT)
    return {"toffoli": tof, "toffoli_unitary": tof + gc.get("and_u", 0),
            "measurements": gc.get("mbu", 0), "phase_fixes": gc.get("zfix", 0),
            "gates": sum(gc.values()), "gate_counts": gc}


def _acc_delta(full: dict, name: str, d: dict) -> None:
    """full[name] += d (chave a chave; ``gate_counts`` somado por tipo)."""
    cur = full.setdefault(name, {})
    for k, v in d.items():
        if k == "gate_counts":
            g = cur.setdefault("gate_counts", {})
            for nm, c in v.items():
                g[nm] = g.get(nm, 0) + c
        else:
            cur[k] = cur.get(k, 0) + v


class _Stats:
    """Acumula os custos emitidos por etapa (ver :data:`STAGES` / :data:`STAGES_DV`).

    ``out``: Toffolis por etapa; ``full``: deltas completos por etapa (Toffolis, portas,
    medições e, em construtores com ``snapshot``, aumento das profundidades).  Construtores
    *streaming* com ``snapshot()``/``delta()`` (``stream.CountingBuilder``) são medidos por
    snapshots — nunca por ``b.ops``, que fica vazio neles; no ``RevBuilder`` usam-se fatias de
    ``b.ops``.  Outros construtores streaming (sem contagem) deixam tudo em 0.
    """

    def __init__(self, b: RevBuilder, out: dict | None, full: dict | None = None):
        self.b, self.out, self.full = b, out, full
        self.active = out is not None or full is not None
        self.snap = callable(getattr(b, "snapshot", None)) and callable(getattr(b, "delta", None))
        self.prev = self._now()

    def _now(self):
        if not self.active:
            return None
        return self.b.snapshot() if self.snap else len(self.b.ops)

    def _delta(self, before, after) -> dict:
        if self.snap:
            return self.b.delta(before, after)
        return _ops_delta(self.b.ops[before:after])

    def mark(self, name: str) -> None:
        if not self.active:
            return
        now = self._now()
        d = self._delta(self.prev, now)
        if self.out is not None:
            self.out[name] = self.out.get(name, 0) + d["toffoli"]
        if self.full is not None:
            _acc_delta(self.full, name, d)
        self.prev = now

    def wants_trace(self) -> bool:
        """True se vale a pena pedir ``trace`` a D/M (fases internas em ``full``)."""
        return self.full is not None and self.snap

    def mark_block(self, name: str, trace: list | None) -> None:
        """Como :meth:`mark`, registrando também as fases internas de D/M (``trace`` com
        snapshots) em ``full['<name>:<fase>']``."""
        if trace and self.full is not None and self.snap:
            prev = self.prev
            for item in trace:
                snap = item.get("snapshot")
                if snap is None:
                    continue
                _acc_delta(self.full, f"{name}:{item['phase']}", self.b.delta(prev, snap))
                prev = snap
        self.mark(name)


def _emit_test(b: RevBuilder, t: _Test, ctrl: Qubit, targets, XY, addr, pool, mbu) -> None:
    """targets ^= ctrl ∧ [R|bits == tabela[addr]] (XOR da tabela, escada AND, desfaz)."""
    qs = [XY[j] for j in t.bits]
    _lookup(b, addr, t.table, qs, pool, None, mbu)
    _and_into(b, [ctrl] + qs, [1] + [0] * len(qs), targets, pool, mbu)
    _lookup(b, addr, t.table, qs, pool, None, mbu)


def _emit_code_tests(b: RevBuilder, S, chain, s: Qubit, f, XY, addr, pool, mbu) -> None:
    """f ^= código_k ∧ s ∧ [R|S == V_k|S] para k = 1, 2, 3 (XORs encadeados de :func:`_chain`)."""
    qs = [XY[j] for j in S]
    for j, code in enumerate((1, 2, 3)):
        _lookup(b, addr, chain[j], qs, pool, None, mbu)
        _and_into(b, [s] + qs, [1] + [0] * len(qs), [f[i] for i in _CODE_TARGETS[code]],
                  pool, mbu)
    _lookup(b, addr, chain[3], qs, pool, None, mbu)


def _general_path(b: RevBuilder, addr, X, Y, cg: Qubit, plan: _Plan, pool: AncillaPool,
                  L: int | None, st: _Stats) -> None:
    """Passos a–g do Alg. 1, controlados por cg (identidade exata com cg = 0: ver módulo)."""
    q, n, mode = plan.q, plan.n, plan.mode
    mbu = mode.mbu
    # a. (X, Y) ← (x2 − x1, y2 − y1)
    Lr = pool.get(2 * n)
    Lx, Ly = Lr[:n], Lr[n:]
    _lookup(b, addr, plan.gen_P, [Lx, Ly], pool, cg, mbu)
    st.mark("lookups")
    _msub(b, Lx, X, q, pool, mode)
    _msub(b, Ly, Y, q, pool, mode)
    st.mark("mod_add_sub")
    _lookup(b, addr, plan.gen_P, [Lx, Ly], pool, cg, mbu)
    st.mark("lookups")
    pool.put(Lr)
    # b. Y ← Y·X⁻¹ = λ
    b.inverse_of(inplace_mul, X, Y, q, pool, L=L, **mode.mul_kw)
    st.mark("inplace_mul_inv")
    # c. X ← X + 3·x1
    T = pool.get(n)
    _lookup(b, addr, plan.gen_3x, [T], pool, cg, mbu)
    st.mark("lookups")
    _madd(b, T, X, q, pool, mode)
    st.mark("mod_add_sub")
    _lookup(b, addr, plan.gen_3x, [T], pool, cg, mbu)
    st.mark("lookups")
    pool.put(T)
    # d. X ← X − cg·λ²
    _msq(b, Y, X, q, pool, cg, mode)
    st.mark("mod_square_sub")
    # e. Y ← Y·X
    inplace_mul(b, X, Y, q, pool, L=L, **mode.mul_kw)
    st.mark("inplace_mul")
    # f. X ← −cg·X
    arith.mod_neg(b, X, q, pool, ctrl=cg, adder=mode.neg)
    st.mark("mod_neg")
    # g. (X, Y) ← (X + x1, Y − y1)
    Lr = pool.get(2 * n)
    Lx, Ly = Lr[:n], Lr[n:]
    _lookup(b, addr, plan.gen_P, [Lx, Ly], pool, cg, mbu)
    st.mark("lookups")
    _msub(b, Ly, Y, q, pool, mode)
    _madd(b, Lx, X, q, pool, mode)
    st.mark("mod_add_sub")
    _lookup(b, addr, plan.gen_P, [Lx, Ly], pool, cg, mbu)
    st.mark("lookups")
    pool.put(Lr)


@lru_cache(maxsize=None)
def _square_spare(q: int, be: ModBackend, dvp: DivstepsPlan) -> int:
    """Ancillas livres para o quadrado (passo d) sob o pico de D/M: o quadrado roda, como D e
    M, só com cg vivo além de X e Y (a caminhada não existe nessa fase), logo pode usar no
    somador controlado híbrido (:meth:`~ecdlp_opt.modbackend.ModBackend.mod_square_sub`
    com ``spare``) tudo o que D/M usam acima do seu próprio pico simples — o pico da adição
    de pontos não muda."""
    n = q.bit_length()
    budget = max(qubit_layout(q, k, be, dvp)["peak"] for k in ("div", "mul")) - 2 * n
    return max(0, budget - be.cost_mod_square_sub(ctrl=True).peak)


def _general_path_dv(b: RevBuilder, addr, X, Y, cg: Qubit, plan: _Plan, pool: AncillaPool,
                     dv: _DV, st: _Stats) -> None:
    """Passos a–g com D/M de divsteps e aritmética do back-end (ver docstring do módulo).

    Com cg = 0: L = 0 nos lookups (somas de 0 são identidades exatas), d e f controlados e D,
    M sobre o mesmo X ⇒ M∘D = id.  Coordenadas carregadas uma de cada vez em L (n qubits).
    """
    q, n = plan.q, plan.n
    be, dvp = dv.backend, dv.plan
    # a. (X, Y) ← (x2 − x1, y2 − y1)
    L = pool.get(n)
    _lookup(b, addr, plan.gen_x, [L], pool, cg, True)          # L = cg·x1
    st.mark("lookups")
    be.mod_sub(b, L, X, pool)
    st.mark("mod_add_sub")
    _lookup(b, addr, plan.gen_dxy, [L], pool, cg, True)        # L = cg·y1
    st.mark("lookups")
    be.mod_sub(b, L, Y, pool)
    st.mark("mod_add_sub")
    _lookup(b, addr, plan.gen_y, [L], pool, cg, True)          # L = 0
    st.mark("lookups")
    pool.put(L)
    # b. Y ← Y·X⁻¹ = λ  (D)
    tr: list | None = [] if st.wants_trace() else None
    inplace_div(b, X, Y, q, pool, backend=be, plan=dvp, trace=tr)
    st.mark_block("divsteps_div", tr)
    # c. X ← X + 3·x1
    T = pool.get(n)
    _lookup(b, addr, plan.gen_3x, [T], pool, cg, True)
    st.mark("lookups")
    be.mod_add(b, T, X, pool)
    st.mark("mod_add_sub")
    _lookup(b, addr, plan.gen_3x, [T], pool, cg, True)
    st.mark("lookups")
    pool.put(T)
    # d. X ← X − cg·λ² (somador híbrido nas ancillas livres sob o pico de D/M)
    be.mod_square_sub(b, Y, X, pool, ctrl=cg, spare=_square_spare(q, be, dvp))
    st.mark("mod_square_sub")
    # e. Y ← Y·X  (M)
    tr = [] if st.wants_trace() else None
    inplace_mul_dv(b, X, Y, q, pool, backend=be, plan=dvp, trace=tr)
    st.mark_block("divsteps_mul", tr)
    # f. X ← −cg·X
    be.mod_neg(b, X, pool, ctrl=cg)
    st.mark("mod_neg")
    # g. (X, Y) ← (X + x1, Y − y1)
    L = pool.get(n)
    _lookup(b, addr, plan.gen_y, [L], pool, cg, True)          # L = cg·y1
    st.mark("lookups")
    be.mod_sub(b, L, Y, pool)
    st.mark("mod_add_sub")
    _lookup(b, addr, plan.gen_dxy, [L], pool, cg, True)        # L = cg·x1
    st.mark("lookups")
    be.mod_add(b, L, X, pool)
    st.mark("mod_add_sub")
    _lookup(b, addr, plan.gen_x, [L], pool, cg, True)          # L = 0
    st.mark("lookups")
    pool.put(L)


def _emit(b: RevBuilder, addr, X, Y, plan: _Plan, pool: AncillaPool, L: int | None,
          stats: dict | None, dv: _DV | None = None, full: dict | None = None) -> None:
    mbu = plan.mode.mbu
    w = plan.w
    XY = list(X) + list(Y)
    st = _Stats(b, stats, full)
    # 1. c = [addr ≠ 0]
    if w == 1:
        c = addr[0]
    else:
        c = pool.get1()
        _c_flag(b, addr, c, pool, mbu, compute=True)
    st.mark("c")
    # 2. classificação: cg = c ∧ caso geral
    cg = pool.get1()
    b.cx(c, cg)
    for t in plan.cls_tests:
        _emit_test(b, t, c, [cg], XY, addr, pool, mbu)
    st.mark("classificacao")
    if w > 1:                               # c não fica vivo durante as multiplicações
        _c_flag(b, addr, c, pool, mbu, compute=False)
        pool.put([c])
    st.mark("c")
    # 3. caminho geral
    if dv is None:
        _general_path(b, addr, X, Y, cg, plan, pool, L, st)
    else:
        _general_path_dv(b, addr, X, Y, cg, plan, pool, dv, st)
    if w > 1:
        c = pool.get1()
        _c_flag(b, addr, c, pool, mbu, compute=True)
    st.mark("c")
    # 4. transições: s = c ∧ ¬cg; f (código) só nesta fase
    s = pool.get1()
    _and_into(b, [c, cg], [1, 0], [s], pool, mbu, final="compute")
    f = pool.get(2)
    _emit_code_tests(b, plan.S_in, plan.fin_chain, s, f, XY, addr, pool, mbu)
    _lookup(b, list(addr) + f, plan.trans, [list(X), list(Y)], pool, s, mbu)
    _emit_code_tests(b, plan.S_out, plan.fout_chain, s, f, XY, addr, pool, mbu)
    pool.put(f)
    _and_into(b, [c, cg], [1, 0], [s], pool, mbu, final="uncompute")
    pool.put([s])
    st.mark("transicoes")
    # 5. descomputação de cg pela saída
    for t in plan.dec_tests:
        _emit_test(b, t, c, [cg], XY, addr, pool, mbu)
    b.cx(c, cg)
    pool.put([cg])
    st.mark("descomputacao")
    if w > 1:
        _c_flag(b, addr, c, pool, mbu, compute=False)
        pool.put([c])
    st.mark("c")


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------
def window_point_add(b: RevBuilder, addr: Sequence[Qubit], X: Sequence[Qubit],
                     Y: Sequence[Qubit], points: Sequence, curve: Curve, pool: AncillaPool,
                     L: int | None = None, adder: str = "lean",
                     stats: dict | None = None, inversion: str = "euclid",
                     backend: ModBackend | None = None, dv_plan=None,
                     budgeted: bool | None = None,
                     stage_metrics: dict | None = None) -> None:
    """(X, Y) ← R + points[addr] (adição janelada exata); addr preservado; ancillas limpas.

    * ``addr``: w qubits (little-endian); ``points``: 2^w pontos (pares de inteiros, numpy
      aceito), ``points[0] = O = (0, 0)``, os demais ≠ O, na curva, num subgrupo de ordem
      prima r ≥ 5 (como em ``shor.EllipticGroup``; para p < 2^32 a ordem de cada P_i é
      conferida exatamente, para p maior só parcialmente — ver docstring do módulo).
    * ``(X, Y)``: n = ``curve.n`` qubits cada, R ∈ ⟨P⟩ ∪ {O} em cada ramo.
    * ``L``: iterações de Euclides das multiplicações (padrão: o mínimo exato; só 'euclid').
    * ``adder``: ver docstring do módulo (``'lean'``, ``'cdkm'``, ``'hybrid'``, ``'gidney'``);
      com ``inversion='divsteps'`` escolhe o ``GenericBackend`` (lean/cdkm/gidney) de q
      genérico.
    * ``inversion``: ``'euclid'`` (padrão: ``inplace_mul`` de Schrottenloher) ou
      ``'divsteps'`` (D/M de :mod:`ecdlp_opt.divsteps`; emite ``mbu``/``zfix`` com chave,
      todos fechados no próprio bloco).  ``backend``, ``dv_plan``, ``budgeted``: só em
      'divsteps' (padrões em :func:`_dv_config`: secp256k1 ⇒ plano orçamentado do JSON e
      ``SparseBackend`` orçamentado se ``budgeted`` ∈ {None, True}, exato se False; outro
      q ⇒ plano e ``GenericBackend`` exatos).
    * ``stats``: se dado, recebe os Toffolis emitidos por etapa (chaves de :data:`STAGES` ou
      :data:`STAGES_DV`).  ``stage_metrics``: deltas completos por etapa (Toffolis, portas,
      medições; profundidades com ``CountingBuilder``) e, em 'divsteps' com construtor de
      snapshots, as fases internas de D/M em ``'divsteps_div:<fase>'``/``'divsteps_mul:<fase>'``
      (fases de ``divsteps.inplace_div``: zero, F, acc, R, phase, end).  Medidos por
      ``snapshot()`` quando o construtor tem (``stream.CountingBuilder``), nunca por ``b.ops``.
    Custos exatos (Toffolis, ancillas criadas a partir de um pool vazio):
    :func:`cost_point_add`.  Usado por ``shor.EllipticGroup.adder``.
    """
    addr, X, Y = list(addr), list(X), list(Y)
    n = curve.n
    if len(X) != n or len(Y) != n:
        raise ValueError(f"X e Y devem ter n = {n} qubits")
    if len(set(addr) | set(X) | set(Y)) != len(addr) + 2 * n:
        raise ValueError("addr, X e Y devem ser disjuntos")
    stages(inversion)
    if inversion == "euclid":
        _mode(adder)
        if backend is not None or dv_plan is not None or budgeted is not None:
            raise ValueError("backend/dv_plan/budgeted só valem com inversion='divsteps'")
        dv = None
    else:
        dv = _dv_config(curve.p, adder, backend, dv_plan, budgeted)
    if not addr:
        if len(points) != 1 or tuple(points[0]) != O:
            raise ValueError("w = 0 exige points = [O]")
        return                              # soma de O: identidade
    if len(points) != 1 << len(addr):
        raise ValueError(f"points deve ter 2^w = {1 << len(addr)} entradas")
    plan = _plan_for(curve, points, adder, None if dv is None else _DV_MODE)
    _emit(b, addr, X, Y, plan, pool, L, stats, dv, stage_metrics)


def controlled_point_add(b: RevBuilder, ctrl: Qubit, X: Sequence[Qubit], Y: Sequence[Qubit],
                         Pconst, curve: Curve, pool: AncillaPool, L: int | None = None,
                         adder: str = "lean", stats: dict | None = None,
                         inversion: str = "euclid", backend: ModBackend | None = None,
                         dv_plan=None, budgeted: bool | None = None,
                         stage_metrics: dict | None = None) -> None:
    """(X, Y) ← R + ctrl·Pconst (= :func:`window_point_add` com w = 1, points = [O, Pconst])."""
    window_point_add(b, [ctrl], X, Y, [O, tuple(Pconst)], curve, pool, L=L, adder=adder,
                     stats=stats, inversion=inversion, backend=backend, dv_plan=dv_plan,
                     budgeted=budgeted, stage_metrics=stage_metrics)


# ---------------------------------------------------------------------------
# Custos exatos (sem construir o circuito) e layout
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _lookup_peak(table: tuple, widths: tuple[int, ...], controlled: bool) -> int:
    """Ancillas criadas por ``lookup_xor`` para esta tabela (construção isolada, O(2^w·n))."""
    w = (len(table) - 1).bit_length()
    addr = [Qubit() for _ in range(w)]
    regs = [[Qubit() for _ in range(k)] for k in widths]
    ctrl = Qubit() if controlled else None
    pool = AncillaPool()
    lookup_xor(RevBuilder(), addr, table, regs if len(regs) > 1 else regs[0], pool, ctrl=ctrl)
    return pool.num_created


def _lk(table: tuple, widths: tuple[int, ...], controlled: bool, mbu: bool) -> tuple[int, int]:
    """(Toffolis, pico) de um lookup (sem MBU cada and_u vira CCX: Toffolis em dobro)."""
    tof = lookup_toffoli_count(table, controlled) * (1 if mbu else 2)
    return tof, _lookup_peak(table, widths, controlled)


def _test_cost(t: _Test, mbu: bool, held: int) -> tuple[int, int]:
    lt, lp = _lk(t.table, (len(t.bits),), False, mbu)
    at, ap = _and_cost(1 + len(t.bits), 1, mbu)
    return 2 * lt + at, held + max(lp, ap)


def _code_tests_cost(S, chain, mbu: bool, held: int) -> tuple[int, int]:
    tof, peak = 0, held
    for tbl in chain:
        lt, lp = _lk(tbl, (len(S),), False, mbu)
        tof += lt
        peak = max(peak, held + lp)
    for code in (1, 2, 3):
        at, ap = _and_cost(1 + len(S), len(_CODE_TARGETS[code]), mbu)
        tof += at
        peak = max(peak, held + ap)
    return tof, peak


def _general_costs_dv(plan: _Plan, dv: _DV, tof: dict, peak) -> dict:
    """Toffolis e picos do caminho geral com divsteps (cg vivo: +1 em todo pico)."""
    q, n = plan.q, plan.n
    be, dvp = dv.backend, dv.plan
    lks = {nm: _lk(getattr(plan, nm), (n,), True, True)
           for nm in ("gen_x", "gen_dxy", "gen_y", "gen_3x")}
    tof["lookups"] = 2 * sum(t for t, _ in lks.values())
    peak("lookups", 1 + n + max(pk for _, pk in lks.values()))
    ma = be.cost_mod_add(ctrl=False)
    tof["mod_add_sub"] = 5 * ma.toffoli
    peak("mod_add_sub", 1 + n + ma.peak)
    out = {}
    for stage, kind in (("divsteps_div", "div"), ("divsteps_mul", "mul")):
        cf = cost_formula(q, kind, be, dvp)
        lay = qubit_layout(q, kind, be, dvp)
        tof[stage] = cf["total"]
        peak(stage, 1 + lay["peak"] - 2 * n)
        out[kind] = {"formula": cf, "layout": lay}
    sq = be.cost_mod_square_sub(ctrl=True, spare=_square_spare(q, be, dvp))
    tof["mod_square_sub"] = sq.toffoli
    peak("mod_square_sub", 1 + sq.peak)
    ng = be.cost_mod_neg(ctrl=True)
    tof["mod_neg"] = ng.toffoli
    peak("mod_neg", 1 + ng.peak)
    return out


def _plan_costs(plan: _Plan, L: int | None, dv: _DV | None = None) -> dict:
    q, n, w, mode = plan.q, plan.n, plan.w, plan.mode
    mbu = mode.mbu
    tof = dict.fromkeys(STAGES if dv is None else STAGES_DV, 0)
    peaks: dict[str, int] = {}

    def peak(name: str, value: int) -> None:
        peaks[name] = max(peaks.get(name, 0), value)

    hc = 1 if w > 1 else 0                              # c vivo (ancilla) ou addr[0]
    # c (até 2 cômputos e 2 descomputações)
    if w > 1:
        ct, cp = _and_cost(w, 1, mbu, "compute")
        ut, up = _and_cost(w, 1, mbu, "uncompute")
        tof["c"] = 2 * (ct + ut)
        peak("c", 2 + max(cp, up))                      # c + cg (+ escada)
    # classificação
    for t in plan.cls_tests:
        tt, tp = _test_cost(t, mbu, hc + 1)
        tof["classificacao"] += tt
        peak("classificacao", tp)
    # caminho geral (cg vivo)
    mul = dvc = None
    if dv is None:
        lpt, lpp = _lk(plan.gen_P, (n, n), True, mbu)
        l3t, l3p = _lk(plan.gen_3x, (n,), True, mbu)
        mat, map_ = _cost_madd(n, mode)
        tof["lookups"] = 4 * lpt + 2 * l3t
        tof["mod_add_sub"] = 5 * mat
        peak("lookups", max(1 + 2 * n + lpp, 1 + n + l3p))   # L = 2n (a, g) ou n (c)
        peak("mod_add_sub", 1 + 2 * n + map_)
        mul = cost_inplace_mul(q, L, adder=mode.mul_adder, mbu=mode.mul_mbu)
        tof["inplace_mul_inv"] = tof["inplace_mul"] = mul["toffoli"]
        peak("inplace_mul_inv", 1 + mul["qubits_peak_ancilla"])
        peak("inplace_mul", 1 + mul["qubits_peak_ancilla"])
        sqt, sqp = _cost_msq(n, mode)
        tof["mod_square_sub"] = sqt
        peak("mod_square_sub", 1 + sqp)
        ngt, ngp = arith.cost_mod_neg(n, ctrl=True, adder=mode.neg)
        tof["mod_neg"] = ngt
        peak("mod_neg", 1 + ngp)
    else:
        dvc = _general_costs_dv(plan, dv, tof, peak)
    # transições: c, cg, s (+ f0, f1)
    st_, sp = _and_cost(2, 1, mbu, "compute")
    su, _ = _and_cost(2, 1, mbu, "uncompute")
    tof["transicoes"] = st_ + su
    peak("transicoes", hc + 2 + sp)
    for S, ch in ((plan.S_in, plan.fin_chain), (plan.S_out, plan.fout_chain)):
        tt, tp = _code_tests_cost(S, ch, mbu, hc + 4)
        tof["transicoes"] += tt
        peak("transicoes", tp)
    trt, trp = _lk(plan.trans, (n, n), True, mbu)
    tof["transicoes"] += trt
    peak("transicoes", hc + 4 + trp)
    # descomputação
    for t in plan.dec_tests:
        tt, tp = _test_cost(t, mbu, hc + 1)
        tof["descomputacao"] += tt
        peak("descomputacao", tp)
    total_peak = max(peaks.values())
    return {"toffoli_breakdown": tof, "toffoli": sum(tof.values()),
            "qubits_peak_ancilla": total_peak, "peak_by_phase": peaks,
            "peak_phase": max(peaks, key=lambda k: peaks[k]), "mul": mul, "dv": dvc}


def cost_point_add(curve_or_q: Curve | int, w: int, points: Sequence | None = None,
                   adder: str = "lean", L: int | None = None, inversion: str = "euclid",
                   backend: ModBackend | None = None, dv_plan=None,
                   budgeted: bool | None = None) -> dict:
    """Custos EXATOS de :func:`window_point_add` sem construir o circuito.

    * ``curve_or_q``: a :class:`~ecdlp_opt.classical.Curve` (obrigatória com ``points``) ou só
      o primo q.  ``points``: a tabela de 2^w pontos (custo exato).  Sem ``points`` usa-se uma
      **tabela genérica** sintética (coordenadas pseudoaleatórias, sem x = 0 e sem
      coincidências): os lookups custam então o mesmo que para pontos "típicos" (com poda e
      "don't care"), e |S| (conjuntos separadores das transições) é o de valores aleatórios.
      Os custos das multiplicações vêm de ``inplace_mul.cost_inplace_mul`` (para q ≥ 2^20
      ele usa L = 2n e larguras n).  **Tempo**: a parte que depende de w (conjuntos
      separadores e picos dos lookups, que constroem os lookups de 2^w entradas) cresce
      até ~4× por bit de janela (≈ 2× até w = 7, ≈ 3,5–4× acima); em n = 256 (secp256k1,
      tabela genérica ou real) w ≤ 6 leva < 0,2 s, w = 7 ≈ 0,25 s, w = 8 ≈ 0,8 s,
      w = 9 ≈ 3 s e w = 10 ≈ 12 s (~250 MB).
    * Chaves: ``toffoli``, ``toffoli_breakdown`` (por etapa, :data:`STAGES`),
      ``qubits_peak_ancilla`` (= ``pool.num_created`` a partir de um pool vazio),
      ``qubits`` (= 2n + w + pico), ``peak_by_phase``, ``peak_phase``,
      ``separating_bits`` (|S_in|, |S_out|), ``tests`` (testes de classificação/descomputação
      e bits), ``generic`` (True se estimativa), ``n``, ``q``, ``w``, ``adder``, ``L``,
      ``inversion``, ``measurements`` (nº de ``mbu``: 2(T + n) em 'divsteps', 0 em 'euclid').
    * ``inversion='divsteps'`` (parâmetros ``backend``, ``dv_plan``, ``budgeted`` como em
      :func:`window_point_add`): etapas de :data:`STAGES_DV`; ``L`` é ``None``; chave extra
      ``divsteps`` = {``config`` (plano/back-end), ``div``/``mul``: {``formula``
      (:func:`~ecdlp_opt.divsteps.cost_formula`), ``layout``
      (:func:`~ecdlp_opt.divsteps.qubit_layout`)}}.  Rápido também em n = 256 (≈ 1 s).
    """
    if isinstance(curve_or_q, Curve):
        curve, q = curve_or_q, curve_or_q.p
    else:
        curve, q = None, int(curve_or_q)
    stages(inversion)
    if inversion == "euclid":
        mode = _mode(adder)
        if backend is not None or dv_plan is not None or budgeted is not None:
            raise ValueError("backend/dv_plan/budgeted só valem com inversion='divsteps'")
        dv = None
    else:
        mode = _DV_MODE
    if q < 5 or q % 2 == 0:
        raise ValueError("q deve ser primo ímpar >= 5")
    n = q.bit_length()
    if w < 1:
        raise ValueError("w >= 1")
    if inversion == "divsteps":
        dv = _dv_config(q, adder, backend, dv_plan, budgeted)
    pmode = None if dv is None else mode
    if points is not None:
        if curve is None:
            raise ValueError("com points é preciso passar a curva")
        if len(points) != 1 << w:
            raise ValueError(f"points deve ter 2^w = {1 << w} entradas")
        plan = _plan_for(curve, points, adder, pmode)
    else:
        plan = _make_plan(q, n, w, _generic_rows(q, w), adder, pmode)
    res = _plan_costs(plan, L, dv)
    mul = res.pop("mul")
    dvc = res.pop("dv")
    res.update({
        "q": q, "n": n, "w": w, "adder": adder if dv is not None else mode.adder,
        "L": mul["L"] if mul else None, "inversion": inversion,
        "qubits": 2 * n + w + res["qubits_peak_ancilla"],
        "separating_bits": (len(plan.S_in), len(plan.S_out)),
        "tests": {"classificacao": [(t.kind, len(t.bits)) for t in plan.cls_tests],
                  "descomputacao": [(t.kind, len(t.bits)) for t in plan.dec_tests]},
        "generic": points is None,
        "measurements": 0 if dv is None else 2 * (dv.plan.T + n),
    })
    if dv is None:
        res["inplace_mul"] = {"toffoli": mul["toffoli"],
                              "qubits_peak_ancilla": mul["qubits_peak_ancilla"]}
    else:
        res["divsteps"] = {"config": dv.describe(), **dvc}
    return res


def point_add_layout(curve_or_q: Curve | int, w: int, points: Sequence | None = None,
                     adder: str = "lean", L: int | None = None, inversion: str = "euclid",
                     backend: ModBackend | None = None, dv_plan=None,
                     budgeted: bool | None = None) -> dict:
    """Layout de qubits de :func:`window_point_add`.

    qubits = 2n (acumulador X, Y) + w (endereço) + ancillas criadas pelo pool; o pico de
    ancillas ocorre nas multiplicações in-place: 1 (cg) + pico do ``inplace_mul``
    (u, z, garbage, temporários).  Com ``inversion='divsteps'`` o pico é o de D ou M
    (1 (cg) + ``qubit_layout(...)['peak']`` − 2n: caminhada/produto escalado) e
    ``registers`` traz ``cg`` e ``divsteps_ancillas``.  Devolve ``registers``, ``total``,
    ``formula``, ``peak_phase`` e ``peak_by_phase``.
    """
    c = cost_point_add(curve_or_q, w, points, adder, L, inversion, backend, dv_plan, budgeted)
    n = c["n"]
    pk = c["qubits_peak_ancilla"]
    regs = {"X": n, "Y": n, "addr": w, "ancillas": pk}
    if inversion == "euclid":
        mulp = c["inplace_mul"]["qubits_peak_ancilla"]
        if c["peak_phase"] in ("inplace_mul", "inplace_mul_inv") and pk == 1 + mulp:
            regs.update({"cg": 1, "inplace_mul_ancillas": mulp})
    else:
        kind = {"divsteps_div": "div", "divsteps_mul": "mul"}.get(c["peak_phase"])
        if kind is not None:
            dvp = c["divsteps"][kind]["layout"]["peak"] - 2 * n
            if pk == 1 + dvp:
                regs.update({"cg": 1, "divsteps_ancillas": dvp})
    return {
        "registers": regs,
        "total": c["qubits"],
        "formula": f"2n + w + ancillas = 2·{n} + {w} + {pk}",
        "peak_phase": c["peak_phase"],
        "peak_by_phase": c["peak_by_phase"],
    }


__all__ = ["window_point_add", "controlled_point_add", "cost_point_add", "point_add_layout",
           "mod_square_sub_lean", "cost_mod_square_sub_lean", "ADDERS", "STAGES", "STAGES_DV",
           "INVERSIONS", "stages", "O"]
