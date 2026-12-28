"""Multiplicação modular in-place (Seção 4 da ARQUITETURA) — Algs. 2–4 de Schrottenloher (2026).

    |x>|y>  ->  |x>|x·y mod q>        (x ≠ 0;  com x = 0, y fica inalterado)

Ideia (Seção 3 do artigo, que a toma de Kaliski/[14]): o algoritmo de Euclides binário
(Alg. 2) transforma ``x`` num vetor de *garbage* ``g`` com as escolhas feitas a cada
iteração; a reconstrução de Bézout (Alg. 3) usa ``g`` para levar ``(r, s) = (y, 0)`` a
``(0, x·y mod q)``; por fim o Euclides é desfeito (``g -> x``).  Tudo é exato para TODO
``x, y ∈ [0, q)``: o número de iterações ``L`` é o máximo exato sobre ``x ∈ [1, q)``
(``classical.euclid_max_iterations``) e as larguras ``W_j`` também são exatas
(``classical.euclid_width_profile``).

Estrutura do circuito (``inplace_mul``)
--------------------------------------
1. ``z ← [x == 0]`` (1 ancilla; escada AND) e ``CX(z → x[0])``: x = 0 vira 1 (multiplica por 1).
2. **Euclides** em ``(u, v) = (q, x)``: ``u`` é um registrador de n qubits do pool carregado
   com ``x_const``; ``v`` são os próprios qubits de x.  Para j = 0..L−1, em ``u[:W_j], v[:W_j]``:
   ``CX(v[0] → b0)``; ``b01 ^= b0 ∧ [v < u]`` (``arith.lt`` controlado); ``cswap(b01, u, v)``;
   ``v ← v − b0·u`` (``arith.csub``, nunca negativo); ``v ← v/2``.  Os bits ``(b0, b01)`` vêm do
   pool; a cada 3 iterações "cheias" ``garbage.compress3`` libera 1 qubit.  Ao final u = 1, v = 0.
3. ``X(u[0])`` ⇒ u = 0 =: B.  ``pool.lend(x)``: x (= v = 0) vira ancilla da aritmética
   modular (registrador de constantes K em ``arith``; carries de Gidney no modo ``'lean'``).
4. **Bézout** em ``(r, s) = (y, B)``, j = L−1..0: (descomprime o grupo ao entrar nele)
   ``mod_dbl(s)``; ``mod_add(r → s, ctrl=b0_j)``; ``cswap(b01_j, r, s)`` (recomprime ao sair).
   Fim: r = 0, s = x·y mod q.
5. ``pool.reclaim(x)``; ``swap_regs(y, B)`` (resultado nos qubits de y; B = 0); ``X(u[0])``.
6. Euclides inverso (a MESMA lista de portas do passo 2, invertida) ⇒ (u, v) = (q, x);
   ``x_const(u, q)``; devolve u e o garbage ao pool.
7. ``CX(z → x[0])``; descomputa z.

Otimizações (todas exatas; cada uma pode ser desligada para medir o ganho)
-------------------------------------------------------------------------
* ``trim=True``: cada iteração de Euclides opera só em ``W_j`` bits (perfil exato).  Os bits
  altos de u e v (comprovadamente 0) são **emprestados ao pool** durante a aritmética da
  iteração (servem de ancillas do comparador/subtrator, inclusive para o somador de Gidney).
* ``compress=True``: grupos de 3 pares ``(b0, b01)`` -> 5 qubits (``garbage.compress3``,
  3 Toffolis; ``decompress3`` 4).  Na reconstrução cada grupo é descomprimido ao entrar e
  recomprimido ao sair (1 qubit temporário).
* ``prune=True`` (conhecimento clássico, verificado exaustivamente sobre x ∈ [1, q) para
  q < 2^20; para q maior só se usa o fato matemático (i)):

  (i)  tipo de cada iteração pelo conjunto de pares possíveis P_j: ``'E'`` (b01 ≡ b0; p.ex.
       j = 0, onde u = q > x): sem comparação, o swap é controlado por b0 e o garbage tem 1
       bit; ``'Z'`` (b01 ≡ 0; p.ex. a última iteração, W = 1): sem comparação nem swap, 1 bit;
       ``'N'`` (b0 ≡ 0, só aparece se L for maior que o necessário): só a divisão por 2,
       0 bit; ``'F'``: caso geral, 2 bits (comprimíveis);
  (ii) u é sempre ímpar e, sempre que b0 = 1, v também: o bit 0 fica fora da comparação, do
       swap e da subtração (que operam em ``[1:W]``) e é zerado por ``CX(b0 → v[0])``
       (economiza 6 Toffolis por iteração com ``'cdkm'``, 4 com Gidney);
  (iii) na 1ª iteração (útil) de Bézout s = 0: ``s ← b0·r`` é uma cópia controlada (n CCX) e o
       ``cswap`` é a identidade (b01 ⇒ b0 ⇒ s = r).
* ``shift='relabel'``: ``v ← v/2`` (v par) é uma rotação dos qubits de ``v[:W]`` feita por
  **renomeação** (0 portas; o Euclides inverso desfaz a renomeação porque é a mesma lista de
  portas invertida).  ``shift='swap'`` emite os SWAPs como na especificação.
* ``adder``:

  - ``'cdkm'`` (padrão da API): variante TTK/CDKM de ``arith`` sem ancillas (pico mínimo);
  - ``'hybrid'``: somador de Gidney só no Euclides (as ancillas vêm dos bits altos emprestados
    e da folga do garbage — mesmo pico do ``'cdkm'`` para q < 2^20, ver abaixo; como sugere
    a Seção 4 do artigo);
  - ``'gidney'``: Gidney em tudo, via ``arith`` (menos Toffolis, mas ``mod_add``/``mod_dbl``
    de ``arith`` carregam q num registrador K: ≈ n qubits a mais na reconstrução);
  - ``'lean'`` (**recomendado**): Gidney no Euclides e, na reconstrução, :func:`mod_add_lean`
    / :func:`mod_dbl_lean`, que somam a constante q **sem registrador K** (carries de Gidney
    com bits clássicos, :func:`const_add`): Toffolis ≤ ``'gidney'`` com o MESMO número de
    qubits do ``'cdkm'`` **para q < 2^20** (−37 % de Toffolis em q = 1021: 64 qubits nos
    dois).

  **Ressalva para q ≥ 2^20** (``'lean'`` e ``'hybrid'``): sem análise exaustiva as larguras
  do Euclides são todas n (``classical.euclid_width_profile``), não há bits altos para
  emprestar e os somadores de Gidney do Euclides precisam de ancillas próprias; o pico passa
  à fase de Euclides, com n − 3 ancillas a mais que ``'cdkm'`` (q = 2^20 + 7, n = 21: 112 vs
  94; secp256k1, n = 256: 1365 vs 1112).  Nesse regime ``'lean'`` troca qubits por Toffolis
  (secp256k1: 2 092 619 vs 3 397 199 Toffolis do ``'cdkm'``).
* ``mbu=True``: a escada de ``z`` e o ``compress3`` usam ``and_c``/``and_u`` (descomputação por
  medição, 0 Toffoli).  Com ``mbu=False`` e ``adder='cdkm'`` a rede é só CCX/CSWAP (os modos
  com Gidney usam ``and_c``/``and_u`` nos somadores de qualquer forma).

Todas as ``and_u`` são válidas (alvo = AND dos controles) em toda entrada válida; os pares
``and_c``/``and_u`` dos blocos aritméticos ficam no mesmo bloco, logo o inverso
(``b.inverse_of(inplace_mul, ...)``, que faz y ← y·x⁻¹) também é válido e tem o mesmo custo.

Custos exatos: :func:`cost_inplace_mul` (Toffolis por fase e pico de qubits do pool, conferidos
pelos testes contra o circuito).  Layout: :func:`inplace_mul_layout` / :func:`format_layout`.
Qubits (pico na reconstrução): x(n) + y(n) + u(n) + z(1) + G + 1 (descompressão) + 1
(aritmética 'cdkm'/'hybrid'/'lean'; n com 'gidney'), com G ≤ ``garbage.garbage_layout(L)``
(o ``prune`` economiza 1–2 qubits de garbage).  Exceção: para q ≥ 2^20 o pico de
'lean'/'hybrid' é no Euclides (ressalva acima).

Números (q = 1021, n = 10, L = 19; ver tests/test_inplace_mul.py): 'cdkm' 3983 Toffolis /
64 qubits; 'hybrid' 3533 / 64; 'gidney' 2525 / 73; 'lean' 2489 / 64; versão literal da
especificação (sem trim/compress/prune) 4843 / 70.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Sequence

from qiskit.circuit import Qubit

from . import arith
from .classical import euclid_max_iterations, euclid_step, euclid_width_profile
from .core import AncillaPool, RevBuilder
from .garbage import (COMPRESS_TOFFOLI, DECOMPRESS_TOFFOLI, compress3, decompress3,
                      garbage_layout)

ADDERS = ("cdkm", "gidney", "hybrid", "lean")
SHIFTS = ("relabel", "swap")
EXHAUSTIVE_LIMIT = 1 << 20  # acima disso não há análise exaustiva (mesmo limite de classical)


# ---------------------------------------------------------------------------
# Plano clássico: L, larguras, tipos de iteração e armazenamento do garbage
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def euclid_pair_sets(q: int, L: int) -> tuple[frozenset, ...]:
    """Conjunto exato P_j de pares ``(b0, b01)`` possíveis na iteração j, para x ∈ [1, q).

    Só para q < 2^20 (exaustivo).  Para q maior use :func:`euclid_kinds` (que recorre ao
    fato matemático b01_0 = b0_0).
    """
    if q >= EXHAUSTIVE_LIMIT:
        raise ValueError("euclid_pair_sets é exaustivo: exige q < 2^20")
    sets: list[set] = [set() for _ in range(L)]
    for x in range(1, q):
        u, v = q, x
        for j in range(L):
            u, v, b0, b01 = euclid_step(u, v)
            sets[j].add((b0, b01))
    return tuple(frozenset(s) for s in sets)


def _kind_of(pairs: frozenset) -> str:
    if pairs <= {(0, 0)}:
        return "N"
    if pairs <= {(0, 0), (1, 1)}:
        return "E"
    if pairs <= {(0, 0), (1, 0)}:
        return "Z"
    return "F"  # inclui o caso (raro, não observado) b0 ≡ 1, tratado como geral


@lru_cache(maxsize=None)
def euclid_kinds(q: int, L: int) -> tuple[str, ...]:
    """Tipo de cada iteração do Euclides ('F', 'E', 'Z' ou 'N'; ver docstring do módulo).

    q < 2^20: exaustivo (:func:`euclid_pair_sets`).  q ≥ 2^20: 'E' em j = 0 (u = q > x = v,
    logo b01 = b0) e 'F' nas demais.
    """
    if q >= EXHAUSTIVE_LIMIT:
        return tuple("E" if j == 0 else "F" for j in range(L))
    return tuple(_kind_of(s) for s in euclid_pair_sets(q, L))


@dataclass(frozen=True)
class EuclidPlan:
    """Plano clássico do circuito (independente dos qubits).

    ``storage[j]``: ``('none',)``, ``('single',)`` (1 bit: b0), ``('pair',)`` (b0, b01) ou
    ``('chunk', c, p)`` (par p ∈ {0,1,2} do grupo comprimido c).  ``chunks[c]``: as 3
    iterações (crescentes) do grupo c.
    """

    q: int
    n: int
    L: int
    widths: tuple[int, ...]
    kinds: tuple[str, ...]
    storage: tuple[tuple, ...]
    chunks: tuple[tuple[int, int, int], ...]
    trim: bool
    compress: bool
    prune: bool

    @property
    def garbage_qubits(self) -> int:
        """Qubits de garbage ocupados ao fim do Euclides (G)."""
        size = {"none": 0, "single": 1, "pair": 2}
        return sum(size.get(s[0], 0) for s in self.storage) + 5 * len(self.chunks)


@lru_cache(maxsize=None)
def euclid_plan(q: int, L: int | None = None, trim: bool = True, compress: bool = True,
                prune: bool = True) -> EuclidPlan:
    """Calcula L, larguras W_j, tipos e o armazenamento do garbage (ver :class:`EuclidPlan`).

    Exige q ímpar ≥ 3 e ``L ≥ euclid_max_iterations(q)`` (senão a semântica não é exata).
    """
    if q < 3 or q % 2 == 0:
        raise ValueError("q deve ser ímpar e >= 3")
    n = q.bit_length()
    Lmin = euclid_max_iterations(q)
    if L is None:
        L = Lmin
    if L < Lmin:
        raise ValueError(f"L={L} < {Lmin} iterações necessárias: a multiplicação não seria exata")
    widths = tuple(euclid_width_profile(q, L)) if trim else (n,) * L
    kinds = euclid_kinds(q, L) if prune else ("F",) * L
    storage: list[tuple] = []
    chunks: list[tuple[int, int, int]] = []
    pending: list[int] = []
    for j, k in enumerate(kinds):
        if k == "N":
            storage.append(("none",))
        elif k in ("E", "Z"):
            storage.append(("single",))
        else:
            storage.append(("pair",))
            if compress:
                pending.append(j)
                if len(pending) == 3:
                    c = len(chunks)
                    chunks.append(tuple(pending))
                    for p, jj in enumerate(pending):
                        storage[jj] = ("chunk", c, p)
                    pending = []
    return EuclidPlan(q, n, L, widths, kinds, tuple(storage), tuple(chunks), trim, compress,
                      prune)


# ---------------------------------------------------------------------------
# Aritmética modular "enxuta" (adder='lean'): constantes clássicas à la Gidney
# ---------------------------------------------------------------------------
# Em ``arith`` uma constante C é carregada (X/CX) num registrador K de n qubits e somada como
# operando quântico; por isso ``mod_add``/``mod_dbl`` com o somador de Gidney precisam de
# K (n) + n−1 carries = 2n ancillas.  Aqui a constante NÃO ocupa qubits: com C_i clássico,
# o carry c_{i+1} = maj(ctrl·C_i, y_i, c_i) custa 1 AND (C_i = 0: y_i ∧ c_i; C_i = 1 sem
# ctrl: y_i ∨ c_i = ¬(¬y_i ∧ ¬c_i); C_i = 1 com ctrl: truque de Gidney
# maj(a, y, c) = (a⊕c)(y⊕c) ⊕ c, alterando ctrl e y temporariamente), e é descomputado por
# medição (``and_u``, 0 Toffoli).  Resultado: Toffolis do somador de Gidney com o pico de
# ancillas do CDKM (n+1 em mod_add controlado) — na reconstrução de Bézout, com x emprestado,
# o pool continua criando 1 qubit.
def _bit(c: int, i: int) -> int:
    return (c >> i) & 1


def _tz(c: int) -> int:
    return (c & -c).bit_length() - 1


def _maj_const(b: RevBuilder, Ci: int, yi: Qubit, ci: Qubit | None, tgt: Qubit,
               ctrl: Qubit | None, gate: str) -> None:
    """tgt ^= maj(ctrl·Ci, yi, ci) (ci None ⇔ carry 0).  ``gate``: 'and_c' (tgt limpo) ou 'ccx'.

    No máximo 1 porta ``gate`` (Toffoli); ctrl e yi são restaurados.
    """
    g = getattr(b, gate)
    if ci is None:                        # maj(a, y, 0) = a ∧ y
        if Ci:
            if ctrl is None:
                b.cx(yi, tgt)
            else:
                g(ctrl, yi, tgt)
        return
    if not Ci:                            # maj(0, y, c) = y ∧ c
        g(yi, ci, tgt)
    elif ctrl is None:                    # maj(1, y, c) = y ∨ c
        b.x(yi)
        b.x(ci)
        g(yi, ci, tgt)
        b.x(tgt)
        b.x(yi)
        b.x(ci)
    else:                                 # maj(ctrl, y, c) = (ctrl⊕c)(y⊕c) ⊕ c
        b.cx(ci, ctrl)
        b.cx(ci, yi)
        g(ctrl, yi, tgt)
        b.cx(ci, tgt)
        b.cx(ci, ctrl)
        b.cx(ci, yi)


def const_add(b: RevBuilder, C: int, y: Sequence[Qubit], pool: AncillaPool,
              ctrl: Qubit | None = None, cout: Qubit | None = None) -> None:
    """y ← y + ctrl·C (mod 2^m); ``cout ^= ctrl ∧ [y + C ≥ 2^m]``.  C clássico, sem registrador K.

    C é reduzido mod 2^m (com cout exige-se 0 ≤ C < 2^m); C ≡ 0: nada.  Com C = C'·2^k
    (C' ímpar) só ``y[k:]`` (w = m − k bits) participa.  Carries c_1..c_{w−1} em w−1 ancillas
    (``and_c`` na subida; na descida, descomputação por ``and_u`` antes de escrever cada bit
    de soma y_i ^= ctrl·C_i ⊕ c_i).  Com ctrl = 0 todos os carries são 0: identidade exata.
    Toffolis: (w−2) + [ctrl] + [cout] para w ≥ 2; para w = 1, [ctrl ∧ cout].
    Ancillas: w − 1.  Inverso (:func:`const_sub`) com o mesmo custo.
    """
    m = len(y)
    ys_all = list(y)
    if len(set(ys_all + [q for q in (ctrl, cout) if q is not None])) != m + (
            ctrl is not None) + (cout is not None):
        raise ValueError("const_add: qubits sobrepostos")
    if cout is not None and (C < 0 or C >> m):
        raise ValueError("const_add com cout exige 0 <= C < 2^m")
    C %= 1 << m
    if C == 0:
        return
    k = _tz(C)
    ys, Cs = ys_all[k:], C >> k
    w = len(ys)
    t = pool.get(w - 1)
    steps = []
    for i in range(w - 1):
        rb = RevBuilder()
        _maj_const(rb, _bit(Cs, i), ys[i], t[i - 1] if i else None, t[i], ctrl, "and_c")
        b.extend(rb.ops)
        steps.append(rb.ops)
    if cout is not None:
        _maj_const(b, _bit(Cs, w - 1), ys[w - 1], t[w - 2] if w >= 2 else None, cout, ctrl,
                   "ccx")

    def write_sum(i: int) -> None:
        if _bit(Cs, i):
            if ctrl is None:
                b.x(ys[i])
            else:
                b.cx(ctrl, ys[i])
        if i >= 1:
            b.cx(t[i - 1], ys[i])

    write_sum(w - 1)
    for i in range(w - 2, -1, -1):
        b.extend_inverse(steps[i])        # t[i] = c_{i+1} -> 0 (and_u; y_i ainda é o antigo)
        write_sum(i)
    pool.put(t)


def const_sub(b: RevBuilder, C: int, y: Sequence[Qubit], pool: AncillaPool,
              ctrl: Qubit | None = None, bout: Qubit | None = None) -> None:
    """y ← y − ctrl·C (mod 2^m); ``bout ^= ctrl ∧ [y < C]``.  Inverso de :func:`const_add`."""
    b.inverse_of(const_add, C, y, pool, ctrl=ctrl, cout=bout)


def cost_const_add(m: int, C: int, ctrl: bool = False, cout: bool = False) -> tuple[int, int]:
    """(Toffolis, ancillas) de :func:`const_add` / :func:`const_sub`."""
    C %= 1 << m
    if C == 0:
        return 0, 0
    w = m - _tz(C)
    if w == 1:
        return (1 if (ctrl and cout) else 0), 0
    return (w - 2) + int(ctrl) + int(cout), w - 1


def mod_add_lean(b: RevBuilder, x: Sequence[Qubit], y: Sequence[Qubit], q: int,
                 pool: AncillaPool, ctrl: Qubit | None = None) -> None:
    """y ← y + ctrl·x mod q (x, y ∈ [0, q)), exato; mesma construção de ``arith.mod_add``.

    (c)add de Gidney com carry-out em ``ay``; ``y‖ay −= q`` e ``y += ay·q`` por
    :func:`const_sub`/:func:`const_add` (sem registrador de constantes); ``ay ^= ctrl∧[y<x]``
    (comparador de Gidney); X(ay).  Toffolis 5n (4n−2 sem ctrl); pico de ancillas n+1 (n sem
    ctrl) — contra 9n−1 / n+1 (``'cdkm'``) e 5n+1 / 2n (``'gidney'``) em ``arith``.
    """
    n = len(y)
    if len(x) != n:
        raise ValueError("tamanhos diferentes")
    ay = pool.get1()
    if ctrl is None:
        arith.add(b, x, y, pool, cout=ay, impl="gidney")
    else:
        arith.cadd(b, ctrl, x, y, pool, cout=ay, impl="gidney")
    const_sub(b, q, y, pool, bout=ay)          # ay = [S < q] (sinal)
    const_add(b, q, y, pool, ctrl=ay)          # y = S mod q
    arith.lt(b, y, x, ay, pool, ctrl=ctrl, impl="gidney")
    b.x(ay)
    pool.put([ay])


def mod_dbl_lean(b: RevBuilder, x: Sequence[Qubit], q: int, pool: AncillaPool) -> None:
    """x ← 2x mod q no lugar (q ímpar); mesma construção de ``arith.mod_dbl`` (Alg. 6).

    Rotação por SWAPs de ``x + [a1]``; ``x‖a1 −= q`` (:func:`const_sub`, borrow em a1);
    ``x += a1·q`` (:func:`const_add` controlado); ``CX(x[0] → a1)``; X(a1).
    Toffolis 2n−2; pico de ancillas n.
    """
    n = len(x)
    a1 = pool.get1()
    R = list(x) + [a1]
    for j in range(n, 0, -1):
        b.swap(R[j], R[j - 1])
    const_sub(b, q, x, pool, bout=a1)
    const_add(b, q, x, pool, ctrl=a1)
    b.cx(x[0], a1)
    b.x(a1)
    pool.put([a1])


def cost_mod_add_lean(n: int, ctrl: bool = False) -> tuple[int, int]:
    """(Toffolis, pico) de :func:`mod_add_lean`: 5n / n+1 (com ctrl), 4n−2 / n (sem)."""
    return (5 * n, n + 1) if ctrl else (4 * n - 2, n)


def cost_mod_dbl_lean(n: int) -> tuple[int, int]:
    """(Toffolis, pico) de :func:`mod_dbl_lean`: 2n−2 / n."""
    return 2 * n - 2, n


# ---------------------------------------------------------------------------
# Blocos internos
# ---------------------------------------------------------------------------
def _impls(adder: str) -> tuple[str, str]:
    """(impl do Euclides para ``arith.lt/csub``, modo da reconstrução: cdkm/gidney/lean)."""
    if adder not in ADDERS:
        raise ValueError(f"adder deve ser um de {ADDERS}")
    euclid_impl = "ttk" if adder == "cdkm" else "gidney"
    bezout_mode = {"cdkm": "cdkm", "hybrid": "cdkm", "gidney": "gidney", "lean": "lean"}[adder]
    return euclid_impl, bezout_mode


def _bezout_ops(mode: str):
    """(mod_dbl(b, s, q, pool), mod_add(b, r, s, q, pool, ctrl), custo dbl, custo add ctrl)."""
    if mode == "lean":
        return (mod_dbl_lean, mod_add_lean, cost_mod_dbl_lean, lambda n: cost_mod_add_lean(n, True))

    def dbl(b, s, q, pool):
        arith.mod_dbl(b, s, q, pool, adder=mode)

    def add(b, r, s, q, pool, ctrl):
        arith.mod_add(b, r, s, q, pool, ctrl=ctrl, adder=mode)

    return (dbl, add, lambda n: arith.cost_mod_dbl(n, adder=mode),
            lambda n: arith.cost_mod_add(n, ctrl=True, adder=mode))


def _zero_flag(b: RevBuilder, x: Sequence[Qubit], z: Qubit, pool: AncillaPool, mbu: bool,
               uncompute: bool) -> None:
    """z ^= [x == 0] (escada AND sobre os bits negados de x; n−2 ancillas).

    ``mbu=True``: escada com ``and_c``/``and_u``; a porta final é ``and_c`` (z limpo) no
    cômputo e ``and_u`` (z = AND) na descomputação.  Toffolis (n ≥ 3): n−1 / n−2;
    com ``mbu=False`` (só CCX): 2n−3 / 2n−3.  n = 2: 1 / (0 com mbu, 1 sem).
    """
    n = len(x)
    for qb in x:
        b.x(qb)
    if n == 1:
        b.cx(x[0], z)
    else:
        if mbu:
            final = b.and_u if uncompute else b.and_c
        else:
            final = b.ccx
        if n == 2:
            final(x[0], x[1], z)
        else:
            anc = pool.get(n - 2)
            ladder = RevBuilder()
            comp = ladder.and_c if mbu else ladder.ccx
            comp(x[0], x[1], anc[0])
            for i in range(2, n - 1):
                comp(x[i], anc[i - 2], anc[i - 1])
            b.extend(ladder.ops)
            final(x[n - 1], anc[n - 3], z)
            b.extend_inverse(ladder.ops)
            pool.put(anc)
    for qb in x:
        b.x(qb)


def _zero_flag_toffoli(n: int, mbu: bool) -> tuple[int, int]:
    """(Toffolis do cômputo, Toffolis da descomputação) de :func:`_zero_flag`."""
    if n == 1:
        return 0, 0
    if n == 2:
        return 1, (0 if mbu else 1)
    if mbu:
        return n - 1, n - 2
    return 2 * n - 3, 2 * n - 3


@dataclass
class _Garbage:
    """Onde ficou o garbage de cada iteração (qubits reais)."""

    loc: list = field(default_factory=list)       # por j: ('none',) | ('single', g0) | ...
    chunks: list = field(default_factory=list)    # grupos comprimidos: 5 qubits cada
    held: list = field(default_factory=list)      # todos os qubits de garbage em uso


def _halve(b: RevBuilder, v: list, W: int, shift: str) -> list:
    """v ← v/2 (v par): rotação de ``v[:W]`` (renomeação ou SWAPs).  Devolve o novo rótulo."""
    if shift == "swap":
        for i in range(W - 1):
            b.swap(v[i], v[i + 1])
        return v
    return v[1:W] + [v[0]] + v[W:]


def _euclid_forward(b: RevBuilder, u: list, v: list, plan: EuclidPlan, pool: AncillaPool,
                    impl: str, mbu: bool, shift: str) -> _Garbage:
    """Alg. 2: (u, v) = (q, x) -> (1, 0) e garbage (ver docstring do módulo)."""
    prune = plan.prune
    v = list(v)
    gar = _Garbage(loc=[None] * plan.L, chunks=[None] * len(plan.chunks))
    six: dict[int, list] = {}
    for j in range(plan.L):
        W, kind, st = plan.widths[j], plan.kinds[j], plan.storage[j]
        if kind == "N":            # v sempre par: só a divisão por 2
            gar.loc[j] = ("none",)
            v = _halve(b, v, W, shift)
            continue
        two = st[0] in ("pair", "chunk")
        bits = pool.get(2 if two else 1)
        g0 = bits[0]
        g1 = bits[1] if two else None
        b.cx(v[0], g0)
        lo = 1 if prune else 0
        uu, vv = u[lo:W], v[lo:W]
        free = u[W:] + v[W:]       # bits altos (= 0): ancillas emprestadas
        has_arith = len(uu) > 0
        if has_arith and free:
            pool.lend(free)
        if kind == "F":
            arith.lt(b, vv, uu, g1, pool, ctrl=g0, impl=impl)      # b01 = b0 ∧ [u > v]
            b.cswap_regs(g1, uu, vv)
        elif kind == "E":                                        # b01 ≡ b0
            b.cswap_regs(g0, uu, vv)
        if has_arith:
            arith.csub(b, g0, uu, vv, pool, impl=impl)           # v ← v − b0·u
            if free:
                pool.reclaim(free)
        if prune:
            b.cx(g0, v[0])         # u e v ímpares quando b0 = 1 ⇒ bit 0 da diferença é 0
        v = _halve(b, v, W, shift)
        if st[0] == "chunk":
            c, p = st[1], st[2]
            gar.loc[j] = ("chunk", c, p)
            six.setdefault(c, [None] * 6)
            six[c][2 * p], six[c][2 * p + 1] = g0, g1
            if p == 2:                       # grupo completo: 6 -> 5 qubits
                compress3(b, six[c], mbu=mbu)
                pool.put([six[c][5]])
                gar.chunks[c] = six[c][:5]
                gar.held.extend(six[c][:5])
        elif two:
            gar.loc[j] = ("pair", g0, g1)
            gar.held.extend([g0, g1])
        else:
            gar.loc[j] = ("single", g0)
            gar.held.append(g0)
    return gar


def _bezout(b: RevBuilder, r: list, s: list, plan: EuclidPlan, gar: _Garbage,
            pool: AncillaPool, mode: str, mbu: bool) -> None:
    """Alg. 3 em (r, s) = (y, 0): para j = L−1..0, s ← 2s; s ← s + b0·r; swap se b01.

    ``mode``: 'cdkm'/'gidney' (``arith.mod_dbl``/``mod_add``) ou 'lean' (:func:`mod_dbl_lean`
    / :func:`mod_add_lean`).
    """
    q = plan.q
    mod_dbl, mod_add, _, _ = _bezout_ops(mode)
    s_zero = plan.prune          # s = 0 conhecido classicamente (otimização (iii))
    open_c, sixq = None, None
    for j in reversed(range(plan.L)):
        kind, st = plan.kinds[j], gar.loc[j]
        b0 = b01 = None
        if st[0] == "chunk":
            c, p = st[1], st[2]
            if open_c != c:
                tmp = pool.get1()
                sixq = list(gar.chunks[c]) + [tmp]
                decompress3(b, sixq, mbu=mbu)
                open_c = c
            b0, b01 = sixq[2 * p], sixq[2 * p + 1]
        elif st[0] == "pair":
            b0, b01 = st[1], st[2]
        elif st[0] == "single":
            b0 = st[1]
            b01 = b0 if kind == "E" else None
        if s_zero:
            if b0 is not None:
                for ri, si in zip(r, s):          # s ← b0·r ; o cswap seria a identidade
                    b.ccx(b0, ri, si)
                s_zero = False
        else:
            mod_dbl(b, s, q, pool)
            if b0 is not None:
                mod_add(b, r, s, q, pool, ctrl=b0)
            if b01 is not None:
                b.cswap_regs(b01, r, s)
        if st[0] == "chunk" and st[2] == 0:
            compress3(b, sixq, mbu=mbu)
            pool.put([sixq[5]])
            open_c, sixq = None, None


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------
def inplace_mul(b: RevBuilder, x: Sequence[Qubit], y: Sequence[Qubit], q: int,
                pool: AncillaPool, L: int | None = None, trim: bool = True,
                compress: bool = True, adder: str = "cdkm", prune: bool = True,
                mbu: bool = True, shift: str = "relabel") -> None:
    """y ← x·y mod q (x ≠ 0); y inalterado se x = 0; x preservado (Alg. 4 de Schrottenloher).

    Pré-condições: q ímpar ≥ 3; ``len(x) == len(y) == n = q.bit_length()``; x, y ∈ [0, q)
    em todo ramo; ``L ≥ euclid_max_iterations(q)`` (padrão: igual).  O resultado fica nos
    mesmos qubits de y; todas as ancillas voltam limpas ao pool.  O inverso
    (``b.inverse_of(inplace_mul, x, y, q, pool, ...)``) faz y ← y·x⁻¹ mod q (y inalterado se
    x = 0), com o mesmo custo.

    Ancillas (pool): u (n) + z (1) + garbage G + 1 qubit de descompressão + temporários da
    aritmética (1 com ``'cdkm'``/``'hybrid'``/``'lean'``; n com ``'gidney'``) — valor exato em
    ``cost_inplace_mul(...)['qubits_peak_ancilla']``.  Toffolis: ``cost_inplace_mul(...)['toffoli']``.
    Parâmetros de otimização: ver docstring do módulo.
    """
    n = q.bit_length()
    x, y = list(x), list(y)
    if len(x) != n or len(y) != n:
        raise ValueError(f"x e y devem ter n = {n} qubits")
    if len(set(x) | set(y)) != 2 * n:
        raise ValueError("x e y devem ser registradores disjuntos")
    if shift not in SHIFTS:
        raise ValueError(f"shift deve ser um de {SHIFTS}")
    impl, bez_adder = _impls(adder)
    plan = euclid_plan(q, L, trim, compress, prune)

    # 1. z = [x == 0]; x = 0 -> 1
    z = pool.get1()
    _zero_flag(b, x, z, pool, mbu, uncompute=False)
    b.cx(z, x[0])
    # 2. Euclides: (u, v) = (q, x) -> (1, 0) + garbage
    u = pool.get(n)
    b.x_const(u, q)
    euclid_ops, gar = b.record(_euclid_forward, u, x, plan, pool, impl, mbu, shift)
    b.extend(euclid_ops)
    # 3. B := u = 0; x (= 0) emprestado ao pool (constantes / carries da aritmética modular)
    b.x(u[0])
    pool.lend(x)
    # 4. Bézout: (y, 0) -> (0, x·y)
    _bezout(b, y, u, plan, gar, pool, bez_adder, mbu)
    # 5. resultado de volta em y
    pool.reclaim(x)
    b.swap_regs(y, u)
    b.x(u[0])
    # 6. Euclides inverso: (1, 0) + garbage -> (q, x)
    b.extend_inverse(euclid_ops)
    b.x_const(u, q)
    pool.put(list(reversed(gar.held)))
    pool.put(u)
    # 7. descomputa z
    b.cx(z, x[0])
    _zero_flag(b, x, z, pool, mbu, uncompute=True)
    pool.put([z])


# ---------------------------------------------------------------------------
# Custos exatos e layout
# ---------------------------------------------------------------------------
def _euclid_iter_cost(kind: str, W: int, prune: bool, impl: str) -> tuple[int, int]:
    """(Toffolis, pico de temporários da aritmética) de UMA iteração de Euclides."""
    if kind == "N":
        return 0, 0
    m = W - 1 if prune else W
    if m <= 0:
        return 0, 0
    t_sub, p_sub = arith.cost_cadd(m, impl=impl)
    if kind == "F":
        t_lt, p_lt = arith.cost_lt(m, ctrl=True, impl=impl)
        return t_lt + m + t_sub, max(p_lt, p_sub)
    if kind == "E":
        return m + t_sub, p_sub
    return t_sub, p_sub  # 'Z'


def _check_args(q: int, adder: str) -> None:
    if q < 3 or q % 2 == 0:
        raise ValueError("q deve ser ímpar e >= 3")
    _impls(adder)


def cost_inplace_mul(q: int, L: int | None = None, trim: bool = True, compress: bool = True,
                     adder: str = "cdkm", prune: bool = True, mbu: bool = True) -> dict:
    """Custos EXATOS de :func:`inplace_mul` (o mesmo vale para o inverso).

    Chaves: ``toffoli`` (total), ``toffoli_breakdown`` (por fase), ``qubits_peak_ancilla``
    (qubits criados pelo pool a partir de um pool vazio = pico de ancillas, sem contar x e y),
    ``qubits_total`` (= 2n + pico), ``garbage_qubits`` (G real), ``garbage_layout_spec``
    (G da especificação, ``garbage.garbage_layout(L, compress)``), ``n``, ``L``, ``widths``,
    ``kinds``, ``chunks``, ``peak_phase`` (fase onde ocorre o pico).
    ``shift`` não altera custos (só portas Clifford).
    """
    _check_args(q, adder)
    impl, bez_adder = _impls(adder)
    plan = euclid_plan(q, L, trim, compress, prune)
    n, Lp = plan.n, plan.L
    cmp_t, dec_t = COMPRESS_TOFFOLI[mbu], DECOMPRESS_TOFFOLI[mbu]
    nchunks = len(plan.chunks)

    # Toffolis -----------------------------------------------------------------
    zc, zu = _zero_flag_toffoli(n, mbu)
    euclid = sum(_euclid_iter_cost(k, W, prune, impl)[0]
                 for k, W in zip(plan.kinds, plan.widths))
    _, _, cost_dbl, cost_add = _bezout_ops(bez_adder)
    t_dbl, p_dbl = cost_dbl(n)
    t_add, p_add = cost_add(n)
    bez = 0
    s_zero = prune
    for j in reversed(range(Lp)):
        k = plan.kinds[j]
        if s_zero:
            if k != "N":
                bez += n
                s_zero = False
            continue
        bez += t_dbl
        if k != "N":
            bez += t_add
        if k in ("E", "F"):
            bez += n
    breakdown = {
        "zero_flag": zc + zu,
        "euclid_forward": euclid + nchunks * cmp_t,
        "euclid_inverse": euclid + nchunks * dec_t,
        "bezout": bez + nchunks * (dec_t + cmp_t),
    }
    total = sum(breakdown.values())

    # Pico de qubits do pool: max_t (em uso − emprestados) -------------------------
    peaks: dict[str, int] = {}
    D = 1                                             # z
    peaks["zero_flag"] = D + max(n - 2, 0)
    D += n                                            # u
    peaks["euclid"] = D
    for j in range(Lp):
        k, W, st = plan.kinds[j], plan.widths[j], plan.storage[j]
        if k == "N":
            continue
        bits = 2 if st[0] in ("pair", "chunk") else 1
        _, temp = _euclid_iter_cost(k, W, prune, impl)
        lent = 2 * (n - W)
        peaks["euclid"] = max(peaks["euclid"], D + bits + max(0, temp - lent))
        D += bits
        if st[0] == "chunk" and st[2] == 2:
            D -= 1                                    # compress3 libera bits6[5]
    G = D - 1 - n
    assert G == plan.garbage_qubits
    # Bézout: x (n qubits) emprestado ⇒ em uso − emprestados = 1 + G + dec + temporários
    bez_peak = D                                      # antes do empréstimo: z + u + G
    s_zero, dec = prune, 0
    for j in reversed(range(Lp)):
        k, st = plan.kinds[j], plan.storage[j]
        if st[0] == "chunk" and st[2] == 2:
            dec = 1                                   # qubit temporário da descompressão
        if s_zero:
            if k != "N":
                s_zero = False                        # cópia controlada: sem ancillas
            temp = 0
        else:
            temp = p_dbl if k == "N" else max(p_dbl, p_add)
        bez_peak = max(bez_peak, 1 + G + dec + temp)
        if st[0] == "chunk" and st[2] == 0:
            dec = 0
    peaks["bezout"] = bez_peak
    peak = max(peaks.values())
    phase = max(peaks, key=lambda k: peaks[k])
    return {
        "q": q, "n": n, "L": Lp,
        "toffoli": total,
        "toffoli_breakdown": breakdown,
        "qubits_peak_ancilla": peak,
        "qubits_total": 2 * n + peak,
        "garbage_qubits": G,
        "garbage_layout_spec": garbage_layout(Lp, compress),
        "peak_by_phase": peaks,
        "peak_phase": phase,
        "widths": plan.widths,
        "kinds": "".join(plan.kinds),
        "chunks": plan.chunks,
        "adder": adder, "trim": trim, "compress": compress, "prune": prune, "mbu": mbu,
    }


def inplace_mul_layout(q: int, L: int | None = None, trim: bool = True, compress: bool = True,
                       adder: str = "cdkm", prune: bool = True, mbu: bool = True) -> dict:
    """Descreve o layout de qubits de :func:`inplace_mul`.

    Devolve ``registers`` (x, y, u, z, garbage, temporários no pico), ``total``,
    ``formula`` (3n + G + c) e ``iterations``: para cada j, largura ``W``, tipo, onde o
    garbage é guardado e quantos qubits de garbage estão em uso ao fim da iteração.
    """
    c = cost_inplace_mul(q, L, trim, compress, adder, prune, mbu)
    plan = euclid_plan(q, L, trim, compress, prune)
    n, G = plan.n, c["garbage_qubits"]
    iters = []
    held = 0
    for j in range(plan.L):
        st = plan.storage[j]
        held += {"none": 0, "single": 1, "pair": 2, "chunk": 2}[st[0]]
        if st[0] == "chunk" and st[2] == 2:
            held -= 1
        where = {"none": "-", "single": "1 bit (b0)", "pair": "2 bits (b0, b01)"}.get(st[0])
        if where is None:
            where = f"grupo {st[1]} (par {st[2]})"
        iters.append({"j": j, "W": plan.widths[j], "kind": plan.kinds[j], "storage": where,
                      "garbage_after": held})
    extra = c["qubits_peak_ancilla"] - (n + 1 + G)
    return {
        "registers": {"x": n, "y": n, "u": n, "z": 1, "garbage": G, "temporarios_no_pico": extra},
        "total": c["qubits_total"],
        "formula": f"3n + G + {1 + extra} = 3·{n} + {G} + {1 + extra}",
        "garbage_layout_spec": c["garbage_layout_spec"],
        "peak_phase": c["peak_phase"],
        "iterations": iters,
    }


def format_layout(q: int, **kw) -> str:
    """Texto legível de :func:`inplace_mul_layout`."""
    lay = inplace_mul_layout(q, **kw)
    r = lay["registers"]
    lines = [f"q={q}: total {lay['total']} qubits = {lay['formula']} "
             f"(G da especificação: {lay['garbage_layout_spec']}; pico na fase {lay['peak_phase']})",
             "  " + ", ".join(f"{k}={v}" for k, v in r.items()),
             "  j  W  tipo  garbage"]
    for it in lay["iterations"]:
        lines.append(f"  {it['j']:2d} {it['W']:2d}  {it['kind']}     {it['storage']} "
                     f"(em uso: {it['garbage_after']})")
    return "\n".join(lines)


__all__ = ["inplace_mul", "cost_inplace_mul", "inplace_mul_layout", "format_layout",
           "euclid_plan", "euclid_kinds", "euclid_pair_sets", "EuclidPlan", "ADDERS", "SHIFTS",
           "const_add", "const_sub", "cost_const_add", "mod_add_lean", "mod_dbl_lean",
           "cost_mod_add_lean", "cost_mod_dbl_lean"]
