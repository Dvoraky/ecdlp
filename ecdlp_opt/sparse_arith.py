"""Aritmética modular esparsa (pseudo-Mersenne q = 2^n − c) com POUCOS ancillas (§7 de DIVSTEPS.md).

Motivação
---------
Na adição de pontos por *divsteps* para secp256k1 (n = 256) ficam vivos, durante as
multiplicações, ~3 registradores de n qubits mais a pilha de decisões.  A aritmética de
``ecdlp_opt.arith`` carrega a constante q num registrador K de n qubits (pico n+1 por
soma modular): isso sozinho custaria ~256 qubits.  Aqui exploramos q = 2^n − c com c
pequeno (secp256k1: c = 2^32 + 977, 33 bits): como 2^n ≡ c (mod q), toda redução vira
"somar c nos bits baixos" (a *dobra*), e as constantes clássicas são somadas SEM
registrador (somador de constante de Gidney: ``and_c`` na subida, ``and_u`` na descida).

Primitivas (todas exatas, testadas exaustivamente em ``tests/test_modbackend.py``)
---------------------------------------------------------------------------------
* :func:`add_chunk` — ``ys ← ys + ctrl·D + cin (mod 2^m)``, ``cout ^= carry``; uma passada,
  m−1 ancillas (carries), Toffolis = (m−1) + [cout] com carry-in quântico ou
  (m−2) + [ctrl] + [cout] sem ele (D ímpar).
* :func:`carry_chunk` — ``out ^= carry-out((ys ou ¬ys) + ctrl·D + cin)``; ys restaurado.
* :func:`const_add` / :func:`const_sub` — soma de constante clássica de m bits em BLOCOS de B
  bits: carries internos de cada bloco em B−1 ancillas (devolvidas no fim do bloco) e só os
  carries ENTRE blocos (⌈m/B⌉−1 qubits) ficam vivos; no fim eles são descomputados de cima
  para baixo recalculando o *borrow* de ``y'_j − ctrl·D_j − k_j`` sobre o bloco já somado.
  Pico ≈ ⌈m/B⌉ + B − 2, Toffolis ≈ 2m (uma passada, B ≥ m: m−1 ancillas e ≈ m Toffolis).
* :func:`const_lt` — ``out ^= ctrl ∧ [y < C]`` (carry-out de ¬y + ctrl·C), em blocos.
* :func:`zero_test` — ``out ^= ctrl ∧ [reg == 0]``: flags de bloco z_j = [bloco_j == 0]
  (escada ``and_c``), AND final das flags, descomputação das z_j por ``and_u`` (0 Toffoli
  no alvo).  Pico ≈ ⌈m/B⌉ + max(B, ⌈m/B⌉+[ctrl]) − 2, Toffolis ≈ 2m − ⌈m/B⌉ + [ctrl].

Operações modulares (:class:`SparseConfig`; valores canônicos em [0, q))
------------------------------------------------------------------------
Modo **EXATO** (``window=None``, ``cmp_bits=None``): reduções com flag canônica
[S ≥ q] (soma de c em n+1 bits com carry completo e subtração condicional de c), carries e
comparações completos (cadeias longas em blocos de ≈ √n bits).  Exato para TODA entrada
válida.

Modo **ORÇAMENTADO** (``window=W``, ``cmp_bits=K``, como no artigo: W ≈ 58, K ≈ 27):
* flag de redução ≈ [S ≥ 2^n] (o próprio bit de transbordo; erra só se S ∈ [q, 2^n),
  probabilidade ≈ c/q ≈ 2^-224);
* "se flag: y += c" só em ``y[0:W]`` (carry além do bit W−1 descartado; erra com
  probabilidade ≈ c/2^W por redução com flag = 1);
* a flag é limpa comparando só os K bits mais significativos (erra só quando houve redução
  e esses bits coincidem: probabilidade ≈ 2^{n−K−1}/q ≈ 2^{−K−1}).
Uma falha deixa o resultado errado e/ou uma ancilla suja; NÃO é necessariamente detectável
(ver abaixo: há falhas com ancillas limpas).  Dentro de cada primitiva TODAS as portas
``and_c``/``and_u`` continuam válidas (os carries são sempre descomputados sobre os mesmos
valores).  ``ctrl = 0`` é a identidade EXATA para entradas válidas (y ∈ [0, q)) em ambos os
modos; no modo orçamentado vale para QUALQUER padrão de n bits, no exato não (para
y ∈ [q, 2^n) a redução, que não é controlada, age).

**Atenção (entradas estruturadas)**: as taxas acima valem para valores "aleatórios".  As
falhas concentram-se em padrões de bits específicos:

* ``mod_sub``/inversos (*subtração de acumulador pequeno*): y − x com y < x e
  y mod 2^W < c — p.ex. **y = 0** (x ≠ 0), determinístico: o circuito inverso de ``mod_add``
  liga a flag ([y_top < x_top]) e faz ``y[0:W] −= c``, cujo *borrow* deveria atravessar
  y[W:n] e a flag; truncado, sai q − x + 2^W com ancillas LIMPAS (falha silenciosa) para
  x ≥ 2^{n−K}.  É a imagem da
  falha de ``mod_add`` com soma em [q, 2^n) (resultado < c após a redução, p.ex.
  ``mod_add(x, q − x)`` = 0, que deixa a flag suja);
* ``mod_halve`` de um valor ímpar pequeno (x mod 2^W < c: o *borrow* de x − c atravessaria o
  registrador inteiro), ``mod_dbl`` de (q+1)/2 (2x ∈ [q, 2^n));
* comparação nos K bits do topo: resultado e operando com o mesmo topo após redução
  (p.ex. ``mod_add(x, y)`` com y ≡ −pequeno);
* ``mod_neg`` de x com x mod 2^W > 2^W − c.

O Horner de :mod:`ecdlp_opt.modbackend` com ``zero_safe`` (padrão no orçamentado) evita que
um acumulador estruturado (0) chegue a essas primitivas.  Testes em n = 256 devem usar
entradas aleatórias (ou o modo exato).  Modelos clássicos bit-exatos (``model_*``)
reproduzem o circuito inclusive nas falhas.

| operação (ctrl)        | construção                                                    |
|------------------------|---------------------------------------------------------------|
| mod_add (y += x)       | TTK (c)add com carry-out em ``ay``; redução; ``ay ^= ctrl∧[y'<x]`` |
| mod_dbl (x ← 2x)       | rotação por SWAPs em x‖a1; redução; ``CX(x[0] → a1)`` (c ímpar)  |
| mod_neg (x ← −x)       | f ← ctrl∧[x≠0]; x ← ¬x se f; x −= f·(c−1); f ^= ctrl∧[x'≠0]     |
| mod_add_const (y += C) | const_add com carry-out; redução; ``ay ^= ctrl∧[y'<C]``          |

Custos exatos: funções ``cost_*`` (espelham a construção laço a laço; conferidas contra o
circuito construído nos testes).  Para secp256k1 com os parâmetros do artigo
(W = 58, K = 27, B = 58, comparador de Gidney) e no modo exato (blocos de ≈ √257) — valores
impressos por ``tests/test_modbackend.py::test_costs_n256_report``:

=====================  ================  ===============  ==========================
operação (n = 256)     artigo (W58 K27)  exato            ``arith`` cdkm (genérico)
=====================  ================  ===============  ==========================
mod_add                595 / 58          2011 / 32        2043 / 257
mod_add (ctrl)         854 / 58          2271 / 32        2303 / 257
mod_dbl / mod_halve    57 / 58           989 / 32         1021 / 257
mod_neg (ctrl)         1017 / 54         1455 / 31        1532 / 257
=====================  ================  ===============  ==========================

(Toffolis / pico de ancillas.)  Pico no modo orçamentado = 1 + (W−1) da dobra em uma
passada; com ``block=16`` a janela também vai em blocos: pico 15 (mod_add 671 Toffolis).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Sequence

from qiskit.circuit import Qubit

from . import arith
from .core import AncillaPool, RevBuilder

Reg = Sequence[Qubit]

CMP_IMPLS = ("gidney", "ttk")


class Cost(NamedTuple):
    """Custo exato de um bloco: Toffolis (``and_u`` = 0) e pico de ancillas do pool."""

    toffoli: int
    peak: int


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _bit(v: int, i: int) -> int:
    return (v >> i) & 1


def _tz(v: int) -> int:
    """Zeros finais de v > 0."""
    return (v & -v).bit_length() - 1


def _blocks(m: int, B: int | None) -> list[tuple[int, int]]:
    """Partição de [0, m) em blocos consecutivos de B bits (o último pode ser menor)."""
    if B is None or B >= m:
        return [(0, m)]
    if B < 1:
        raise ValueError("bloco deve ter >= 1 bit")
    return [(s, min(s + B, m)) for s in range(0, m, B)]


def _check_distinct(*groups) -> None:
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


def _flip(b: RevBuilder, qs: Reg) -> None:
    for q in qs:
        b.x(q)


# ---------------------------------------------------------------------------
# Maioria com constante clássica (1 porta Toffoli no máximo)
# ---------------------------------------------------------------------------
def _maj(b: RevBuilder, Di: int, yi: Qubit, ci: Qubit | None, tgt: Qubit,
         ctrl: Qubit | None, gate: str) -> None:
    """tgt ^= maj(ctrl·Di, yi, ci) (ci None ⇔ carry 0); ctrl, yi, ci restaurados.

    ``gate``: ``'and_c'`` (alvo limpo) ou ``'ccx'``.  Casos: ci ausente ⇒ ctrl·Di ∧ yi
    (CX se Di = 1 sem ctrl); Di = 0 ⇒ yi ∧ ci; Di = 1 sem ctrl ⇒ yi ∨ ci = ¬(¬yi ∧ ¬ci);
    Di = 1 com ctrl ⇒ maj(ctrl, y, c) = (ctrl⊕c)(y⊕c) ⊕ c (truque de Gidney).
    """
    g = getattr(b, gate)
    if ci is None:
        if Di:
            if ctrl is None:
                b.cx(yi, tgt)
            else:
                g(ctrl, yi, tgt)
        return
    if not Di:
        g(yi, ci, tgt)
    elif ctrl is None:
        b.x(yi)
        b.x(ci)
        g(yi, ci, tgt)
        b.x(tgt)
        b.x(yi)
        b.x(ci)
    else:
        b.cx(ci, ctrl)
        b.cx(ci, yi)
        g(ctrl, yi, tgt)
        b.cx(ci, tgt)
        b.cx(ci, ctrl)
        b.cx(ci, yi)


def _mc(Di: int, has_ci: bool, ctrl: bool) -> int:
    """Toffolis de :func:`_maj`."""
    if has_ci:
        return 1
    return 1 if (Di and ctrl) else 0


# ---------------------------------------------------------------------------
# Blocos de uma passada (carry-in quântico opcional)
# ---------------------------------------------------------------------------
def add_chunk(b: RevBuilder, D: int, ys: Reg, pool: AncillaPool, ctrl: Qubit | None = None,
              cin: Qubit | None = None, cout: Qubit | None = None) -> None:
    """ys ← ys + ctrl·D + cin (mod 2^m); ``cout ^= carry-out``.  D clássico, 0 ≤ D < 2^m.

    Somador de constante de Gidney com carry-in: carries c_1..c_{m−1} em m−1 ancillas
    (``and_c``), carry-out em ``cout`` (CCX), descida com ``and_u`` + bits de soma
    ``y_i ^= ctrl·D_i ⊕ c_i``.  Com ctrl = 0 e cin = 0 é a identidade exata.
    Custo: :func:`cost_add_chunk`.
    """
    m = len(ys)
    if m == 0:
        raise ValueError("registrador vazio")
    if D < 0 or D >> m:
        raise ValueError("constante não cabe no bloco")
    if D == 0 and cin is None:
        return
    t = pool.get(m - 1) if m >= 2 else []
    carries: list = [cin] + list(t)
    steps = []
    for i in range(m - 1):
        rb = RevBuilder()
        _maj(rb, _bit(D, i), ys[i], carries[i], t[i], ctrl, "and_c")
        b.extend(rb.ops)
        steps.append(rb.ops)
    if cout is not None:
        _maj(b, _bit(D, m - 1), ys[m - 1], carries[m - 1], cout, ctrl, "ccx")

    def write_sum(i: int) -> None:
        if _bit(D, i):
            if ctrl is None:
                b.x(ys[i])
            else:
                b.cx(ctrl, ys[i])
        if carries[i] is not None:
            b.cx(carries[i], ys[i])

    write_sum(m - 1)
    for i in range(m - 2, -1, -1):
        b.extend_inverse(steps[i])      # c_{i+1} -> 0 (y_i e c_i ainda são os antigos)
        write_sum(i)
    if t:
        pool.put(t)


def cost_add_chunk(m: int, D: int, ctrl: bool = False, cin: bool = False,
                   cout: bool = False) -> Cost:
    """Custo exato de :func:`add_chunk`."""
    if D == 0 and not cin:
        return Cost(0, 0)
    tof = sum(_mc(_bit(D, i), cin or i > 0, ctrl) for i in range(m - 1))
    if cout:
        tof += _mc(_bit(D, m - 1), cin or m > 1, ctrl)
    return Cost(tof, max(m - 1, 0))


def carry_chunk(b: RevBuilder, D: int, ys: Reg, out: Qubit, pool: AncillaPool,
                ctrl: Qubit | None = None, cin: Qubit | None = None,
                invert: bool = False) -> None:
    """``out ^= carry-out(ys' + ctrl·D + cin)`` com ys' = ys (ou ¬ys se ``invert``); ys restaurado.

    Com ``invert``: carry-out(¬a + d + bin) = [a < d + bin] = *borrow* de a − d − bin.
    m−1 ancillas; Toffolis :func:`cost_carry_chunk` (= m com carry-in).
    """
    m = len(ys)
    if m == 0:
        raise ValueError("registrador vazio")
    if invert:
        _flip(b, ys)
    t = pool.get(m - 1) if m >= 2 else []
    carries: list = [cin] + list(t)
    fwd = RevBuilder()
    for i in range(m - 1):
        _maj(fwd, _bit(D, i), ys[i], carries[i], t[i], ctrl, "and_c")
    b.extend(fwd.ops)
    _maj(b, _bit(D, m - 1), ys[m - 1], carries[m - 1], out, ctrl, "ccx")
    b.extend_inverse(fwd.ops)
    if t:
        pool.put(t)
    if invert:
        _flip(b, ys)


def cost_carry_chunk(m: int, D: int, ctrl: bool = False, cin: bool = False) -> Cost:
    """Custo exato de :func:`carry_chunk`."""
    tof = sum(_mc(_bit(D, i), cin or i > 0, ctrl) for i in range(m))
    return Cost(tof, max(m - 1, 0))


# ---------------------------------------------------------------------------
# Constantes em blocos (pico ≈ ⌈m/B⌉ + B)
# ---------------------------------------------------------------------------
def const_add(b: RevBuilder, D: int, y: Reg, pool: AncillaPool, ctrl: Qubit | None = None,
              cout: Qubit | None = None, block: int | None = None) -> None:
    """y ← y + ctrl·D (mod 2^m); ``cout ^= ctrl ∧ [y + D ≥ 2^m]``.  D clássico.

    D é reduzido mod 2^m (com ``cout`` exige-se 0 ≤ D < 2^m); D ≡ 0: nada.  Os tz(D) bits
    baixos não participam.  ``block`` = B: os w = m − tz(D) bits restantes são somados em
    blocos de B bits (:func:`add_chunk` com carry-in = carry-out do bloco anterior, guardado
    num qubit k_j); depois, de cima para baixo, k_{j+1} é descomputado como o *borrow* de
    ``y'_j − ctrl·D_j − k_j`` (:func:`carry_chunk` sobre ¬y'_j).  ``block=None`` ou B ≥ w:
    uma passada (w−1 ancillas).  Custo: :func:`cost_const_add`.
    """
    m = len(y)
    _check_distinct(y, ctrl, cout)
    if cout is not None and (D < 0 or D >> m):
        raise ValueError("const_add com cout exige 0 <= D < 2^m")
    D %= 1 << m
    if D == 0:
        return
    k = _tz(D)
    ys = list(y[k:])
    D >>= k
    blocks = _blocks(len(ys), block)
    nb = len(blocks)
    ks: list = [None]
    for j, (s, e) in enumerate(blocks):
        Dj = (D >> s) & ((1 << (e - s)) - 1)
        kout = cout if j == nb - 1 else pool.get1()
        add_chunk(b, Dj, ys[s:e], pool, ctrl=ctrl, cin=ks[j], cout=kout)
        ks.append(kout)
    for j in range(nb - 2, -1, -1):
        s, e = blocks[j]
        Dj = (D >> s) & ((1 << (e - s)) - 1)
        carry_chunk(b, Dj, ys[s:e], ks[j + 1], pool, ctrl=ctrl, cin=ks[j], invert=True)
        pool.put([ks[j + 1]])


def const_sub(b: RevBuilder, D: int, y: Reg, pool: AncillaPool, ctrl: Qubit | None = None,
              bout: Qubit | None = None, block: int | None = None) -> None:
    """y ← y − ctrl·D (mod 2^m); ``bout ^= ctrl ∧ [y < D]``.  Inverso exato de :func:`const_add`."""
    b.inverse_of(const_add, D, y, pool, ctrl=ctrl, cout=bout, block=block)


def cost_const_add(m: int, D: int, ctrl: bool = False, cout: bool = False,
                   block: int | None = None) -> Cost:
    """Custo exato de :func:`const_add` / :func:`const_sub`.

    Uma passada (w = m − tz(D) ≤ B): Toffolis (w−2) + [ctrl] + [cout] (w ≥ 2), w−1 ancillas.
    """
    if cout and (D < 0 or D >> m):
        raise ValueError("const_add com cout exige 0 <= D < 2^m")
    D %= 1 << m
    if D == 0:
        return Cost(0, 0)
    k = _tz(D)
    return _cost_blocks_add(m - k, D >> k, ctrl, cout, block)


def _cost_blocks_add(w: int, D: int, ctrl: bool, cout: bool, block: int | None) -> Cost:
    blocks = _blocks(w, block)
    nb = len(blocks)
    tof = peak = 0
    for j, (s, e) in enumerate(blocks):
        Dj = (D >> s) & ((1 << (e - s)) - 1)
        last = j == nb - 1
        t, p = cost_add_chunk(e - s, Dj, ctrl, j > 0, (not last) or cout)
        tof += t
        peak = max(peak, j + (0 if last else 1) + p)
    for j in range(nb - 2, -1, -1):
        s, e = blocks[j]
        Dj = (D >> s) & ((1 << (e - s)) - 1)
        t, p = cost_carry_chunk(e - s, Dj, ctrl, j > 0)
        tof += t
        peak = max(peak, j + 1 + p)
    return Cost(tof, peak)


def const_lt(b: RevBuilder, y: Reg, C: int, out: Qubit, pool: AncillaPool,
             ctrl: Qubit | None = None, block: int | None = None) -> None:
    """``out ^= ctrl ∧ [y < C]`` (y sem sinal de m bits, C clássico); y preservado.

    C ≤ 0: nada; C ≥ 2^m: ``out ^= ctrl``.  C = C'·2^k: compara ``y[k:]`` com C' como o
    carry-out de ¬y + ctrl·C' (com ctrl = 0 dá [y < 0] = 0).  Em blocos: carries entre
    blocos k_j calculados em sequência (:func:`carry_chunk`) e descomputados de cima para
    baixo.  Custo: :func:`cost_const_lt`.
    """
    m = len(y)
    _check_distinct(y, out, ctrl)
    if C <= 0:
        return
    if C >> m:
        if ctrl is None:
            b.x(out)
        else:
            b.cx(ctrl, out)
        return
    k = _tz(C)
    ys = list(y[k:])
    D = C >> k
    blocks = _blocks(len(ys), block)
    nb = len(blocks)
    ks: list = [None]
    for j, (s, e) in enumerate(blocks):
        Dj = (D >> s) & ((1 << (e - s)) - 1)
        tgt = out if j == nb - 1 else pool.get1()
        carry_chunk(b, Dj, ys[s:e], tgt, pool, ctrl=ctrl, cin=ks[j], invert=True)
        ks.append(tgt)
    for j in range(nb - 2, -1, -1):
        s, e = blocks[j]
        Dj = (D >> s) & ((1 << (e - s)) - 1)
        carry_chunk(b, Dj, ys[s:e], ks[j + 1], pool, ctrl=ctrl, cin=ks[j], invert=True)
        pool.put([ks[j + 1]])


def cost_const_lt(m: int, C: int, ctrl: bool = False, block: int | None = None) -> Cost:
    """Custo exato de :func:`const_lt`."""
    if C <= 0 or C >> m:
        return Cost(0, 0)
    k = _tz(C)
    D = C >> k
    blocks = _blocks(m - k, block)
    nb = len(blocks)
    tof = peak = 0
    for j, (s, e) in enumerate(blocks):
        Dj = (D >> s) & ((1 << (e - s)) - 1)
        t, p = cost_carry_chunk(e - s, Dj, ctrl, j > 0)
        tof += t
        peak = max(peak, j + (0 if j == nb - 1 else 1) + p)
    for j in range(nb - 2, -1, -1):
        s, e = blocks[j]
        Dj = (D >> s) & ((1 << (e - s)) - 1)
        t, p = cost_carry_chunk(e - s, Dj, ctrl, j > 0)
        tof += t
        peak = max(peak, j + 1 + p)
    return Cost(tof, peak)


# ---------------------------------------------------------------------------
# Teste de zero em blocos
# ---------------------------------------------------------------------------
def _and_into(b: RevBuilder, ctrls: Reg, tgt: Qubit, pool: AncillaPool, final: str) -> None:
    """tgt ^= AND(ctrls) por escada ``and_c`` (k−2 ancillas) com porta final ``final``.

    ``final``: ``'and_c'`` (alvo limpo), ``'ccx'`` (XOR genérico) ou ``'and_u'`` (alvo vale o
    AND: descomputação por medição, 0 Toffoli).  k = 0: X; k = 1: CX.
    """
    k = len(ctrls)
    if k == 0:
        b.x(tgt)
        return
    if k == 1:
        b.cx(ctrls[0], tgt)
        return
    if k == 2:
        getattr(b, final)(ctrls[0], ctrls[1], tgt)
        return
    t = pool.get(k - 2)
    lad = RevBuilder()
    lad.and_c(ctrls[0], ctrls[1], t[0])
    for i in range(2, k - 1):
        lad.and_c(ctrls[i], t[i - 2], t[i - 1])
    b.extend(lad.ops)
    getattr(b, final)(ctrls[k - 1], t[k - 3], tgt)
    b.extend_inverse(lad.ops)
    pool.put(t)


def _cost_and_into(k: int, final: str) -> Cost:
    if k <= 1:
        return Cost(0, 0)
    last = 0 if final == "and_u" else 1
    return Cost(k - 2 + last, max(k - 2, 0))


def zero_test(b: RevBuilder, reg: Reg, out: Qubit, pool: AncillaPool,
              ctrl: Qubit | None = None, block: int | None = None) -> None:
    """``out ^= ctrl ∧ [reg == 0]``; reg preservado.

    ``block=None`` ou m ≤ B: escada única ``and_c``/``and_u`` sobre (ctrl, ¬reg): k−1
    Toffolis, k−2 ancillas (k = m + [ctrl]).  Em blocos: z_j ← [bloco_j == 0] (escada
    terminada em ``and_c``), ``out ^= ctrl ∧ AND_j z_j`` (escada + CCX) e z_j descomputada
    recalculando a escada do bloco e terminando em ``and_u``.  Custo: :func:`cost_zero_test`.
    """
    m = len(reg)
    _check_distinct(reg, out, ctrl)
    head = [ctrl] if ctrl is not None else []
    blocks = _blocks(m, block)
    if len(blocks) == 1:
        _flip(b, reg)
        _and_into(b, head + list(reg), out, pool, "ccx")
        _flip(b, reg)
        return
    zs = []
    for s, e in blocks:
        z = pool.get1()
        _flip(b, reg[s:e])
        _and_into(b, list(reg[s:e]), z, pool, "and_c")
        _flip(b, reg[s:e])
        zs.append(z)
    _and_into(b, head + zs, out, pool, "ccx")
    for (s, e), z in reversed(list(zip(blocks, zs))):
        _flip(b, reg[s:e])
        _and_into(b, list(reg[s:e]), z, pool, "and_u")
        _flip(b, reg[s:e])
        pool.put([z])


def cost_zero_test(m: int, ctrl: bool = False, block: int | None = None) -> Cost:
    """Custo exato de :func:`zero_test`."""
    blocks = _blocks(m, block)
    if len(blocks) == 1:
        return _cost_and_into(m + int(ctrl), "ccx")
    nb = len(blocks)
    tof = peak = 0
    for j, (s, e) in enumerate(blocks):
        t, p = _cost_and_into(e - s, "and_c")
        tof += t
        peak = max(peak, j + 1 + p)
    t, p = _cost_and_into(nb + int(ctrl), "ccx")
    tof += t
    peak = max(peak, nb + p)
    for j, (s, e) in enumerate(blocks):
        t, p = _cost_and_into(e - s, "and_u")
        tof += t
        peak = max(peak, j + 1 + p)
    return Cost(tof, peak)


# ---------------------------------------------------------------------------
# Soma controlada híbrida (Gidney nos L bits baixos + CDKM no resto)
# ---------------------------------------------------------------------------
def cadd_hybrid(b: RevBuilder, ctrl: Qubit, a: Reg, y: Reg, pool: AncillaPool, low: int,
                cout: Qubit | None = None) -> None:
    """y ← y + ctrl·a (mod 2^n); ``cout ^= ctrl ∧ [a + y ≥ 2^n]``; a e ctrl preservados.

    Somador controlado HÍBRIDO, para quando há L = ``low`` ancillas sobrando:

    * bits 0..L−1 — somador de Gidney (2018) controlado: subida com os carries da soma SEM
      controle c_{i+1} = c_i ⊕ (a_i ⊕ c_i)(y_i ⊕ c_i) em L ancillas (1 ``and_c`` por bit;
      a_i, y_i guardam a_i ⊕ c_i, y_i ⊕ c_i); descida com ``and_u`` (0 Toffoli) e o bit de
      soma ``y_i ^= ctrl·(a_i ⊕ c_i)`` (1 CCX): 2 Toffolis e 1 ancilla por bit;
    * bits L..n−1 — CDKM (MAJ + UMA controlada, 3 Toffolis/bit, sem ancilla) com *carry-in*
      c_L (o último carry da parte baixa) e ``cout ^= ctrl·c_n`` por CCX no topo.

    Os carries são os de a + y (independentes de ctrl): com ctrl = 0 a parte CDKM é a
    identidade exata para qualquer carry-in e as escritas controladas não agem ⇒ identidade
    exata (ancillas limpas) para QUALQUER entrada.  ``low`` é saturado em [0, n]; L = 0 é o
    TTK de ``arith.cadd`` (sem carry-in: 3n−2 / 3n+1 com cout).  O inverso (``inverse_of``,
    ``and_c`` ↔ ``and_u``) é a subtração controlada.  Custo: :func:`cost_cadd_hybrid`
    (3n − L + [cout] Toffolis com L ancillas, 1 ≤ L < n).
    """
    n = len(a)
    if len(y) != n or n == 0:
        raise ValueError("cadd_hybrid exige len(a) = len(y) >= 1")
    _check_distinct(ctrl, a, y, cout)
    L = max(0, min(int(low), n))
    if L == 0:
        arith.cadd(b, ctrl, a, y, pool, cout=cout, impl="ttk")
        return
    nc = L if (L < n or cout is not None) else n - 1    # carries c_1..c_nc (t[i] = c_{i+1})
    t = pool.get(nc) if nc else []
    for i in range(nc):                                 # subida (Gidney, sem controle)
        if i == 0:
            b.and_c(a[0], y[0], t[0])
        else:
            ci = t[i - 1]
            b.cx(ci, a[i])
            b.cx(ci, y[i])
            b.and_c(a[i], y[i], t[i])
            b.cx(ci, t[i])
    if L < n:                                           # parte alta: CDKM com carry-in c_L
        cin = t[L - 1]
        arith._maj(b, cin, y[L], a[L])
        for i in range(L + 1, n):
            arith._maj(b, a[i - 1], y[i], a[i])
        if cout is not None:
            b.ccx(ctrl, a[n - 1], cout)                 # a[n−1] guarda c_n
        for i in range(n - 1, L, -1):
            arith._uma(b, a[i - 1], y[i], a[i], ctrl)
        arith._uma(b, cin, y[L], a[L], ctrl)
    elif cout is not None:                              # L = n: t[n−1] = c_n
        b.ccx(ctrl, t[n - 1], cout)
    for i in range(L - 1, -1, -1):                      # descida: and_u + bit de soma
        ci = t[i - 1] if i >= 1 else None
        if i < nc:                                      # a_i, y_i guardam ⊕ c_i; c_{i+1} → 0
            if ci is not None:
                b.cx(ci, t[i])
            b.and_u(a[i], y[i], t[i])
            if ci is not None:
                b.cx(ci, y[i])
            b.ccx(ctrl, a[i], y[i])
            if ci is not None:
                b.cx(ci, a[i])
        else:                                           # topo sem carry-out (L = n, sem cout)
            if ci is not None:
                b.cx(ci, a[i])
            b.ccx(ctrl, a[i], y[i])
            if ci is not None:
                b.cx(ci, a[i])
    if t:
        pool.put(t)


def cost_cadd_hybrid(n: int, low: int, cout: bool = False) -> Cost:
    """Custo exato de :func:`cadd_hybrid` (L = ``low`` saturado em [0, n]).

    L = 0: TTK (3n−2, 0 ancillas; com cout 3n+1, 1 ancilla de *padding*).  1 ≤ L < n:
    3n − L + [cout] Toffolis, L ancillas.  L = n (Gidney puro): 2n + 1 com cout (n
    ancillas), 2n − 1 sem (n − 1 ancillas).
    """
    L = max(0, min(int(low), n))
    if L == 0:
        return Cost(*arith.cost_cadd(n, cout=cout, impl="ttk"))
    if L < n:
        return Cost(3 * n - L + int(cout), L)
    nc = n if cout else n - 1
    return Cost(nc + int(cout) + n, nc)


# ---------------------------------------------------------------------------
# Configuração do back-end esparso
# ---------------------------------------------------------------------------
def _ceil_sqrt(v: int) -> int:
    r = math.isqrt(v)
    return r if r * r == v else r + 1


@lru_cache(maxsize=None)
def _opt_block(kind: str, L: int, bmax: int) -> int:
    """Bloco b ∈ [2, min(bmax, L−1)] que minimiza o pico de uma cadeia de L bits em blocos
    (desempate: menos Toffolis).  ``kind``: ``'add'`` (:func:`const_add` com ctrl e cout),
    ``'lt'`` (:func:`const_lt` com ctrl) ou ``'zero'`` (:func:`zero_test` com ctrl).  O custo
    é avaliado com a constante "todos os bits 1" (o pico não depende da constante)."""
    best = None
    full = (1 << L) - 1
    for blk in range(2, max(2, min(bmax, L - 1)) + 1):
        if kind == "add":
            cst = cost_const_add(L, full, ctrl=True, cout=True, block=blk)
        elif kind == "lt":
            cst = cost_const_lt(L, full, ctrl=True, block=blk)
        else:
            cst = cost_zero_test(L, ctrl=True, block=blk)
        key = (cst.peak, cst.toffoli, -blk)
        if best is None or key < best[0]:
            best = (key, blk)
    return best[1]


@dataclass(frozen=True)
class SparseConfig:
    """Parâmetros da aritmética esparsa para q = 2^n − c (q ímpar, c = 2^n − q ≥ 1).

    * ``window`` (W): ``None`` = modo EXATO; inteiro = modo ORÇAMENTADO, com a dobra
      "+c" aplicada só aos W bits baixos (exige bitlen(c) ≤ W ≤ n).
    * ``cmp_bits`` (K): ``None`` = comparações completas (n bits); inteiro = só os K bits
      mais significativos (1 ≤ K ≤ n).
    * ``block`` (B): maior cadeia de carry processada numa passada (L ≤ B: L−1 ancillas,
      ≈ L Toffolis).  Cadeias mais longas (somas/comparações de constantes de n bits,
      reduções exatas, testes de zero, ou a janela W > B) vão em blocos de tamanho b
      escolhido para MINIMIZAR o pico (b ≈ √L: pico ≈ 2√L, Toffolis ≈ 2L quase
      independentes de b) — ver :meth:`chain_block`.  ``None`` = automático:
      max(⌈√(n+1)⌉, 2) no modo exato e max(⌈√(n+1)⌉, W) no orçamentado (a janela da
      dobra é somada numa passada: W−1 ancillas).
    * ``cmp_impl``: comparador de dois registradores (``arith.lt``) — ``'gidney'`` (K
      Toffolis, K−1 ancillas; +1/+1 com ctrl) ou ``'ttk'`` (2K−1, 0 ancillas; com ctrl a
      cadeia MAJ: 2K+1, 1 ancilla).  ``None`` = ``'gidney'`` se K ≤ B, senão ``'ttk'``.
    * ``cadd_low`` (L, 0 ≤ L ≤ n): a soma CONTROLADA de :func:`mod_add` usa o somador
      híbrido :func:`cadd_hybrid` (Gidney nos L bits baixos, L ancillas, 1 Toffoli a menos
      por bit); 0 = TTK.  Não muda a função calculada (modelos e falhas inalterados), só
      Toffolis e pico; escolhido por ``SparseBackend`` a partir das ancillas sobrando
      (``spare`` de ``ModBackend.mod_mul_add``).
    """

    q: int
    window: int | None = None
    cmp_bits: int | None = None
    block: int | None = None
    cmp_impl: str | None = None
    cadd_low: int = 0

    def __post_init__(self):
        q = self.q
        if q < 3 or q % 2 == 0:
            raise ValueError("q deve ser ímpar e >= 3")
        n = q.bit_length()
        c = (1 << n) - q
        if self.window is not None and not (max(c.bit_length(), 2) <= self.window <= n):
            raise ValueError(f"window deve estar em [max(bitlen(c),2), n] = "
                             f"[{max(c.bit_length(), 2)}, {n}]")
        if self.cmp_bits is not None and not (1 <= self.cmp_bits <= n):
            raise ValueError("cmp_bits deve estar em [1, n]")
        if self.block is not None and self.block < 2:
            raise ValueError("block deve ser >= 2")
        if self.cmp_impl is not None and self.cmp_impl not in CMP_IMPLS:
            raise ValueError(f"cmp_impl deve ser um de {CMP_IMPLS}")
        if not 0 <= self.cadd_low <= n:
            raise ValueError(f"cadd_low deve estar em [0, n] = [0, {n}]")

    # -- grandezas derivadas ----------------------------------------------
    @property
    def n(self) -> int:
        return self.q.bit_length()

    @property
    def c(self) -> int:
        return (1 << self.n) - self.q

    @property
    def exact(self) -> bool:
        """True no modo EXATO de redução (``window=None``) com comparações completas."""
        return self.window is None and self.cmp_bits is None

    @property
    def K(self) -> int:
        return self.n if self.cmp_bits is None else self.cmp_bits

    @property
    def B(self) -> int:
        if self.block is not None:
            return self.block
        base = max(_ceil_sqrt(self.n + 1), 2)
        return base if self.window is None else max(base, self.window)

    def chain_block(self, L: int, kind: str = "add") -> int | None:
        """Bloco usado numa cadeia de L bits: ``None`` (uma passada) se L ≤ B; senão o
        tamanho b ∈ [2, L) de menor pico (:func:`_opt_block`; ≈ √L)."""
        if L <= self.B:
            return None
        return _opt_block(kind, L, L - 1)

    @property
    def cmpi(self) -> str:
        if self.cmp_impl is not None:
            return self.cmp_impl
        return "gidney" if self.K <= self.B else "ttk"

    def describe(self) -> str:
        mode = "exato" if self.window is None else f"W={self.window}"
        hyb = f", cadd_low={self.cadd_low}" if self.cadd_low else ""
        return (f"q=2^{self.n}-{self.c}, {mode}, K={self.K}, B={self.B}, "
                f"cmp={self.cmpi}{hyb}")


# ---------------------------------------------------------------------------
# Operações modulares
# ---------------------------------------------------------------------------
def _reduce(b: RevBuilder, y: Reg, top: Qubit, cfg: SparseConfig, pool: AncillaPool) -> None:
    """Redução de S = y‖top ∈ [0, 2q−1): y ← S mod q e top ← flag de redução.

    EXATO: y‖top += c (n+1 bits, carry completo) ⇒ top = [S + c ≥ 2^n] = [S ≥ q] e, se
    top, y = S + c − 2^n = S − q; senão ``y −= c`` (controlado por ¬top) devolve S.
    ORÇAMENTADO: top = [S ≥ 2^n] (inalterado) e ``y[0:W] += top·c`` (carry truncado).
    """
    c = cfg.c
    if cfg.window is None:
        n = cfg.n
        const_add(b, c, list(y) + [top], pool, block=cfg.chain_block(n + 1))
        b.x(top)
        const_sub(b, c, y, pool, ctrl=top, block=cfg.chain_block(n))
        b.x(top)
    else:
        W = cfg.window
        const_add(b, c, list(y[:W]), pool, ctrl=top, block=cfg.chain_block(W))


def cost_reduce(cfg: SparseConfig) -> Cost:
    """Custo de :func:`_reduce` (o qubit ``top`` é externo)."""
    n, c = cfg.n, cfg.c
    if cfg.window is None:
        a = cost_const_add(n + 1, c, block=cfg.chain_block(n + 1))
        s = cost_const_add(n, c, ctrl=True, block=cfg.chain_block(n))
        return Cost(a.toffoli + s.toffoli, max(a.peak, s.peak))
    W = cfg.window
    return cost_const_add(W, c, ctrl=True, block=cfg.chain_block(W))


def _cmp_regs(b: RevBuilder, a: Reg, d: Reg, out: Qubit, cfg: SparseConfig,
              pool: AncillaPool, ctrl: Qubit | None) -> None:
    """``out ^= ctrl ∧ [a_top < d_top]`` (K bits mais significativos; K = n ⇒ exato)."""
    s = cfg.n - cfg.K
    arith.lt(b, list(a[s:]), list(d[s:]), out, pool, ctrl=ctrl, impl=cfg.cmpi)


def mod_add(b: RevBuilder, x: Reg, y: Reg, cfg: SparseConfig, pool: AncillaPool,
            ctrl: Qubit | None = None) -> None:
    """y ← y + ctrl·x mod q (x, y ∈ [0, q)); x preservado.

    1. ``ay`` ← ancilla; y‖ay ← y + ctrl·x (TTK: 2n−1 Toffolis, 0 ancillas; controlado
       3n+1 com 1 ancilla de *padding*, ou o híbrido :func:`cadd_hybrid` com
       L = ``cfg.cadd_low`` ≥ 1: 3n+1−L Toffolis, L ancillas).
    2. :func:`_reduce` ⇒ y = S mod q, ay = flag (houve redução ⇔ y' < x).
    3. ``ay ^= ctrl ∧ [y'_top < x_top]`` (K bits; exato com K = n) e devolve ay.
    Com ctrl = 0: S = y, flag = 0 e nada muda para y ∈ [0, q) (identidade exata em ambos os
    modos; no orçamentado também para y ∈ [q, 2^n)).  Custo: :func:`cost_mod_add`.
    """
    n = cfg.n
    if len(x) != n or len(y) != n:
        raise ValueError(f"registradores devem ter n = {n} qubits")
    _check_distinct(x, y, ctrl)
    ay = pool.get1()
    if ctrl is None:
        arith.add(b, x, y, pool, cout=ay, impl="ttk")
    else:
        cadd_hybrid(b, ctrl, x, y, pool, cfg.cadd_low, cout=ay)
    _reduce(b, y, ay, cfg, pool)
    _cmp_regs(b, y, x, ay, cfg, pool, ctrl)
    pool.put([ay])


def mod_sub(b: RevBuilder, x: Reg, y: Reg, cfg: SparseConfig, pool: AncillaPool,
            ctrl: Qubit | None = None) -> None:
    """y ← y − ctrl·x mod q: inverso exato (circuito invertido) de :func:`mod_add`.

    Orçamentado: falha quando o MINUENDO é pequeno (y < x e y mod 2^W < c): y = 0 com x ≠ 0
    sempre falha (com ancillas LIMPAS se x ≥ 2^{n−K}) — ver a docstring do módulo.
    """
    b.inverse_of(mod_add, x, y, cfg, pool, ctrl=ctrl)


def cost_mod_add(cfg: SparseConfig, ctrl: bool = False) -> Cost:
    """Custo exato de :func:`mod_add` / :func:`mod_sub`.

    Orçamentado em uma passada (W ≤ B, c ímpar), comparador de Gidney:
    (2n−1) + (W−1) + K sem ctrl; (3n+1) + (W−1) + (K+1) com ctrl; pico 1 + max(W−1, K+[ctrl]).
    Com ``cfg.cadd_low`` = L ≥ 1 (só com ctrl): −L Toffolis e pico 1 + max(L, W−1, K+1).
    """
    n = cfg.n
    add = cost_cadd_hybrid(n, cfg.cadd_low, cout=True) if ctrl else arith.cost_add(
        n, cout=True, impl="ttk")
    red = cost_reduce(cfg)
    cmp_ = arith.cost_lt(cfg.K, ctrl=ctrl, impl=cfg.cmpi)
    return Cost(add[0] + red.toffoli + cmp_[0], 1 + max(add[1], red.peak, cmp_[1]))


def mod_dbl(b: RevBuilder, x: Reg, cfg: SparseConfig, pool: AncillaPool) -> None:
    """x ← 2x mod q NO LUGAR (x ∈ [0, q)).

    Rotação por SWAPs de x‖a1 (2x em n+1 bits, a1 = antigo bit n−1); :func:`_reduce`
    (x = 2x mod q, a1 = flag); como c é ímpar, resultado ímpar ⇔ houve redução:
    ``CX(x[0] → a1)`` limpa a1 (em ambos os modos).  Custo: :func:`cost_mod_dbl`.
    """
    n = cfg.n
    if len(x) != n:
        raise ValueError(f"registrador deve ter n = {n} qubits")
    a1 = pool.get1()
    R = list(x) + [a1]
    for j in range(n, 0, -1):
        b.swap(R[j], R[j - 1])
    _reduce(b, x, a1, cfg, pool)
    b.cx(x[0], a1)
    pool.put([a1])


def mod_halve(b: RevBuilder, x: Reg, cfg: SparseConfig, pool: AncillaPool) -> None:
    """x ← x/2 mod q: inverso exato (circuito invertido) de :func:`mod_dbl`."""
    b.inverse_of(mod_dbl, x, cfg, pool)


def cost_mod_dbl(cfg: SparseConfig) -> Cost:
    """Custo exato de :func:`mod_dbl` / :func:`mod_halve` (orçamentado: W−1 Toffolis, pico W)."""
    red = cost_reduce(cfg)
    return Cost(red.toffoli, 1 + red.peak)


def _nonzero(b: RevBuilder, x: Reg, f: Qubit, cfg: SparseConfig, pool: AncillaPool,
             ctrl: Qubit | None) -> None:
    """f ^= ctrl ∧ [x ≠ 0] = ctrl ⊕ (ctrl ∧ [x == 0])."""
    if ctrl is None:
        b.x(f)
    else:
        b.cx(ctrl, f)
    zero_test(b, x, f, pool, ctrl=ctrl, block=cfg.chain_block(len(x), "zero"))


def mod_neg(b: RevBuilder, x: Reg, cfg: SparseConfig, pool: AncillaPool,
            ctrl: Qubit | None = None) -> None:
    """x ← −ctrl·x mod q, exato (0 ↦ 0), x ∈ [0, q).

    f ← ctrl ∧ [x ≠ 0] (:func:`zero_test` em blocos); se f: x ← ¬x (CX) e
    ``x −= c − 1`` (constante de bitlen(c) bits; janela W no modo orçamentado), pois
    ¬x − (c−1) = 2^n − 1 − x − c + 1 = q − x; como [q − x ≠ 0] = [x ≠ 0], f é limpa
    recalculando o teste sobre o resultado.  Custo: :func:`cost_mod_neg`.
    """
    n = cfg.n
    if len(x) != n:
        raise ValueError(f"registrador deve ter n = {n} qubits")
    _check_distinct(x, ctrl)
    f = pool.get1()
    _nonzero(b, x, f, cfg, pool, ctrl)
    for qb in x:
        b.cx(f, qb)
    W = n if cfg.window is None else cfg.window
    const_sub(b, cfg.c - 1, list(x[:W]), pool, ctrl=f, block=cfg.chain_block(W))
    _nonzero(b, x, f, cfg, pool, ctrl)
    pool.put([f])


def cost_mod_neg(cfg: SparseConfig, ctrl: bool = False) -> Cost:
    """Custo exato de :func:`mod_neg`: 2·zero_test(n) + const_sub(c−1)."""
    n = cfg.n
    W = n if cfg.window is None else cfg.window
    z = cost_zero_test(n, ctrl=ctrl, block=cfg.chain_block(n, "zero"))
    s = cost_const_add(W, cfg.c - 1, ctrl=True, block=cfg.chain_block(W))
    return Cost(2 * z.toffoli + s.toffoli, 1 + max(z.peak, s.peak))


def mod_add_const(b: RevBuilder, C: int, y: Reg, cfg: SparseConfig, pool: AncillaPool,
                  ctrl: Qubit | None = None) -> None:
    """y ← y + ctrl·C mod q (C clássico qualquer, reduzido mod q; y ∈ [0, q)).

    ``ay`` ← carry-out de y + ctrl·C (:func:`const_add` em blocos, n bits); :func:`_reduce`;
    a flag vale ctrl ∧ [y' < C] e é limpa por :func:`const_lt` sobre os K bits do topo
    (``y[n−K:]`` contra ⌊C/2^{n−K}⌋; exato com K = n).  C ≡ 0: nada.
    Custo: :func:`cost_mod_add_const`.
    """
    n = cfg.n
    if len(y) != n:
        raise ValueError(f"registrador deve ter n = {n} qubits")
    _check_distinct(y, ctrl)
    C %= cfg.q
    if C == 0:
        return
    ay = pool.get1()
    const_add(b, C, y, pool, ctrl=ctrl, cout=ay, block=cfg.chain_block(n))
    _reduce(b, y, ay, cfg, pool)
    s = n - cfg.K
    const_lt(b, list(y[s:]), C >> s, ay, pool, ctrl=ctrl, block=cfg.chain_block(cfg.K, "lt"))
    pool.put([ay])


def cost_mod_add_const(cfg: SparseConfig, C: int, ctrl: bool = False) -> Cost:
    """Custo exato de :func:`mod_add_const`."""
    n = cfg.n
    C %= cfg.q
    if C == 0:
        return Cost(0, 0)
    a = cost_const_add(n, C, ctrl=ctrl, cout=True, block=cfg.chain_block(n))
    r = cost_reduce(cfg)
    s = n - cfg.K
    k = cost_const_lt(cfg.K, C >> s, ctrl=ctrl, block=cfg.chain_block(cfg.K, "lt"))
    return Cost(a.toffoli + r.toffoli + k.toffoli, 1 + max(a.peak, r.peak, k.peak))


# ---------------------------------------------------------------------------
# Modelos clássicos bit-exatos (inclusive as falhas do modo orçamentado)
# ---------------------------------------------------------------------------
# Cada modelo devolve (saída, sujeira): ``sujeira`` = valor final da ancilla de flag (0 em
# caso de sucesso).  Reproduzem EXATAMENTE o circuito (conferido nos testes contra a
# simulação), servindo para estimar taxas de falha por Monte Carlo sem simular portas.
def _win_add(v: int, D: int, W: int) -> int:
    m = (1 << W) - 1
    return (v & ~m) | ((v + D) & m)


def _win_sub(v: int, D: int, W: int) -> int:
    m = (1 << W) - 1
    return (v & ~m) | ((v - D) & m)


def _model_reduce(cfg: SparseConfig, y: int, top: int) -> tuple[int, int]:
    n, c, mask = cfg.n, cfg.c, (1 << cfg.n) - 1
    if cfg.window is None:
        S = (y | (top << n)) + c
        top, y = S >> n, S & mask
        if not top:
            y = (y - c) & mask
        return y, top
    if top:
        y = _win_add(y, c, cfg.window)
    return y, top


def _model_reduce_inv(cfg: SparseConfig, y: int, top: int) -> tuple[int, int]:
    """Inverso exato de :func:`_model_reduce` (modelo do circuito invertido)."""
    n, c, mask = cfg.n, cfg.c, (1 << cfg.n) - 1
    if cfg.window is None:
        if not top:
            y = (y + c) & mask
        S = ((y | (top << n)) - c) % (1 << (n + 1))
        return S & mask, S >> n
    if top:
        y = _win_sub(y, c, cfg.window)
    return y, top


def model_mod_add(cfg: SparseConfig, x: int, y: int, ctrl: int = 1) -> tuple[int, int]:
    """Modelo de :func:`mod_add`: (y', ancilla ay ao final)."""
    if not ctrl:
        return y, 0
    n = cfg.n
    S = x + y
    y, top = _model_reduce(cfg, S & ((1 << n) - 1), S >> n)
    s = n - cfg.K
    top ^= int((y >> s) < (x >> s))
    return y, top


def model_mod_sub(cfg: SparseConfig, x: int, y: int, ctrl: int = 1) -> tuple[int, int]:
    """Modelo de :func:`mod_sub` (circuito invertido de mod_add)."""
    if not ctrl:
        return y, 0
    n = cfg.n
    s = n - cfg.K
    top = int((y >> s) < (x >> s))
    y, top = _model_reduce_inv(cfg, y, top)
    S = (y | (top << n)) - x
    if S < 0:   # o circuito inverso calcula (y‖top − x) mod 2^{n+1}
        S %= 1 << (n + 1)
    return S & ((1 << n) - 1), S >> n


def model_mod_dbl(cfg: SparseConfig, x: int) -> tuple[int, int]:
    """Modelo de :func:`mod_dbl`: (x', ancilla a1 ao final)."""
    n = cfg.n
    v = x << 1
    v, a1 = _model_reduce(cfg, v & ((1 << n) - 1), v >> n)
    return v, a1 ^ (v & 1)


def model_mod_halve(cfg: SparseConfig, x: int) -> tuple[int, int]:
    """Modelo de :func:`mod_halve` (circuito invertido de mod_dbl)."""
    n = cfg.n
    a1 = x & 1
    v, a1 = _model_reduce_inv(cfg, x, a1)
    R = v | (a1 << n)
    return R >> 1, R & 1


def model_mod_neg(cfg: SparseConfig, x: int, ctrl: int = 1) -> tuple[int, int]:
    """Modelo de :func:`mod_neg`: (x', ancilla f ao final)."""
    if not ctrl:
        return x, 0
    n, mask = cfg.n, (1 << cfg.n) - 1
    f = int(x != 0)
    if f:
        x ^= mask
        W = n if cfg.window is None else cfg.window
        x = _win_sub(x, cfg.c - 1, W)
    return x, f ^ int(x != 0)


def model_mod_neg_inv(cfg: SparseConfig, x: int, ctrl: int = 1) -> tuple[int, int]:
    """Modelo do circuito INVERSO de :func:`mod_neg` (f; x[0:W] += f·(c−1); x ← ¬x se f; f)."""
    if not ctrl:
        return x, 0
    n, mask = cfg.n, (1 << cfg.n) - 1
    f = int(x != 0)
    if f:
        W = n if cfg.window is None else cfg.window
        x = _win_add(x, cfg.c - 1, W) ^ mask
    return x, f ^ int(x != 0)


def model_mod_add_const(cfg: SparseConfig, C: int, y: int, ctrl: int = 1) -> tuple[int, int]:
    """Modelo de :func:`mod_add_const`: (y', ancilla ay ao final)."""
    C %= cfg.q
    if C == 0 or not ctrl:
        return y, 0
    n = cfg.n
    S = y + C
    y, top = _model_reduce(cfg, S & ((1 << n) - 1), S >> n)
    s = n - cfg.K
    top ^= int((y >> s) < (C >> s))
    return y, top


def model_mod_add_const_inv(cfg: SparseConfig, C: int, y: int,
                            ctrl: int = 1) -> tuple[int, int]:
    """Modelo do circuito INVERSO de :func:`mod_add_const` (y ← y − C): (y', ancilla ay)."""
    C %= cfg.q
    if C == 0 or not ctrl:
        return y, 0
    n = cfg.n
    s = n - cfg.K
    top = int((y >> s) < (C >> s))
    y, top = _model_reduce_inv(cfg, y, top)
    S = ((y | (top << n)) - C) % (1 << (n + 1))
    return S & ((1 << n) - 1), S >> n


def model_mul_add(cfg: SparseConfig, A: int, m: int, y: int, acc: int, ctrl: int = 1,
                  signed: bool = False, sub: bool = False, acc_zero: bool = False,
                  zero_safe: bool | None = None, inverse: bool = False) -> tuple[int, int]:
    """Modelo do Horner (``ModBackend.mod_mul_add*``/``mod_square_sub``) com este back-end.

    Executa o plano :func:`ecdlp_opt.modbackend.horner_plan` (``zero_safe=None``: padrão de
    :class:`~ecdlp_opt.modbackend.SparseBackend`, True no modo orçamentado) com os modelos
    das primitivas; ``inverse``: o circuito inverso (plano ao contrário, cada passo
    invertido).  ``ctrl = 0`` desliga os termos e os passos de deslocamento (±K).
    A: inteiro sem sinal de m bits (padrão de bits; com ``signed`` o bit m−1 tem peso
    −2^{m−1}; para ``mod_square_sub`` use A = y, m = n, ``sub=True``).  Devolve
    (acc', número de passos que deixaram ancilla suja — 0 em caso de sucesso).  Após o
    primeiro passo sujo o circuito reaproveita a ancilla suja e diverge do modelo: o modelo
    serve para decidir SUCESSO (sucesso no modelo ⇔ sucesso no circuito, com acc' igual).
    """
    from .modbackend import horner_offset, horner_plan, horner_start
    if zero_safe is None:
        zero_safe = not cfg.exact
    plan = horner_plan(m, signed, sub, acc_zero, zero_safe)
    K, K0 = horner_offset(cfg.q), horner_start(cfg.q, m)
    dirty = 0
    for st in (reversed(plan) if inverse else plan):
        k = st[0]
        d = 0
        if k in ("add", "sub"):
            if not (ctrl and (A >> st[1]) & 1):
                continue
            add = (k == "add") != inverse
            acc, d = (model_mod_add if add else model_mod_sub)(cfg, y, acc)
        elif k in ("halve", "dbl"):
            dbl = (k == "dbl") != inverse
            acc, d = (model_mod_dbl if dbl else model_mod_halve)(cfg, acc)
        elif k == "kset":
            if ctrl:
                acc ^= K0
        else:   # kadd / kinv
            fwd = (k == "kadd") != inverse
            acc, d = (model_mod_add_const if fwd else model_mod_add_const_inv)(cfg, K, acc,
                                                                               ctrl)
        dirty += d
    return acc, dirty


# ---------------------------------------------------------------------------
# Estimativas analíticas de falha (modo orçamentado)
# ---------------------------------------------------------------------------
def failure_estimates(cfg: SparseConfig) -> dict[str, float]:
    """Probabilidades aproximadas de falha POR USO, para entradas uniformes em [0, q).

    * ``carry_add``: P(x+y ≥ 2^n)·c/2^W — dobra com carry além da janela (mod_add);
    * ``carry_dbl``: P(2x ≥ 2^n)·c/2^W (mod_dbl); ``carry_halve``: P(x ímpar)·c/2^W;
    * ``flag``: P(S ∈ [q, 2^n)) ≈ c/q (flag aproximada [S ≥ 2^n]);
    * ``cmp``: ≈ (2^{n−K} − 1)/(2q) — redução com os K bits do topo iguais;
    * ``mod_add``/``mod_dbl``/``mod_halve``: somas (união) das parcelas pertinentes;
    * ``mod_neg``: (c−1)/2^W (borrow além da janela);
    * ``mod_add_const``: pior caso sobre C — c/2^W + ``flag`` + ``cmp`` (o mesmo vale para o
      seu circuito inverso, por bijeção).
    Para ``mod_sub`` (circuito inverso de mod_add) a taxa com (x, y) uniformes é a mesma de
    ``mod_add``.  Padrões ESTRUTURADOS (docstring do módulo) podem falhar com certeza.
    No modo exato todas valem 0.
    """
    n, c, q = cfg.n, cfg.c, cfg.q
    out = dict.fromkeys(("carry_add", "carry_dbl", "carry_halve", "flag", "cmp",
                         "mod_add", "mod_dbl", "mod_halve", "mod_neg", "mod_add_const"), 0.0)
    if cfg.window is not None:
        W = cfg.window
        p_top_add = (2 * q - (1 << n)) ** 2 / (2 * q * q) if 2 * q > (1 << n) else 0.0
        p_top_dbl = (q - (1 << (n - 1))) / q
        out["carry_add"] = p_top_add * c / 2 ** W
        out["carry_dbl"] = p_top_dbl * c / 2 ** W
        out["carry_halve"] = 0.5 * c / 2 ** W
        out["flag"] = c / q
        out["mod_neg"] = (c - 1) / 2 ** W
    if cfg.K < n:
        out["cmp"] = ((1 << (n - cfg.K)) - 1) / (2 * q)
    out["mod_add"] = out["carry_add"] + out["flag"] + out["cmp"]
    out["mod_dbl"] = out["carry_dbl"] + out["flag"]
    out["mod_halve"] = out["carry_halve"] + out["flag"]
    carry_const = c / 2 ** cfg.window if cfg.window is not None else 0.0
    out["mod_add_const"] = carry_const + out["flag"] + out["cmp"]
    return out


def secp256k1_config(budget: bool = True, **kw) -> SparseConfig:
    """Configuração para p = 2^256 − 2^32 − 977.  ``budget=True``: parâmetros do artigo
    (W = 58, K = 27); ``budget=False``: modo exato (blocos de ⌈√257⌉ = 17 bits)."""
    p = 2 ** 256 - 2 ** 32 - 977
    if budget:
        kw.setdefault("window", 58)
        kw.setdefault("cmp_bits", 27)
    return SparseConfig(p, **kw)


__all__ = [
    "Cost", "SparseConfig", "secp256k1_config",
    "add_chunk", "carry_chunk", "const_add", "const_sub", "const_lt", "zero_test",
    "cost_add_chunk", "cost_carry_chunk", "cost_const_add", "cost_const_lt", "cost_zero_test",
    "cadd_hybrid", "cost_cadd_hybrid",
    "mod_add", "mod_sub", "mod_dbl", "mod_halve", "mod_neg", "mod_add_const",
    "cost_reduce", "cost_mod_add", "cost_mod_dbl", "cost_mod_neg", "cost_mod_add_const",
    "model_mod_add", "model_mod_sub", "model_mod_dbl", "model_mod_halve", "model_mod_neg",
    "model_mod_add_const", "model_mod_neg_inv", "model_mod_add_const_inv", "model_mul_add",
    "failure_estimates",
]
