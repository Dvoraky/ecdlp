"""Modelo clássico da inversão modular por *divsteps* SEM congelamento e seus parâmetros.

Fonte: Gu, Kemeny, Yelin, Lukin, arXiv:2610.22367v1 — SI II.1 ("Divsteps", pp. 11–13 do
artigo) e Apêndice A ("Exact branch recovery"); especificação local em
``docs/DIVSTEPS.md`` (§1–§4 e §8).  Este módulo é puramente clássico (sem portas): ele
define a semântica que os circuitos reversíveis devem reproduzir e calcula os parâmetros de
layout (larguras por passo, tamanho da pilha de histórico, largura do contador z).

Recorrência e convenções
------------------------
Estado ``(z, f, g, fv, gv)`` (tupla de inteiros Python, com sinal), início
``(0, p, w, 0, 1)`` com ``w ∈ [1, p)``.  Um passo (:func:`divstep`) tem dois bits de decisão:
``b = g mod 2`` e ``s = b ∧ (z ≥ 0)`` (troca):

* s = 1:          ``(−z, g, (g − f)/2, 2·gv, gv − fv)``
* s = 0, b = 1:   ``(z + 1, f, (g + f)/2, 2·fv, gv + fv)``
* s = 0, b = 0:   ``(z + 1, f, g/2, 2·fv, gv)``

**Sem congelamento**: a caminhada roda sempre ``T`` passos; depois de ``g = 0`` os passos
seguem a 3ª regra (g par).  Invariantes (Lema A.1, Prop. A.2, valem também após g = 0):
``f·gv − g·fv = p``; f, gv ímpares; fv par; ``fv·w ≡ 2^t·f (mod p)`` após t passos.  Se a
caminhada terminou (g = 0) até o passo T, então f = ±1 e ``f·fv·2^{−T} ≡ w^{−1} (mod p)``
(:func:`scale_inverse`, :func:`scale_check`).

Recuperação de (s, b) a partir do estado ATUALIZADO (:func:`decode`, Lema A.4/Teorema A.6):

1. ``s = 1 ⇔ fv' ≡ 2 (mod 4)``; s = 1 ⇒ b = 1                         → ``kind='swap'``
2. ``s = 0 e z' ≥ 1 ⇒ b = 0``                                          → ``kind='zpos'``
3. senão (nonswap com contador negativo, "ambígua"): ``j = v2(fv') ≥ 2``,
   ``q = fv'/2^j`` (ímpar) e ``b = bit_{j−1}(p·(f'·q)^{−1} mod 2^j)
   = bit_{j−1}(gv'·q^{−1} mod 2^j)``                                    → ``'decoded'`` se
   ``j < jstore`` (o circuito reverso decodifica) ou ``'stored'`` se ``j ≥ jstore`` (o
   passo direto empilha b na pilha de histórico).  ``jstore ≤ 2`` armazena todas.

A *profundidade* j de uma decisão é ``v2(fv')``: 1 numa troca (início de excursão), j ≥ 2
nas ambíguas; não definida (``None``) em ``'zpos'``.

Bits e larguras (complemento de dois)
-------------------------------------
``u[i]`` = bit i de u em complemento de dois (``(u >> i) & 1`` em Python, também para
u < 0).  Largura com sinal ``signed_width(u)`` = menor W tal que ``−2^{W−1} ≤ u < 2^{W−1}``
(0 e −1 → 1; p de 256 bits → 257).  Num campo de W qubits, bits de índice ≥ W valem o bit
de sinal (índice W − 1).

Layout simétrico por passo (docs/DIVSTEPS.md §3–§4): ``Wfg(k)`` = largura comum dos campos
f e g e ``Wv(k)`` = largura comum de fv e gv no estado ANTES do passo k (k = 0..T; k = T é o
estado final).  ``R = max_k (Wfg(k) + Wv(k))`` = largura de cada um dos dois registradores
empacotados RA = [g | fv] e RB = [f | gv].  Durante um passo a soma ``g ± f`` cabe em
``Wfg(k) + 1`` bits e ``gv ± fv`` em ``Wv(k) + 1``: +1 bit de sinal POR CAMPO, ou seja
**+4 qubits transitórios** (f, g, fv, gv estendidos; docs/DIVSTEPS.md §3), a cargo do
circuito.  O contador z ocupa ``Wz`` bits com sinal, cobrindo os estados e o valor
transitório ``z' − 1`` (o circuito faz ``z ← ¬z = −z − 1`` na troca e ``z ← z + 1`` no fim
de todo passo).  ``K`` = tamanho da pilha de histórico (nº máximo de decisões
``'stored'`` numa caminhada de T passos).  Registradores da caminhada: ``qubits_walk =
2R + K + Wz``; isso NÃO inclui os transitórios do passo (+4 de extensão de sinal, b, s,
amb, cond, flags de profundidade, d, flag [w = 0], temporários da aritmética) —
:func:`walk_qubit_budget` itemiza uma cota inferior.

Parâmetros
----------
* :func:`exact_params` — exaustivo sobre w ∈ [1, p) (p < 2^20): larguras, K, Wz exatos.
* :func:`sample_params` / :func:`explore_params` — p grande (secp256k1): três amostras
  independentes (ajuste, sintonia, teste); larguras por passo ajustadas por histograma
  conjunto com margem, (R, K, Wz) escolhidos para minimizar ``2R + K + Wz`` com falha total
  estimada ≤ alvo, e falhas por componente reportadas com cota de Clopper–Pearson.

Hipótese de entrada (modo orçamentado) e o caso w = 0
-----------------------------------------------------
As taxas de falha amostradas valem para **w UNIFORME em [1, p)**.  Elas NÃO são cotas de
pior caso: entradas de baixa entropia falham DETERMINISTICAMENTE em todos os layouts
amostrados de secp256k1 (inclusive T = 590).  Medido (``resultados/...json``,
``structured_inputs`` e ``low_entropy_scan``): w = 1, k e p − k (k ≤ 64), 2^e e 2^e ± 1,
±1/k, (p ± 1)/2 — 1750 de 1750 falham nas 12 configurações; no layout escolhido
(T = 533, jstore = 7), com 100 amostras por classe, |w| ou |p − w| ≈ 2^b falham sempre
para b ≤ 104, ≈ 70 % em b = 112, 1–3 % em b = 120 e 0 em b ≥ 128; v2(w) = e falha
0 % em e = 16, 1–2 % em e = 20–24, 11 % em 28, 34 % em 32 e 100 % em e ≥ 36.  Nessas
caminhadas f fica pequeno após a 1ª troca, z sobe a ≈ +190 nas metades de g, troca para
≈ −190 e os ≈ 190 passos seguintes de contador negativo geram ≈ 200 decisões ambíguas
profundas (w = 1: z ∈ [−193, 192] com transitório, 200 empilhamentos contra K = 32,
estouro de largura em 320 passos a partir de k = 97).  Sob w uniforme essas classes têm
probabilidade ≲ 10^{−8} (v2 ≥ 20) e ≲ 2^{−130} (magnitude), já contida na amostragem.

O caso w = 0 é a exceção relevante: o truque ``z = [w = 0]; X(w[0])`` (inplace_mul) põe a
caminhada em w = 1 em TODO ramo com w = 0 — p.ex. a 1ª adição de pontos de ``shor``
(acumulador O = (0, 0), cg = 0, X = 0).  Use :func:`zero_substitute`: uma constante w*
cuja caminhada CABE (conferida por :func:`walk_failures`) nos layouts dados, carregada por
``cx_const(z, X, w*)`` no lugar de ``X(w[0])``.  Para parâmetros exatos (exaustivos) w = 1
já cabe e w* = 1 (truque atual inalterado).  Com w* ≠ 1, D(0, a) = a·w*^{−1} e
M(0, λ) = λ·w*; no caminho geral com cg = 0 o X de b e de e é o mesmo, logo M∘D = id
(quem usar D ou M ISOLADOS com X = 0 não tem mais a identidade e deve compensar w*).
Com cg = 0 e R ≠ O, X = x2 (coordenada de R): pseudoaleatório, coberto pela taxa amostrada.

Decodificadores (ANF)
---------------------
:func:`decoder_anf` sintetiza a regra de profundidade j como polinômio booleano (soma XOR de
monômios) por tabela-verdade + transformada de Möbius.  Variáveis: ``('f', i)`` = f'[i]
(forma ``'f'``, Eq. A11 2ª forma / Eqs. 56) ou ``('gv', i)`` = gv'[i] (forma ``'gv'``,
Eq. A11 1ª forma, independente de p), e ``('q', i)`` = q[i] = fv'[j + i], com i = 1..j−1
(os bits 0 de f', gv' e q valem 1).  Monômio = tupla ordenada dessas variáveis; ``()`` é a
constante 1.  Para secp256k1 (forma 'f') as contagens de termos para j = 2..8 são
3, 3, 11, 26, 79, 268, 1092 — iguais às do artigo (p. 12) — e as regras coincidem com as
Eqs. 56a–56d (:func:`paper_decoder_secp256k1`).

Tempos medidos (Python 3.14, 1 núcleo): perfil de uma caminhada de 590 passos em 256 bits
(``_walk_profile``) ≈ 0,24 ms; ``walk(..., check=True)`` ≈ 0,8 µs/passo;
``exact_params(65521, 5)`` ≈ 0,9 s; ``decoder_anf(p, 8)`` ≈ 30 ms;
``scripts/divsteps_params.py`` (2·10^5 + 5·10^5 + 5·10^5 caminhadas) ≈ 5 min, pico ≈ 750 MB.

Resultado (secp256k1, ``resultados/divsteps_params_secp256k1.json``): T = 533, jstore = 7,
R = 292, K = 32, Wz = 7 ⇒ 2R + K + Wz = 623; falha total por caminhada (w uniforme) no
teste 14/500 000 = 2,8·10⁻⁵ (cota 95 %: 4,4·10⁻⁵).  Sem congelamento R ≈ T − 239 (fv
dobra após g = 0 nas caminhadas que terminam cedo, t_stop ≥ ≈ 494); com congelamento seria
≈ 290.  O JSON traz também ``chosen.zero_substitute`` (w* conferido em TODAS as
configurações do arquivo) e a tabela de entradas estruturadas que falham.
"""
from __future__ import annotations

import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, NamedTuple, Sequence

State = tuple[int, int, int, int, int]
Monomial = tuple[tuple[str, int], ...]

SECP256K1_P = 2**256 - 2**32 - 977
#: Cotas de pior caso de passos até g = 0 conhecidas (Wuille; Prop. A.3 do artigo).
WORST_CASE_STEPS = {SECP256K1_P: 590}

KINDS = ("swap", "zpos", "decoded", "stored")
EXACT_LIMIT = 1 << 20


# ---------------------------------------------------------------------------
# Utilidades de bits
# ---------------------------------------------------------------------------
def v2(u: int) -> int:
    """Valuação 2-ádica (nº de zeros à direita) de u ≠ 0."""
    if u == 0:
        raise ValueError("v2(0) é infinito")
    return (u & -u).bit_length() - 1


def signed_width(u: int) -> int:
    """Menor W ≥ 1 com −2^{W−1} ≤ u < 2^{W−1} (largura em complemento de dois)."""
    return (u if u >= 0 else ~u).bit_length() + 1


def range_width(lo: int, hi: int) -> int:
    """Menor largura com sinal que representa todos os inteiros de [lo, hi]."""
    return max(signed_width(lo), signed_width(hi))


def bit(u: int, i: int) -> int:
    """Bit i de u em complemento de dois (vale para u < 0)."""
    return (u >> i) & 1


# ---------------------------------------------------------------------------
# Recorrência, decodificação e caminhada
# ---------------------------------------------------------------------------
def initial_state(p: int, w: int) -> State:
    """Estado inicial (z, f, g, fv, gv) = (0, p, w, 0, 1)."""
    return (0, p, w, 0, 1)


def divstep(state: State) -> tuple[State, int, int]:
    """Um divstep (regra acima, sem congelamento).  Devolve ``(novo_estado, s, b)``."""
    z, f, g, fv, gv = state
    b = g & 1
    if b and z >= 0:
        return (-z, g, (g - f) >> 1, gv << 1, gv - fv), 1, 1
    if b:
        return (z + 1, f, (g + f) >> 1, fv << 1, gv + fv), 0, 1
    return (z + 1, f, g >> 1, fv << 1, gv), 0, 0


def undo_divstep(state_after: State, s: int, b: int) -> State:
    """Inverso de :func:`divstep` dado (s, b) (o que o passo reverso do circuito faz)."""
    z, f, g, fv, gv = state_after
    if s:
        # (−z, g, (g−f)/2, 2gv, gv−fv) ← (z, f, g, fv, gv)
        gv0 = fv >> 1
        g0 = f
        f0 = g0 - 2 * g
        return (-z, f0, g0, gv0 - gv, gv0)
    fv0 = fv >> 1
    if b:
        return (z - 1, f, 2 * g - f, fv0, gv - fv0)
    return (z - 1, f, 2 * g, fv0, gv)


def decode(state_after: State, p: int, jstore: int) -> tuple[int, int, str, int | None]:
    """Recupera a decisão do passo a partir do estado ATUALIZADO.

    Devolve ``(s, b, kind, j)``: kind ∈ {'swap', 'zpos', 'decoded', 'stored'} (regras 1–3 do
    cabeçalho); j = profundidade v2(fv') (1 em 'swap', None em 'zpos', ≥ 2 nas ambíguas).
    Em 'stored' o valor b devolvido é o verdadeiro (o circuito o obtém da pilha).
    Pré-condição: estado alcançável a partir de (0, p, w, 0, 1).
    """
    z, f, g, fv, gv = state_after
    if fv & 3 == 2:
        return 1, 1, "swap", 1
    if z >= 1:
        return 0, 0, "zpos", None
    if fv == 0:
        raise ValueError("estado inalcançável: nonswap com z' ≤ 0 e fv' = 0")
    j = v2(fv)
    m = 1 << j
    q = fv >> j
    b = ((p * pow(f * q % m, -1, m)) % m) >> (j - 1) & 1
    return 0, b, ("decoded" if j < jstore else "stored"), j


class StepRecord(NamedTuple):
    """Registro de um passo k da caminhada (estados antes/depois, decisão e sua recuperação)."""
    k: int
    before: State
    after: State
    s: int
    b: int
    kind: str
    j: int | None


def walk(p: int, w: int, T: int, jstore: int, check: bool = True) -> list[StepRecord]:
    """Caminhada de T passos fixos (sem congelamento) a partir de (0, p, w, 0, 1).

    Devolve um :class:`StepRecord` por passo (k = 0..T−1).  Com ``check=True`` confere, em
    todo passo, que :func:`decode` recupera (s, b) e que :func:`undo_divstep` restaura o
    estado anterior (``AssertionError`` caso contrário).  Memória O(T) estados.
    """
    st = initial_state(p, w)
    rec: list[StepRecord] = []
    for k in range(T):
        new, s, b = divstep(st)
        sd, bd, kind, j = decode(new, p, jstore)
        if check:
            if (sd, bd) != (s, b):
                raise AssertionError(f"decodificação errada p={p} w={w} passo {k}: "
                                     f"{(s, b)} vs {(sd, bd)} kind={kind} j={j}")
            if undo_divstep(new, s, b) != st:
                raise AssertionError(f"undo_divstep errado p={p} w={w} passo {k}")
        rec.append(StepRecord(k, st, new, s, b, kind, j))
        st = new
    return rec


def final_state(p: int, w: int, T: int) -> State:
    """Estado após T passos (sem registros)."""
    st = initial_state(p, w)
    for _ in range(T):
        st = divstep(st)[0]
    return st


def stop_time(p: int, w: int, limit: int | None = None) -> int:
    """Nº de passos até g = 0 (0 se w = 0); −1 se não terminar em ``limit`` passos."""
    z, f, g, fv, gv = initial_state(p, w)
    k = 0
    while g != 0:
        if limit is not None and k >= limit:
            return -1
        if g & 1:
            if z >= 0:
                z, f, g = -z, g, (g - f) >> 1
            else:
                z, g = z + 1, (g + f) >> 1
        else:
            z, g = z + 1, g >> 1
        k += 1
    return k


@lru_cache(maxsize=None)
def t_max(p: int) -> int:
    """Máximo de passos até g = 0 sobre w ∈ [1, p).

    Exaustivo para p < 2^20 (em cache); para secp256k1 usa a cota de Wuille (590, Prop. A.3).
    Outros p grandes: ``ValueError`` (passe T explicitamente).
    """
    if p in WORST_CASE_STEPS:
        return WORST_CASE_STEPS[p]
    if p >= EXACT_LIMIT:
        raise ValueError("t_max exaustivo só para p < 2^20; informe T")
    return max(stop_time(p, w) for w in range(1, p))


def scale_inverse(p: int, state: State, T: int) -> int:
    """``f·fv·2^{−T} mod p`` — igual a w^{−1} se a caminhada terminou (g = 0) em ≤ T passos."""
    z, f, g, fv, gv = state
    return f * fv * pow(2, -T, p) % p


def scale_check(p: int, w: int, state: State, T: int) -> bool:
    """Identidade de escala ``f·fv·2^{−T}·w ≡ 1 (mod p)`` (e g = 0, f = ±1, gv = f·p)."""
    z, f, g, fv, gv = state
    return g == 0 and f in (1, -1) and gv == f * p and scale_inverse(p, state, T) * w % p == 1


def state_widths(state: State) -> tuple[int, int]:
    """``(max(sw(f), sw(g)), max(sw(fv), sw(gv)))`` do estado."""
    z, f, g, fv, gv = state
    return max(signed_width(f), signed_width(g)), max(signed_width(fv), signed_width(gv))


def _walk_profile(p: int, w: int, T: int):
    """Laço rápido (sem tuplas de estado) usado por exact_params e pela amostragem.

    Devolve ``(sfg, sv, zs, jd, tstop)``: ``sfg[k], sv[k], zs[k]`` (listas de T+1) = larguras
    max(sw(f), sw(g)), max(sw(fv), sw(gv)) e z no estado k (antes do passo k; k = T final);
    ``jd`` (bytearray de T) = profundidade da decisão do passo k: 0 em 'zpos', 1 em troca,
    j ≥ 2 (saturado em 255) nas ambíguas; ``tstop`` = nº de passos até g = 0 (0 se w = 0,
    −1 se não terminou em T passos).
    """
    z = 0
    f = p
    g = w
    fv = 0
    gv = 1
    sfg = [0] * (T + 1)
    sv = [0] * (T + 1)
    zs = [0] * (T + 1)
    jd = bytearray(T)
    tstop = 0 if g == 0 else -1
    for k in range(T):
        a = f if f >= 0 else ~f
        c = g if g >= 0 else ~g
        sfg[k] = (a | c).bit_length() + 1
        a = fv if fv >= 0 else ~fv
        c = gv if gv >= 0 else ~gv
        sv[k] = (a | c).bit_length() + 1
        zs[k] = z
        if g & 1:
            if z >= 0:
                z = -z
                f, g, fv, gv = g, (g - f) >> 1, gv << 1, gv - fv
                jd[k] = 1
            else:
                z += 1
                g = (g + f) >> 1
                gv += fv
                fv <<= 1
                j = (fv & -fv).bit_length() - 1
                jd[k] = j if j < 255 else 255
        else:
            z += 1
            g >>= 1
            fv <<= 1
            if z <= 0:
                j = (fv & -fv).bit_length() - 1
                jd[k] = j if j < 255 else 255
        if tstop < 0 and g == 0:
            tstop = k + 1
    a = f if f >= 0 else ~f
    c = g if g >= 0 else ~g
    sfg[T] = (a | c).bit_length() + 1
    a = fv if fv >= 0 else ~fv
    c = gv if gv >= 0 else ~gv
    sv[T] = (a | c).bit_length() + 1
    zs[T] = z
    return sfg, sv, zs, jd, tstop


def z_range(zs: Sequence[int]) -> tuple[int, int]:
    """Faixa [lo, hi] que o registrador z assume: estados zs[0..T] e transitórios zs[k]−1, k ≥ 1."""
    lo = min(0, min(zs[1:]) - 1) if len(zs) > 1 else 0
    return lo, max(zs)


# ---------------------------------------------------------------------------
# Decodificadores de ramo: regra direta, tabela-verdade, ANF
# ---------------------------------------------------------------------------
_FORMS = ("f", "gv")


def decoder_rule(p: int, j: int, u: int, q: int, form: str = "f") -> int:
    """Regra direta (Teorema A.6) da decisão ambígua de profundidade j ≥ 2.

    ``form='f'``: u = f' e ``b = bit_{j−1}(p·(u·q)^{−1} mod 2^j)``;
    ``form='gv'``: u = gv' e ``b = bit_{j−1}(u·q^{−1} mod 2^j)`` (não depende de p).
    Só os resíduos de u e q mod 2^j importam (ambos ímpares).
    """
    if j < 2:
        raise ValueError("profundidade ambígua começa em j = 2")
    m = 1 << j
    if form == "f":
        val = p * pow(u * q % m, -1, m) % m
    elif form == "gv":
        val = u * pow(q, -1, m) % m
    else:
        raise ValueError(f"forma desconhecida: {form!r}")
    return (val >> (j - 1)) & 1


def decoder_variables(j: int, form: str = "f") -> list[tuple[str, int]]:
    """Variáveis da regra de profundidade j, na ordem dos bits do índice da tabela-verdade:
    índice v = i − 1 ↔ (u, i) e v = (j − 1) + (i − 1) ↔ ('q', i), i = 1..j−1, u = form."""
    if form not in _FORMS:
        raise ValueError(f"forma desconhecida: {form!r}")
    return [(form, i) for i in range(1, j)] + [("q", i) for i in range(1, j)]


def decoder_truth_table(p: int, j: int, form: str = "f") -> bytearray:
    """Tabela-verdade da regra de profundidade j sobre 2(j−1) variáveis.

    Entrada x ∈ [0, 2^{2(j−1)}): u = 1 + 2·(x mod 2^{j−1}) e q = 1 + 2·(x >> (j−1))
    (ou seja, bit v de x = variável v de :func:`decoder_variables`).
    """
    if j < 2:
        raise ValueError("profundidade ambígua começa em j = 2")
    if form not in _FORMS:
        raise ValueError(f"forma desconhecida: {form!r}")
    h = j - 1
    m = 1 << j
    lowmask = (1 << h) - 1
    tt = bytearray(1 << (2 * h))
    for x in range(len(tt)):
        u = 1 | ((x & lowmask) << 1)
        q = 1 | ((x >> h) << 1)
        if form == "f":
            val = p * pow(u * q % m, -1, m) % m
        elif form == "gv":
            val = u * pow(q, -1, m) % m
        else:
            raise ValueError(f"forma desconhecida: {form!r}")
        tt[x] = (val >> h) & 1
    return tt


def mobius(table: Sequence[int]) -> bytearray:
    """Transformada de Möbius sobre GF(2) (involução): tabela-verdade ↔ coeficientes ANF."""
    a = bytearray(table)
    n = len(a)
    step = 1
    while step < n:
        for base in range(0, n, 2 * step):
            for x in range(base + step, base + 2 * step):
                a[x] ^= a[x - step]
        step <<= 1
    return a


def _mask_to_monomial(mask: int, j: int, form: str) -> Monomial:
    names = decoder_variables(j, form)
    return tuple(names[v] for v in range(len(names)) if mask >> v & 1)


def _monomial_to_mask(mono: Monomial, j: int, form: str) -> int:
    index = {v: i for i, v in enumerate(decoder_variables(j, form))}
    m = 0
    for var in mono:
        m |= 1 << index[var]
    return m


@lru_cache(maxsize=None)
def _decoder_anf_cached(p: int, j: int, form: str) -> tuple[Monomial, ...]:
    coef = mobius(decoder_truth_table(p, j, form))
    masks = [x for x in range(len(coef)) if coef[x]]
    masks.sort(key=lambda m: (bin(m).count("1"), m))
    return tuple(_mask_to_monomial(m, j, form) for m in masks)


def decoder_anf(p: int, j: int, form: str = "f") -> list[Monomial]:
    """Monômios (ANF) da regra de profundidade j ≥ 2: ``b = ⊕_{m} ∏_{v∈m} v``.

    Variáveis ``(form, i)`` = u[i] (u = f' na forma 'f', gv' na forma 'gv') e ``('q', i)`` =
    q[i] = fv'[j + i], i = 1..j−1; ``()`` = constante 1.  Ordem: grau, depois índice.
    Sintetizada por tabela-verdade (:func:`decoder_truth_table`) + :func:`mobius`.
    """
    return list(_decoder_anf_cached(p, j, form))


def anf_term_count(monomials: Sequence[Monomial]) -> int:
    """Nº de termos (monômios, incluindo a constante) da ANF."""
    return len(monomials)


def anf_eval(monomials: Iterable[Monomial], u: int, q: int) -> int:
    """Avalia a ANF lendo u[i] = bit i de u (f' ou gv', conforme a forma) e q[i] = bit i de q."""
    acc = 0
    for mono in monomials:
        t = 1
        for name, i in mono:
            src = q if name == "q" else u
            if not (src >> i) & 1:
                t = 0
                break
        acc ^= t
    return acc


def anf_truth_table(monomials: Iterable[Monomial], j: int, form: str = "f") -> bytearray:
    """Tabela-verdade (mesma indexação de :func:`decoder_truth_table`) gerada pela ANF."""
    coef = bytearray(1 << (2 * (j - 1)))
    for mono in monomials:
        coef[_monomial_to_mask(mono, j, form)] ^= 1
    return mobius(coef)


def decoder_inputs(state_after: State, form: str = "f") -> tuple[int, int, int]:
    """``(j, u, q)`` lidos de um estado atualizado ambíguo: j = v2(fv'), q = fv'/2^j,
    u = f' (forma 'f') ou gv' (forma 'gv').  Bits do circuito: u[i] = campo u[i] e
    q[i] = campo fv[j + i] (com extensão de sinal acima da largura do campo)."""
    z, f, g, fv, gv = state_after
    j = v2(fv)
    return j, (f if form == "f" else gv), fv >> j


def paper_decoder_secp256k1(j: int, f: int, q: int) -> int:
    """Eqs. 56a–56d do artigo (p de secp256k1), com fi = f'[i] e qi = q[i]; j ∈ {2,3,4,5}."""
    f1, f2, f3, f4 = (bit(f, i) for i in (1, 2, 3, 4))
    q1, q2, q3, q4 = (bit(q, i) for i in (1, 2, 3, 4))
    if j == 2:
        return 1 ^ f1 ^ q1
    if j == 3:
        return 1 ^ f2 ^ q2
    if j == 4:
        return 1 ^ f1 ^ f2 ^ f3 ^ q1 ^ q2 ^ q3 ^ ((f1 ^ f2) & (q1 ^ q2))
    if j == 5:
        mf = (f1 & f2) ^ (f1 & f3) ^ (f2 & f3)
        mq = (q1 & q2) ^ (q1 & q3) ^ (q2 & q3)
        return (f3 ^ f4 ^ q3 ^ q4 ^ mf ^ mq ^ (f1 & q1) ^ (f2 & q3) ^ (f3 & q2) ^ (f3 & q3)
                ^ (mf & (q1 ^ q2)) ^ ((f1 ^ f2) & mq))
    raise ValueError("o artigo dá as Eqs. 56a–56d só para j = 2..5")


def decoder_term_counts(p: int, jmax: int, form: str = "f") -> dict[int, int]:
    """{j: nº de termos da ANF} para j = 2..jmax."""
    return {j: anf_term_count(decoder_anf(p, j, form)) for j in range(2, jmax + 1)}


def decoder_cost_proxy(p: int, jstore: int) -> dict:
    """Proxy de custo dos decodificadores de um passo reverso com corte jstore.

    Para cada j = 2..jstore−1 escolhe a forma ('f' ou 'gv') com menos termos não constantes;
    devolve ``{'per_depth': {j: (forma, termos)}, 'nonconst_terms': soma}`` — cada termo que
    lê bits custa ≥ 1 Toffoli (condicionado à flag de profundidade; ver artigo p. 12).
    """
    per = {}
    tot = 0
    for j in range(2, jstore):
        best = None
        for form in _FORMS:
            mons = decoder_anf(p, j, form)
            nc = sum(1 for m in mons if m)
            if best is None or nc < best[1]:
                best = (form, nc)
        per[j] = best
        tot += best[1]
    return {"per_depth": per, "nonconst_terms": tot}


# ---------------------------------------------------------------------------
# Parâmetros exatos (exaustivos)
# ---------------------------------------------------------------------------
def _store_threshold(jstore: int) -> int:
    return max(jstore, 2)


def exact_params(p: int, jstore: int, T: int | None = None) -> dict:
    """Parâmetros EXATOS por enumeração de todo w ∈ [1, p) (p ímpar < 2^20).

    ``T`` padrão = :func:`t_max` (todas as caminhadas terminam).  Devolve dict serializável
    (JSON) com:

    * ``Wfg``, ``Wv`` (listas de T+1): larguras máximas com sinal no estado antes do passo k;
    * ``R`` = max_k(Wfg+Wv) e ``k_R`` (um passo onde é atingido);
    * ``zlo``, ``zhi``, ``Wz``: faixa de z (inclui transitórios z'−1) e largura com sinal;
    * ``K``: máximo real de decisões empilhadas ('stored') numa caminhada; ``push_hist``;
    * ``kind_counts`` (total de passos por tipo), ``depth_hist`` (ambíguas por j), ``j_max``;
    * ``nonterminating`` (nº de w com g ≠ 0 após T passos; 0 se T ≥ t_max) e
      ``qubits_walk`` = 2R + K + Wz.

    Custo: (p−1)·T passos em Python puro (p = 65521: ≈ 0,9 s; p ≈ 2^20: ≈ 17 s).
    """
    if p >= EXACT_LIMIT or p < 3 or p % 2 == 0:
        raise ValueError("exact_params exige p ímpar, 3 ≤ p < 2^20")
    tm = t_max(p)
    if T is None:
        T = tm
    thr = _store_threshold(jstore)
    below = bytes(range(thr))
    wfg = [0] * (T + 1)
    wv = [0] * (T + 1)
    zlo = zhi = 0
    K = 0
    kcap = [-1] * T                                  # máx. de P_k nos passos com push
    push_hist: Counter = Counter()
    depth_hist: Counter = Counter()
    nonterm = 0
    for w in range(1, p):
        sfg, sv, zs, jd, ts = _walk_profile(p, w, T)
        pk = 0
        for k in range(T):
            if jd[k] >= thr:
                if pk > kcap[k]:
                    kcap[k] = pk
                pk += 1
        wfg = list(map(max, wfg, sfg))
        wv = list(map(max, wv, sv))
        lo, hi = z_range(zs)
        zlo = min(zlo, lo)
        zhi = max(zhi, hi)
        depth_hist.update(jd)
        pushes = len(jd.translate(None, below))      # nº de passos com j ≥ limiar
        push_hist[pushes] += 1
        K = max(K, pushes)
        if ts < 0:
            nonterm += 1
    sums = [a + b for a, b in zip(wfg, wv)]
    R = max(sums)
    Wz = range_width(zlo, zhi)
    amb = {j: c for j, c in depth_hist.items() if j >= 2}
    kind_counts = {
        "zpos": depth_hist[0],
        "swap": depth_hist[1],
        "decoded": sum(c for j, c in amb.items() if j < thr),
        "stored": sum(c for j, c in amb.items() if j >= thr),
    }
    return {
        "mode": "exact",
        "p": p,
        "n": p.bit_length(),
        "jstore": jstore,
        "T": T,
        "t_max": tm,
        "num_walks": p - 1,
        "nonterminating": nonterm,
        "Wfg": wfg,
        "Wv": wv,
        "R": R,
        "k_R": sums.index(R),
        "zlo": zlo,
        "zhi": zhi,
        "Wz": Wz,
        "K": K,
        "Kcap": [min(max(c, 0), max(K - 1, 0)) for c in kcap],
        "push_hist": {str(k): v for k, v in sorted(push_hist.items())},
        "kind_counts": kind_counts,
        "depth_hist": {str(j): c for j, c in sorted(amb.items())},
        "j_max": max(amb) if amb else 0,
        "qubits_walk": 2 * R + K + Wz,
    }


# ---------------------------------------------------------------------------
# Uma entrada contra um layout; substituto do caso w = 0; entradas estruturadas
# ---------------------------------------------------------------------------
FAILURE_MODES = ("nonterminating", "width", "stack", "z")


def walk_failures(p: int, w: int, cfg: dict) -> list[str]:
    """Modos de falha da caminhada de ``w ∈ [1, p)`` no layout ``cfg`` (lista vazia ⇒ cabe).

    ``cfg``: dict com ``T``, ``jstore``, ``Wfg``, ``Wv`` (listas de T+1), ``K``, ``Wz`` —
    p.ex. a saída de :func:`exact_params`, uma entrada de ``explore_params(...)['configs']``
    ou ``['chosen']`` do JSON.  Modos (subconjunto ordenado de :data:`FAILURE_MODES`, mesmas
    definições da amostragem): ``'nonterminating'`` (g ≠ 0 após T passos), ``'width'``
    (algum estado k = 0..T com sw(f|g) > Wfg[k] ou sw(fv|gv) > Wv[k]), ``'stack'`` (mais de
    K decisões 'stored'), ``'z'`` (faixa de z com transitórios, :func:`z_range`, fora de
    Wz bits com sinal).  Determinístico; ≈ 0,3 ms para T = 533 em 256 bits.
    """
    if not 1 <= w < p:
        raise ValueError("w deve estar em [1, p)")
    return _profile_failures(_walk_profile(p, w, int(cfg["T"])), cfg)


def _profile_failures(prof, cfg: dict) -> list[str]:
    """:func:`walk_failures` a partir de um perfil de :func:`_walk_profile` com T' ≥ T passos
    (o perfil é truncado em T: estados 0..T, decisões 0..T−1)."""
    sfg, sv, zs, jd, ts = prof
    T = int(cfg["T"])
    Wfg, Wv = cfg["Wfg"], cfg["Wv"]
    if len(Wfg) != T + 1 or len(Wv) != T + 1:
        raise ValueError("Wfg e Wv devem ter T + 1 entradas")
    if len(sfg) < T + 1:
        raise ValueError("perfil mais curto que T")
    K, Wz = int(cfg["K"]), int(cfg["Wz"])
    out = []
    if ts < 0 or ts > T:
        out.append("nonterminating")
    if any(a > int(A) or b > int(B) for a, b, A, B in zip(sfg[:T + 1], sv[:T + 1], Wfg, Wv)):
        out.append("width")
    thr = _store_threshold(int(cfg["jstore"]))
    if sum(1 for j in jd[:T] if j >= thr) > K:
        out.append("stack")
    elif cfg.get("Kcap"):                             # capacidade por passo (deslocamentos)
        cap = cfg["Kcap"]
        pk = 0
        for k in range(T):
            if jd[k] >= thr:
                if pk > int(cap[k]):
                    out.append("stack")
                    break
                pk += 1
    lo, hi = z_range(zs[:T + 1])
    if lo < -(1 << (Wz - 1)) or hi > (1 << (Wz - 1)) - 1:
        out.append("z")
    return out


def audit_inputs(p: int, cfgs: Sequence[dict], inputs: dict[str, int],
                 max_examples: int = 8) -> list[dict]:
    """Confere cada entrada nomeada contra cada layout (um perfil por w, T = máx. dos T).

    Devolve, por layout (mesma ordem de ``cfgs``): ``{'T', 'jstore', 'N', 'failures',
    'by_mode': {modo: contagem}, 'examples': [[nome, [modos]], ...]}``.
    """
    Tm = max(int(c["T"]) for c in cfgs)
    res = [{"T": int(c["T"]), "jstore": int(c["jstore"]), "N": 0, "failures": 0,
            "by_mode": {m: 0 for m in FAILURE_MODES}, "examples": []} for c in cfgs]
    for name, w in inputs.items():
        prof = _walk_profile(p, w, Tm)
        for c, r in zip(cfgs, res):
            modes = _profile_failures(prof, c)
            r["N"] += 1
            if modes:
                r["failures"] += 1
                for m in modes:
                    r["by_mode"][m] += 1
                if len(r["examples"]) < max_examples:
                    r["examples"].append([name, modes])
    return res


def zero_substitute(p: int, cfgs: dict | Sequence[dict], seed: int = 0,
                    max_tries: int = 10_000) -> int:
    """Constante ``w* ∈ [1, p)`` para o ramo w = 0 cuja caminhada cabe em TODOS os ``cfgs``.

    Uso no circuito (D e M; docs/DIVSTEPS.md §5): ``z ← [w = 0]``; ``cx_const(z, X, w*)``
    (CX de z em cada bit 1 de w*; 0 Toffoli) no lugar de ``X(w[0])``; ... ; desfaz com o
    mesmo ``cx_const`` antes de descomputar z.  Devolve 1 quando w = 1 já cabe em todos os
    layouts (sempre o caso de :func:`exact_params`, que é exaustivo em [1, p)) — o truque
    atual fica inalterado e D(0, a) = a.  Senão (layouts AMOSTRADOS: w = 1 falha
    deterministicamente, ver cabeçalho) devolve o 1º candidato uniforme de
    ``random.Random(seed)`` que cabe — exato, não probabilístico, pois w* é constante.  Com
    w* ≠ 1: D(0, a) = a·w*^{−1} e M(0, λ) = λ·w*, logo M∘D = id quando X é o mesmo nos dois
    (caminho geral com cg = 0).  ``ValueError`` se nada couber em ``max_tries`` candidatos.
    """
    if isinstance(cfgs, dict):
        cfgs = [cfgs]
    cfgs = list(cfgs)
    if not cfgs:
        raise ValueError("informe ao menos um layout")

    Tm = max(int(c["T"]) for c in cfgs)

    def fits(w):
        prof = _walk_profile(p, w, Tm)
        return all(not _profile_failures(prof, c) for c in cfgs)

    if fits(1):
        return 1
    rng = random.Random(seed)
    for _ in range(max_tries):
        w = rng.randrange(2, p)
        if fits(w):
            return w
    raise ValueError(f"nenhum w* cabe nos layouts em {max_tries} tentativas")


def structured_inputs(p: int, kmax: int = 64) -> dict[str, int]:
    """Entradas de baixa entropia (nome → w ∈ [1, p)) para auditar a hipótese de w uniforme.

    k e p − k (k = 1..kmax), 2^e − 1, 2^e, 2^e + 1 e p − (2^e ± 1, 2^e) (e < n), 1/k e −1/k
    (k = 2..kmax), (p ± 1)/2.  Valores repetidos ficam com o 1º nome.
    """
    out: dict[str, int] = {}

    def add(name, v):
        v %= p
        if v and v not in out.values():
            out[name] = v

    for k in range(1, kmax + 1):
        add(f"{k}", k)
        add(f"p-{k}", p - k)
    for e in range(p.bit_length()):
        for d in (-1, 0, 1):
            add(f"2^{e}{d:+d}", (1 << e) + d)
            add(f"p-(2^{e}{d:+d})", p - (1 << e) - d)
    for k in range(2, kmax + 1):
        add(f"1/{k}", pow(k, -1, p))
        add(f"-1/{k}", -pow(k, -1, p))
    add("(p-1)/2", (p - 1) // 2)
    add("(p+1)/2", (p + 1) // 2)
    return out


def walk_qubit_budget(cfg: dict) -> dict:
    """Orçamento itemizado de qubits da caminhada: COTA INFERIOR do pico do circuito.

    * ``registers`` = 2R + K + Wz (RA, RB, pilha, z) = ``qubits_walk``;
    * ``sign_extension`` = 4: +1 bit de sinal em f, g, fv e gv durante a soma (§3);
    * ``decision`` = 2 (b, s); ``amb_cond`` = 2 (amb, cond);
    * ``depth_flags`` = max(jstore − 2, 0) (flags j = 2..jstore−1 do passo reverso);
    * ``decoder_out`` = 1 (d); ``zero_flag`` = 1 ([w = 0]).

    NÃO inclui temporários da aritmética (carry do somador, ANDs dos monômios da ANF,
    comparações) nem o 2º operando (n qubits) de D/M.  O valor real é
    ``pool.num_created`` + registradores do circuito.
    """
    R, K, Wz, js = int(cfg["R"]), int(cfg["K"]), int(cfg["Wz"]), int(cfg["jstore"])
    items = {"registers": 2 * R + K + Wz, "sign_extension": 4, "decision": 2, "amb_cond": 2,
             "depth_flags": max(js - 2, 0), "decoder_out": 1, "zero_flag": 1}
    items["total_lower_bound"] = sum(items.values())
    return items


# ---------------------------------------------------------------------------
# Estatística: cotas de Clopper–Pearson
# ---------------------------------------------------------------------------
def _binom_cdf(k: int, n: int, q: float) -> float:
    if q <= 0.0:
        return 1.0
    if q >= 1.0:
        return 1.0 if k >= n else 0.0
    lq, l1q = math.log(q), math.log1p(-q)
    lg_n = math.lgamma(n + 1)
    tot = 0.0
    for i in range(0, min(k, n) + 1):
        tot += math.exp(lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lq + (n - i) * l1q)
    return min(tot, 1.0)


def binom_upper(k: int, n: int, conf: float = 0.95) -> float:
    """Cota superior unilateral de Clopper–Pearson (nível ``conf``) para k sucessos em n.

    k = 0 ⇒ 1 − (1 − conf)^{1/n} ≈ 3/n (conf = 0,95).
    """
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (1.0 - conf) ** (1.0 / n)
    alpha = 1.0 - conf
    lo, hi = k / n, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return hi


def binom_lower(k: int, n: int, conf: float = 0.95) -> float:
    """Cota inferior unilateral de Clopper–Pearson (0 se k = 0)."""
    if k <= 0 or n <= 0:
        return 0.0
    alpha = 1.0 - conf
    lo, hi = 0.0, k / n
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        # P(X ≥ k | mid) = 1 − cdf(k−1)
        if 1.0 - _binom_cdf(k - 1, n, mid) < alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return lo


def rate_report(k: int, n: int, conf: float = 0.95) -> dict:
    """``{'count', 'N', 'rate', 'lower', 'upper'}``: estimativa pontual e cotas unilaterais de
    Clopper–Pearson (cada uma no nível ``conf``; juntas formam um IC de nível 2·conf − 1)."""
    return {"count": int(k), "N": int(n), "rate": k / n if n else float("nan"),
            "lower": binom_lower(k, n, conf), "upper": binom_upper(k, n, conf)}


# ---------------------------------------------------------------------------
# Amostragem (p grande)
# ---------------------------------------------------------------------------
def _np():
    import numpy as np  # import tardio: o modelo exato não precisa de numpy
    return np


def _profiles_chunk(p: int, ws: Sequence[int], T: int):
    """Perfis de várias caminhadas em arrays numpy: (TS, SFG, SV, Z, JD)."""
    np = _np()
    n = len(ws)
    SFG = np.empty((n, T + 1), np.uint16)
    SV = np.empty((n, T + 1), np.uint16)
    Z = np.empty((n, T + 1), np.int16)
    JD = np.empty((n, T), np.uint8)
    TS = np.empty(n, np.int32)
    for i, w in enumerate(ws):
        sfg, sv, zs, jd, ts = _walk_profile(p, w, T)
        SFG[i] = sfg
        SV[i] = sv
        Z[i] = zs
        JD[i] = np.frombuffer(bytes(jd), np.uint8)
        TS[i] = ts
    return TS, SFG, SV, Z, JD


def _iter_chunks(p: int, N: int, seed: int, T: int, chunk: int):
    """Gera blocos de perfis para N valores w uniformes em [1, p) (``random.Random(seed)``)."""
    rng = random.Random(seed)
    done = 0
    while done < N:
        m = min(chunk, N - done)
        ws = [rng.randrange(1, p) for _ in range(m)]
        yield _profiles_chunk(p, ws, T)
        done += m


@dataclass
class _Summaries:
    """Resumo por caminhada (sintonia/teste): tudo o que a falha precisa, sem perfis."""
    tstop: object                     # (N,) int32; −1 = não terminou em T_max passos
    zlo: dict                         # T -> (N,) int16 (inclui transitórios z'−1)
    zhi: dict                         # T -> (N,) int16
    pushes: dict                      # (T, js) -> (N,) uint16
    wfail: dict                       # T -> (N, m) bool: [i] = falha de largura no layout i
    first_fail: dict                  # T -> (N, m) int16: 1º passo k com estouro (−1: nenhum)
    capfail: dict = None              # (T, js) -> (N,) bool: P_k > Kcap[k] num empilhamento


def _push_prefix(JD, thr):
    """(empilha, P) para um limiar: empilha[i, k] = decisão do passo k vai à pilha e
    P[i, k] = nº de empilhamentos ANTES do passo k (int16)."""
    np = _np()
    pu = JD >= thr
    P = np.cumsum(pu, axis=1, dtype=np.int16)
    P = np.concatenate([np.zeros((len(JD), 1), np.int16), P[:, :-1]], axis=1)
    return pu, P


def _summarize(p, N, seed, T_max, Ts, jstores, layouts, chunk, caps=None) -> _Summaries:
    """Percorre N caminhadas em blocos e guarda só os resumos por caminhada.

    Falha de largura: só as colunas (passos) em que o máximo do bloco excede a menor largura
    entre os layouts precisam de comparação detalhada (as demais não têm estouro no bloco).
    ``wfail[T]`` é uma matriz booleana (N, nº de layouts) — sem limite no nº de layouts.
    """
    np = _np()
    thrs = sorted({_store_threshold(js) for js in jstores})
    parts = {"ts": [], "zlo": {T: [] for T in Ts}, "zhi": {T: [] for T in Ts},
             "pu": {(T, js): [] for T in Ts for js in jstores},
             "wf": {T: [] for T in Ts}, "ff": {T: [] for T in Ts},
             "cf": {key: [] for key in (caps or {})}}
    lay = {}
    for T in Ts:
        L = layouts.get(T, [])
        if L:
            Lfg = np.stack([np.asarray(x[0], np.int64) for x in L])
            Lv = np.stack([np.asarray(x[1], np.int64) for x in L])
            lay[T] = (Lfg, Lv, Lfg.min(axis=0), Lv.min(axis=0))
    for TS, SFG, SV, Z, JD in _iter_chunks(p, N, seed, T_max, chunk):
        n = len(TS)
        parts["ts"].append(TS)
        zmin1 = np.minimum.accumulate(Z[:, 1:], axis=1)       # mínimo de z_1..z_k
        zmax_acc = np.maximum.accumulate(Z, axis=1)
        cums = {thr: np.cumsum(JD >= thr, axis=1, dtype=np.int32) for thr in thrs}
        for (T, js), cap in (caps or {}).items():
            pu, Pk = _push_prefix(JD[:, :T], _store_threshold(js))
            parts["cf"][(T, js)].append((pu & (Pk > np.asarray(cap)[None, :T])).any(axis=1))
        for T in Ts:
            if T >= 1:
                lo = np.minimum(zmin1[:, T - 1].astype(np.int32) - 1, 0)
            else:
                lo = np.zeros(n, np.int32)
            parts["zlo"][T].append(lo.astype(np.int16))
            parts["zhi"][T].append(zmax_acc[:, T].astype(np.int16))
            for js in jstores:
                c = cums[_store_threshold(js)]
                parts["pu"][(T, js)].append(
                    (c[:, T - 1] if T >= 1 else np.zeros(n, np.int32)).astype(np.uint16))
            if T not in lay:
                parts["wf"][T].append(np.zeros((n, 0), bool))
                parts["ff"][T].append(np.full((n, 0), -1, np.int16))
                continue
            Lfg, Lv, mfg, mv = lay[T]
            m = len(Lfg)
            a = SFG[:, :T + 1]
            b = SV[:, :T + 1]
            cols = np.nonzero((a.max(axis=0) > mfg) | (b.max(axis=0) > mv))[0]
            mask = np.zeros((n, m), bool)
            ff = np.full((n, m), -1, np.int16)
            if len(cols):
                sa = a[:, cols].astype(np.int64)
                sb = b[:, cols].astype(np.int64)
                for i in range(m):
                    badm = (sa > Lfg[i, cols][None, :]) | (sb > Lv[i, cols][None, :])
                    bad = badm.any(axis=1)
                    mask[:, i] = bad
                    ff[bad, i] = cols[badm[bad].argmax(axis=1)]
            parts["wf"][T].append(mask)
            parts["ff"][T].append(ff)
    cat = np.concatenate
    return _Summaries(
        tstop=cat(parts["ts"]),
        zlo={T: cat(v) for T, v in parts["zlo"].items()},
        zhi={T: cat(v) for T, v in parts["zhi"].items()},
        pushes={k: cat(v) for k, v in parts["pu"].items()},
        wfail={T: cat(v) for T, v in parts["wf"].items()},
        first_fail={T: cat(v) for T, v in parts["ff"].items()},
        capfail={k: cat(v) for k, v in parts["cf"].items()},
    )


def _fit_layouts(SFG, SV, TS, T: int, R_list: Sequence[int], margin: int | None,
                 cap_fg: int) -> dict:
    """Layouts por passo (Wfg, Wv) para cada R da lista, ajustados no conjunto de ajuste.

    Só entram caminhadas que terminam em ≤ T passos (as demais falham de qualquer modo).
    Para cada passo k e cada R, a divisão R = A + B minimiza o nº de caminhadas de ajuste com
    sw(f|g) > A ou sw(fv|gv) > B (histograma conjunto); entre as divisões ótimas escolhe a
    mais próxima da folga balanceada (a folga vira margem dos dois campos).  Depois aplica as
    cotas determinísticas (falha zero): Wfg(k) ≤ ``cap_fg`` = sw(p) (max(|f|,|g|) nunca cresce
    e começa em p) e Wv(k) ≤ k + 2 (max(|fv|,|gv|) ≤ 2^k); com ``margin`` inteiro, cada campo
    é ainda limitado a (máximo observado + margin) — menos Toffolis, mais risco.
    """
    np = _np()
    idx = np.nonzero((TS >= 0) & (TS <= T))[0]
    n_ok = len(idx)
    R_list = [R for R in R_list if R >= 2]
    out = {R: (np.zeros(T + 1, np.int64), np.zeros(T + 1, np.int64)) for R in R_list}
    exceed_fit = {R: np.zeros(T + 1, np.int64) for R in R_list}
    for k in range(T + 1):
        a = SFG[idx, k].astype(np.int64)
        b = SV[idx, k].astype(np.int64)
        amax = int(a.max())
        bmax = int(b.max())
        H = np.bincount(a * (bmax + 1) + b, minlength=(amax + 1) * (bmax + 1))
        C = H.reshape(amax + 1, bmax + 1).cumsum(axis=0).cumsum(axis=1)
        for R in R_list:
            A = np.arange(1, R)                     # larguras ≥ 1 para os dois campos
            B = R - A
            e = n_ok - C[np.minimum(A, amax), np.minimum(B, bmax)]
            emin = int(e.min())
            cand = A[e == emin]
            a_bal = amax + (R - amax - bmax) // 2
            Ak = int(cand[np.argmin(np.abs(cand - a_bal))])
            Bk = R - Ak
            Ak = min(Ak, cap_fg)
            Bk = min(Bk, k + 2)
            if margin is not None:
                Ak = min(Ak, amax + margin)
                Bk = min(Bk, bmax + margin)
            out[R][0][k] = Ak
            out[R][1][k] = Bk
            exceed_fit[R][k] = emin
    return {R: (out[R][0], out[R][1], exceed_fit[R]) for R in R_list}


def _need_zero(SFG, SV, TS, T: int) -> int:
    """Menor R com zero excessos no conjunto de ajuste (máximo de max_A + max_B por passo)."""
    np = _np()
    ok = (TS >= 0) & (TS <= T)
    return int((SFG[ok, :T + 1].max(axis=0).astype(np.int64)
                + SV[ok, :T + 1].max(axis=0).astype(np.int64)).max())


def _need_zero_frozen(SFG, SV, TS, T: int) -> int:
    """Como :func:`_need_zero`, mas supondo CONGELAMENTO em g = 0 (estado fixo após t_stop):
    só para comparação (custo em R de não congelar)."""
    np = _np()
    idx = np.nonzero((TS >= 0) & (TS <= T))[0]
    ts = TS[idx].astype(np.int64)
    a = SFG[idx, :T + 1].max(axis=0).astype(np.int64)    # f, g não mudam após g = 0
    frozen_v = SV[idx, ts].astype(np.int64)                # sw(fv|gv) no passo de parada
    order = np.argsort(ts)
    ts_sorted = ts[order]
    pref = np.maximum.accumulate(frozen_v[order])          # máx. das que já pararam
    best = 0
    for k in range(T + 1):
        live = ts > k
        bv = int(SV[idx[live], k].max()) if live.any() else 0
        c = np.searchsorted(ts_sorted, k, side="right")
        if c:
            bv = max(bv, int(pref[c - 1]))
        best = max(best, int(a[k]) + bv)
    return best


def max_allowed_failures(N: int, target: float, conf: float = 0.95,
                         criterion: str = "upper95") -> int:
    """Maior contagem k de falhas em N que satisfaz o critério (−1 se nem k = 0 satisfaz).

    ``'upper95'``: cota superior de Clopper–Pearson(k, N, conf) ≤ target;
    ``'point'``: k/N ≤ target.
    """
    if criterion == "point":
        return int(math.floor(target * N + 1e-9))
    if criterion != "upper95":
        raise ValueError(f"critério desconhecido: {criterion!r}")
    k = -1
    while binom_upper(k + 1, N, conf) <= target:
        k += 1
    return k


def _select(summ: _Summaries, T: int, js: int, R_list, target: float, conf: float,
            criterion: str) -> dict | None:
    """Escolhe (R, K, Wz) minimizando 2R + K + Wz com falha total aceitável na sintonia.

    Falha aceitável: contagem ≤ :func:`max_allowed_failures`.  Se nenhuma escolha atinge o
    critério (N pequeno demais), relaxa para a menor contagem alcançável e marca
    ``criterion_met=False``.
    """
    np = _np()
    N = len(summ.tstop)
    nonterm = (summ.tstop < 0) | (summ.tstop > T)
    zlo = summ.zlo[T].astype(np.int64)
    zhi = summ.zhi[T].astype(np.int64)
    pushes = summ.pushes[(T, js)].astype(np.int64)
    wf = summ.wfail[T]
    capf = (summ.capfail or {}).get((T, js))
    Wz_max = range_width(int(zlo.min()), int(zhi.max())) + 1
    kmax = max_allowed_failures(N, target, conf, criterion)

    cases = []          # (R, i, Wz, nb, above)
    if wf.shape[1] != len(R_list):
        raise ValueError("nº de layouts resumidos difere de R_list")
    for i, R in enumerate(R_list):
        wfail = wf[:, i]
        for Wz in range(1, Wz_max + 1):
            zfail = (zlo < -(1 << (Wz - 1))) | (zhi > (1 << (Wz - 1)) - 1)
            base = nonterm | wfail | zfail
            if capf is not None:
                base = base | capf
            nb = int(base.sum())
            cnt = np.bincount(pushes[~base], minlength=int(pushes.max()) + 2)
            above = cnt[::-1].cumsum()[::-1]           # above[K] = #(pushes ≥ K)
            above = np.append(above, 0)
            cases.append((R, i, Wz, nb, above))
    if not cases:
        return None
    kmin = min(nb for _, _, _, nb, _ in cases)
    allowed = max(kmax, kmin)
    best = None
    for R, i, Wz, nb, above in cases:
        if nb > allowed:
            continue
        # menor K com nb + #(pushes > K) ≤ allowed
        over = above[1:]                               # over[K] = #(pushes > K)
        okK = np.nonzero(nb + over <= allowed)[0]
        K = int(okK[0])
        q = 2 * R + K + Wz
        key = (q, R, K, Wz)
        if best is None or key < best[0]:
            best = (key, {"R": R, "K": K, "Wz": Wz, "layout_index": i, "qubits": q,
                          "tune_failures": int(nb + over[K]), "allowed_failures": int(kmax),
                          "criterion_met": bool(kmin <= kmax)})
    return best[1]


def _components(summ: _Summaries, T: int, js: int, wfail, K: int, Wz: int, conf: float) -> dict:
    np = _np()
    N = len(summ.tstop)
    nonterm = (summ.tstop < 0) | (summ.tstop > T)
    zf = ((summ.zlo[T].astype(np.int64) < -(1 << (Wz - 1)))
          | (summ.zhi[T].astype(np.int64) > (1 << (Wz - 1)) - 1))
    st = summ.pushes[(T, js)].astype(np.int64) > K
    capf = (summ.capfail or {}).get((T, js))
    if capf is not None:
        st = st | capf
    tot = nonterm | wfail | zf | st
    return {
        "nonterminating": rate_report(int(nonterm.sum()), N, conf),
        "width_overflow": rate_report(int(wfail.sum()), N, conf),
        "stack_overflow": rate_report(int(st.sum()), N, conf),
        "z_overflow": rate_report(int(zf.sum()), N, conf),
        "total": rate_report(int(tot.sum()), N, conf),
    }


def explore_params(p: int, Ts: Sequence[int], jstores: Sequence[int], N_fit: int = 100_000,
                   N_tune: int = 200_000, N_test: int = 200_000, seed: int = 2610_22367,
                   target: float = 5e-5, conf: float = 0.95, criterion: str = "upper95",
                   margin: int | None = None, R_below: int = 10, R_above: int = 2,
                   chunk: int = 5000,
                   jstores_report: Sequence[int] = (2, 3, 4, 5, 6, 7, 8, 9),
                   log=None, stack_margin: int | None = None) -> dict:
    """Explora configurações (T, jstore) por amostragem e escolhe a de menos qubits.

    Três amostras independentes de w uniforme em [1, p) (``random.Random``): ajuste
    (semente ``seed``, N_fit), sintonia (``seed+1``, N_tune) e teste (``seed+2``, N_test).
    **As falhas reportadas valem para w uniforme**; entradas de baixa entropia (w = 1, |w|
    ou |p − w| pequenos, v2(w) grande) falham deterministicamente — ver o cabeçalho do
    módulo, :func:`walk_failures` e :func:`zero_substitute` (o ramo w = 0 do circuito).

    1. Ajuste: perfis completos guardados (N_fit·(T_max+1)·4 bytes); para cada T, layouts por
       passo (:func:`_fit_layouts`) para R ∈ [R0 − R_below, R0 + R_above], R0 = menor R com
       zero excessos no ajuste.  ``margin=None`` (padrão) distribui TODA a folga R − (máx. A +
       máx. B) do passo como margem (custa ≈ 1 % a mais de Σ larguras e reduz falhas no meio
       da caminhada); um inteiro limita a margem a esse nº de bits por campo.
    2. Sintonia (streaming): por caminhada, falha de largura em cada layout, nº de empilhamentos
       por jstore, faixa de z, tempo de parada.  Para cada (T, jstore) escolhe (R, K, Wz)
       minimizando ``2R + K + Wz`` sujeito a: cota superior de Clopper–Pearson (``conf``) da
       falha TOTAL (união: não terminar até T, largura, pilha, z) ≤ ``target``
       (``criterion='upper95'``; ``'point'`` usa a estimativa pontual).
    3. Teste (streaming, independente): estimativa honesta de cada componente e da união
       para o layout escolhido de cada configuração (contagens + cotas de Clopper–Pearson).

    Devolve dict serializável com ``'configs'`` (uma entrada por (T, jstore)), ``'best'``
    (menor ``qubits_walk`` entre as que cumprem o critério na sintonia; desempate por T,
    depois jstore menores), ``'zero_substitute'`` (w* de :func:`zero_substitute` conferido
    em TODAS as configurações viáveis; None se nenhum couber) e metadados.
    Memória ≈ N_fit·(T_max+1)·4 B + O(chunk·T_max) (N_fit = 10^5, T_max = 590: ≈ 240 MB).
    """
    np = _np()
    t0 = time.time()
    Ts = sorted(set(Ts))
    T_max = max(Ts)
    jst = sorted(set(jstores) | set(jstores_report))

    def say(msg):
        if log:
            log(f"[{time.time() - t0:7.1f}s] {msg}")

    # 1. ajuste
    say(f"ajuste: {N_fit} caminhadas de {T_max} passos")
    TS = np.empty(N_fit, np.int32)
    SFG = np.empty((N_fit, T_max + 1), np.uint16)
    SV = np.empty((N_fit, T_max + 1), np.uint16)
    pos = 0
    fitcap = {js: np.full(T_max, -1, np.int64) for js in jstores} \
        if stack_margin is not None else {}
    for ts_c, sfg_c, sv_c, _z, _jd in _iter_chunks(p, N_fit, seed, T_max, chunk):
        for js, mx in fitcap.items():                 # máx. de P_k nos passos com push
            pu, Pk = _push_prefix(_jd, _store_threshold(js))
            np.maximum(mx, np.where(pu, Pk, -1).max(axis=0), out=mx)
        m = len(ts_c)
        TS[pos:pos + m] = ts_c
        SFG[pos:pos + m] = sfg_c
        SV[pos:pos + m] = sv_c
        pos += m
    fit = {}
    for T in Ts:
        R0 = _need_zero(SFG, SV, TS, T)
        R_list = list(range(max(2, R0 - R_below), R0 + R_above + 1))
        lay = _fit_layouts(SFG, SV, TS, T, R_list, margin, signed_width(p))
        fit[T] = {"R0": R0, "R0_frozen": _need_zero_frozen(SFG, SV, TS, T),
                  "R_list": R_list, "layouts": lay}
        say(f"ajuste T={T}: R0={R0} (com congelamento seria {fit[T]['R0_frozen']})")
    sens_T = sorted(set(range(max(1, Ts[0] - 8), Ts[0] + 9)) | set(Ts))
    sens_T = [T for T in sens_T if T <= T_max]
    R0_by_T = {str(T): _need_zero(SFG, SV, TS, T) for T in sens_T}
    fit_tstop = TS
    del SFG, SV
    layouts = {T: [(fit[T]["layouts"][R][0], fit[T]["layouts"][R][1]) for R in fit[T]["R_list"]]
               for T in Ts}

    # capacidades por passo (antes do limite K − 1, que depende de K)
    caps = {(T, js): fitcap[js][:T] + stack_margin for T in Ts for js in fitcap}
    # 2. sintonia
    say(f"sintonia: {N_tune} caminhadas")
    tune = _summarize(p, N_tune, seed + 1, T_max, Ts, jst, layouts, chunk, caps=caps)
    choices = {}
    for T in Ts:
        for js in jstores:
            choices[(T, js)] = _select(tune, T, js, fit[T]["R_list"], target, conf, criterion)
            say(f"seleção T={T} jstore={js}: {choices[(T, js)]}")

    # 3. teste (layout escolhido por T: pode haver vários R por T entre os jstores)
    say(f"teste: {N_test} caminhadas")
    test_layouts = {}
    for T in Ts:
        idx = sorted({c["layout_index"] for (TT, js), c in choices.items() if TT == T and c})
        test_layouts[T] = [(layouts[T][i][0], layouts[T][i][1]) for i in idx]
        fit[T]["test_idx"] = idx
    test = _summarize(p, N_test, seed + 2, T_max, Ts, jst, test_layouts, chunk, caps=caps)

    configs = []
    for T in Ts:
        tune_nonterm = int(((tune.tstop < 0) | (tune.tstop > T)).sum())
        for js in jstores:
            c = choices[(T, js)]
            entry = {"T": T, "jstore": js, "extra_steps_vs_min_T": T - Ts[0],
                     "decoder_cost": decoder_cost_proxy(p, js)}
            if c is None:
                entry["feasible"] = False
                entry["tune_nonterminating"] = tune_nonterm
                configs.append(entry)
                continue
            R = c["R"]
            Wfg, Wv, exf = fit[T]["layouts"][R]
            ti = fit[T]["test_idx"].index(c["layout_index"])
            wfail_test = test.wfail[T][:, ti]
            wfail_tune = tune.wfail[T][:, c["layout_index"]]
            comp_test = _components(test, T, js, wfail_test, c["K"], c["Wz"], conf)
            comp_tune = _components(tune, T, js, wfail_tune, c["K"], c["Wz"], conf)
            ff = test.first_fail[T][:, ti]
            ks, cs = np.unique(ff[ff >= 0], return_counts=True)
            entry.update({
                "feasible": True,
                "criterion_met_tune": c["criterion_met"],
                "tune_failures": c["tune_failures"], "tune_allowed_failures": c["allowed_failures"],
                "R": R, "R0_fit": fit[T]["R0"], "R0_fit_if_frozen": fit[T]["R0_frozen"],
                "R_range_searched": [fit[T]["R_list"][0], fit[T]["R_list"][-1]],
                "K": c["K"], "Wz": c["Wz"],
                "qubits_walk": c["qubits"],
                "sum_widths": int(sum(int(a) + int(b) for a, b in zip(Wfg[:T], Wv[:T]))),
                "width_fail_first_step_test": {str(int(k)): int(v) for k, v in zip(ks, cs)},
                "Wfg": [int(x) for x in Wfg], "Wv": [int(x) for x in Wv],
                **({"Kcap": [int(min(max(v, 0), max(c["K"] - 1, 0)))
                             for v in caps[(T, js)]], "stack_margin": stack_margin}
                   if caps else {}),
                "R_check": int(max(int(a) + int(b) for a, b in zip(Wfg, Wv))),
                "fit_exceed_steps": int((exf > 0).sum()),
                "failure_test": comp_test,
                "failure_tune": comp_tune,
                "meets_target_test_upper": comp_test["total"]["upper"] <= target,
                "meets_target_test_point": comp_test["total"]["rate"] <= target,
            })
            configs.append(entry)
    feas = [c for c in configs if c.get("feasible")]
    best = (min(feas, key=lambda c: (not c["criterion_met_tune"], c["qubits_walk"], c["T"],
                                     c["jstore"])) if feas else None)

    # estatísticas descritivas (sintonia + teste juntos; independem dos layouts)
    ts_all = np.concatenate([tune.tstop, test.tstop])
    ts_term = ts_all[ts_all >= 0]
    stop_stats = {
        "N": int(len(ts_all)),
        "min": int(ts_term.min()) if len(ts_term) else None,
        "max": int(ts_term.max()) if len(ts_term) else None,
        "quantiles": {str(qq): float(np.quantile(ts_term, qq)) for qq in
                      (1e-4, 1e-3, 0.01, 0.5, 0.99, 0.999, 0.9999)} if len(ts_term) else {},
        "nonterminating": {str(T): rate_report(int(((ts_all < 0) | (ts_all > T)).sum()),
                                               len(ts_all), conf) for T in sens_T},
    }
    stack_stats = {}
    for T in Ts:
        for js in jst:
            pu = np.concatenate([tune.pushes[(T, js)], test.pushes[(T, js)]]).astype(np.int64)
            stack_stats[f"T={T},jstore={js}"] = {
                "mean": float(pu.mean()), "max": int(pu.max()),
                "q0.9999": float(np.quantile(pu, 0.9999)),
            }
    z_stats = {str(T): {"zlo_min": int(min(tune.zlo[T].min(), test.zlo[T].min())),
                        "zhi_max": int(max(tune.zhi[T].max(), test.zhi[T].max()))} for T in Ts}
    try:
        wstar = zero_substitute(p, feas) if feas else None
    except ValueError:
        wstar = None
    say(f"substituto do ramo w = 0: {wstar if wstar is None else hex(wstar)}")
    return {
        "p": p, "n": p.bit_length(), "mode": "sampled",
        "target_per_walk": target, "conf": conf, "criterion": criterion, "margin": margin,
        "stack_margin": stack_margin,
        "N_fit": N_fit, "N_tune": N_tune, "N_test": N_test,
        "seeds": {"fit": seed, "tune": seed + 1, "test": seed + 2},
        "Ts": Ts, "jstores": list(jstores),
        "configs": configs, "best": best,
        "input_assumption": "w uniforme em [1, p)",
        "zero_substitute": wstar,
        "stop_time": stop_stats, "stack": stack_stats, "z": z_stats,
        "fit_nonterminating": {str(T): int(((fit_tstop < 0) | (fit_tstop > T)).sum()) for T in Ts},
        "R0_fit_by_T": R0_by_T,
        "runtime_s": round(time.time() - t0, 1),
    }


def sample_params(p: int, jstore: int, T: int, N: int = 100_000, seed: int = 2610_22367,
                  target: float = 5e-5, conf: float = 0.95, criterion: str = "upper95",
                  margin: int | None = None, chunk: int = 5000, log=None) -> dict:
    """Parâmetros ORÇAMENTADOS para uma configuração (T, jstore) por amostragem.

    Usa :func:`explore_params` com três amostras independentes de N caminhadas cada
    (ajuste/sintonia/teste; sementes seed, seed+1, seed+2).  Devolve a entrada da
    configuração (``T, jstore, R, K, Wz, Wfg, Wv, qubits_walk, failure_test, failure_tune``,
    ...) acrescida de ``N``, ``seeds`` e ``zero_substitute`` (w* conferido neste layout).
    Se nenhuma escolha satisfaz o critério (N pequeno demais para certificar ``target``),
    devolve ``feasible=False``.  Falhas estimadas para w UNIFORME (ver :func:`explore_params`).
    Tempo ≈ 3N·0,25 ms + avaliação (N = 10^5, T = 533: ≈ 1,5 min); memória ≈ N·(T+1)·4 B.
    """
    res = explore_params(p, [T], [jstore], N_fit=N, N_tune=N, N_test=N, seed=seed,
                         target=target, conf=conf, criterion=criterion, margin=margin,
                         chunk=chunk, jstores_report=(), log=log)
    out = dict(res["configs"][0])
    out.update({"p": p, "N": N, "seeds": res["seeds"], "target_per_walk": target,
                "criterion": criterion, "conf": conf, "margin": margin,
                "input_assumption": res["input_assumption"],
                "zero_substitute": res["zero_substitute"],
                "runtime_s": res["runtime_s"]})
    return out
