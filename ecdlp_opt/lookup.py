"""QROM (tabela clássica endereçada por qubits) por iteração unária e testes de igualdade.

Funções públicas (todas só emitem ``x, cx, ccx, and_c, and_u`` via :class:`RevBuilder`):

* :func:`lookup_xor`      — ``targets ^= ctrl·table[addr]`` (QROM; Babbush et al. 2018).
* :func:`compare_to_table` — ``out ^= ctrl ∧ [targets == table[addr]]``.
* :func:`or_flag_nonzero`  — ``out ^= ctrl ∧ [reg != 0]`` (alias :func:`is_nonzero_flag`).
* :func:`eq_const_flag`    — ``out ^= ctrl ∧ [reg == C]``.
* :func:`lookup_toffoli_count`, :func:`lookup_toffoli_formula`,
  :func:`compare_toffoli_count`, :func:`mcx_mbu_toffoli` — custos exatos.

Iteração unária (QROM)
----------------------
Endereço ``addr`` com w bits (little-endian), tabela com 2^w entradas.  A árvore binária
de endereços é percorrida do bit mais significativo para o menos significativo.

*Com controle* (``ctrl`` = qubit c): em cada nó com qubit de controle c (que vale
``ctrl ∧ [prefixo do endereço confere]``) e bit de endereço a:

    and_c(c, a, t)            t = c ∧ a                       (1 Toffoli)
    CX(t → c)                 c = c ∧ ¬a  -> subárvore a = 0 controlada por c
    CX(t → c)                 c restaurado
                              subárvore a = 1 controlada por t
    and_u(c, a, t)            descomputação por medição        (0 Toffoli)

Folha: ``cx_const(c, reg, valor)`` para cada registrador (0 Toffoli).  São 2^w − 1 nós
internos, logo **2^w − 1 Toffolis** e **w ancillas** (uma por nível).

*Sem controle*: usa-se a identidade ``T[a] = T_lo[a'] ⊕ a_{w−1}·(T_lo ⊕ T_hi)[a']``
(a' = bits baixos): uma consulta não controlada de w−1 bits (recursiva) mais uma
consulta de w−1 bits **controlada pelo próprio qubit a_{w−1}** (sem Toffoli no topo).
U(w) = U(w−1) + (2^{w−1} − 1), U(0) = 0  =>  **2^w − w − 1 Toffolis** e
**max(w−1, 0) ancillas**.  Em particular w = 1 usa só X/CX (0 Toffoli).

Poda (``prune=True``, padrão): subárvores com todas as entradas nulas não emitem nada, e
em cada nó escolhe-se, pelo menor custo exato, entre a forma acima e a forma "delta"
``c·T[a] = c·T_lo[a'] ⊕ (c∧a)·(T_lo⊕T_hi)[a']`` (ou a simétrica com T_hi e c∧¬a), o que
elimina nós cujas duas metades são iguais.  O custo resultante é dado exatamente por
:func:`lookup_toffoli_count` e nunca excede a fórmula fechada
(:func:`lookup_toffoli_formula`), que vale com igualdade para ``prune=False``.  O
planejamento é memoizado e custa O(2^w · 1,5^w) operações clássicas (adequado para
w ≲ 12; as janelas usadas no projeto têm w ≤ 6).

Todas as funções são auto-inversas (XOR) e, com ``ctrl = |0>``, são a identidade exata
(inclusive nas ancillas, que sempre terminam limpas).  ``and_c``/``and_u`` aparecem em
pares dentro do mesmo bloco, de modo que ``b.inverse_of`` também é válido.
"""
from __future__ import annotations

import numbers

from functools import lru_cache
from typing import Sequence

from qiskit.circuit import Qubit

from .core import AncillaPool, RevBuilder, mcx

Entry = tuple[int, ...]  # um inteiro por registrador-alvo


# ---------------------------------------------------------------------------
# Normalização de argumentos
# ---------------------------------------------------------------------------
def _normalize_targets(targets) -> list[list[Qubit]]:
    """Aceita lista de registradores ou um único registrador (lista de Qubit)."""
    regs = list(targets)
    if regs and isinstance(regs[0], Qubit):
        return [regs]
    return [list(r) for r in regs]


def _normalize_table(table, regs: list[list[Qubit]], w: int) -> tuple[Entry, ...]:
    entries = list(table)
    if len(entries) != 1 << w:
        raise ValueError(f"tabela deve ter 2^{w} = {1 << w} entradas (tem {len(entries)})")
    out = []
    for e in entries:
        if isinstance(e, numbers.Integral):
            if len(regs) != 1:
                raise ValueError("entrada inteira simples exige um único registrador-alvo")
            e = (e,)
        e = tuple(int(v) for v in e)
        if len(e) != len(regs):
            raise ValueError("cada entrada deve ter um inteiro por registrador-alvo")
        for v, r in zip(e, regs):
            if v < 0 or v >> len(r):
                raise ValueError(f"valor {v} não cabe em {len(r)} qubits")
        out.append(e)
    return tuple(out)


def _check_disjoint(*groups: Sequence[Qubit]) -> None:
    seen: set[Qubit] = set()
    for g in groups:
        for q in g:
            if q in seen:
                raise ValueError("registradores (addr/targets/ctrl/out) devem ser disjuntos")
            seen.add(q)


def _is_zero(vals: tuple[Entry, ...]) -> bool:
    return all(v == 0 for e in vals for v in e)


def _xor_entries(a: tuple[Entry, ...], b: tuple[Entry, ...]) -> tuple[Entry, ...]:
    return tuple(tuple(x ^ y for x, y in zip(ea, eb)) for ea, eb in zip(a, b))


# ---------------------------------------------------------------------------
# Custos exatos (mesma recursão que o emissor; memoizados)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1 << 16)
def _ctl_plan(vals: tuple[Entry, ...], prune: bool) -> tuple[int, str]:
    """(Toffolis, forma) da consulta CONTROLADA de ``vals``.

    Formas: 'zero' (nada), 'leaf', 'T' (transição por CX; zera ramos nulos com poda),
    'Dlo' (base T_lo + delta controlado por c∧a), 'Dhi' (base T_hi + delta por c∧¬a).
    """
    if prune and _is_zero(vals):
        return 0, "zero"
    if len(vals) == 1:
        return 0, "leaf"
    h = len(vals) // 2
    lo, hi = vals[:h], vals[h:]
    if not prune:
        return 1 + _ctl_plan(lo, False)[0] + _ctl_plan(hi, False)[0], "T"
    best = (1 + _ctl_plan(lo, True)[0] + _ctl_plan(hi, True)[0], "T")
    d = _xor_entries(lo, hi)
    dc = 0 if _is_zero(d) else 1 + _ctl_plan(d, True)[0]
    for cost, form in ((_ctl_plan(lo, True)[0] + dc, "Dlo"), (_ctl_plan(hi, True)[0] + dc, "Dhi")):
        if cost < best[0]:
            best = (cost, form)
    return best


@lru_cache(maxsize=1 << 16)
def _unctl_plan(vals: tuple[Entry, ...], prune: bool) -> tuple[int, str]:
    """(Toffolis, base) da consulta NÃO controlada: base 'lo' ou 'hi' (ou 'zero'/'leaf')."""
    if prune and _is_zero(vals):
        return 0, "zero"
    if len(vals) == 1:
        return 0, "leaf"
    h = len(vals) // 2
    lo, hi = vals[:h], vals[h:]
    dc = _ctl_plan(_xor_entries(lo, hi), prune)[0]
    clo = _unctl_plan(lo, prune)[0]
    if not prune:
        return clo + dc, "lo"
    chi = _unctl_plan(hi, prune)[0]
    return (clo + dc, "lo") if clo <= chi else (chi + dc, "hi")


def lookup_toffoli_formula(w: int, controlled: bool) -> int:
    """Fórmula fechada (sem poda): 2^w − 1 com controle; 2^w − w − 1 sem controle."""
    if w < 0:
        raise ValueError("w < 0")
    return (1 << w) - 1 if controlled else (1 << w) - w - 1


def lookup_toffoli_count(table, controlled: bool, prune: bool = True,
                         widths: Sequence[int] | None = None) -> int:
    """Toffolis exatos emitidos por :func:`lookup_xor` para esta tabela.

    ``widths`` (larguras dos registradores) é opcional: só serve para validar a tabela.
    Sem poda o valor é :func:`lookup_toffoli_formula`; com poda é ≤ a fórmula.
    """
    entries = list(table)
    w = max(len(entries) - 1, 0).bit_length()
    if widths is not None:
        vals = _normalize_table(entries, [[None] * k for k in widths], w)
    else:
        if len(entries) != 1 << w:
            raise ValueError("o tamanho da tabela deve ser potência de 2")
        vals = tuple((int(e),) if isinstance(e, numbers.Integral) else tuple(int(v) for v in e) for e in entries)
    plan = _ctl_plan if controlled else _unctl_plan
    return plan(vals, prune)[0]


def mcx_mbu_toffoli(k: int) -> int:
    """Toffolis de ``core.mcx(..., mbu=True)`` com k controles: max(k − 1, 0)."""
    return max(k - 1, 0)


def compare_toffoli_count(table, nbits: int, controlled: bool, prune: bool = True) -> int:
    """Toffolis de :func:`compare_to_table`: 2·U(tabela) + max(nbits + [ctrl] − 1, 0).

    ``nbits`` = número total de qubits em ``targets``; U = consulta não controlada.
    """
    return (2 * lookup_toffoli_count(table, False, prune)
            + mcx_mbu_toffoli(nbits + (1 if controlled else 0)))


# ---------------------------------------------------------------------------
# Emissores recursivos
# ---------------------------------------------------------------------------
def _leaf(b: RevBuilder, c: Qubit | None, regs, entry: Entry) -> None:
    for r, v in zip(regs, entry):
        if c is None:
            b.x_const(r, v)
        else:
            b.cx_const(c, r, v)


def _emit_ctl(b: RevBuilder, c: Qubit, bits: list[Qubit], vals: tuple[Entry, ...], regs,
              pool: AncillaPool, prune: bool) -> None:
    """targets ^= vals[bits] se c = 1 (c restaurado; ancillas limpas)."""
    _, form = _ctl_plan(vals, prune)
    if form == "zero":
        return
    if form == "leaf":
        _leaf(b, c, regs, vals[0])
        return
    a, rest = bits[-1], bits[:-1]
    h = len(vals) // 2
    lo, hi = vals[:h], vals[h:]
    if form == "T":
        t = pool.get1()
        lo_nz = not (prune and _is_zero(lo))
        hi_nz = not (prune and _is_zero(hi))
        b.and_c(c, a, t)                       # t = c ∧ a
        if lo_nz and hi_nz:
            b.cx(t, c)                         # c = c ∧ ¬a
            _emit_ctl(b, c, rest, lo, regs, pool, prune)
            b.cx(t, c)                         # c restaurado
            _emit_ctl(b, t, rest, hi, regs, pool, prune)
        elif hi_nz:
            _emit_ctl(b, t, rest, hi, regs, pool, prune)
        else:
            b.cx(c, t)                         # t = c ∧ ¬a
            _emit_ctl(b, t, rest, lo, regs, pool, prune)
            b.cx(c, t)                         # t = c ∧ a
        b.and_u(c, a, t)
        pool.put([t])
    else:  # formas delta: c·T = c·T_base ⊕ (c ∧ [a == bit])·Δ
        base, neg = (lo, False) if form == "Dlo" else (hi, True)
        d = _xor_entries(lo, hi)
        _emit_ctl(b, c, rest, base, regs, pool, prune)
        if not _is_zero(d):
            t = pool.get1()
            b.and_c(c, a, t)                   # t = c ∧ a
            if neg:
                b.cx(c, t)                     # t = c ∧ ¬a
            _emit_ctl(b, t, rest, d, regs, pool, prune)
            if neg:
                b.cx(c, t)
            b.and_u(c, a, t)
            pool.put([t])


def _emit_unctl(b: RevBuilder, bits: list[Qubit], vals: tuple[Entry, ...], regs,
                pool: AncillaPool, prune: bool) -> None:
    """targets ^= vals[bits] (sem controle)."""
    _, form = _unctl_plan(vals, prune)
    if form == "zero":
        return
    if form == "leaf":
        _leaf(b, None, regs, vals[0])
        return
    a, rest = bits[-1], bits[:-1]
    h = len(vals) // 2
    lo, hi = vals[:h], vals[h:]
    d = _xor_entries(lo, hi)
    if form == "lo":                           # T = T_lo ⊕ a·Δ
        _emit_unctl(b, rest, lo, regs, pool, prune)
        _emit_ctl(b, a, rest, d, regs, pool, prune)
    else:                                      # T = T_hi ⊕ ¬a·Δ
        _emit_unctl(b, rest, hi, regs, pool, prune)
        if not (prune and _is_zero(d)):
            b.x(a)
            _emit_ctl(b, a, rest, d, regs, pool, prune)
            b.x(a)


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------
def lookup_xor(b: RevBuilder, addr: Sequence[Qubit], table, targets, pool: AncillaPool,
               ctrl: Qubit | None = None, prune: bool = True) -> None:
    """QROM: ``targets ^= table[addr]`` (se ``ctrl`` é None ou ``ctrl = 1``).

    * ``addr``: registrador de w ≥ 0 qubits (little-endian), preservado.
    * ``table``: 2^w entradas; cada entrada é uma tupla com um inteiro por registrador de
      ``targets`` (ou um ``int`` simples se houver um único registrador).
    * ``targets``: lista de registradores (ou um único registrador).
    * Ancillas: w (com ``ctrl``) ou max(w−1, 0) (sem ``ctrl``), devolvidas limpas.
    * Toffolis (``prune=False``): 2^w − 1 com ``ctrl``; 2^w − w − 1 sem ``ctrl``
      (w = 1 sem ctrl: só X/CX).  Com ``prune=True`` (padrão): exatamente
      :func:`lookup_toffoli_count` (≤ fórmula).  Em modo unitário (``and_u`` como
      Toffoli) o dobro dos ``and_c``.
    * Auto-inverso; ``ctrl = 0`` -> identidade exata.
    """
    addr = list(addr)
    regs = _normalize_targets(targets)
    vals = _normalize_table(table, regs, len(addr))
    _check_disjoint(addr, [q for r in regs for q in r], [ctrl] if ctrl is not None else [])
    if ctrl is None:
        _emit_unctl(b, addr, vals, regs, pool, prune)
    else:
        _emit_ctl(b, ctrl, addr, vals, regs, pool, prune)


def compare_to_table(b: RevBuilder, addr: Sequence[Qubit], table, targets, out: Qubit,
                     pool: AncillaPool, ctrl: Qubit | None = None, prune: bool = True) -> None:
    """``out ^= ctrl ∧ [targets == table[addr]]`` (igualdade em todos os registradores).

    Implementação: ``targets ^= table[addr]`` (consulta NÃO controlada), teste de zero de
    todos os qubits de ``targets`` (e ``ctrl = 1``) com ``core.mcx(..., ctrl_state,
    mbu=True)`` sobre ``out``, e desfaz a consulta.  ``targets`` e ``addr`` preservados.
    Toffolis: 2·U + max(m + [ctrl] − 1, 0), m = nº de qubits de ``targets`` e U =
    :func:`lookup_toffoli_count` (sem controle; 2^w − w − 1 sem poda) — ver
    :func:`compare_toffoli_count`.  Ancillas: max(w−1, m + [ctrl] − 2, 0).
    """
    addr = list(addr)
    regs = _normalize_targets(targets)
    vals = _normalize_table(table, regs, len(addr))
    flat = [q for r in regs for q in r]
    extra = [ctrl] if ctrl is not None else []
    _check_disjoint(addr, flat, extra, [out])
    _emit_unctl(b, addr, vals, regs, pool, prune)
    mcx(b, flat + extra, out, pool, ctrl_state=[0] * len(flat) + [1] * len(extra), mbu=True)
    _emit_unctl(b, addr, vals, regs, pool, prune)


def or_flag_nonzero(b: RevBuilder, reg: Sequence[Qubit], out: Qubit, pool: AncillaPool,
                    ctrl: Qubit | None = None) -> None:
    """``out ^= ctrl ∧ [reg != 0]`` (OR de todos os bits de ``reg``).

    Sem ctrl: ``mcx`` com estado 0 em todos os bits (= [reg == 0]) seguido de X(out).
    Com ctrl: ``mcx`` sobre reg + [ctrl] (estado 0…01) seguido de CX(ctrl → out).
    Toffolis (k = len(reg)): max(k − 1, 0) sem ctrl; k com ctrl.  Ancillas: k − 2 (ou k − 1).
    """
    reg = list(reg)
    extra = [ctrl] if ctrl is not None else []
    _check_disjoint(reg, extra, [out])
    mcx(b, reg + extra, out, pool, ctrl_state=[0] * len(reg) + [1] * len(extra), mbu=True)
    if ctrl is None:
        b.x(out)
    else:
        b.cx(ctrl, out)


is_nonzero_flag = or_flag_nonzero


def eq_const_flag(b: RevBuilder, reg: Sequence[Qubit], C: int, out: Qubit, pool: AncillaPool,
                  ctrl: Qubit | None = None) -> None:
    """``out ^= ctrl ∧ [reg == C]`` (C constante clássica, 0 ≤ C < 2^len(reg)).

    Toffolis: max(k + [ctrl] − 1, 0) (``mcx`` com ``mbu=True``).  Ancillas: k + [ctrl] − 2.
    """
    reg = list(reg)
    if C < 0 or C >> len(reg):
        raise ValueError("constante não cabe no registrador")
    extra = [ctrl] if ctrl is not None else []
    _check_disjoint(reg, extra, [out])
    states = [(C >> i) & 1 for i in range(len(reg))] + [1] * len(extra)
    mcx(b, reg + extra, out, pool, ctrl_state=states, mbu=True)
