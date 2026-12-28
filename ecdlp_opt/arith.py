"""Aritmética reversível (Seção 2 da ARQUITETURA): somadores, comparadores e aritmética modular.

Todos os blocos seguem as convenções de ``ecdlp_opt.core``: registradores little-endian,
apenas portas ``x/cx/ccx/swap/cswap`` (e ``and_c/and_u`` no ramo ``adder='gidney'``),
ancillas do :class:`~ecdlp_opt.core.AncillaPool` devolvidas limpas e contagem de Toffolis
EXATA (as fórmulas estão nas funções ``cost_*`` no fim do módulo e são conferidas pelos
testes em ``tests/test_arith.py``).

Escolhas de projeto (e desvios documentados em relação à especificação)
----------------------------------------------------------------------
* **Somador padrão (``impl='ttk'``)**: variante de Takahashi–Tani–Kunihiro (2010) do somador
  CDKM.  Mesma estrutura em "V" (cadeia de carries e descomputação), mas o carry fica
  codificado como ``a_i ⊕ c_i`` dentro do próprio registrador ``a`` — portanto **nenhuma
  ancilla** (nem o carry-in do CDKM) e 1 Toffoli a menos:
  soma 2n−2 (2n−1 com carry-out); soma controlada 3n−2 (3n+1 com carry-out, usando 1
  ancilla de "padding").  Ancilla zero é o que interessa dentro de Bézout, onde o registrador
  de constantes já ocupa todos os qubits emprestados.
* **CDKM literal (``impl='cdkm'``)**: MAJ/UMA exatamente como na especificação (1 ancilla de
  carry; 2n e 3n Toffolis; UMA controlada = CCX(c,b→a), CCX(ctrl,c→b), CX(a→b), CX(a→c)).
  Mantido e testado exaustivamente; o comparador controlado usa a cadeia MAJ.
* **Constantes** são carregadas por ``x_const``/``cx_const`` (0 Toffoli) num registrador
  limpo ``K`` do pool.  "Somar ctrl·C" = carregar ``ctrl·C`` e somar sem controle, logo uma
  soma controlada de constante custa o mesmo que uma soma simples.  Zeros finais da constante
  são explorados: somar/comparar ``C'·2^k`` só toca ``y[k:]``.
* **Redução modular**: em ``mod_add`` usamos a forma "subtrai q incondicionalmente e soma q de
  volta se o resultado ficou negativo" (Alg. 8 do artigo, com comparações completas), que
  aproveita o próprio bit de transbordo ``ay`` como sinal e por isso usa **uma ancilla a
  menos** que o Alg. 9 (pico n+1 em vez de n+2) com o mesmo número de Toffolis.
  A ancilla é limpa no fim com ``ay ^= ctrl ∧ [y' < x]`` (+X) — exato inclusive para x+y=q.
* **Duplicação modular** (Alg. 5/6): rotação por SWAPs para 2x em n+1 bits nas posições
  ``x + [a1]``; ``x‖a1 −= q`` (o borrow cai em ``a1`` = sinal); soma ``a1·q`` de volta;
  ``a1 ^= x[0] ⊕ 1`` (resultado par ⇔ não houve redução).  4n−3 Toffolis, pico n+1.
* **mod_square_sub** usa Horner sobre o acumulador em vez de duplicar ``y``:
  ``acc ← acc/2^{n−1}`` (n−1 metades) e, para i = n−1..0, ``acc −= (ctrl∧y_i)·y`` seguido de
  ``acc ← 2acc`` (se i>0).  Mesmo custo da especificação (n subtrações controladas e 2(n−1)
  dobras/metades), mas ``y`` nunca é modificado: não precisa da cópia T (pico n+2 em vez de
  2n+2) e, com ctrl=0, é a identidade exata para QUALQUER y ∈ [0,2^n) (ver docstring).

* **Variante ``adder='gidney'``** (opcional, para quando há ancillas sobrando, p.ex. no
  quadrado modular da adição de pontos): somador de Gidney (2018) com carries em n−1
  ancillas, ``and_c`` na computação e ``and_u`` (descomputação por medição, 0 Toffoli).
  O ramo padrão ``'cdkm'`` usa só CCX (rede de Toffoli unitária pura).
* **is_zero** usa ``core.mcx`` (escada CCX; ``mbu=True`` usa and_c/and_u).

Tabela de custos exatos (n = len do registrador; ver ``cost_*``; "pico" = máximo de ancillas
do pool em uso simultâneo, que é o número de qubits que o pool cria quando começa vazio)
-----------------------------------------------------------------------------------------
=====================  ============================  ===============  ===================  ==========
bloco                  Toffolis ``'cdkm'``           pico             Toffolis ``'gidney'``  pico
=====================  ============================  ===============  ===================  ==========
add / sub              2n−2  (2n−1 com cout)         0                n−1  (n com cout)    n−1
cadd / csub            3n−2  (3n+1 com cout)         0 (1 com cout)   2n−1 (2n+1 c/ cout)  n−1 (n)
lt                     2n−1  (2n+1 com ctrl)         0 (1 com ctrl)   n    (n+1 c/ ctrl)   n−1 (n)
lt_const (w=n−tz(C))   2w−1                          w                w                    2w−1
add_const (w=n−tz(C))  2w−2  (2w−1 com cout)         w                w−1  (w c/ cout)     2w−1
mod_add / mod_sub      8n−5  (9n−1 com ctrl)         n+1              4n−1 (5n+1 c/ ctrl)  2n
mod_add_const          6n−4−2tz(C)−2tz(q−C)          n+1              3n−1−tz(C)−tz(q−C)   2n
mod_dbl / mod_halve    4n−3                          n+1              2n−1                 2n
mod_neg (n ≥ 2)        6n−8  (6n−4 com ctrl)         n+1              3n−3 (3n−1 c/ ctrl)  2n
is_zero (k=n+ctrl)     mcx(k) = 2k−3 (k ≥ 3)         k−2              k−1 (mbu=True)       k−2
mod_square_sub         17n²−15n+6 (+2n com ctrl)     n+2              9n²−5n+2 (+n c/ ctrl) 2n+1
mod_mul_add            17n²−15n+6 (+2n com ctrl)     n+1 (n+2 ctrl)   9n²−5n+2 (+n c/ ctrl) 2n (2n+1)
=====================  ============================  ===============  ===================  ==========

O ``impl='cdkm'`` literal (MAJ/UMA) custa 2n (add/sub, com ou sem cout), 3n (+1 com cout)
(cadd/csub) e 2n (+1 com ctrl) (lt), sempre com 1 ancilla.

Uso em Bézout (pool com o registrador x de n qubits emprestado via ``pool.lend``):
``mod_dbl`` e ``mod_add`` controlado têm pico n+1, logo o pool cria só **1** qubit novo
(conferido em ``test_bezout_pattern_with_lent_pool``).
"""
from __future__ import annotations

from typing import Sequence

from qiskit.circuit import Qubit

from .core import AncillaPool, RevBuilder, mcx
from .metrics import toffoli_cost_mcx

Reg = Sequence[Qubit]

IMPLS = ("ttk", "cdkm", "gidney")
ADDERS = ("cdkm", "gidney")


# ---------------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------------
def _flat(*groups) -> list[Qubit]:
    out: list[Qubit] = []
    for g in groups:
        if g is None:
            continue
        if isinstance(g, Qubit):
            out.append(g)
        else:
            out.extend(g)
    return out


def _check_distinct(*groups) -> None:
    qs = _flat(*groups)
    if len(set(qs)) != len(qs):
        raise ValueError("registradores/qubits de controle sobrepostos")


def _check_same_len(a: Reg, y: Reg) -> int:
    if len(a) != len(y):
        raise ValueError(f"registradores de tamanhos diferentes ({len(a)} != {len(y)})")
    if len(a) == 0:
        raise ValueError("registrador vazio")
    return len(a)


def _tz(c: int) -> int:
    """Número de zeros finais de c > 0."""
    return (c & -c).bit_length() - 1


def _check_impl(impl: str) -> None:
    if impl not in IMPLS:
        raise ValueError(f"impl deve ser um de {IMPLS}")


def _impl_of(adder: str) -> str:
    if adder not in ADDERS:
        raise ValueError(f"adder deve ser um de {ADDERS}")
    return "ttk" if adder == "cdkm" else "gidney"


def _check_mod(q: int, n: int, odd: bool = False) -> None:
    if q < 2 or q >> n:
        raise ValueError(f"q={q} não cabe em {n} bits (exige 2 <= q < 2^n)")
    if odd and q % 2 == 0:
        raise ValueError("q deve ser ímpar")


# ---------------------------------------------------------------------------
# Núcleo 1: somador de Takahashi–Tani–Kunihiro (variante sem ancilla do CDKM)
# ---------------------------------------------------------------------------
def _ttk_add(b: RevBuilder, a: Reg, y: Reg, z: Qubit | None = None,
             ctrl: Qubit | None = None) -> None:
    """y ← y + ctrl·a (mod 2^n); z ^= carry (só sem ctrl).  Sem ancillas.

    Passos (Takahashi, Tani, Kunihiro, QIC 10, 2010), com c_i = carry na posição i:
      1. y_i ^= a_i (i ≥ 1)                 ⇒ y_i = a_i ⊕ y_i
      2. z ^= a_{n−1}; a_{i+1} ^= a_i (i = n−2..1)
      3. CCX(y_i, a_i → a_{i+1}) (i = 0..n−2) e CCX(y_{n−1}, a_{n−1} → z)
                                            ⇒ a_i = a_i ⊕ c_i (i ≥ 1), z ^= c_n
      4. i = n−1..1: y_i ^= ctrl·a_i (⇒ y_i ⊕ c_i); CCX(y_{i−1}, a_{i−1} → a_i) (descomputa)
      5. a_{i+1} ^= a_i (i = 1..n−2)        ⇒ a restaurado
      6. y_0 ^= ctrl·a_0; y_i ^= a_i (i ≥ 1) ⇒ y_i = a_i ⊕ y_i ⊕ c_i
    Com ctrl=0: os passos 1 e 6 se cancelam e os 4/6 controlados não agem ⇒ identidade exata
    para qualquer entrada.  Toffolis: 2n−2 (+1 com z); controlado 3n−2.
    """
    n = _check_same_len(a, y)
    if z is not None and ctrl is not None:
        raise ValueError("_ttk_add: ctrl e z simultâneos exigem padding (use cadd)")
    for i in range(1, n):
        b.cx(a[i], y[i])
    if z is not None and n >= 2:
        b.cx(a[n - 1], z)
    for i in range(n - 2, 0, -1):
        b.cx(a[i], a[i + 1])
    for i in range(n - 1):
        b.ccx(y[i], a[i], a[i + 1])
    if z is not None:
        b.ccx(y[n - 1], a[n - 1], z)
    for i in range(n - 1, 0, -1):
        if ctrl is None:
            b.cx(a[i], y[i])
        else:
            b.ccx(ctrl, a[i], y[i])
        b.ccx(y[i - 1], a[i - 1], a[i])
    for i in range(1, n - 1):
        b.cx(a[i], a[i + 1])
    if ctrl is None:
        b.cx(a[0], y[0])
    else:
        b.ccx(ctrl, a[0], y[0])
    for i in range(1, n):
        b.cx(a[i], y[i])


def _ttk_carry(b: RevBuilder, a: Reg, y: Reg, z: Qubit) -> None:
    """z ^= carry(a + y); a e y restaurados.  2n−1 Toffolis, sem ancillas."""
    n = _check_same_len(a, y)
    if n >= 2:
        b.cx(a[n - 1], z)
    fwd = RevBuilder()
    for i in range(1, n):
        fwd.cx(a[i], y[i])
    for i in range(n - 2, 0, -1):
        fwd.cx(a[i], a[i + 1])
    for i in range(n - 1):
        fwd.ccx(y[i], a[i], a[i + 1])
    b.extend(fwd.ops)
    b.ccx(y[n - 1], a[n - 1], z)
    b.extend_inverse(fwd.ops)


# ---------------------------------------------------------------------------
# Núcleo 2: CDKM literal (MAJ/UMA) com 1 ancilla de carry
# ---------------------------------------------------------------------------
def _maj(b: RevBuilder, c: Qubit, y: Qubit, a: Qubit) -> None:
    """MAJ(c,b,a) = CX(a→b), CX(a→c), CCX(c,b→a) ⇒ a = maj(a,b,c)."""
    b.cx(a, y)
    b.cx(a, c)
    b.ccx(c, y, a)


def _uma(b: RevBuilder, c: Qubit, y: Qubit, a: Qubit, ctrl: Qubit | None = None) -> None:
    """UMA de 2 CNOTs; versão controlada: CCX(c,b→a), CCX(ctrl,c→b), CX(a→b), CX(a→c)."""
    b.ccx(c, y, a)
    if ctrl is None:
        b.cx(a, c)
        b.cx(c, y)
    else:
        b.ccx(ctrl, c, y)
        b.cx(a, y)
        b.cx(a, c)


def _cdkm_add(b: RevBuilder, a: Reg, y: Reg, pool: AncillaPool, z: Qubit | None = None,
              ctrl: Qubit | None = None) -> None:
    """CDKM: y ← y + ctrl·a; z ^= ctrl·carry.  2n (3n controlado, +1 com z e ctrl); 1 ancilla."""
    n = _check_same_len(a, y)
    c0 = pool.get1()
    _maj(b, c0, y[0], a[0])
    for i in range(1, n):
        _maj(b, a[i - 1], y[i], a[i])
    if z is not None:
        if ctrl is None:
            b.cx(a[n - 1], z)
        else:
            b.ccx(ctrl, a[n - 1], z)
    for i in range(n - 1, 0, -1):
        _uma(b, a[i - 1], y[i], a[i], ctrl)
    _uma(b, c0, y[0], a[0], ctrl)
    pool.put([c0])


def _cdkm_carry(b: RevBuilder, a: Reg, y: Reg, z: Qubit, pool: AncillaPool,
                ctrl: Qubit | None = None) -> None:
    """z ^= ctrl ∧ carry(a + y) pela cadeia MAJ.  2n (+1 com ctrl) Toffolis; 1 ancilla."""
    n = _check_same_len(a, y)
    c0 = pool.get1()
    fwd = RevBuilder()
    _maj(fwd, c0, y[0], a[0])
    for i in range(1, n):
        _maj(fwd, a[i - 1], y[i], a[i])
    b.extend(fwd.ops)
    if ctrl is None:
        b.cx(a[n - 1], z)
    else:
        b.ccx(ctrl, a[n - 1], z)
    b.extend_inverse(fwd.ops)
    pool.put([c0])


# ---------------------------------------------------------------------------
# Núcleo 3: somador de Gidney (2018) com AND lógico (and_c / and_u)
# ---------------------------------------------------------------------------
def _gidney_compute(fb: RevBuilder, a: Reg, y: Reg, t: Reg) -> None:
    """Fase de computação dos carries (Gidney 2018): t[i−1] ← c_i para i = 1..n−1.

    Posição i ≥ 1: a_i ^= c_i, y_i ^= c_i, ``and_c(a_i, y_i → t)``, t ^= c_i
    ⇒ t = c_i ⊕ (a_i⊕c_i)(y_i⊕c_i) = maj(a_i, y_i, c_i) = c_{i+1}.  Ao final da fase,
    para i = 1..n−1: a_i e y_i guardam a_i⊕c_i e y_i⊕c_i (o topo inclusive).
    """
    n = len(a)
    for i in range(n - 1):
        if i == 0:
            fb.and_c(a[0], y[0], t[0])
        else:
            ci = t[i - 1]
            fb.cx(ci, a[i])
            fb.cx(ci, y[i])
            fb.and_c(a[i], y[i], t[i])
            fb.cx(ci, t[i])
    if n >= 2:
        fb.cx(t[n - 2], a[n - 1])
        fb.cx(t[n - 2], y[n - 1])


def _gidney_top_carry(b: RevBuilder, a: Reg, y: Reg, t: Reg, z: Qubit, pool: AncillaPool,
                      ctrl: Qubit | None) -> None:
    """z ^= ctrl·c_n no topo (após :func:`_gidney_compute`).

    c_n = c_{n−1} ⊕ a'·y' com a' = a_{n−1}⊕c_{n−1}, y' = y_{n−1}⊕c_{n−1}.  Sem ctrl:
    CCX(a', y' → z) + CX(c_{n−1} → z) (1 Toffoli).  Com ctrl: c_n numa ancilla temporária
    (and_c + CX), CCX(ctrl, ·, z), descomputa com and_u (2 Toffolis, +1 ancilla).
    """
    n = len(a)
    cn1 = t[n - 2] if n >= 2 else None
    if ctrl is None:
        b.ccx(a[n - 1], y[n - 1], z)
        if cn1 is not None:
            b.cx(cn1, z)
        return
    tn = pool.get1()
    b.and_c(a[n - 1], y[n - 1], tn)
    if cn1 is not None:
        b.cx(cn1, tn)
    b.ccx(ctrl, tn, z)
    if cn1 is not None:
        b.cx(cn1, tn)
    b.and_u(a[n - 1], y[n - 1], tn)
    pool.put([tn])


def _gidney_sum(b: RevBuilder, ai: Qubit, yi: Qubit, ci: Qubit | None,
                ctrl: Qubit | None) -> None:
    """Entrada a_i⊕c_i, y_i⊕c_i; saída a_i, y_i ⊕ ctrl·(a_i⊕c_i) (= bit de soma se ctrl)."""
    if ctrl is None:
        if ci is not None:
            b.cx(ci, ai)
        b.cx(ai, yi)
    else:
        if ci is not None:
            b.cx(ci, yi)
        b.ccx(ctrl, ai, yi)
        if ci is not None:
            b.cx(ci, ai)


def _gidney_add(b: RevBuilder, a: Reg, y: Reg, pool: AncillaPool, z: Qubit | None = None,
                ctrl: Qubit | None = None) -> None:
    """y ← y + ctrl·a (mod 2^n); z ^= ctrl·carry — somador de Gidney (2018).

    Carries c_1..c_{n−1} em n−1 ancillas limpas, cada um com 1 ``and_c``; a descomputação
    usa ``(CX, and_u)`` (medição, 0 Toffoli), escrevendo o bit de soma logo depois
    (``y_i ^= ctrl·(a_i⊕c_i)``: CX sem ctrl, CCX com ctrl).
    Toffolis: n−1 (+1 com z); controlado 2n−1 (+2 com z).  Ancillas n−1 (+1 com z e ctrl).
    Com ctrl=0 é a identidade exata: a fase de carries é independente de ctrl e
    descomputada exatamente; as escritas controladas não agem.
    """
    n = _check_same_len(a, y)
    t = pool.get(n - 1) if n >= 2 else []
    _gidney_compute(b, a, y, t)
    if z is not None:
        _gidney_top_carry(b, a, y, t, z, pool, ctrl)
    _gidney_sum(b, a[n - 1], y[n - 1], t[n - 2] if n >= 2 else None, ctrl)
    for i in range(n - 2, -1, -1):
        ci = t[i - 1] if i >= 1 else None
        if ci is not None:
            b.cx(ci, t[i])
        b.and_u(a[i], y[i], t[i])
        _gidney_sum(b, a[i], y[i], ci, ctrl)
    if t:
        pool.put(t)


def _gidney_carry(b: RevBuilder, a: Reg, y: Reg, z: Qubit, pool: AncillaPool,
                  ctrl: Qubit | None = None) -> None:
    """z ^= ctrl ∧ carry(a + y), a e y restaurados.  n Toffolis (n+1 com ctrl).

    Ancillas n−1 (n com ctrl).
    """
    n = _check_same_len(a, y)
    t = pool.get(n - 1) if n >= 2 else []
    fwd = RevBuilder()
    _gidney_compute(fwd, a, y, t)
    b.extend(fwd.ops)
    _gidney_top_carry(b, a, y, t, z, pool, ctrl)
    b.extend_inverse(fwd.ops)
    if t:
        pool.put(t)


# ---------------------------------------------------------------------------
# Somadores, subtratores e comparadores públicos
# ---------------------------------------------------------------------------
def add(b: RevBuilder, a: Reg, y: Reg, pool: AncillaPool, cout: Qubit | None = None,
        impl: str = "ttk") -> None:
    """y ← y + a (mod 2^n); ``cout ^= [a + y ≥ 2^n]``; a preservado.

    Toffolis: ``impl='ttk'`` 2n−2 (2n−1 com cout), 0 ancillas;
    ``impl='cdkm'`` 2n (com ou sem cout: o carry sai por CX no topo), 1 ancilla;
    ``impl='gidney'`` n−1 (n com cout), n−1 ancillas (and_c/and_u).
    """
    _check_impl(impl)
    _check_same_len(a, y)
    _check_distinct(a, y, cout)
    if impl == "ttk":
        _ttk_add(b, a, y, z=cout)
    elif impl == "cdkm":
        _cdkm_add(b, a, y, pool, z=cout)
    else:
        _gidney_add(b, a, y, pool, z=cout)


def sub(b: RevBuilder, a: Reg, y: Reg, pool: AncillaPool, bout: Qubit | None = None,
        impl: str = "ttk") -> None:
    """y ← y − a (mod 2^n); ``bout ^= [y < a]`` (borrow).  Inverso exato de :func:`add`.

    Mesmos custos de :func:`add`.
    """
    b.inverse_of(add, a, y, pool, cout=bout, impl=impl)


def cadd(b: RevBuilder, ctrl: Qubit, a: Reg, y: Reg, pool: AncillaPool,
         cout: Qubit | None = None, impl: str = "ttk") -> None:
    """y ← y + ctrl·a (mod 2^n); ``cout ^= ctrl ∧ [a + y ≥ 2^n]``.  ctrl=0 ⇒ identidade exata.

    ``impl='ttk'``: 3n−2 Toffolis sem ancilla; com cout soma de n+1 bits (a‖pad, y‖cout)
    com 1 ancilla de padding: 3n+1.  ``impl='cdkm'`` (MAJ + UMA controlada): 3n (+1 com
    cout), 1 ancilla.  ``impl='gidney'``: 2n−1 (2n+1 com cout), n−1 ancillas (n com cout).
    """
    _check_impl(impl)
    _check_same_len(a, y)
    _check_distinct(ctrl, a, y, cout)
    if impl == "ttk":
        if cout is None:
            _ttk_add(b, a, y, ctrl=ctrl)
        else:
            pad = pool.get1()
            _ttk_add(b, list(a) + [pad], list(y) + [cout], ctrl=ctrl)
            pool.put([pad])
    elif impl == "cdkm":
        _cdkm_add(b, a, y, pool, z=cout, ctrl=ctrl)
    else:
        _gidney_add(b, a, y, pool, z=cout, ctrl=ctrl)


def csub(b: RevBuilder, ctrl: Qubit, a: Reg, y: Reg, pool: AncillaPool,
         bout: Qubit | None = None, impl: str = "ttk") -> None:
    """y ← y − ctrl·a (mod 2^n); ``bout ^= ctrl ∧ [y < a]``.  Inverso de :func:`cadd`."""
    b.inverse_of(cadd, ctrl, a, y, pool, cout=bout, impl=impl)


def lt(b: RevBuilder, x: Reg, y: Reg, out: Qubit, pool: AncillaPool,
       ctrl: Qubit | None = None, impl: str = "ttk") -> None:
    """out ^= ctrl ∧ [x < y]  (sem sinal, n bits); x e y preservados.

    [x < y] = carry-out de (¬x + y) com carry-in 0.  ``impl='ttk'`` sem ctrl: 2n−1 Toffolis,
    0 ancillas.  ``impl='ttk'`` com ctrl ou ``impl='cdkm'``: cadeia MAJ com 1 ancilla,
    2n Toffolis (+1 com ctrl: CCX(ctrl, carry, out)).  ``impl='gidney'``: n Toffolis
    (n+1 com ctrl), n−1 ancillas (n com ctrl).
    """
    _check_impl(impl)
    _check_same_len(x, y)
    _check_distinct(x, y, out, ctrl)
    for qb in x:
        b.x(qb)
    if impl == "gidney":
        _gidney_carry(b, x, y, out, pool, ctrl)
    elif ctrl is None and impl == "ttk":
        _ttk_carry(b, x, y, out)
    else:
        _cdkm_carry(b, x, y, out, pool, ctrl)
    for qb in x:
        b.x(qb)


def _load(b: RevBuilder, K: Reg, value: int, ctrl: Qubit | None) -> None:
    """K ^= ctrl·value (CX) ou value (X)."""
    if ctrl is None:
        b.x_const(K, value)
    else:
        b.cx_const(ctrl, K, value)


def lt_const(b: RevBuilder, x: Reg, C: int, out: Qubit, pool: AncillaPool,
             ctrl: Qubit | None = None, impl: str = "ttk") -> None:
    """out ^= ctrl ∧ [x < C] para constante clássica C; x preservado.

    C ≤ 0: nada.  C ≥ 2^m: out ^= ctrl (CX/X).  Caso geral C = C'·2^k (C' ímpar): como
    x < C'·2^k ⇔ ⌊x/2^k⌋ < C', compara só ``x[k:]`` com ``K ← ctrl·C'`` (carregado por CX;
    com ctrl=0 a comparação vira [x < 0] = 0).  Com w = m−k: Toffolis 2w−1, ancillas w
    (``impl='gidney'``: w Toffolis, 2w−1 ancillas).
    """
    m = len(x)
    _check_distinct(x, out, ctrl)
    if C <= 0:
        return
    if C >> m:
        if ctrl is None:
            b.x(out)
        else:
            b.cx(ctrl, out)
        return
    k = _tz(C)
    xs = list(x[k:])
    K = pool.get(len(xs))
    _load(b, K, C >> k, ctrl)
    lt(b, xs, K, out, pool, impl=impl)
    _load(b, K, C >> k, ctrl)
    pool.put(K)


def add_const(b: RevBuilder, C: int, y: Reg, pool: AncillaPool, ctrl: Qubit | None = None,
              cout: Qubit | None = None, impl: str = "ttk") -> None:
    """y ← y + ctrl·C (mod 2^m); ``cout ^= ctrl ∧ [y + C ≥ 2^m]``.

    C é reduzido mod 2^m (com cout exige-se 0 ≤ C < 2^m).  C ≡ 0: nada.  C = C'·2^k:
    soma ``K ← ctrl·C'`` (carregado por CX) a ``y[k:]``: os k bits baixos não mudam e o carry
    é o mesmo.  Com w = m−k: Toffolis 2w−2 (2w−1 com cout), ancillas w (o registrador K);
    ``impl='gidney'``: w−1 (w com cout) Toffolis, 2w−1 ancillas.
    """
    m = len(y)
    _check_distinct(y, ctrl, cout)
    if cout is not None and (C < 0 or C >> m):
        raise ValueError("add_const com cout exige 0 <= C < 2^m")
    C %= 1 << m
    if C == 0:
        return
    k = _tz(C)
    ys = list(y[k:])
    K = pool.get(len(ys))
    _load(b, K, C >> k, ctrl)
    add(b, K, ys, pool, cout=cout, impl=impl)
    _load(b, K, C >> k, ctrl)
    pool.put(K)


def sub_const(b: RevBuilder, C: int, y: Reg, pool: AncillaPool, ctrl: Qubit | None = None,
              bout: Qubit | None = None, impl: str = "ttk") -> None:
    """y ← y − ctrl·C (mod 2^m); ``bout ^= ctrl ∧ [y < C]``.  Inverso de :func:`add_const`."""
    b.inverse_of(add_const, C, y, pool, ctrl=ctrl, cout=bout, impl=impl)


def is_zero(b: RevBuilder, reg: Reg, out: Qubit, pool: AncillaPool,
            ctrl: Qubit | None = None, mbu: bool = False) -> None:
    """out ^= ctrl ∧ [reg == 0] via :func:`~ecdlp_opt.core.mcx` com ctrl_state.

    k = len(reg) (+1 com ctrl) controles: Toffolis = mcx(k) = 2k−3 (k≥3; 1 se k=2; 0 se k≤1),
    ou k−1 com ``mbu=True`` (escada and_c/and_u); ancillas max(k−2, 0).
    """
    _check_distinct(reg, out, ctrl)
    controls = ([ctrl] if ctrl is not None else []) + list(reg)
    states = ([1] if ctrl is not None else []) + [0] * len(reg)
    mcx(b, controls, out, pool, ctrl_state=states, mbu=mbu)


# ---------------------------------------------------------------------------
# Aritmética modular exata
# ---------------------------------------------------------------------------
def mod_add(b: RevBuilder, x: Reg, y: Reg, q: int, pool: AncillaPool,
            ctrl: Qubit | None = None, adder: str = "cdkm") -> None:
    """y ← y + ctrl·x mod q, exato para x, y ∈ [0, q) (inclusive x + y = q); x preservado.

    Construção (Alg. 8 de [Roetteler et al.]/Schrottenloher com comparações completas):
      1. ``ay`` ← ancilla; (c)add x em y com carry-out em ay ⇒ S = y‖ay = y + ctrl·x < 2q.
      2. K ← q; ``y‖ay −= q`` (sub n bits com borrow em ay): ay = [S < q] = sinal
         (se ay já era 1, y = S − 2^n < q e o borrow o zera).
      3. K ← ay·q (Clifford); y += K (mod 2^n) ⇒ y = S mod q; K ← 0.
      4. ay = [não houve redução] = 1 ⊕ ctrl·[y' < x]  ⇒  ``ay ^= ctrl ∧ [y' < x]``; X(ay).
    Ancillas: pico n+1 (K + ay); com ``adder='cdkm'`` o somador controlado usa 1 ancilla de
    padding e o comparador controlado 1 ancilla de carry, mas só enquanto K está livre.
    Toffolis (``adder='cdkm'``): 8n−5 sem ctrl; 9n−1 com ctrl.  ``adder='gidney'``: 4n−1 /
    5n+1, pico 2n.
    """
    n = _check_same_len(x, y)
    _check_mod(q, n)
    _check_distinct(x, y, ctrl)
    impl = _impl_of(adder)
    ay = pool.get1()
    if ctrl is None:
        add(b, x, y, pool, cout=ay, impl=impl)
    else:
        cadd(b, ctrl, x, y, pool, cout=ay, impl=impl)
    K = pool.get(n)
    b.x_const(K, q)
    sub(b, K, y, pool, bout=ay, impl=impl)
    b.cx_const(ay, K, q)        # K = (1 − ay)·q
    b.x_const(K, q)             # K = ay·q
    add(b, K, y, pool, impl=impl)
    b.cx_const(ay, K, q)        # K = 0
    pool.put(K)
    lt(b, y, x, ay, pool, ctrl=ctrl, impl=impl)
    b.x(ay)
    pool.put([ay])


def mod_sub(b: RevBuilder, x: Reg, y: Reg, q: int, pool: AncillaPool,
            ctrl: Qubit | None = None, adder: str = "cdkm") -> None:
    """y ← y − ctrl·x mod q (inverso exato de :func:`mod_add`; mesmos custos)."""
    b.inverse_of(mod_add, x, y, q, pool, ctrl=ctrl, adder=adder)


def mod_add_const(b: RevBuilder, C: int, y: Reg, q: int, pool: AncillaPool,
                  ctrl: Qubit | None = None, adder: str = "cdkm") -> None:
    """y ← y + ctrl·C mod q, y ∈ [0, q), C qualquer inteiro (reduzido mod q).

    Com D = q − C:  flag ← ctrl∧[y < D] como borrow de ``y −= ctrl·D``; ``y += flag·q``
    (mod 2^n); então flag = ctrl ∧ [y' ≥ C] e é limpa por ``flag ^= ctrl∧[y' < C]`` e
    ``flag ^= ctrl``.  Toffolis 6n−4−2·tz(C)−2·tz(D) (tz = zeros finais; como q é ímpar no
    máximo um dos dois é par); 0 se C ≡ 0.  Pico de ancillas n+1.
    """
    n = len(y)
    _check_mod(q, n)
    _check_distinct(y, ctrl)
    impl = _impl_of(adder)
    C %= q
    if C == 0:
        return
    D = q - C
    flag = pool.get1()
    sub_const(b, D, y, pool, ctrl=ctrl, bout=flag, impl=impl)
    add_const(b, q, y, pool, ctrl=flag, impl=impl)
    lt_const(b, y, C, flag, pool, ctrl=ctrl, impl=impl)
    if ctrl is None:
        b.x(flag)
    else:
        b.cx(ctrl, flag)
    pool.put([flag])


def mod_sub_const(b: RevBuilder, C: int, y: Reg, q: int, pool: AncillaPool,
                  ctrl: Qubit | None = None, adder: str = "cdkm") -> None:
    """y ← y − ctrl·C mod q  (= :func:`mod_add_const` com −C; mesmos custos para q − C)."""
    mod_add_const(b, (-C) % q, y, q, pool, ctrl=ctrl, adder=adder)


def mod_dbl(b: RevBuilder, x: Reg, q: int, pool: AncillaPool, adder: str = "cdkm") -> None:
    """x ← 2x mod q NO LUGAR (q ímpar, x ∈ [0, q)).

    1. a1 ← ancilla (MSB); rotação por SWAPs de ``x + [a1]`` ⇒ 2x em n+1 bits nas mesmas
       posições físicas (x[0] = 0, a1 = antigo x[n−1]).
    2. K ← q; ``x‖a1 −= q`` (borrow em a1) ⇒ a1 = [2x < q] (sinal).
    3. K ← a1·q; x += K (mod 2^n) ⇒ x = 2x mod q; K ← 0.
    4. Resultado ímpar ⇔ houve redução ⇒ a1 = 1 ⊕ x[0]: ``CX(x[0]→a1)``, ``X(a1)``.
    Toffolis 4n−3 (``adder='cdkm'``), pico n+1 (K + a1); ``adder='gidney'``: 2n−1, pico 2n.
    """
    n = len(x)
    _check_mod(q, n, odd=True)
    impl = _impl_of(adder)
    a1 = pool.get1()
    R = list(x) + [a1]
    for j in range(n, 0, -1):
        b.swap(R[j], R[j - 1])
    K = pool.get(n)
    b.x_const(K, q)
    sub(b, K, x, pool, bout=a1, impl=impl)
    b.cx_const(a1, K, q)
    b.x_const(K, q)
    add(b, K, x, pool, impl=impl)
    b.cx_const(a1, K, q)
    pool.put(K)
    b.cx(x[0], a1)
    b.x(a1)
    pool.put([a1])


def mod_halve(b: RevBuilder, x: Reg, q: int, pool: AncillaPool, adder: str = "cdkm") -> None:
    """x ← x/2 mod q (inverso exato de :func:`mod_dbl`; mesmos custos)."""
    b.inverse_of(mod_dbl, x, q, pool, adder=adder)


def mod_neg(b: RevBuilder, x: Reg, q: int, pool: AncillaPool, ctrl: Qubit | None = None,
            adder: str = "cdkm") -> None:
    """x ← −ctrl·x mod q, exato (0 ↦ 0), x ∈ [0, q).

    f ← ctrl ∧ [x ≠ 0] (is_zero); x ← ¬x se ctrl (CX); ``x += ctrl + f·q`` (mod 2^n) com a
    constante carregada em K por CX (¬x + 1 + q = q − x para x ≠ 0; ¬0 + 1 = 0); como
    [−x ≠ 0] = [x ≠ 0], f é descomputada recalculando-a sobre o resultado.
    Toffolis: 2·mcx(n) + 2n−2 = 6n−8 sem ctrl; 2·mcx(n+1) + 2n−2 = 6n−4 com ctrl
    (com ``adder='gidney'`` o is_zero usa a escada MBU: 2(n−1)+n−1 / 2n+n−1).
    Pico de ancillas n+1.
    """
    n = len(x)
    _check_mod(q, n)
    _check_distinct(x, ctrl)
    impl = _impl_of(adder)
    mbu = impl == "gidney"
    f = pool.get1()

    def flag(bb: RevBuilder) -> None:
        if ctrl is None:
            bb.x(f)
        else:
            bb.cx(ctrl, f)
        is_zero(bb, x, f, pool, ctrl=ctrl, mbu=mbu)

    flag(b)
    for qb in x:
        if ctrl is None:
            b.x(qb)
        else:
            b.cx(ctrl, qb)
    c1 = ((q + 1) % (1 << n)) ^ 1
    K = pool.get(n)

    def loadK(bb: RevBuilder) -> None:
        _load(bb, K, 1, ctrl)
        bb.cx_const(f, K, c1)

    loadK(b)
    add(b, K, x, pool, impl=impl)
    loadK(b)
    pool.put(K)
    flag(b)
    pool.put([f])


def _horner(b: RevBuilder, a: Reg, y: Reg, acc: Reg, q: int, pool: AncillaPool,
            ctrl: Qubit | None, sign: int, adder: str) -> None:
    """acc ← acc + sign·ctrl·a·y mod q por Horner no acumulador (a pode ser y)."""
    n = len(acc)
    _check_same_len(y, acc)
    _check_mod(q, n, odd=True)
    same = list(a) == list(y)
    if not same:
        _check_distinct(a, y, acc, ctrl)
    else:
        _check_distinct(y, acc, ctrl)
    op = mod_add if sign > 0 else mod_sub
    na = len(a)
    for _ in range(na - 1):
        mod_halve(b, acc, q, pool, adder=adder)
    for i in range(na - 1, -1, -1):
        if ctrl is None and not same:
            op(b, y, acc, q, pool, ctrl=a[i], adder=adder)
        else:
            # t ← ctrl ∧ a_i (o controle do mod_add não pode ser qubit do operando y).
            # 'cdkm': CCX/CCX (2 Toffolis); 'gidney': and_c/and_u (1 Toffoli).
            t = pool.get1()
            if ctrl is None:
                b.cx(a[i], t)
            elif adder == "gidney":
                b.and_c(ctrl, a[i], t)
            else:
                b.ccx(ctrl, a[i], t)
            op(b, y, acc, q, pool, ctrl=t, adder=adder)
            if ctrl is None:
                b.cx(a[i], t)
            elif adder == "gidney":
                b.and_u(ctrl, a[i], t)
            else:
                b.ccx(ctrl, a[i], t)
            pool.put([t])
        if i > 0:
            mod_dbl(b, acc, q, pool, adder=adder)


def mod_square_sub(b: RevBuilder, y: Reg, acc: Reg, q: int, pool: AncillaPool,
                   ctrl: Qubit | None = None, adder: str = "cdkm") -> None:
    """acc ← acc − ctrl·y² mod q; y preservado (passo 10 do Alg. 1 de Schrottenloher).

    Horner no acumulador: n−1 metades de acc, depois para i = n−1..0:
    ``t ← ctrl ∧ y_i`` (CCX; sem ctrl, CX — o controle não pode ser um qubit do operando y),
    ``acc −= t·y`` (mod_sub controlado), descomputa t e, se i > 0, ``acc ← 2acc``.
    Resultado: 2^{n−1}·acc/2^{n−1} − Σ_i 2^i y_i y = acc − y².

    **Identidade exata com ctrl=0 para qualquer y ∈ [0, 2^n)**: y nunca é escrito; todos os
    t_i valem 0, e mod_sub com controle 0 é a identidade exata para qualquer operando
    (a soma controlada e o comparador controlado não agem e as etapas de redução atuam sobre
    acc ∈ [0, q) válido); as n−1 metades e n−1 dobras atuam sobre acc ∈ [0, q) e são
    inversas exatas uma da outra.  Nenhuma ancilla fica suja em nenhum ponto.
    Toffolis: n·(9n−1) + 2(n−1)(4n−3) = 17n²−15n+6 (+2n com ctrl).  Pico n+2.
    """
    _horner(b, y, y, acc, q, pool, ctrl, -1, adder)


def mod_mul_add(b: RevBuilder, a: Reg, y: Reg, acc: Reg, q: int, pool: AncillaPool,
                ctrl: Qubit | None = None, adder: str = "cdkm") -> None:
    """acc ← acc + ctrl·a·y mod q (a, y ∈ [0, q), registradores distintos); a, y preservados.

    Horner como em :func:`mod_square_sub`; sem ctrl o bit a_i controla diretamente o
    mod_add.  Toffolis 17n²−15n+6 (+2n com ctrl); pico n+1 (n+2 com ctrl).
    """
    if list(a) == list(y):
        raise ValueError("use registradores distintos (para y² veja mod_square_sub)")
    _check_same_len(a, y)
    _horner(b, a, y, acc, q, pool, ctrl, +1, adder)


# ---------------------------------------------------------------------------
# Fórmulas de custo exatas: (Toffolis, pico de ancillas)
# ---------------------------------------------------------------------------
def cost_add(n: int, cout: bool = False, impl: str = "ttk") -> tuple[int, int]:
    """(Toffolis, pico de ancillas) de :func:`add`/:func:`sub`."""
    if impl == "ttk":
        return (2 * n - 1 if cout else 2 * n - 2), 0
    if impl == "cdkm":
        return 2 * n, 1
    return (n if cout else n - 1), n - 1


def cost_cadd(n: int, cout: bool = False, impl: str = "ttk") -> tuple[int, int]:
    """(Toffolis, pico) de :func:`cadd`/:func:`csub`."""
    if impl == "ttk":
        return (3 * n + 1, 1) if cout else (3 * n - 2, 0)
    if impl == "cdkm":
        return 3 * n + (1 if cout else 0), 1
    return (2 * n + 1, n) if cout else (2 * n - 1, n - 1)


def cost_lt(n: int, ctrl: bool = False, impl: str = "ttk") -> tuple[int, int]:
    """(Toffolis, pico) de :func:`lt`."""
    if impl == "gidney":
        return (n + 1, n) if ctrl else (n, n - 1)
    if impl == "ttk" and not ctrl:
        return 2 * n - 1, 0
    return 2 * n + (1 if ctrl else 0), 1


def cost_lt_const(m: int, C: int, impl: str = "ttk") -> tuple[int, int]:
    """(Toffolis, pico) de :func:`lt_const` (w = m − zeros finais de C)."""
    if C <= 0 or C >> m:
        return 0, 0
    w = m - _tz(C)
    t, p = cost_lt(w, impl=impl)
    return t, w + p


def cost_add_const(m: int, C: int, cout: bool = False, impl: str = "ttk") -> tuple[int, int]:
    """(Toffolis, pico) de :func:`add_const`/:func:`sub_const`."""
    C %= 1 << m
    if C == 0:
        return 0, 0
    w = m - _tz(C)
    t, p = cost_add(w, cout=cout, impl=impl)
    return t, w + p


def cost_is_zero(n: int, ctrl: bool = False, mbu: bool = False) -> tuple[int, int]:
    """(Toffolis, pico) de :func:`is_zero` (k = n + ctrl controles)."""
    k = n + (1 if ctrl else 0)
    tof = (k - 1 if k >= 2 else 0) if mbu else toffoli_cost_mcx(k)
    return tof, max(k - 2, 0)


def cost_mod_add(n: int, ctrl: bool = False, adder: str = "cdkm") -> tuple[int, int]:
    """(Toffolis, pico) de :func:`mod_add`/:func:`mod_sub`.

    'cdkm': 8n−5 (9n−1 com ctrl), pico n+1.  'gidney': 4n−1 (5n+1 com ctrl), pico 2n.
    """
    if adder == "cdkm":
        return (9 * n - 1 if ctrl else 8 * n - 5), n + 1
    return (5 * n + 1 if ctrl else 4 * n - 1), 2 * n


def cost_mod_dbl(n: int, adder: str = "cdkm") -> tuple[int, int]:
    """(Toffolis, pico) de :func:`mod_dbl`/:func:`mod_halve`: 4n−3 / n+1 ('gidney': 2n−1 / 2n)."""
    if adder == "cdkm":
        return 4 * n - 3, n + 1
    return 2 * n - 1, 2 * n


def cost_mod_add_const(n: int, q: int, C: int, adder: str = "cdkm") -> tuple[int, int]:
    """(Toffolis, pico) de :func:`mod_add_const`.

    'cdkm': 6n − 4 − 2·tz(C) − 2·tz(q−C), pico n+1.
    'gidney': 3n − 1 − tz(C) − tz(q−C), pico 2n.   (0, 0) se C ≡ 0 (mod q).
    """
    C %= q
    if C == 0:
        return 0, 0
    D = q - C
    if adder == "cdkm":
        return 6 * n - 4 - 2 * _tz(C) - 2 * _tz(D), n + 1
    return 3 * n - 1 - _tz(C) - _tz(D), 2 * n


def cost_mod_neg(n: int, ctrl: bool = False, adder: str = "cdkm") -> tuple[int, int]:
    """(Toffolis, pico) de :func:`mod_neg` (n ≥ 2).

    'cdkm': 6n−8 (6n−4 com ctrl), pico n+1.  'gidney': 3n−3 (3n−1 com ctrl), pico 2n.
    """
    if adder == "cdkm":
        return (6 * n - 4 if ctrl else 6 * n - 8), n + 1
    return (3 * n - 1 if ctrl else 3 * n - 3), 2 * n


def cost_mod_square_sub(n: int, ctrl: bool = False, adder: str = "cdkm") -> tuple[int, int]:
    """(Toffolis, pico) de :func:`mod_square_sub`.

    'cdkm': n(9n−1) + 2(n−1)(4n−3) = 17n²−15n+6 (+2n com ctrl), pico n+2.
    'gidney': n(5n+1) + 2(n−1)(2n−1) = 9n²−5n+2 (+n com ctrl), pico 2n+1.
    """
    if adder == "cdkm":
        return 17 * n * n - 15 * n + 6 + (2 * n if ctrl else 0), n + 2
    return 9 * n * n - 5 * n + 2 + (n if ctrl else 0), 2 * n + 1


def cost_mod_mul_add(n: int, ctrl: bool = False, adder: str = "cdkm") -> tuple[int, int]:
    """(Toffolis, pico) de :func:`mod_mul_add`: mesmos Toffolis de :func:`cost_mod_square_sub`;
    pico n+1 / 2n sem ctrl (o bit a_i controla direto), n+2 / 2n+1 com ctrl."""
    tof, _ = cost_mod_square_sub(n, ctrl=ctrl, adder=adder)
    if adder == "cdkm":
        return tof, n + 2 if ctrl else n + 1
    return tof, 2 * n + 1 if ctrl else 2 * n


__all__ = [
    "add", "sub", "cadd", "csub", "lt", "lt_const", "add_const", "sub_const", "is_zero",
    "mod_add", "mod_sub", "mod_add_const", "mod_sub_const", "mod_dbl", "mod_halve",
    "mod_neg", "mod_square_sub", "mod_mul_add",
    "cost_add", "cost_cadd", "cost_lt", "cost_lt_const", "cost_add_const", "cost_is_zero",
    "cost_mod_add", "cost_mod_dbl", "cost_mod_add_const", "cost_mod_neg",
    "cost_mod_square_sub", "cost_mod_mul_add",
]
