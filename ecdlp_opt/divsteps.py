"""Circuito de inversão modular por *divsteps* com decodificação de ramo (§3–§5 de
``docs/DIVSTEPS.md``; Gu et al., arXiv:2610.22367v1, SI II.1 e Apêndice A).

Blocos públicos
---------------
* :func:`inplace_div` — **D**: ``|w⟩|a⟩ → |w⟩|a·w⁻¹ mod q⟩`` (w = 0 ⇒ identidade com o plano
  exato; ver "ramo w = 0").
* :func:`inplace_mul_dv` — **M**: ``|e⟩|λ⟩ → |e⟩|λ·e mod q⟩`` (e = 0 ⇒ identidade).

Ambos são EXATOS para todo x, y ∈ [0, q) com o plano exato (:meth:`DivstepsPlan.exact`,
parâmetros exaustivos de :func:`ecdlp_opt.divsteps_model.exact_params`) e um back-end exato
(:class:`~ecdlp_opt.modbackend.GenericBackend` ou ``SparseBackend`` exato); M∘D = D∘M = id
(X inalterado).  O resultado termina nos MESMOS qubits de Y e X é devolvido nos seus
próprios qubits.  Com parâmetros orçamentados (:meth:`DivstepsPlan.secp256k1`) e o
``SparseBackend`` orçamentado as falhas são as do modelo (caminhada fora do layout:
:func:`ecdlp_opt.divsteps_model.walk_failures`) mais as da aritmética truncada.

Os blocos emitem só ``x/cx/ccx/swap/cswap/and_c/and_u`` e as medições com chave
``mbu:<chave>``/``zfix:<chave>`` (portanto NÃO têm ``inverse_of``: D e M são escritos
explicitamente, e M não é o inverso literal de D).  Ancillas do ``pool``, devolvidas limpas;
qubits físicos = ``pool.num_created`` + 2n (X e Y).

Caminhada (estado (z, f, g, fv, gv), início (0, p, w, 0, 1), T passos fixos SEM congelamento)
--------------------------------------------------------------------------------------------
Campos com sinal (complemento de dois) como LISTAS de qubits little-endian: g e f com
``Wfg(k)`` qubits, fv e gv com ``Wv(k)`` qubits no estado antes do passo k (layout do plano);
"RA = [g | fv]" e "RB = [f | gv]" são só a contabilidade (≤ 2R qubits).  Estender um campo =
CX do bit de sinal num qubit novo; encolher = CX do novo topo no topo antigo (que fica 0 se o
valor cabe) e devolver o qubit.  z (``Wz`` qubits) e a pilha (``K`` qubits) são fixos.

**Passo direto F_k** (layout k → k+1):

1. ``b ← g[0]`` (CX num qubit novo); ``s ← b ∧ ¬z[sinal]`` (``and_c``; s = 1 ⇔ troca).
2. Núcleo reversível U_k (:func:`_core_events`, controlado por s e b):
   ``cswap(s; g↔f, fv↔gv)``; ``CX(s → z)`` (z ← ¬z = −z−1); ``CX(s → g)``, ``CX(s → gv)``;
   +1 bit de sinal em g e gv; ``g ← g + b·f + s`` e ``gv ← gv + b·fv + s`` (somador CDKM
   controlado com *carry-in* s e extensão de sinal VIRTUAL do operando, :func:`_cadd_cin_sext`);
   *relabel*: o LSB de g (= 0) vira o novo LSB de fv (g ← g/2, fv ← 2fv sem portas);
   larguras ajustadas para o layout k+1 (primeiro encolhe, depois estende).  Com s = 1 isso
   dá (−z−1, g, (g−f)/2, 2gv, gv−fv); com s = 0, (z, f, (g+b·f)/2, 2fv, gv+b·fv).
3. ``b ← b ⊕ s``; ``s ← s ⊕ fv'[1]`` (zera s: fv' ≡ 2 mod 4 ⇔ troca).  Agora b = amb ∧ b.
4. Cadeia P_1 = [z_mid < 0] ∧ ¬fv'[1], P_i = P_{i−1} ∧ ¬fv'[i] (i ≤ J = max(jstore−1, 1);
   z_mid = z' − 1 é o valor do registrador z neste ponto); ``cond = P_J`` (decisão ambígua
   de profundidade ≥ jstore); *push* de b controlado por cond (K ``cswap``); descomputa a
   cadeia (``and_u``).  Omitido se K = 0.
5. ``mbu(b, chave_k)`` (fase pendente (−1)^{m·b}; b = 0 exceto nas ambíguas decodificáveis).
6. ``z ← z + 1`` (incrementador com escada ``and_c``/``and_u``: Wz − 2 Toffolis).

**Passo reverso R_k** (estado k+1 → k; k = T−1 … 0): ``z ← z − 1``; cadeia P (como em F);
``e_j = P_{j−1} ⊕ P_j`` no lugar (= amb ∧ [v2(fv') = j]), j = 2..jstore−1;
``b ← ⊕_j e_j ∧ regra_j(u', q)`` (ANF de :func:`ecdlp_opt.divsteps_model.decoder_anf` com
u = f' ou gv' — a forma de menor custo —, q[i] = fv'[j+i]; avaliada por uma *trie* de
monômios: 1 Toffoli por nó, :func:`decoder_program`); ``zfix(b, chave_k)``; *pop*
controlado por cond (b = 0 quando cond = 1); descomputa e_j e a cadeia; ``b ← b ⊕ fv'[1]``
(⊕ s); ``s ← fv'[1]``; ``U_k⁻¹`` (os mesmos eventos de U_k em ordem reversa, com *relabel*
inverso); ``s ← s ⊕ b ∧ ¬z[sinal]`` (``and_u``); ``b ← b ⊕ g[0]``.  Diferenças em relação
ao texto de docs/DIVSTEPS.md §3 (mesma semântica): ``z ← z + 1`` fica FORA de U_k, depois da
análise (assim "z' ≤ 0" é só o bit de sinal de z_mid = z' − 1, sem comparador); o bit
decodificado d é escrito direto em b ANTES do *pop* (d = 0 quando cond = 1), o que dispensa
o qubit d e sua descomputação; e_j = P_{j−1} ⊕ P_j sai da cadeia por CX (0 Toffoli); s só é
alocado para U_k⁻¹ (1 qubit a menos no pico da caminhada reversa).

O *relabel* (qubits que migram entre campos, extensões e encolhimentos) é gravado uma vez por
passo com qubits marcadores (:func:`_core_events`: lista de eventos ``('ops', portas)``,
``('alloc', marcador)``, ``('free', marcador)``) e executado em qualquer sentido
(:func:`_run_events` / :func:`_run_events_inverse`): no inverso, ``free`` vira alocação de
um qubit limpo e ``alloc`` vira devolução.

Blocos D e M (docs/DIVSTEPS.md §5)
----------------------------------
D: ``zf ← [X = 0]``; ``cx_const(zf, X, w*)`` (w* = :attr:`DivstepsPlan.wstar`, 1 no exato);
F (T passos sobre X, que vira parte de g); σ ← sinal de f (f = ±1); zera f e gv (padrões
±1, ±p por CX controlado por σ, 0 Toffoli) e devolve g, f, gv ao pool; ``acc ← Y·fv``
(``mod_mul_add_signed`` com ``acc_zero``); ``mod_neg(acc, ctrl=σ)``; T ``mod_halve``
(acc = f·fv·2^{−T}·a = a·w⁻¹); ``mbu`` em cada bit de Y; troca acc ↔ Y; restaura f, gv
a partir de σ e limpa σ; R; zera as constantes (f = p, gv = 1) e devolve w aos qubits de X
(SWAPs); correção de fase: ``T' ← X·Y`` (= a), ``zfix`` bit a bit, descomputa T' (circuito
inverso); desfaz o truque do zero.
M: truque do zero; ``T' ← X·Y`` (= λ·e); ``mbu`` nos bits de Y; troca T' ↔ Y; F; σ; zera
RB; ``acc ← Y·fv·(−1)^σ·2^{−T}`` (= λ); ``zfix`` bit a bit em acc; desfaz acc (inverso
exato dos mesmos passos); restaura RB; R; devolve X; desfaz o truque do zero.

Ramo w = 0: w* = 1 no plano exato (D(0, a) = a, M(0, λ) = λ).  No orçamentado
w* = ``chosen.zero_substitute`` do JSON (w = 1 falha deterministicamente nos layouts
amostrados): D(0, a) = a·w*⁻¹ e M(0, λ) = λ·w* — M∘D = id continua valendo com o mesmo X.

Custos (Toffolis; ``and_u`` = 0): ver :func:`cost_formula` (fórmula exata, conferida contra o
circuito em ``tests/test_divsteps.py``).  Por passo, com A = Wfg(k), B = Wv(k) e L_k ancillas
para os somadores híbridos do núcleo (:func:`_walk_lows`; ``walk_hybrid='auto'``):
F_k = 1 + 4(A + B) + 4 − min(L_k, A) − min(L_k, B) + [K > 0]·(J + K) + max(Wz − 2, 0);
R_k = max(Wz − 2, 0) + [K > 0 ou jstore > 2]·J + Σ_j custo_j + [K > 0]·K + 4(A + B) + 4
      − min(L_k, A) − min(L_k, B),
com custo_j do decodificador de profundidade j (:func:`decoder_program`: mudança de base
:data:`GV_BASIS_OPS`, 1, 1, 3, 5, 11, 35 Toffolis para j = 2..7 sem saturação).
Qubits: :func:`qubit_layout` (pico previsto por fase = medido com o pool).  Medidos com
:func:`cost_inplace_div`/:func:`cost_inplace_mul_dv` (``CountingBuilder``, ≈ 6 s, 80 MB).

Otimizações do loop SOTA (nov/2026; docs/DIVSTEPS.md §9, SOTA_ATINGIDO.md)
--------------------------------------------------------------------------
* somadores controlados HÍBRIDOS (Gidney nos L bits baixos + CDKM): no núcleo da caminhada
  (L_k = ancillas livres sob o pico simples do bloco), nas multiplicações n×n (``mul_spare``)
  e no produto escalado (``spare=0``: L = W − 1 sem subir o pico);
* produto escalado por Horner LSB-first com as T metades embutidas (sem as m − 1 dobras) e
  **dobra de fv** (:func:`fold_spec`/:func:`_fold`: fv ≡ L + H·c, n termos sem sinal);
* decodificadores por **mudança de base** (CX no lugar + parte linear em 1 Toffoli);
* larguras por passo justas (margem de 3 bits; ``resultados/divsteps_params_secp256k1.json``).

Resultados (secp256k1, ``DivstepsPlan.secp256k1()``: T = 533, jstore = 7, R = 292, K = 32,
Wz = 7, Σ larguras 152 812; ``SparseBackend.secp256k1(budget=True)``, W = 58, K_cmp = 27)
---------------------------------------------------------------------------------------
=====  ======  ==========  ==============  =========  ========  ==================  =========
bloco  qubits  Toffolis    prof. Toffoli   F          R         produto (+ dobra)   mul n
=====  ======  ==========  ==============  =========  ========  ==================  =========
D      901     1 867 633   1 864 507       608 867    619 612   236 006 ×1 + 2 240  200 199 ×2
M      901     1 903 440   1 900 315       608 867    619 612   236 006 ×2 + 2 240  200 199 ×1
=====  ======  ==========  ==============  =========  ========  ==================  =========

R inclui 11 278 Toffolis de decodificadores; 789 medições (T + n) por bloco.  O pico (901)
ocorre no produto escalado: Y, acc, fv (290), z, pilha, [w = 0], σ e as 58 ancillas do
Horner; a caminhada usa os qubits que sobram sob esse pico nos somadores híbridos do núcleo
(o pico do bloco não muda).  Antes do loop: D 2 118 702 / M 2 181 074 Toffolis, com o mesmo
pico.  Comparação (artigo, Tabela S3 e p. 13): adição de pontos completa com 4,0·10⁶
Toffolis e 935 qubits, as quatro caminhadas somando 2,5·10⁶ (aqui 4 × ≈ 0,61·10⁶).
Simulação conferida (``StreamSimBuilder``) de D, M e M∘D em 256 pares aleatórios: ≈ 4 s
por bloco; todas corretas (o modelo prevê 0 falhas nesses w).  Entradas estruturadas que o
modelo reprova (w = 1, 3, p − 1, 2^100) são detectadas (``OracleCheckError``: ancilla suja).
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Sequence

from qiskit.circuit import Qubit

from . import arith
from .core import AncillaPool, RevBuilder
from .divsteps_model import (SECP256K1_P, decoder_anf, decoder_truth_table, exact_params,
                             mobius, signed_width, zero_substitute)
from .modbackend import GenericBackend, ModBackend

Reg = Sequence[Qubit]

#: JSON com os parâmetros orçamentados de secp256k1 (``scripts/divsteps_params.py``).
DEFAULT_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "resultados", "divsteps_params_secp256k1.json")


# ---------------------------------------------------------------------------
# Plano de layout
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DivstepsPlan:
    """Parâmetros de layout da caminhada (um por passo) e do ramo w = 0.

    ``Wfg[k]``, ``Wv[k]`` (k = 0..T): larguras com sinal de f/g e fv/gv no estado antes do
    passo k; ``K``: tamanho da pilha; ``Wz``: largura de z; ``jstore``: profundidade a partir
    da qual a decisão ambígua é empilhada (≤ 2: todas); ``wstar``: substituto do ramo w = 0
    (1 no exato); ``mode``: ``'exact'`` (exaustivo) ou ``'budgeted'`` (amostrado).
    """

    p: int
    T: int
    jstore: int
    Wfg: tuple
    Wv: tuple
    K: int
    Wz: int
    wstar: int = 1
    mode: str = "exact"
    Kcap: tuple = ()

    def __post_init__(self):
        p, T = self.p, self.T
        if p < 3 or p % 2 == 0:
            raise ValueError("p deve ser ímpar >= 3")
        if len(self.Wfg) != T + 1 or len(self.Wv) != T + 1:
            raise ValueError("Wfg e Wv devem ter T + 1 entradas")
        if T < 1:
            raise ValueError("T >= 1")
        if self.Wfg[0] < signed_width(p):
            raise ValueError("Wfg[0] deve comportar f = p")
        if min(self.Wfg) < 1 or min(self.Wv) < 2 or self.Wv[0] < 2:
            raise ValueError("larguras mínimas: Wfg >= 1, Wv >= 2")
        if self.Wv[T] < signed_width(p):
            raise ValueError("Wv[T] deve comportar gv = ±p")
        if self.Wz < 1 or self.K < 0:
            raise ValueError("Wz >= 1 e K >= 0")
        if not 1 <= self.wstar < p:
            raise ValueError("wstar deve estar em [1, p)")
        if self.Kcap and (len(self.Kcap) != T or
                          not all(0 <= c <= max(self.K - 1, 0) for c in self.Kcap)):
            raise ValueError("Kcap deve ter T entradas em [0, K − 1]")

    # -- propriedades -------------------------------------------------------
    @property
    def n(self) -> int:
        return self.p.bit_length()

    @property
    def R(self) -> int:
        """max_k (Wfg(k) + Wv(k)): largura de cada registrador empacotado RA/RB."""
        return max(a + b for a, b in zip(self.Wfg, self.Wv))

    @property
    def J(self) -> int:
        """Comprimento da cadeia P (flags de profundidade): max(jstore − 1, 1)."""
        return max(self.jstore - 1, 1)

    @property
    def depths(self) -> range:
        """Profundidades decodificadas no passo reverso: j = 2..jstore−1."""
        return range(2, max(self.jstore, 2))

    def layout(self, k: int) -> tuple[int, int]:
        return self.Wfg[k], self.Wv[k]

    def cap(self, k: int) -> int:
        """Posições da pilha deslocadas no passo k (*push*/*pop*): ``Kcap[k]`` = cota para o nº
        de decisões já empilhadas antes do passo k (vazio: K − 1, a pilha inteira)."""
        return self.Kcap[k] if self.Kcap else max(self.K - 1, 0)

    def as_config(self) -> dict:
        """Dict no formato de ``divsteps_model.walk_failures``."""
        out = {"T": self.T, "jstore": self.jstore, "Wfg": list(self.Wfg),
               "Wv": list(self.Wv), "K": self.K, "Wz": self.Wz}
        if self.Kcap:
            out["Kcap"] = list(self.Kcap)
        return out

    # -- construtores -------------------------------------------------------
    @classmethod
    def exact(cls, p: int, jstore: int = 5, T: int | None = None) -> "DivstepsPlan":
        """Plano EXATO (exaustivo sobre w ∈ [1, p); p < 2^20; em cache)."""
        return _exact_plan(p, jstore, T)

    @classmethod
    def from_config(cls, p: int, cfg: dict, wstar: int | None = None,
                    mode: str = "budgeted") -> "DivstepsPlan":
        """Plano a partir de um dict com T, jstore, Wfg, Wv, K, Wz (saída de ``exact_params``,
        ``sample_params`` ou ``chosen`` do JSON).  ``wstar=None``: usa
        ``cfg['zero_substitute']`` se houver, senão :func:`zero_substitute` (busca)."""
        if wstar is None:
            zs = cfg.get("zero_substitute")
            if isinstance(zs, dict):
                wstar = int(zs["w_hex"], 16)
            elif isinstance(zs, int):
                wstar = zs
            else:
                wstar = zero_substitute(p, cfg)
        return cls(p=p, T=int(cfg["T"]), jstore=int(cfg["jstore"]),
                   Wfg=tuple(int(x) for x in cfg["Wfg"]), Wv=tuple(int(x) for x in cfg["Wv"]),
                   K=int(cfg["K"]), Wz=int(cfg["Wz"]), wstar=int(wstar), mode=mode,
                   Kcap=tuple(min(int(x), int(cfg["K"]) - 1) for x in cfg.get("Kcap") or ())
                   if int(cfg["K"]) > 0 else ())

    @classmethod
    def secp256k1(cls, path: str | None = None) -> "DivstepsPlan":
        """Plano orçamentado escolhido para secp256k1 (``chosen`` do JSON de parâmetros)."""
        with open(path or DEFAULT_JSON, encoding="utf-8") as fh:
            d = json.load(fh)
        p = int(d["p"], 16) if isinstance(d["p"], str) else int(d["p"])
        if p != SECP256K1_P:
            raise ValueError("JSON não é de secp256k1")
        return cls.from_config(p, d["chosen"], mode="budgeted")


@lru_cache(maxsize=64)
def _exact_plan(p: int, jstore: int, T: int | None) -> DivstepsPlan:
    e = exact_params(p, jstore, T)
    if e["nonterminating"]:
        raise ValueError("T menor que t_max: o plano exato exige que toda caminhada termine")
    return DivstepsPlan(p=p, T=e["T"], jstore=jstore, Wfg=tuple(e["Wfg"]), Wv=tuple(e["Wv"]),
                        K=e["K"], Wz=e["Wz"], wstar=1, mode="exact",
                        Kcap=tuple(e["Kcap"]) if e["K"] > 0 else ())


def as_plan(q: int, plan, jstore: int = 5) -> DivstepsPlan:
    """Normaliza ``plan`` (None → exato; dict → :meth:`DivstepsPlan.from_config`)."""
    if plan is None:
        return DivstepsPlan.exact(q, jstore)
    if isinstance(plan, dict):
        mode = "exact" if plan.get("mode") == "exact" else "budgeted"
        return DivstepsPlan.from_config(q, plan, wstar=1 if mode == "exact" else None,
                                        mode=mode)
    if not isinstance(plan, DivstepsPlan):
        raise TypeError("plan deve ser DivstepsPlan, dict ou None")
    if plan.p != q:
        raise ValueError("plano de outro módulo")
    return plan


# ---------------------------------------------------------------------------
# Alocação de qubits ciente de X (os qubits de X circulam pelos campos)
# ---------------------------------------------------------------------------
class _Alloc:
    """Alocador sobre o ``pool`` que acompanha os qubits do registrador X.

    Os qubits de X entram na caminhada como parte de g e migram entre campos.  Quando um
    deles fica livre (|0>) é EMPRESTADO ao pool (``lend``), de modo que o pool o reutilize
    (inclusive na aritmética) em vez de criar qubits novos; :meth:`restore_x` devolve, no fim,
    o valor de w aos qubits originais de X por SWAPs e os retira do pool (``reclaim``).
    Estados de um qubit de X: ``'own'`` (com o bloco, fora do pool), ``'lent'`` (emprestado e
    livre no pool, ou em uso temporário por outro bloco) e ``'held'`` (emprestado e obtido de
    volta por este alocador).
    """

    def __init__(self, pool: AncillaPool, own: Reg):
        self.pool = pool
        self.state = {q: "own" for q in own}

    def get(self) -> Qubit:
        q = self.pool.get1()
        st = self.state.get(q)
        if st is not None:
            if st != "lent":  # pragma: no cover - erro de contabilidade
                raise RuntimeError("pool devolveu qubit de X que não estava emprestado")
            self.state[q] = "held"
        return q

    def get_n(self, k: int) -> list[Qubit]:
        return [self.get() for _ in range(k)]

    def free(self, q: Qubit) -> None:
        st = self.state.get(q)
        if st is None:
            self.pool.put([q])
        elif st == "own":
            self.pool.lend([q])
            self.state[q] = "lent"
        elif st == "held":
            self.pool.put([q])
            self.state[q] = "lent"
        else:  # pragma: no cover
            raise RuntimeError("qubit de X liberado duas vezes")

    def free_all(self, qs: Reg) -> None:
        for q in reversed(list(qs)):
            self.free(q)

    def restore_x(self, b: RevBuilder, g: list[Qubit], X: Reg) -> None:
        """Leva w (nos qubits ``g``: bits ≥ len(X) valem 0) para os qubits de X (SWAPs)."""
        n = len(X)
        for q in reversed(g[n:]):
            self.free(q)
        g = list(g[:n])
        pos = {q: i for i, q in enumerate(g)}
        for i, xi in enumerate(X):
            h = g[i]
            if h is xi:
                continue
            if xi in pos:                              # xi guarda o bit j > i
                j = pos[xi]
                b.swap(h, xi)
                g[j], pos[h] = h, j
                g[i], pos[xi] = xi, i
            else:                                      # xi livre no pool: retoma
                if self.state.get(xi) != "lent":  # pragma: no cover
                    raise RuntimeError("qubit de X perdido")
                self.pool.reclaim([xi])
                self.state[xi] = "own"
                b.swap(h, xi)
                del pos[h]
                g[i], pos[xi] = xi, i
                self.free(h)
        for xi in X:
            if self.state[xi] == "held":               # obtido do pool: só contabilidade
                self.pool.put([xi])
                self.pool.reclaim([xi])
                self.state[xi] = "own"
            elif self.state[xi] != "own":  # pragma: no cover
                raise RuntimeError("qubit de X fora do registrador")


# ---------------------------------------------------------------------------
# Portas auxiliares
# ---------------------------------------------------------------------------
def _maj(b: RevBuilder, c: Qubit, y: Qubit, a: Qubit) -> None:
    """MAJ(c, y, a): a ← maj(a, y, c); y ← y ⊕ a; c ← c ⊕ a (1 Toffoli)."""
    b.cx(a, y)
    b.cx(a, c)
    b.ccx(c, y, a)


def _uma_c(b: RevBuilder, c: Qubit, y: Qubit, a: Qubit, ctrl: Qubit) -> None:
    """UMA controlado: restaura a, c e escreve y ← y ⊕ ctrl·(a ⊕ c_i) (2 Toffolis)."""
    b.ccx(c, y, a)
    b.ccx(ctrl, c, y)
    b.cx(a, y)
    b.cx(a, c)


def _cadd_cin_sext(b: RevBuilder, ctrl: Qubit, cin: Qubit, a: Reg, y: Reg,
                   tmp: Reg = ()) -> None:
    """y ← y + ctrl·(sext(a) + cin) mod 2^{len(y)}, com len(y) = len(a) + 1.

    a (m bits, complemento de dois) é estendido VIRTUALMENTE em 1 bit (o topo de y recebe
    ctrl·a[m−1] antes de tudo); cin é o *carry-in* (restaurado).  a, cin e ctrl preservados;
    ctrl = 0 ⇒ identidade exata (para qualquer cin).

    * Sem ``tmp`` — CDKM: m MAJ, topo y[m] ^= ctrl·c_m (a[m−1] guarda c_m após a cadeia),
      m UMA controlados.  Toffolis 3m + 2; sem ancillas.
    * Com ``tmp`` (L = len(tmp) ≤ m qubits LIMPOS) — HÍBRIDO, como
      :func:`ecdlp_opt.sparse_arith.cadd_hybrid`: nos L bits baixos os carries da soma SEM
      controle a + y + cin (c_0 = cin) vão para ``tmp`` (c_{i+1} = c_i ⊕ (a_i ⊕ c_i)(y_i ⊕
      c_i): 1 ``and_c`` por bit) e, na descida, cada carry é descomputado por ``and_u``
      (0 Toffoli) e o bit de soma é y_i ^= ctrl·(a_i ⊕ c_i) (1 CCX); os m − L bits altos são o
      CDKM acima com *carry-in* c_L.  Toffolis 3m + 2 − L; ``tmp`` devolvido limpo.
    """
    m = len(a)
    L = len(tmp)
    if len(y) != m + 1 or m < 1:
        raise ValueError("_cadd_cin_sext exige len(y) = len(a) + 1 >= 2")
    if L > m:
        raise ValueError("_cadd_cin_sext: no máximo len(a) ancillas")
    b.ccx(ctrl, a[m - 1], y[m])
    for i in range(L):                                 # subida (Gidney, carries de a+y+cin)
        ci = cin if i == 0 else tmp[i - 1]
        b.cx(ci, a[i])
        b.cx(ci, y[i])
        b.and_c(a[i], y[i], tmp[i])
        b.cx(ci, tmp[i])
    if L < m:                                          # parte alta: CDKM com carry-in c_L
        ch = cin if L == 0 else tmp[L - 1]
        _maj(b, ch, y[L], a[L])
        for i in range(L + 1, m):
            _maj(b, a[i - 1], y[i], a[i])
        b.ccx(ctrl, a[m - 1], y[m])
        for i in range(m - 1, L, -1):
            _uma_c(b, a[i - 1], y[i], a[i], ctrl)
        _uma_c(b, ch, y[L], a[L], ctrl)
    else:                                              # L = m: c_m está em tmp[m − 1]
        b.ccx(ctrl, tmp[m - 1], y[m])
    for i in range(L - 1, -1, -1):                     # descida: and_u + bit de soma
        ci = cin if i == 0 else tmp[i - 1]
        b.cx(ci, tmp[i])
        b.and_u(a[i], y[i], tmp[i])
        b.cx(ci, y[i])
        b.ccx(ctrl, a[i], y[i])
        b.cx(ci, a[i])


def _inc(b: RevBuilder, z: Reg, alloc: _Alloc) -> None:
    """z ← z + 1 mod 2^{len(z)}: escada c_i = z_0 ∧ … ∧ z_{i−1} (``and_c``), z_i ^= c_i de cima
    para baixo com ``and_u`` logo depois.  Toffolis max(W − 2, 0); ancillas max(W − 2, 0)."""
    W = len(z)
    if W >= 3:
        c: dict[int, Qubit] = {}
        prev = z[0]
        for i in range(2, W):
            c[i] = alloc.get()
            b.and_c(prev, z[i - 1], c[i])
            prev = c[i]
        for i in range(W - 1, 1, -1):
            b.cx(c[i], z[i])
            b.and_u(c[i - 1] if i > 2 else z[0], z[i - 1], c[i])
            alloc.free(c[i])
    if W >= 2:
        b.cx(z[0], z[1])
    b.x(z[0])


def _dec(b: RevBuilder, z: Reg, alloc: _Alloc) -> None:
    """z ← z − 1 = ¬(¬z + 1) (mesmo custo de :func:`_inc`)."""
    for q in z:
        b.x(q)
    _inc(b, z, alloc)
    for q in z:
        b.x(q)


def _bit(field: Reg, i: int) -> Qubit:
    """Qubit do bit i de um campo com sinal (i ≥ len ⇒ bit de sinal)."""
    return field[min(i, len(field) - 1)]


# ---------------------------------------------------------------------------
# Núcleo U_k gravado com marcadores (relabel em qualquer sentido)
# ---------------------------------------------------------------------------
def _core_events(A: int, B: int, A1: int, B1: int, Wz: int, L: int = 0):
    """Grava o núcleo U_k (layout (A, B) → (A1, B1)) sobre qubits MARCADORES.

    Devolve ``(eventos, ins, outs, z, s, b)``: ``ins``/``outs`` = dict campo → lista de
    marcadores (g, f, fv, gv) antes/depois; ``eventos`` = lista de ``('ops', portas)``,
    ``('alloc', m)`` (qubit limpo novo) e ``('free', m)`` (qubit devolvido limpo).
    ``L``: ancillas para os somadores HÍBRIDOS (:func:`_cadd_cin_sext` com ``tmp``), alocadas
    só durante as duas somas.  Toffolis: (A + B) cswaps + (3A + 2 − min(L, A)) +
    (3B + 2 − min(L, B)).
    """
    def ph(k):
        return [Qubit() for _ in range(k)]

    g, f, fv, gv, z = ph(A), ph(A), ph(B), ph(B), ph(Wz)
    s, bq = Qubit(), Qubit()
    ins = {"g": list(g), "f": list(f), "fv": list(fv), "gv": list(gv)}
    ev: list[tuple] = []
    rb = RevBuilder()

    def flush():
        if rb.ops:
            ev.append(("ops", rb.ops))
            rb.ops = []

    def alloc():
        flush()
        q = Qubit()
        ev.append(("alloc", q))
        return q

    def free(q):
        flush()
        ev.append(("free", q))

    # 1. troca controlada por s e negações (z ← ¬z, g ← ¬g, gv ← ¬gv)
    for i in range(A):
        rb.cswap(s, g[i], f[i])
    for i in range(B):
        rb.cswap(s, fv[i], gv[i])
    for q in z:
        rb.cx(s, q)
    for q in g:
        rb.cx(s, q)
    for q in gv:
        rb.cx(s, q)
    # 2. +1 bit de sinal em g e gv (f e fv: extensão virtual no somador)
    e1 = alloc()
    rb.cx(g[-1], e1)
    g.append(e1)
    e2 = alloc()
    rb.cx(gv[-1], e2)
    gv.append(e2)
    # 3. somas controladas por b com carry-in s (híbridas com L ancillas)
    tl = [alloc() for _ in range(L)]
    _cadd_cin_sext(rb, bq, s, f, g, tl[:min(L, len(f))])
    _cadd_cin_sext(rb, bq, s, fv, gv, tl[:min(L, len(fv))])
    for q in reversed(tl):
        free(q)
    # 4. relabel: g ← g/2 e fv ← 2fv (o LSB de g vale 0)
    fv.insert(0, g.pop(0))
    # 5. larguras do passo k+1: primeiro encolhe, depois estende
    target = ((g, A1), (f, A1), (fv, B1), (gv, B1))
    for fld, W in target:
        while len(fld) > W:
            rb.cx(fld[-2], fld[-1])
            free(fld.pop())
    for fld, W in target:
        while len(fld) < W:
            e = alloc()
            rb.cx(fld[-1], e)
            fld.append(e)
    flush()
    outs = {"g": g, "f": f, "fv": fv, "gv": gv}
    return ev, ins, outs, z, s, bq


def _map_ops(ops, bind):
    return [(nm, tuple(bind[q] for q in qs)) for nm, qs in ops]


def _run_events(b: RevBuilder, ev, bind: dict, alloc: _Alloc) -> None:
    """Executa os eventos no sentido direto (``bind``: marcador → qubit real, atualizado)."""
    for kind, x in ev:
        if kind == "ops":
            b.extend(_map_ops(x, bind))
        elif kind == "alloc":
            bind[x] = alloc.get()
        else:
            alloc.free(bind[x])


def _run_events_inverse(b: RevBuilder, ev, bind: dict, alloc: _Alloc) -> None:
    """Executa o INVERSO dos eventos (``bind`` começa nas saídas)."""
    for kind, x in reversed(ev):
        if kind == "ops":
            b.extend_inverse(_map_ops(x, bind))
        elif kind == "free":
            bind[x] = alloc.get()
        else:
            alloc.free(bind[x])


class _Walk:
    """Registradores da caminhada: campos (listas), z, pilha e chaves de mbu."""

    __slots__ = ("g", "f", "fv", "gv", "z", "stack", "keys", "lows")

    def __init__(self, g, f, fv, gv, z, stack):
        self.g, self.f, self.fv, self.gv = g, f, fv, gv
        self.z, self.stack = z, stack
        self.keys: list = []
        self.lows: tuple = ()              # L_k dos somadores híbridos (vazio = CDKM puro)


def _apply_core(b, W: _Walk, plan: DivstepsPlan, k: int, s: Qubit, bq: Qubit,
                alloc: _Alloc, inverse: bool) -> None:
    A, B = plan.layout(k)
    A1, B1 = plan.layout(k + 1)
    L = W.lows[k] if W.lows else 0
    ev, ins, outs, zph, sph, bph = _core_events(A, B, A1, B1, plan.Wz, L)
    src, dst = (outs, ins) if inverse else (ins, outs)
    bind = {sph: s, bph: bq}
    bind.update(zip(zph, W.z))
    for name in ("g", "f", "fv", "gv"):
        cur = getattr(W, name)
        if len(cur) != len(src[name]):  # pragma: no cover
            raise RuntimeError(f"campo {name} fora do layout do passo {k}")
        bind.update(zip(src[name], cur))
    if inverse:
        _run_events_inverse(b, ev, bind, alloc)
    else:
        _run_events(b, ev, bind, alloc)
    for name in ("g", "f", "fv", "gv"):
        setattr(W, name, [bind[q] for q in dst[name]])


# ---------------------------------------------------------------------------
# Decodificadores (ANF → trie de monômios)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DecoderProgram:
    """Avaliação de ``d ^= e ∧ regra_j`` por uma trie de monômios.

    ``form``: 'f' (u = f') ou 'gv' (u = gv'); ``trie`` = (terminal, ((slot, filho), ...)),
    slot = ('u', i) ou ('v', i) (bit i de u' ou de fv', já com saturação no bit de sinal);
    ``nodes`` = Toffolis (1 por nó: ``and_c`` nos internos, CCX nas folhas); ``depth`` =
    ancillas simultâneas (nós internos num caminho)."""

    j: int
    form: str
    trie: tuple
    nodes: int
    depth: int
    terms: int


def _build_trie(monos: list[frozenset]) -> tuple:
    """Trie gulosa: em cada nó, separa pela variável mais frequente nos monômios restantes."""
    terminal = sum(1 for m in monos if not m) & 1
    rest = [m for m in monos if m]
    children = []
    while rest:
        cnt = Counter(v for m in rest for v in m)
        v = min(cnt, key=lambda x: (-cnt[x], x))
        sub = [m - {v} for m in rest if v in m]
        rest = [m for m in rest if v not in m]
        children.append((v, _build_trie(sub)))
    return (bool(terminal), tuple(children))


def _trie_stats(node) -> tuple[int, int]:
    """(nº de nós exceto a raiz, profundidade máxima de nós internos)."""
    nodes = 0
    depth = 0
    for _, child in node[1]:
        cn, cd = _trie_stats(child)
        nodes += 1 + cn
        depth = max(depth, (1 + cd) if child[1] else 0)
    return nodes, depth


@lru_cache(maxsize=None)
def _program_form(p: int, j: int, form: str, lu: int, lv: int) -> DecoderProgram:
    acc: dict[frozenset, int] = {}
    for mono in decoder_anf(p, j, form):
        slots = frozenset(("v", min(j + i, lv - 1)) if name == "q" else ("u", min(i, lu - 1))
                          for name, i in mono)
        acc[slots] = acc.get(slots, 0) ^ 1
    monos = sorted((m for m, c in acc.items() if c), key=lambda m: (len(m), sorted(m)))
    trie = _build_trie(monos)
    nodes, depth = _trie_stats(trie)
    return DecoderProgram(j, form, trie, nodes, depth, len(monos))


#: Mudança de base por CX no lugar (0 Toffoli) para a regra de profundidade j na forma 'gv'
#: (que NÃO depende de p): ``(i, k)`` = "variável i ^= variável k", na ordem de
#: ``divsteps_model.decoder_variables(j, 'gv')`` (gv'[1..j−1], depois q[1..j−1]).  Obtida por
#: busca local que minimiza [parte linear ≠ ∅] + nós da trie da parte NÃO linear da ANF na nova
#: base: custo por passo reverso j = 2..7: 1, 1, 3, 5, 11, 35 Toffolis (a trie direta da ANF
#: custa 2, 2, 8, 27, 82, 298).
GV_BASIS_OPS: dict[int, tuple[tuple[int, int], ...]] = {
    2: (),
    3: (),
    4: ((0, 1), (3, 4)),
    5: ((1, 0), (2, 0), (4, 6), (4, 2), (5, 2), (2, 1), (6, 5)),
    6: ((2, 5), (1, 7), (3, 8), (3, 0), (2, 7), (1, 7), (2, 0), (0, 6), (8, 0), (8, 2), (3, 7),
        (0, 6), (6, 5), (0, 6), (8, 2), (5, 7), (8, 1), (1, 0), (1, 2), (5, 3), (7, 2)),
    7: ((8, 0), (3, 2), (0, 1), (1, 0), (3, 8), (4, 2), (6, 2), (2, 9), (1, 6), (4, 10),
        (4, 2), (6, 0), (9, 8), (9, 2), (9, 1), (8, 6), (4, 2), (2, 6), (10, 4), (7, 4),
        (3, 2), (6, 3), (8, 2), (4, 1), (4, 7), (0, 8), (0, 2), (7, 8), (5, 6), (3, 10),
        (10, 2), (2, 8), (11, 0), (2, 4), (1, 8), (3, 0), (2, 9), (10, 7), (3, 7), (5, 9),
        (3, 8), (5, 10), (1, 2), (3, 10), (3, 8), (5, 7), (1, 11), (9, 6), (6, 9), (1, 6)),
}


@dataclass(frozen=True)
class BasisProgram:
    """Avaliação de ``d ^= e ∧ regra_j`` com mudança de base (forma 'gv', sem saturação).

    1. ``ops`` (CX nas variáveis: y = M·x); 2. ``const``: CX(e → d); 3. parte LINEAR
    ⊕_{i ∈ lin} y_i: acumulada por CX numa das variáveis, UM CCX(e, ·, d) e desfeita; 4. trie
    dos monômios de grau ≥ 2 em y com raiz e (1 Toffoli por nó, como :class:`DecoderProgram`);
    5. desfaz ``ops``.  ``nodes`` = Toffolis = [lin ≠ ∅] + nós da trie; ``depth`` = ancillas."""

    j: int
    form: str
    ops: tuple
    const: bool
    lin: tuple
    trie: tuple
    nodes: int
    depth: int
    terms: int


@lru_cache(maxsize=None)
def basis_program(p: int, j: int, form: str = "gv") -> BasisProgram:
    """Programa com mudança de base (:data:`GV_BASIS_OPS`; base trivial se não houver)."""
    tt = decoder_truth_table(p, j, form)
    v = 2 * (j - 1)
    ops = GV_BASIS_OPS.get(j, ()) if form == "gv" else ()
    tbl = bytearray(len(tt))
    for y in range(len(tt)):                       # r_novo(y) = r(M⁻¹·y)
        x = y
        for i, k in reversed(ops):
            x ^= ((x >> k) & 1) << i
        tbl[y] = tt[x]
    anf = mobius(tbl)
    monos = [frozenset(i for i in range(v) if (mask >> i) & 1)
             for mask in range(len(tbl)) if anf[mask]]
    const = frozenset() in monos
    lin = tuple(sorted(next(iter(m)) for m in monos if len(m) == 1))
    nonlin = sorted((m for m in monos if len(m) >= 2), key=lambda m: (len(m), sorted(m)))
    trie = _build_trie(nonlin)
    nodes, depth = _trie_stats(trie)
    return BasisProgram(j, form, tuple(ops), const, lin, trie, nodes + (1 if lin else 0),
                        depth, len(monos))


def decoder_program(p: int, j: int, lf: int, lgv: int, lv: int):
    """Programa de menor custo para a profundidade j com campos de larguras lf (f'), lgv (gv')
    e lv (fv'): sem saturação da forma 'gv' (lgv ≥ j e lv ≥ 2j) a mudança de base
    (:func:`basis_program`) quando não for pior; senão a trie direta (formas 'f'/'gv'; só a
    saturação — bits ≥ largura — importa)."""
    a = _program_form(p, j, "f", min(lf, j + 1), min(lv, 2 * j + 1))
    c = _program_form(p, j, "gv", min(lgv, j + 1), min(lv, 2 * j + 1))
    best = min((a, c), key=lambda pr: (pr.nodes, pr.depth, pr.form))
    if lgv >= j and lv >= 2 * j:
        bp = basis_program(p, j, "gv")
        if (bp.nodes, bp.depth) <= (best.nodes, best.depth) or bp.nodes < best.nodes:
            return bp
    return best


def _emit_trie(b: RevBuilder, node, cur: Qubit, target: Qubit, qof: Callable,
               alloc: _Alloc) -> None:
    for slot, child in node[1]:
        v = qof(slot)
        if child[1]:
            t = alloc.get()
            b.and_c(cur, v, t)
            if child[0]:
                b.cx(t, target)
            _emit_trie(b, child, t, target, qof, alloc)
            b.and_u(cur, v, t)
            alloc.free(t)
        else:
            b.ccx(cur, v, target)


def _emit_decoder(b: RevBuilder, plan: DivstepsPlan, j: int, e: Qubit, W: _Walk,
                  target: Qubit, alloc: _Alloc) -> int:
    """target ^= e ∧ regra_j(u', q); devolve o nº de Toffolis emitidos."""
    prog = decoder_program(plan.p, j, len(W.f), len(W.gv), len(W.fv))
    if isinstance(prog, BasisProgram):
        qv = [W.gv[i] for i in range(1, j)] + [W.fv[j + i] for i in range(1, j)]
        for i, k in prog.ops:
            b.cx(qv[k], qv[i])
        if prog.const:
            b.cx(e, target)
        if prog.lin:
            i0 = prog.lin[0]
            for i in prog.lin[1:]:
                b.cx(qv[i], qv[i0])
            b.ccx(e, qv[i0], target)
            for i in reversed(prog.lin[1:]):
                b.cx(qv[i], qv[i0])
        _emit_trie(b, prog.trie, e, target, lambda var: qv[var], alloc)
        for i, k in reversed(prog.ops):
            b.cx(qv[k], qv[i])
        return prog.nodes
    ufield = W.f if prog.form == "f" else W.gv

    def qof(slot):
        return ufield[slot[1]] if slot[0] == "u" else W.fv[slot[1]]

    if prog.trie[0]:
        b.cx(e, target)
    _emit_trie(b, prog.trie, e, target, qof, alloc)
    return prog.nodes


# ---------------------------------------------------------------------------
# Cadeia de flags, pilha
# ---------------------------------------------------------------------------
def _chain(b: RevBuilder, W: _Walk, J: int, alloc: _Alloc) -> list[Qubit]:
    """P_1 = z[sinal] ∧ ¬fv'[1], P_i = P_{i−1} ∧ ¬fv'[i] (i ≤ J): J ``and_c``."""
    P = []
    prev = W.z[-1]
    for i in range(1, J + 1):
        v = _bit(W.fv, i)
        t = alloc.get()
        b.x(v)
        b.and_c(prev, v, t)
        b.x(v)
        P.append(t)
        prev = t
    return P


def _unchain(b: RevBuilder, W: _Walk, P: list[Qubit], alloc: _Alloc) -> None:
    for i in range(len(P), 0, -1):
        v = _bit(W.fv, i)
        prev = P[i - 2] if i >= 2 else W.z[-1]
        b.x(v)
        b.and_u(prev, v, P[i - 1])
        b.x(v)
        alloc.free(P[i - 1])


def _push(b: RevBuilder, cond: Qubit, bq: Qubit, stack: Reg, cap: int | None = None) -> None:
    """Se cond: pilha ← [b] + pilha[:-1] e b ← 0.  Só as ``cap`` primeiras posições são
    deslocadas (exige pilha[cap] = 0, i.e. no máximo ``cap`` decisões já empilhadas; padrão
    K − 1, a pilha inteira).  cap + 1 cswaps."""
    c = len(stack) - 1 if cap is None else min(cap, len(stack) - 1)
    for i in range(c - 1, -1, -1):
        b.cswap(cond, stack[i], stack[i + 1])
    b.cswap(cond, bq, stack[0])


def _pop(b: RevBuilder, cond: Qubit, bq: Qubit, stack: Reg, cap: int | None = None) -> None:
    """Inverso de :func:`_push` (exige b = 0 quando cond = 1)."""
    c = len(stack) - 1 if cap is None else min(cap, len(stack) - 1)
    b.cswap(cond, bq, stack[0])
    for i in range(c):
        b.cswap(cond, stack[i], stack[i + 1])


# ---------------------------------------------------------------------------
# Passos e caminhadas
# ---------------------------------------------------------------------------
def _forward_step(b: RevBuilder, W: _Walk, plan: DivstepsPlan, k: int,
                  alloc: _Alloc) -> None:
    bq = alloc.get()
    s = alloc.get()
    b.cx(W.g[0], bq)
    zs = W.z[-1]
    b.x(zs)
    b.and_c(bq, zs, s)
    b.x(zs)
    _apply_core(b, W, plan, k, s, bq, alloc, inverse=False)
    b.cx(s, bq)
    b.cx(_bit(W.fv, 1), s)
    alloc.free(s)
    if plan.K > 0:
        P = _chain(b, W, plan.J, alloc)
        _push(b, P[-1], bq, W.stack, plan.cap(k))
        _unchain(b, W, P, alloc)
    W.keys.append(b.mbu(bq))
    alloc.free(bq)
    _inc(b, W.z, alloc)


def _reverse_step(b: RevBuilder, W: _Walk, plan: DivstepsPlan, k: int,
                  alloc: _Alloc) -> None:
    key = W.keys.pop()                 # chave do mbu do passo k (pilha: ordem reversa)
    _dec(b, W.z, alloc)
    need_chain = plan.K > 0 or plan.jstore > 2
    bq = alloc.get()
    if need_chain:
        P = _chain(b, W, plan.J, alloc)
        for j in plan.depths:                      # e_j = P_{j−1} ⊕ P_j (no lugar)
            b.cx(P[j - 1], P[j - 2])
        for j in plan.depths:
            _emit_decoder(b, plan, j, P[j - 2], W, bq, alloc)
    b.zfix(bq, key)
    if need_chain:
        if plan.K > 0:
            _pop(b, P[-1], bq, W.stack, plan.cap(k))
        for j in reversed(plan.depths):
            b.cx(P[j - 1], P[j - 2])
        _unchain(b, W, P, alloc)
    s_bit = _bit(W.fv, 1)                          # s = fv'[1] (troca)
    b.cx(s_bit, bq)                                # b ← b ⊕ s
    s = alloc.get()                                # s só precisa existir durante U_k⁻¹
    b.cx(s_bit, s)
    _apply_core(b, W, plan, k, s, bq, alloc, inverse=True)
    zs = W.z[-1]
    b.x(zs)
    b.and_u(bq, zs, s)
    b.x(zs)
    alloc.free(s)
    b.cx(W.g[0], bq)
    alloc.free(bq)


def _walk_init(b: RevBuilder, X: Reg, plan: DivstepsPlan, alloc: _Alloc) -> _Walk:
    """Estado (0, p, w, 0, 1) no layout 0: g = X (+ zeros), f = p, fv = 0, gv = 1."""
    A0, B0 = plan.layout(0)
    g = list(X) + alloc.get_n(A0 - len(X))
    f = alloc.get_n(A0)
    b.x_const(f, plan.p)
    fv = alloc.get_n(B0)
    gv = alloc.get_n(B0)
    b.x(gv[0])
    z = alloc.get_n(plan.Wz)
    stack = alloc.get_n(plan.K)
    return _Walk(g, f, fv, gv, z, stack)


def _walk_finish(b: RevBuilder, W: _Walk, X: Reg, plan: DivstepsPlan, alloc: _Alloc) -> None:
    """Zera as constantes do estado inicial e devolve w aos qubits de X."""
    b.x_const(W.f, plan.p)
    b.x(W.gv[0])
    for fld in (W.stack, W.z, W.gv, W.fv, W.f):
        alloc.free_all(fld)
    alloc.restore_x(b, W.g, X)


def _rb_patterns(plan: DivstepsPlan, W_gv: int) -> tuple[int, int]:
    mod = 1 << W_gv
    P = plan.p % mod
    return P, P ^ ((-plan.p) % mod)


def _clear_rb(b: RevBuilder, W: _Walk, plan: DivstepsPlan, sigma: Qubit,
              alloc: _Alloc) -> None:
    """σ ← sinal de f (f = ±1); zera f e gv (= ±p) por portas X/CX; devolve g, f, gv."""
    b.cx(W.f[-1], sigma)
    b.x(W.f[0])
    for q in W.f[1:]:
        b.cx(sigma, q)
    P, D = _rb_patterns(plan, len(W.gv))
    b.x_const(W.gv, P)
    b.cx_const(sigma, W.gv, D)
    for fld in (W.gv, W.f, W.g):
        alloc.free_all(fld)
    W.g = W.f = W.gv = None


def _restore_rb(b: RevBuilder, W: _Walk, plan: DivstepsPlan, sigma: Qubit,
                alloc: _Alloc) -> None:
    """Inverso de :func:`_clear_rb`: realoca g = 0, f = ±1, gv = ±p e zera σ."""
    A, B = plan.layout(plan.T)
    W.g = alloc.get_n(A)
    W.f = alloc.get_n(A)
    W.gv = alloc.get_n(B)
    P, D = _rb_patterns(plan, B)
    b.x_const(W.gv, P)
    b.cx_const(sigma, W.gv, D)
    b.x(W.f[0])
    for q in W.f[1:]:
        b.cx(sigma, q)
    b.cx(W.f[-1], sigma)


def _walk_forward(b, W, plan, alloc, trace=None):
    for k in range(plan.T):
        _forward_step(b, W, plan, k, alloc)
    _mark(trace, "F", b, alloc.pool)


def _walk_reverse(b, W, plan, alloc, trace=None):
    for k in range(plan.T - 1, -1, -1):
        _reverse_step(b, W, plan, k, alloc)
    _mark(trace, "R", b, alloc.pool)


def _mark(trace, name, b, pool) -> None:
    if trace is None:
        return
    item = {"phase": name, "created": pool.num_created}
    if hasattr(b, "snapshot"):
        item["snapshot"] = b.snapshot()
    trace.append(item)


# ---------------------------------------------------------------------------
# Dobra de fv (q = 2^n − c esparso, back-end orçamentado)
# ---------------------------------------------------------------------------
#: Janela (bits acima do operando) das somas truncadas da dobra: falha ≈ 2^{−64} por soma.
FOLD_WINDOW = 64


def fold_spec(be: ModBackend, n: int, m: int) -> tuple | None:
    """``(c, h, termos)`` se a dobra de fv se aplica, senão None.

    fv tem m bits com sinal; fv = H·2^n + L (L = n bits baixos, sem sinal; H = h = m − n bits
    altos, com sinal) ≡ L + H·c (mod q).  Só com back-end esparso ORÇAMENTADO
    (:meth:`~ecdlp_opt.modbackend.ModBackend.fold_constant`) e quando todas as janelas
    ficam abaixo do bit n (termo j de c: bits [j, j + h + FOLD_WINDOW)) — nunca nos
    back-ends exatos.
    """
    c = be.fold_constant()
    if not c or m <= n:
        return None
    h = m - n
    terms = tuple(j for j in range(c.bit_length()) if (c >> j) & 1)
    if max(terms) + h + FOLD_WINDOW > n:
        return None
    return c, h, terms


def _fold(b: RevBuilder, fv: Reg, n: int, spec: tuple, pool: AncillaPool) -> None:
    """L ← L + H·c (fv = H·2^n + L): depois, ``fv[:n]`` ≡ fv (mod q), sem sinal (F < 2^n).

    Para cada bit j de c: L[j : j+h+W] += H_u (H lido sem sinal, completado com zeros; soma
    de Gidney com carries em ancillas, ``and_u`` na descida) e L[j+h : j+h+W] −= H_{h−1}
    (o bit de sinal: H = H_u − H_{h−1}·2^h).  W = :data:`FOLD_WINDOW`: o carry/borrow que
    sairia da janela é descartado (falha ≈ 2^{−W} por soma, para L genérico).  H fica intacto;
    o inverso (``inverse_of``) desfaz exatamente.  Custo: :func:`cost_fold`.
    """
    c, h, terms = spec
    L, H = list(fv[:n]), list(fv[n:])
    for j in terms:
        win = L[j:j + h + FOLD_WINDOW]
        z = pool.get(FOLD_WINDOW)
        arith.add(b, H + z, win, pool, impl="gidney")
        pool.put(z)
        win2 = L[j + h:j + h + FOLD_WINDOW]
        z2 = pool.get(FOLD_WINDOW - 1)
        arith.sub(b, [H[-1]] + z2, win2, pool, impl="gidney")
        pool.put(z2)


def cost_fold(spec: tuple) -> tuple[int, int]:
    """(Toffolis, pico de ancillas) de :func:`_fold` (o inverso custa o mesmo)."""
    c, h, terms = spec
    l1 = h + FOLD_WINDOW
    per = (l1 - 1) + (FOLD_WINDOW - 1)
    peak = max(FOLD_WINDOW + (l1 - 1), (FOLD_WINDOW - 1) + (FOLD_WINDOW - 1))
    return len(terms) * per, peak


# ---------------------------------------------------------------------------
# Escala: acc ← (−1)^σ·fv·y·2^{−T}
# ---------------------------------------------------------------------------
def _scaled_product(b, be: ModBackend, fv: Reg, y: Reg, acc: Reg, sigma: Qubit,
                    T: int, pool: AncillaPool, inverse: bool = False,
                    folded: bool = False) -> None:
    """acc ← acc + (−1)^σ·fv·y·2^{−T} com acc = 0 (``inverse``: o circuito inverso exato).

    Horner LSB-first com as T metades embutidas (``ModBackend.mod_mul_scaled_signed``: m
    termos + T metades, sem dobras) seguido de ``mod_neg`` controlado por σ.  ``spare=0``: o
    somador controlado híbrido com as ancillas que a própria multiplicação já tem livres
    durante a soma (as da dobra; L = W − 1 no orçamentado) — esta fase é o pico do bloco, e o
    pico do Horner não muda.  ``folded``: fv já dobrado (:func:`_fold`) — o multiplicador são
    os n bits baixos, sem sinal."""
    A = list(fv[:len(acc)]) if folded else fv
    if not inverse:
        be.mod_mul_scaled_signed(b, A, y, acc, pool, halvings=T, spare=0, signed=not folded)
        be.mod_neg(b, acc, pool, ctrl=sigma)
    else:
        b.inverse_of(be.mod_neg, acc, pool, ctrl=sigma)
        be.mod_mul_scaled_signed(b, A, y, acc, pool, halvings=T, inverse=True, spare=0,
                                 signed=not folded)


def _mul_spare(q: int, kind: str, be: ModBackend, plan: DivstepsPlan,
               mul_spare: int | str | None) -> int | None:
    """``spare`` das multiplicações n×n do bloco (fase de D: T' ← X·Y e inverso; M: T' ← λ·e).

    Nelas só estão vivos X, Y, [w = 0] e T' (3n + 1 qubits) — os registradores da caminhada
    não existem —, de modo que o Horner pode usar, num somador controlado mais barato
    (``ModBackend.mod_mul_add`` com ``spare``), as ancillas que sobram sob o pico do
    restante do bloco (produto escalado/caminhada).  ``'auto'``: pico de
    :func:`qubit_layout` com o somador padrão − (3n + 1 + pico do Horner padrão) ≥ 0 (o pico
    do bloco não muda); ``None``: somador padrão; inteiro ≥ 0: explícito.
    """
    if mul_spare != "auto":
        return mul_spare
    n = plan.n
    plain = 3 * n + 1 + be.cost_mod_mul_add(m=n, ctrl=False, acc_zero=True).peak
    return _plain_peak(q, kind, be, plan) - plain


@lru_cache(maxsize=256)
def _plain_peak(q: int, kind: str, be: ModBackend, plan: DivstepsPlan) -> int:
    """Pico de D/M SEM somadores híbridos (referência dos ``'auto'``: o pico não muda)."""
    return qubit_layout(q, kind, be, plan, mul_spare=None, walk_hybrid=None)["peak"]


def _walk_lows(q: int, kind: str, be: ModBackend, plan: DivstepsPlan,
               walk_hybrid: str | None) -> tuple:
    """L_k (k = 0..T−1) dos somadores híbridos do núcleo U_k da caminhada.

    Durante as duas somas do passo k estão vivos Y, [w = 0], z, a pilha, b, s e os campos
    estendidos — base + 2(A_k + B_k) + 4 qubits (:func:`qubit_layout`); ``'auto'``: as
    ancillas que sobram sob o pico SIMPLES do bloco (:func:`_plain_peak`), limitadas a
    max(A_k, B_k): o pico não muda.  ``None``: CDKM puro (L_k = 0).
    """
    if walk_hybrid is None:
        return ()
    if walk_hybrid != "auto":
        raise ValueError("walk_hybrid deve ser 'auto' ou None")
    return _walk_lows_auto(q, kind, be, plan)


@lru_cache(maxsize=256)
def _walk_lows_auto(q: int, kind: str, be: ModBackend, plan: DivstepsPlan) -> tuple:
    top = _plain_peak(q, kind, be, plan)
    base = plan.n + 1 + plan.Wz + plan.K
    out = []
    for k in range(plan.T):
        A, B = plan.layout(k)
        out.append(max(0, min(max(A, B), top - (base + 2 * (A + B) + 4))))
    return tuple(out)


def _zero_trick(b, X, zf, plan, pool, undo=False):
    if not undo:
        arith.is_zero(b, X, zf, pool, mbu=True)
        b.cx_const(zf, X, plan.wstar)
    else:
        b.cx_const(zf, X, plan.wstar)
        arith.is_zero(b, X, zf, pool, mbu=True)


def _prepare(q, X, Y, pool, backend, plan, jstore):
    plan = as_plan(q, plan, jstore)
    be = backend if backend is not None else GenericBackend(q)
    if be.q != q:
        raise ValueError("back-end de outro módulo")
    n = q.bit_length()
    if len(X) != n or len(Y) != n:
        raise ValueError(f"X e Y devem ter n = {n} qubits")
    if len(set(X) | set(Y)) != 2 * n:
        raise ValueError("X e Y sobrepostos")
    return plan, be, n


# ---------------------------------------------------------------------------
# Blocos públicos
# ---------------------------------------------------------------------------
def inplace_div(b: RevBuilder, X: Reg, Y: Reg, q: int, pool: AncillaPool,
                backend: ModBackend | None = None, plan: DivstepsPlan | dict | None = None,
                jstore: int = 5, trace: list | None = None,
                mul_spare: int | str | None = "auto",
                walk_hybrid: str | None = "auto") -> None:
    """**D**: |w⟩|a⟩ → |w⟩|a·w⁻¹ mod q⟩ (resultado nos qubits de Y; X preservado).

    Pré-condições: w, a ∈ [0, q); w = 0 ⇒ Y ← a·w*⁻¹ (= a no plano exato, w* = 1).  Exato
    para toda entrada com plano exato (padrão: ``DivstepsPlan.exact(q, jstore)``, q < 2^20)
    e back-end exato (padrão ``GenericBackend(q)``).  Ancillas do pool, devolvidas limpas.
    Emite T ``mbu`` + n ``mbu`` (todos corrigidos por ``zfix`` no próprio bloco).
    ``trace``: lista que recebe ``{'phase', 'created'[, 'snapshot']}`` por fase.
    ``mul_spare``: ``spare`` das multiplicações n×n da correção de fase (:func:`_mul_spare`;
    ``'auto'`` = ancillas livres sob o pico do bloco, ``None`` = somador padrão).
    ``walk_hybrid``: somadores híbridos no núcleo da caminhada (:func:`_walk_lows`).
    Custo: :func:`cost_formula`; qubits: :func:`qubit_layout`.
    """
    plan, be, n = _prepare(q, X, Y, pool, backend, plan, jstore)
    spare = _mul_spare(q, "div", be, plan, mul_spare)
    alloc = _Alloc(pool, X)
    zf = pool.get1()
    _zero_trick(b, X, zf, plan, pool)
    _mark(trace, "zero", b, pool)
    W = _walk_init(b, X, plan, alloc)
    W.lows = _walk_lows(q, "div", be, plan, walk_hybrid)
    _walk_forward(b, W, plan, alloc, trace)
    sigma = pool.get1()
    _clear_rb(b, W, plan, sigma, alloc)
    fs = fold_spec(be, n, len(W.fv))
    if fs:
        _fold(b, W.fv, n, fs, pool)
    acc = pool.get(n)
    _scaled_product(b, be, W.fv, Y, acc, sigma, plan.T, pool, folded=bool(fs))
    keys = [b.mbu(qy) for qy in Y]
    b.swap_regs(acc, Y)
    pool.put(acc)
    if fs:
        b.inverse_of(_fold, W.fv, n, fs, pool)
    _mark(trace, "acc", b, pool)
    _restore_rb(b, W, plan, sigma, alloc)
    pool.put([sigma])
    _walk_reverse(b, W, plan, alloc, trace)
    _walk_finish(b, W, X, plan, alloc)
    tp = pool.get(n)
    be.mod_mul_add(b, X, Y, tp, pool, acc_zero=True, spare=spare)
    for qt, key in zip(tp, keys):
        b.zfix(qt, key)
    be.mod_mul_add(b, X, Y, tp, pool, acc_zero=True, inverse=True, spare=spare)
    pool.put(tp)
    _mark(trace, "phase", b, pool)
    _zero_trick(b, X, zf, plan, pool, undo=True)
    pool.put([zf])
    _mark(trace, "end", b, pool)


def inplace_mul_dv(b: RevBuilder, X: Reg, Y: Reg, q: int, pool: AncillaPool,
                   backend: ModBackend | None = None, plan: DivstepsPlan | dict | None = None,
                   jstore: int = 5, trace: list | None = None,
                   mul_spare: int | str | None = "auto",
                   walk_hybrid: str | None = "auto") -> None:
    """**M**: |e⟩|λ⟩ → |e⟩|λ·e mod q⟩ (resultado nos qubits de Y; X preservado).

    Pré-condições: e, λ ∈ [0, q); e = 0 ⇒ Y ← λ·w* (= λ no plano exato).  Mesmos padrões e
    garantias de :func:`inplace_div`; M∘D = D∘M = id.  Emite T + n ``mbu``/``zfix``.
    ``mul_spare``: como em :func:`inplace_div`, para T' ← λ·e; ``walk_hybrid`` idem.
    """
    plan, be, n = _prepare(q, X, Y, pool, backend, plan, jstore)
    alloc = _Alloc(pool, X)
    zf = pool.get1()
    _zero_trick(b, X, zf, plan, pool)
    tp = pool.get(n)
    be.mod_mul_add(b, X, Y, tp, pool, acc_zero=True,
                   spare=_mul_spare(q, "mul", be, plan, mul_spare))
    keys = [b.mbu(qy) for qy in Y]
    b.swap_regs(tp, Y)
    pool.put(tp)
    _mark(trace, "zero", b, pool)
    W = _walk_init(b, X, plan, alloc)
    W.lows = _walk_lows(q, "mul", be, plan, walk_hybrid)
    _walk_forward(b, W, plan, alloc, trace)
    sigma = pool.get1()
    _clear_rb(b, W, plan, sigma, alloc)
    fs = fold_spec(be, n, len(W.fv))
    if fs:
        _fold(b, W.fv, n, fs, pool)
    acc = pool.get(n)
    _scaled_product(b, be, W.fv, Y, acc, sigma, plan.T, pool, folded=bool(fs))
    for qa, key in zip(acc, keys):
        b.zfix(qa, key)
    _scaled_product(b, be, W.fv, Y, acc, sigma, plan.T, pool, inverse=True, folded=bool(fs))
    pool.put(acc)
    if fs:
        b.inverse_of(_fold, W.fv, n, fs, pool)
    _mark(trace, "acc", b, pool)
    _restore_rb(b, W, plan, sigma, alloc)
    pool.put([sigma])
    _walk_reverse(b, W, plan, alloc, trace)
    _walk_finish(b, W, X, plan, alloc)
    _mark(trace, "phase", b, pool)
    _zero_trick(b, X, zf, plan, pool, undo=True)
    pool.put([zf])
    _mark(trace, "end", b, pool)


# ---------------------------------------------------------------------------
# Custos
# ---------------------------------------------------------------------------
def step_decoder_nodes(plan: DivstepsPlan, k: int) -> int:
    """Toffolis dos decodificadores no passo reverso k (estado k+1)."""
    A1, B1 = plan.layout(k + 1)
    if not (plan.K > 0 or plan.jstore > 2):
        return 0
    return sum(decoder_program(plan.p, j, A1, B1, B1).nodes for j in plan.depths)


def cost_formula(q: int, kind: str = "div", backend: ModBackend | None = None,
                 plan: DivstepsPlan | dict | None = None, jstore: int = 5,
                 mul_spare: int | str | None = "auto",
                 walk_hybrid: str | None = "auto") -> dict:
    """Toffolis EXATOS de D (``kind='div'``) ou M (``'mul'``) por componente.

    Chaves: ``zero`` (2 ``is_zero`` com escada and_c: 2·mcx_mbu(n)), ``F``, ``R``
    (caminhadas; ``decoders`` incluído em R), ``scaled`` (Horner com sinal m = Wv(T) +
    mod_neg controlado + T metades, uma vez em D e duas em M), ``mul`` (``mod_mul_add`` de n
    bits com ``spare`` = :func:`_mul_spare`: duas vezes em D, uma em M), ``mul_spare`` e
    ``mul_low`` (L do somador híbrido; 0 = padrão), ``walk_saved`` (Toffolis poupados pelos
    somadores híbridos do núcleo, por caminhada), ``total``.
    """
    plan = as_plan(q, plan, jstore)
    be = backend if backend is not None else GenericBackend(q)
    n = plan.n
    k_ctrl = n
    zero1 = (k_ctrl - 1) if k_ctrl >= 3 else (1 if k_ctrl == 2 else 0)
    wz = max(plan.Wz - 2, 0)
    if kind not in ("div", "mul"):
        raise ValueError("kind deve ser 'div' ou 'mul'")
    lows = _walk_lows(q, kind, be, plan, walk_hybrid)
    F = R = dec = saved = 0
    for k in range(plan.T):
        A, B = plan.layout(k)
        L = lows[k] if lows else 0
        core = 4 * (A + B) + 4 - min(L, A) - min(L, B)
        saved += min(L, A) + min(L, B)
        stk = plan.cap(k) + 1 if plan.K > 0 else 0          # cswaps do push/pop
        F += 1 + core + ((plan.J + stk) if plan.K > 0 else 0) + wz
        dk = step_decoder_nodes(plan, k)
        dec += dk
        chain = plan.J if (plan.K > 0 or plan.jstore > 2) else 0
        R += wz + chain + dk + stk + core
    mT = plan.Wv[plan.T]
    fs = fold_spec(be, n, mT)
    fold = 2 * cost_fold(fs)[0] if fs else 0               # dobra + desdobra (uma vez/bloco)
    scaled = (be.cost_mod_mul_scaled_signed(n if fs else mT, plan.T, spare=0).toffoli
              + be.cost_mod_neg(ctrl=True).toffoli)
    if kind not in ("div", "mul"):
        raise ValueError("kind deve ser 'div' ou 'mul'")
    spare = _mul_spare(q, kind, be, plan, mul_spare)
    mul = be.cost_mod_mul_add(m=n, ctrl=False, acc_zero=True, spare=spare).toffoli
    if kind == "div":
        total = 2 * zero1 + F + R + fold + scaled + 2 * mul
        n_scaled, n_mul = 1, 2
    else:
        total = 2 * zero1 + F + R + fold + 2 * scaled + mul
        n_scaled, n_mul = 2, 1
    return {"zero": 2 * zero1, "F": F, "R": R, "decoders": dec, "scaled": scaled,
            "scaled_uses": n_scaled, "mul": mul, "mul_uses": n_mul, "total": total,
            "measurements": plan.T + n, "mul_spare": spare,
            "mul_low": be.spare_low(n, False, True, spare), "walk_saved": saved,
            "fold": fold, "folded": bool(fs)}


def qubit_layout(q: int, kind: str = "div", backend: ModBackend | None = None,
                 plan: DivstepsPlan | dict | None = None, jstore: int = 5,
                 mul_spare: int | str | None = "auto",
                 walk_hybrid: str | None = "auto") -> dict:
    """Qubits vivos previstos (pico por fase, X e Y incluídos) de D ou M.

    Fases (máximo acumulado ao FIM de cada fase, como ``trace``): ``zero`` (truque w = 0; em
    M também T' ← λ·e), ``F`` (caminhada direta), ``acc`` (produto escalado), ``R``,
    ``phase`` (correção de fase de D), ``end``.  O pico físico (``peak``) deve ser igual a
    ``pool.num_created + 2n`` medido.  Também devolve ``walk_step_peak`` (máximo dentro da
    caminhada), ``registers`` = 2R + K + Wz e ``mul_phase`` (pico das multiplicações n×n:
    3n + 1 + pico do Horner com ``spare`` = :func:`_mul_spare`; com ``'auto'`` ≤ o pico do
    restante do bloco).  ``walk_hybrid``: as L_k ancillas dos somadores híbridos do núcleo
    (:func:`_walk_lows`) entram no pico do núcleo (com ``'auto'`` ≤ o pico do bloco).
    """
    plan = as_plan(q, plan, jstore)
    be = backend if backend is not None else GenericBackend(q)
    n, T, K, Wz, J = plan.n, plan.T, plan.K, plan.Wz, plan.J
    mcx_anc = max(n - 2, 0)
    base0 = 2 * n + 1                                  # X, Y, zf
    zero = base0 + mcx_anc
    mul_peak = be.cost_mod_mul_add(m=n, ctrl=False, acc_zero=True,
                                   spare=_mul_spare(q, kind, be, plan, mul_spare)).peak
    if kind == "mul":
        zero = max(zero, base0 + n + mul_peak)
    # base da caminhada: Y, zf, z, pilha (X está dentro dos campos)
    base = n + 1 + Wz + K
    inc = max(Wz - 2, 0)
    need_chain = K > 0 or plan.jstore > 2
    lows = _walk_lows(q, kind, be, plan, walk_hybrid)
    walkF = walkR = 0
    for k in range(T):
        A, B = plan.layout(k)
        A1, B1 = plan.layout(k + 1)
        fk, fk1 = 2 * (A + B), 2 * (A1 + B1)
        core = base + 2 + max(fk + 2 + (lows[k] if lows else 0), fk1)
        post = base + fk1 + 1 + (J if K > 0 else 0)
        zinc = base + fk1 + inc
        walkF = max(walkF, base + fk + 2, core, post, zinc)
        dec_depth = 0
        if need_chain:
            dec_depth = max((decoder_program(plan.p, j, A1, B1, B1).depth
                             for j in plan.depths), default=0)
        rpost = base + fk1 + 1 + (J + dec_depth if need_chain else 0)
        walkR = max(walkR, base + fk1 + inc, rpost, core)
    A_T, B_T = plan.layout(T)
    init = base + 2 * (plan.Wfg[0] + plan.Wv[0])
    walkF = max(walkF, init)
    mT = B_T
    fs = fold_spec(be, n, mT)
    scaled_peak = max(be.cost_mod_mul_scaled_signed(n if fs else mT, T, spare=0).peak,
                      be.cost_mod_neg(ctrl=True).peak)
    acc = base + mT + 1 + n + scaled_peak
    if fs:                                             # dobra antes de alocar acc
        acc = max(acc, base + mT + 1 + cost_fold(fs)[1])
    acc = max(acc, base + 2 * (A_T + B_T) + 1)        # σ com RB ainda vivo
    end_walk = base + 2 * (plan.Wfg[0] + plan.Wv[0])
    phase = base0 + n + mul_peak if kind == "div" else 0
    out = {}
    run = 0
    for name, val in (("zero", zero), ("F", walkF), ("acc", acc), ("R", max(walkR, end_walk)),
                      ("phase", phase), ("end", base0 + mcx_anc)):
        run = max(run, val)
        out[name] = run
    out["peak"] = run
    out["walk_step_peak"] = max(walkF, walkR)
    out["registers"] = 2 * plan.R + K + Wz
    out["mul_phase"] = base0 + n + mul_peak
    return out


def block_metrics(q: int, kind: str = "div", backend: ModBackend | None = None,
                  plan: DivstepsPlan | dict | None = None, jstore: int = 5) -> dict:
    """Constrói D ou M num ``CountingBuilder`` (streaming: serve para n = 256) e devolve
    ``{'metrics': ..., 'qubits': pool.num_created + 2n, 'phases': {fase: delta},
    'created_by_phase': {...}}``."""
    from .stream import CountingBuilder
    plan = as_plan(q, plan, jstore)
    be = backend if backend is not None else GenericBackend(q)
    n = plan.n
    X = [Qubit() for _ in range(n)]
    Y = [Qubit() for _ in range(n)]
    pool = AncillaPool()
    b = CountingBuilder()
    trace: list = []
    start = b.snapshot()
    fn = inplace_div if kind == "div" else inplace_mul_dv
    fn(b, X, Y, q, pool, backend=be, plan=plan, trace=trace)
    phases = {}
    prev = start
    for item in trace:
        phases[item["phase"]] = b.delta(prev, item["snapshot"])
        prev = item["snapshot"]
    m = b.metrics(X + Y + pool.qubits)
    return {"metrics": m, "qubits": pool.num_created + 2 * n, "pool_created": pool.num_created,
            "phases": phases, "created_by_phase": {it["phase"]: it["created"] + 2 * n
                                                   for it in trace}}


def cost_inplace_div(q: int, backend: ModBackend | None = None,
                     plan: DivstepsPlan | dict | None = None, jstore: int = 5) -> dict:
    """Custos MEDIDOS de :func:`inplace_div` (``CountingBuilder``, streaming; n = 256 ok):
    :func:`block_metrics` + ``'formula'`` (:func:`cost_formula`) + ``'layout'``
    (:func:`qubit_layout`)."""
    out = block_metrics(q, "div", backend, plan, jstore)
    out["formula"] = cost_formula(q, "div", backend, plan, jstore)
    out["layout"] = qubit_layout(q, "div", backend, plan, jstore)
    return out


def cost_inplace_mul_dv(q: int, backend: ModBackend | None = None,
                        plan: DivstepsPlan | dict | None = None, jstore: int = 5) -> dict:
    """Como :func:`cost_inplace_div`, para :func:`inplace_mul_dv`."""
    out = block_metrics(q, "mul", backend, plan, jstore)
    out["formula"] = cost_formula(q, "mul", backend, plan, jstore)
    out["layout"] = qubit_layout(q, "mul", backend, plan, jstore)
    return out


__all__ = ["DivstepsPlan", "as_plan", "inplace_div", "inplace_mul_dv", "decoder_program",
           "DecoderProgram", "cost_formula", "qubit_layout", "block_metrics",
           "step_decoder_nodes", "cost_inplace_div", "cost_inplace_mul_dv"]
