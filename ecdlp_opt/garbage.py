"""Compressão do *garbage* do Euclides binário: 3 pares (b0, b0∧b1) -> 5 bits (Seção 3).

Cada iteração do Alg. 2 de Schrottenloher (2026) deixa um par de bits de *garbage*
``(b0, b01)`` com ``b01 = b0 ∧ [u > v]``; logo o par só assume os valores
``(0,0), (1,0), (1,1)`` (o par ``(0,1)`` é impossível).  Três pares têm 3^3 = 27 < 2^5
valores possíveis, de modo que cabem em 5 qubits.  :func:`compress3` faz essa
compressão **no lugar**, sobre os 6 qubits ``[b0_0, b01_0, b0_1, b01_1, b0_2, b01_2]``:
para toda palavra válida o qubit ``bits6[5]`` termina em |0> (e pode ser devolvido ao
pool), e o mapa palavra -> palavra comprimida é injetivo.  :func:`decompress3` é o
inverso exato (exige ``bits6[5]`` em |0> na entrada).

Origem do circuito
------------------
O circuito foi obtido por busca computacional (``scripts/busca_compressao.py``): portas
X/CX são afins e gratuitas, de modo que todo circuito é um mapa afim composto com
*Toffolis generalizadas* ``T_{U,v}(x) = x ⊕ v·[x ∈ U]`` (U subespaço afim de
codimensão 2).  Uma busca bidirecional por classes de equivalência afim encontrou
soluções com **4 Toffolis generalizadas**, e uma verificação exaustiva (sem heurística:
86 órbitas do nível 1 sob um subgrupo do estabilizador das 27 palavras, 1 235 517
candidatos do nível 2) prova que **3 não bastam** — o circuito de 5 Toffolis da Fig. 1
do artigo não é ótimo.  A última Toffoli zera ``bits6[5]`` (o alvo vale exatamente o AND
dos controles em toda palavra válida), portanto é uma descomputação por medição
(``and_u``, 0 Toffoli; Gidney 2018):

* ``compress3``: 3 Toffolis (``ccx``) + 1 ``and_u``  ->  **3 Toffolis**;
* ``decompress3``: 1 ``and_c`` + 3 ``ccx``             ->  **4 Toffolis**;
* com ``mbu=False`` a última porta é uma ``ccx`` comum: 4 Toffolis em cada sentido.

Nenhuma ancilla é usada.  A lista de portas é fixa (:data:`COMPRESS_GATES`): nada é
buscado em tempo de importação.

Mapeamento (palavras de 6 bits little-endian -> palavras de 5 bits; ``bits6[5] = 0``)
------------------------------------------------------------------------------------
Pares (b0, b01) escritos como dígitos 0 = (0,0), 1 = (1,0), 2 = (1,1), na ordem
(par 0, par 1, par 2).  Valor de entrada = Σ_k (b0_k·2^{2k} + b01_k·2^{2k+1}).
Veja :func:`compress_map` (calculado simulando :data:`COMPRESS_GATES`)::

    000: 0->1    001:16->17   002:48->22   010: 4->20   011:20->4    012:52->6
    020:12->30   021:28->14   022:60->2    100: 1->29   101:17->13   102:49->15
    110: 5->12   111:21->28   112:53->31   120:13->8    121:29->24   122:61->27
    200: 3->5    201:19->21   202:51->23   210: 7->16   211:23->0    212:55->7
    220:15->26   221:31->10   222:63->3

(dígito i da chave = par i; ``entrada->saída`` em decimal).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from qiskit.circuit import Qubit

from .core import RevBuilder

# ---------------------------------------------------------------------------
# Circuito fixo (índices relativos a bits6).  Gerado por scripts/busca_compressao.py
# a partir da solução de 4 Toffolis generalizadas; a última porta é o ``and_u``.
# ---------------------------------------------------------------------------
COMPRESS_GATES: tuple[tuple, ...] = (
    ("cx", 0, 2),
    ("cx", 2, 4),
    ("ccx", 4, 5, 2),
    ("cx", 0, 1),
    ("cx", 1, 4),
    ("cx", 1, 5),
    ("ccx", 2, 5, 1),
    ("cx", 0, 4),
    ("cx", 2, 0),
    ("cx", 2, 3),
    ("x", 3),
    ("ccx", 1, 3, 2),
    ("x", 3),
    ("cx", 1, 5),
    ("cx", 2, 3),
    ("cx", 3, 1),
    ("cx", 5, 3),
    ("x", 0),
    ("and_u", 0, 3, 5),  # alvo == bits[0] ∧ bits[3] em toda palavra válida -> zera bits6[5]
)

#: Toffolis de :func:`compress3` / :func:`decompress3` (``and_u`` conta 0, ``and_c`` conta 1).
COMPRESS_TOFFOLI = {True: 3, False: 4}
DECOMPRESS_TOFFOLI = {True: 4, False: 4}


def compress3(b: RevBuilder, bits6: Sequence[Qubit], mbu: bool = True) -> None:
    """Comprime 3 pares de garbage (6 qubits) em 5 qubits, no lugar.

    Pré-condição: ``bits6 = [b0_0, b01_0, b0_1, b01_1, b0_2, b01_2]`` contém uma palavra
    válida (cada par em {(0,0), (1,0), (1,1)}) em cada ramo da superposição.
    Pós-condição: ``bits6[5] = |0>``; ``bits6[:5]`` = ``compress_map()[palavra]``.
    Ancillas: nenhuma.  Toffolis: 3 (``mbu=True``: a última porta é ``and_u``, válida
    apenas em entradas válidas) ou 4 (``mbu=False``: ``ccx`` comum).
    """
    if len(bits6) != 6:
        raise ValueError("compress3 exige exatamente 6 qubits")
    q = list(bits6)
    for g in COMPRESS_GATES:
        nm, idx = g[0], g[1:]
        if nm == "and_u" and not mbu:
            nm = "ccx"
        getattr(b, nm)(*(q[i] for i in idx))


def decompress3(b: RevBuilder, bits6: Sequence[Qubit], mbu: bool = True) -> None:
    """Inverso exato de :func:`compress3` (``and_u`` vira ``and_c``).

    Pré-condição: ``bits6[5] = |0>`` e ``bits6[:5]`` na imagem de :func:`compress_map`.
    Toffolis: 4 (com ou sem ``mbu``).  Ancillas: nenhuma.
    """
    b.inverse_of(compress3, bits6, mbu)


# ---------------------------------------------------------------------------
# Modelo clássico e dimensionamento
# ---------------------------------------------------------------------------
def _run_gates(word: int) -> int:
    bits = [(word >> i) & 1 for i in range(6)]
    for g in COMPRESS_GATES:
        nm, idx = g[0], g[1:]
        if nm == "x":
            bits[idx[0]] ^= 1
        elif nm == "cx":
            bits[idx[1]] ^= bits[idx[0]]
        else:  # ccx / and_u (semântica unitária = Toffoli)
            bits[idx[2]] ^= bits[idx[0]] & bits[idx[1]]
    return sum(v << i for i, v in enumerate(bits))


@lru_cache(maxsize=None)
def _compress_table() -> tuple[tuple[int, int], ...]:
    from .classical import valid_garbage_words

    return tuple((w, _run_gates(w)) for w in valid_garbage_words())


def compress_map() -> dict[int, int]:
    """Dicionário palavra válida de 6 bits -> palavra comprimida (bit 5 = 0), 27 entradas."""
    return dict(_compress_table())


def decompress_map() -> dict[int, int]:
    """Inverso de :func:`compress_map` (palavra comprimida -> palavra de 6 bits)."""
    return {v: k for k, v in _compress_table()}


def garbage_layout(L: int, compress: bool = True) -> int:
    """Número de qubits de garbage após ``L`` iterações de Euclides.

    Com compressão: cada grupo completo de 3 iterações ocupa 5 qubits e as ``L mod 3``
    iterações restantes ocupam 2 qubits cada: ``5·⌊L/3⌋ + 2·(L mod 3)``.
    Sem compressão: ``2L``.  (Durante a descompressão de um grupo é preciso 1 qubit
    temporário adicional.)
    """
    if L < 0:
        raise ValueError("L < 0")
    if not compress:
        return 2 * L
    return 5 * (L // 3) + 2 * (L % 3)
