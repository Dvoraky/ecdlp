"""Construtores *streaming*: contam ou simulam portas à medida que são emitidas.

Para n = 256 (secp256k1) um bloco de adição de pontos tem milhões de portas; guardar a lista
``RevBuilder.ops`` inteira (tuplas de objetos ``Qubit``) custaria GBs.  As classes
abaixo são subclasses de :class:`~ecdlp_opt.core.RevBuilder` que processam cada porta no
momento da emissão e **não guardam a lista de portas**: ``b.ops`` fica SEMPRE vazio (é uma
lista somente-leitura; escrever nela diretamente levanta ``RuntimeError``).  Qualquer bloco
do pacote pode ser emitido nelas sem alteração, pois toda emissão do ``RevBuilder`` passa por
``_add``/``extend``/``extend_inverse``, que são sobrescritos aqui:

* ``record(fn, ...)`` continua devolvendo a lista de portas do sub-bloco (gravada num
  ``RevBuilder`` temporário comum) sem emitir nada;
* ``inverse_of(fn, ...)`` grava o sub-bloco num ``RevBuilder`` temporário COMPACTO
  (:class:`CompactRecorder`: ~11 bytes por porta em ``array``, contra ~120 bytes de uma
  tupla de ``RevBuilder.ops``; ``inverse_of`` aninhados também são compactos) e o reemite
  invertido no streaming — o pico de memória é o do maior sub-bloco invertido, não o do
  circuito inteiro; ``ValueError`` (nada emitido) se o sub-bloco tiver ``mbu``/``zfix``;
* ``extend``/``extend_inverse`` processam a lista recebida porta a porta.

Limitações: o que depende de ``b.ops`` (``to_qiskit``, ``point_add``'s ``stats``, que mede
fatias de ``b.ops``) não funciona — ``to_qiskit`` levanta ``NotImplementedError`` e os
``stats`` por etapa ficam zerados; use :meth:`CountingBuilder.snapshot` /
:meth:`CountingBuilder.delta` para custos por etapa.

:class:`CountingBuilder`
    Conta portas por tipo (``mbu:<chave>``/``zfix:<chave>`` agregadas em ``'mbu'``/
    ``'zfix'``), Toffolis (``ccx + cswap + and_c``), ``toffoli_unitary`` (+ ``and_u``),
    medições (``mbu``), correções de fase (``zfix``), profundidade Toffoli e profundidade
    total (tempos por qubit, exatamente as definições de ``metrics.builder_metrics``) e
    qubits tocados.  ``metrics(qubits)`` devolve o mesmo dicionário que
    ``metrics.builder_metrics(b_equivalente, qubits)``.

:class:`StreamSimBuilder`
    Simulação clássica bit-sliced (inteiro Python por qubit, bit j = caso j) feita na
    emissão, com a mesma conferência estrita de ``shor.simulate_checked``: ``and_c`` exige
    alvo 0, ``and_u`` alvo = AND dos controles, ``mbu`` registra o valor por chave e zera o
    qubit, ``zfix`` exige o valor registrado em TODOS os casos (chaves únicas; ao final
    :meth:`StreamSimBuilder.check_all_keys_fixed`).  Erros: ``shor.OracleCheckError``.
"""
from __future__ import annotations

from array import array
from collections import Counter
from typing import Callable, Iterable, Sequence

import numpy as np
from qiskit.circuit import Qubit

from .core import (GATE_ARITY, INVERSE_NAME, MBU_PREFIX, ZFIX_PREFIX, RevBuilder,
                   check_invertible, is_keyed)
from .shor import OracleCheckError

#: Peso Toffoli de cada tipo de porta (as demais pesam 0) — igual a ``metrics``.
TOFFOLI_WEIGHT = {"ccx": 1, "cswap": 1, "and_c": 1}
#: Tipos de porta aceitos (``mbu``/``zfix`` aparecem como ``'mbu:<chave>'``/``'zfix:<chave>'``).
PLAIN_KINDS = frozenset(INVERSE_NAME)


class _NoOps(list):
    """Lista vazia somente-leitura usada como ``ops`` dos construtores streaming."""

    def _refuse(self, *args, **kwargs):
        raise RuntimeError("construtor streaming não guarda portas: emita via b.x/b.cx/... "
                           "ou b.extend(ops)")

    append = extend = insert = __iadd__ = __setitem__ = _refuse  # type: ignore[assignment]


def _kind_of(name: str) -> str:
    """Tipo da porta (``'mbu:3'`` -> ``'mbu'``); ``ValueError`` para nomes desconhecidos."""
    if name in PLAIN_KINDS:
        return name
    if name.startswith(MBU_PREFIX) and len(name) > len(MBU_PREFIX):
        return "mbu"
    if name.startswith(ZFIX_PREFIX) and len(name) > len(ZFIX_PREFIX):
        return "zfix"
    raise ValueError(f"porta desconhecida {name!r}")


class StreamingBuilder(RevBuilder):
    """Base dos construtores streaming: cada porta vai para ``_apply`` e não é guardada."""

    #: marca usada por ``metrics.builder_metrics`` (não há lista de portas a medir)
    streaming = True

    def __init__(self):
        super().__init__()
        self.ops = _NoOps()
        #: número de portas processadas (índice da próxima porta nas mensagens de erro)
        self.gate_index = 0

    # -- pontos de emissão (únicos) -----------------------------------------
    def _apply(self, name: str, qs: tuple[Qubit, ...]) -> None:  # pragma: no cover
        raise NotImplementedError

    def _add(self, name: str, *qs: Qubit) -> None:
        if len(qs) > 1 and len(set(qs)) != len(qs):
            raise ValueError(f"porta {name} com qubits repetidos: {qs}")
        self._apply(name, qs)

    def extend(self, ops: Iterable[tuple[str, tuple[Qubit, ...]]]) -> None:
        for name, qs in ops:
            self._apply(name, tuple(qs))

    def extend_inverse(self, ops: Sequence[tuple[str, tuple[Qubit, ...]]]) -> None:
        """Inverso de ``ops`` porta a porta; ``ValueError`` (nada emitido) se houver mbu/zfix."""
        check_invertible(ops)
        for name, qs in reversed(ops):
            self._apply(INVERSE_NAME[name], tuple(qs))

    # ``record`` herdado: grava o sub-bloco num RevBuilder comum e devolve a lista (o
    # chamador a guarda e a emite com extend/extend_inverse).

    def inverse_of(self, fn: Callable, *args, **kwargs):
        """Emite o INVERSO de ``fn(builder, *args, **kwargs)``; devolve o retorno de fn.

        O sub-bloco é gravado num :class:`CompactRecorder` (também um ``RevBuilder``) e
        reemitido de trás para frente (``and_c`` <-> ``and_u``).  ``ValueError`` (nada
        emitido) se ele contiver ``mbu``/``zfix``.
        """
        rec = CompactRecorder()
        ret = fn(rec, *args, **kwargs)
        rec.replay_inverse(self)
        return ret

    def to_qiskit(self, *args, **kwargs):
        raise NotImplementedError("construtor streaming não guarda portas: construa o bloco "
                                  "num RevBuilder para exportar")


#: Códigos compactos das portas invertíveis (e nome da porta inversa por código).
_CODE = {name: i for i, name in enumerate(sorted(INVERSE_NAME))}
_NAME_OF = sorted(INVERSE_NAME)
_INV_NAME_OF = [INVERSE_NAME[nm] for nm in _NAME_OF]
_ARITY_OF = [GATE_ARITY[nm] for nm in _NAME_OF]


class CompactRecorder(StreamingBuilder):
    """``RevBuilder`` temporário que grava portas invertíveis de forma compacta.

    Cada porta ocupa 1 byte (código) + 4 bytes por qubit (índice numa tabela de qubits),
    em ``array``.  Usado por :meth:`StreamingBuilder.inverse_of`.  ``mbu``/``zfix`` não são
    gravados: o primeiro é lembrado em ``keyed`` e :meth:`replay_inverse` levanta
    ``ValueError`` (como ``RevBuilder.extend_inverse``).  ``ops`` fica vazio.
    """

    def __init__(self):
        super().__init__()
        self.codes = array("B")
        self.ids = array("I")
        self.table: list[Qubit] = []
        self._index: dict[Qubit, int] = {}
        self.keyed: str | None = None

    def _apply(self, name: str, qs: tuple[Qubit, ...]) -> None:
        code = _CODE.get(name)
        if code is None:
            if is_keyed(name) and len(qs) == 1:
                if self.keyed is None:
                    self.keyed = name
                return
            raise ValueError(f"porta desconhecida {name!r}")
        if len(qs) != _ARITY_OF[code]:
            raise ValueError(f"porta {name!r} com {len(qs)} qubit(s)")
        self.codes.append(code)
        index, ids = self._index, self.ids
        for q in qs:
            i = index.get(q)
            if i is None:
                i = index[q] = len(self.table)
                self.table.append(q)
            ids.append(i)
        self.gate_index += 1

    @property
    def num_ops(self) -> int:
        """Número de portas gravadas."""
        return len(self.codes)

    @property
    def nbytes(self) -> int:
        """Bytes ocupados pelos arrays de portas (sem a tabela de qubits)."""
        return self.codes.itemsize * len(self.codes) + self.ids.itemsize * len(self.ids)

    def qubits_used(self) -> list[Qubit]:
        return list(self.table)

    def replay_inverse(self, target: RevBuilder) -> None:
        """Emite em ``target`` o inverso do que foi gravado (ordem reversa, and_c <-> and_u)."""
        if self.keyed is not None:
            check_invertible([(self.keyed, ())])          # ValueError padronizado
        table, ids, pos = self.table, self.ids, len(self.ids)
        if isinstance(target, StreamingBuilder):
            emit = target._apply
        else:
            def emit(name, qs):
                target.extend(((name, qs),))
        for code in reversed(self.codes):
            ar = _ARITY_OF[code]
            emit(_INV_NAME_OF[code], tuple(table[i] for i in ids[pos - ar:pos]))
            pos -= ar


# ---------------------------------------------------------------------------
# Contagem
# ---------------------------------------------------------------------------
class CountingBuilder(StreamingBuilder):
    """Conta recursos na emissão (mesmas definições de ``metrics.builder_metrics``).

    Atributos/propriedades: ``gate_counts`` (Counter por tipo), ``toffoli``,
    ``toffoli_unitary``, ``measurements``, ``phase_fixes``, ``gates``, ``toffoli_depth``,
    ``depth``, ``qubits_touched``.  ``snapshot()``/``delta()`` medem custos por etapa.
    Memória: O(qubits tocados).  ``b.ops`` fica vazio.
    """

    def __init__(self):
        super().__init__()
        self.gate_counts: Counter = Counter()
        self.toffoli = 0
        self.toffoli_depth = 0
        self.depth = 0
        self._t_tof: dict[Qubit, int] = {}
        self._t_all: dict[Qubit, int] = {}

    def _apply(self, name: str, qs: tuple[Qubit, ...]) -> None:
        kind = name if name in PLAIN_KINDS else _kind_of(name)
        if len(qs) != GATE_ARITY[kind]:
            raise ValueError(f"porta {name!r} com {len(qs)} qubit(s)")
        self.gate_counts[kind] += 1
        self.gate_index += 1
        w = TOFFOLI_WEIGHT.get(kind, 0)
        if w:
            self.toffoli += w
        tt, ta = self._t_tof, self._t_all
        m1 = m2 = 0
        for q in qs:                     # tempos ASAP (mesma regra de metrics)
            v = tt.get(q, 0)
            if v > m1:
                m1 = v
            v = ta.get(q, 0)
            if v > m2:
                m2 = v
        m1 += w
        m2 += 1
        for q in qs:
            tt[q] = m1
            ta[q] = m2
        if m1 > self.toffoli_depth:
            self.toffoli_depth = m1
        if m2 > self.depth:
            self.depth = m2

    # -- leitura -----------------------------------------------------------
    @property
    def toffoli_unitary(self) -> int:
        """Toffolis contando cada ``and_u`` como CCX (exportação ``mode='unitary'``)."""
        return self.toffoli + self.gate_counts["and_u"]

    @property
    def measurements(self) -> int:
        """Número de ``mbu`` (medições com chave)."""
        return self.gate_counts["mbu"]

    @property
    def phase_fixes(self) -> int:
        """Número de ``zfix`` (correções de fase)."""
        return self.gate_counts["zfix"]

    @property
    def gates(self) -> int:
        return sum(self.gate_counts.values())

    @property
    def qubits_touched(self) -> int:
        return len(self._t_all)

    def qubits_used(self) -> list[Qubit]:
        """Qubits tocados por alguma porta (ordem da primeira ocorrência)."""
        return list(self._t_all)

    def metrics(self, qubits: Sequence[Qubit] | None = None) -> dict:
        """Mesmo dicionário de ``metrics.builder_metrics`` (universo ``qubits``).

        ``qubits=None``: universo = qubits tocados.  ``ValueError`` se alguma porta tocou
        qubit fora do universo (``builder_metrics`` levantaria ``KeyError``).
        """
        if qubits is None:
            nq = self.qubits_touched
        else:
            universe = set(qubits)
            missing = sum(1 for q in self._t_all if q not in universe)
            if missing:
                raise ValueError(f"{missing} qubit(s) tocados fora do universo fornecido")
            nq = len(qubits)
        c = self.gate_counts
        return {
            "qubits": nq,
            "toffoli": self.toffoli,
            "toffoli_unitary": self.toffoli_unitary,
            "toffoli_depth": self.toffoli_depth,
            "depth": self.depth,
            "gates": self.gates,
            "gate_counts": dict(c),
            "cx_like": c["cx"] + 3 * c["swap"] + 2 * c["cswap"],
            "measurements": c["mbu"],
            "phase_fixes": c["zfix"],
        }

    def snapshot(self) -> dict:
        """Cópia dos contadores agora (para medir uma etapa: ``delta(antes)``).

        Chaves: ``toffoli``, ``toffoli_unitary``, ``measurements``, ``phase_fixes``,
        ``gates``, ``toffoli_depth``, ``depth``, ``qubits_touched`` e ``gate_counts``.
        """
        return {
            "toffoli": self.toffoli,
            "toffoli_unitary": self.toffoli_unitary,
            "measurements": self.measurements,
            "phase_fixes": self.phase_fixes,
            "gates": self.gates,
            "toffoli_depth": self.toffoli_depth,
            "depth": self.depth,
            "qubits_touched": self.qubits_touched,
            "gate_counts": dict(self.gate_counts),
        }

    def delta(self, before: dict, after: dict | None = None) -> dict:
        """Diferença ``after - before`` (``after`` padrão: agora) chave a chave.

        Contagens são aditivas (custo exato da etapa).  ``toffoli_depth``/``depth``: aumento
        do caminho crítico GLOBAL durante a etapa (não é a profundidade da etapa isolada,
        que pode ser maior se ela correr em paralelo ao que veio antes).
        """
        if after is None:
            after = self.snapshot()
        out = {k: after[k] - before[k] for k in after if k != "gate_counts"}
        gc = Counter(after["gate_counts"])
        gc.subtract(before["gate_counts"])
        out["gate_counts"] = {k: v for k, v in gc.items() if v}
        return out


# ---------------------------------------------------------------------------
# Simulação bit-sliced conferida
# ---------------------------------------------------------------------------
def pack_columns(values: Sequence[int], nbits: int) -> list[int]:
    """Valores por caso -> ``nbits`` colunas bit-sliced (coluna i: bit j = bit i do caso j).

    Aceita inteiros Python de qualquer tamanho (n = 256); ``ValueError`` se algum valor for
    negativo ou não couber em ``nbits`` bits.
    """
    vals = [int(v) for v in values]
    for v in vals:
        if v < 0 or v >> nbits:
            raise ValueError(f"valor {v} não cabe em {nbits} bits")
    if not vals or nbits == 0:
        return [0] * nbits
    if nbits <= 62:
        arr = np.asarray(vals, dtype=np.int64)
        cols = []
        for i in range(nbits):
            packed = np.packbits(((arr >> i) & 1).astype(np.uint8), bitorder="little")
            cols.append(int.from_bytes(packed.tobytes(), "little"))
        return cols
    # strings binárias: coluna i = bits i dos casos, caso 0 no bit menos significativo
    rows = [format(v, f"0{nbits}b")[::-1] for v in reversed(vals)]
    return [int("".join(r[i] for r in rows), 2) for i in range(nbits)]


def unpack_columns(cols: Sequence[int], batch: int) -> list[int]:
    """Inverso de :func:`pack_columns`: valor (inteiro Python) de cada um dos ``batch`` casos."""
    if not cols:
        return [0] * batch
    mask = (1 << batch) - 1
    strs = [format(c & mask, f"0{batch}b")[::-1] for c in reversed(cols)]  # MSB primeiro
    return [int("".join(s[j] for s in strs), 2) for j in range(batch)]


class StreamSimBuilder(StreamingBuilder):
    """Simulação bit-sliced conferida, porta a porta, sem guardar a lista de portas.

    Uso::

        b = StreamSimBuilder()
        b.set_inputs(X, xs); b.set_inputs(Y, ys)      # define o lote (len(xs) casos)
        bloco(b, X, Y, ..., pool)                     # emite = simula
        b.check_all_keys_fixed()
        b.read(Y); b.dirty(pool.qubits)

    Estado: ``state`` = {Qubit: coluna}; qubits nunca vistos valem 0.  Semântica e
    verificações idênticas às de ``shor.simulate_checked`` (erros ``OracleCheckError`` com
    o índice da porta, ``gate_index``, e o 1º caso inválido): ``and_c`` com alvo ≠ 0,
    ``and_u`` com alvo ≠ AND dos controles, ``mbu`` repetido na mesma chave, ``zfix`` sem
    ``mbu``, repetido ou com valor ≠ do medido em algum caso.  ``measured``:
    {chave: coluna medida}; ``fixed``: chaves já corrigidas.  ``b.ops`` fica vazio.
    """

    def __init__(self, batch: int | None = None):
        super().__init__()
        self.batch: int | None = None
        self.mask = 0
        if batch is not None:
            self._set_batch(batch)
        self.state: dict[Qubit, int] = {}
        self.measured: dict[str, int] = {}
        self.fixed: set[str] = set()

    def _set_batch(self, batch: int) -> None:
        if batch < 1:
            raise ValueError("lote deve ter >= 1 caso")
        self.batch = int(batch)
        self.mask = (1 << self.batch) - 1

    # -- entradas e leitura --------------------------------------------------
    def set_inputs(self, reg: Sequence[Qubit], values: Sequence[int]) -> None:
        """Define (sobrescreve) o valor de ``reg`` em cada caso.  O 1º uso fixa o lote."""
        values = list(values)
        if self.batch is None:
            self._set_batch(len(values))
        elif len(values) != self.batch:
            raise ValueError(f"lote tem {self.batch} casos, recebidos {len(values)} valores")
        reg = list(reg)
        if len(set(reg)) != len(reg):
            raise ValueError("registrador com qubits repetidos")
        for q, col in zip(reg, pack_columns(values, len(reg))):
            self.state[q] = col

    def _ensure_batch(self) -> None:
        if self.batch is None:
            self._set_batch(1)

    def read(self, reg: Sequence[Qubit]) -> list[int]:
        """Valor inteiro (little-endian, inteiro Python) de ``reg`` em cada caso."""
        self._ensure_batch()
        return unpack_columns([self.state.get(q, 0) for q in reg], self.batch)

    def read_bit(self, q: Qubit) -> list[int]:
        self._ensure_batch()
        c = self.state.get(q, 0)
        return [(c >> j) & 1 for j in range(self.batch)]

    def dirty(self, qubits: Iterable[Qubit]) -> list[int]:
        """Casos em que algum dos ``qubits`` NÃO está em 0 (lista vazia = todos limpos)."""
        self._ensure_batch()
        acc = 0
        get = self.state.get
        for q in qubits:
            acc |= get(q, 0)
        out = []
        while acc:
            low = acc & -acc
            out.append(low.bit_length() - 1)
            acc ^= low
        return out

    def pending_keys(self) -> list[str]:
        """Chaves com ``mbu`` ainda sem ``zfix``."""
        return sorted(k for k in self.measured if k not in self.fixed)

    def check_all_keys_fixed(self) -> None:
        """``OracleCheckError`` se alguma chave de ``mbu`` ficou sem ``zfix``."""
        pending = self.pending_keys()
        if pending:
            raise OracleCheckError(f"{len(pending)} chave(s) de mbu sem zfix: {pending[:5]}")

    def qubits_used(self) -> list[Qubit]:
        """Qubits com estado registrado (entradas + tocados por portas)."""
        return list(self.state)

    # -- simulação ------------------------------------------------------------
    @staticmethod
    def _first_case(col: int) -> int:
        return (col & -col).bit_length() - 1

    def _apply(self, name: str, qs: tuple[Qubit, ...]) -> None:
        if self.batch is None:
            self._set_batch(1)
        s = self.state
        get = s.get
        pos = self.gate_index
        if name == "cx":
            c, t = qs
            s[t] = get(t, 0) ^ get(c, 0)
        elif name in ("ccx", "and_c", "and_u"):
            a, b, t = qs
            prod = get(a, 0) & get(b, 0)
            cur = get(t, 0)
            if name == "and_c" and cur:
                raise OracleCheckError(
                    f"and_c #{pos} com alvo != 0 em {cur.bit_count()} caso(s) "
                    f"(1º caso: {self._first_case(cur)})")
            if name == "and_u" and cur != prod:
                bad = cur ^ prod
                raise OracleCheckError(
                    f"and_u #{pos} com alvo != AND dos controles em {bad.bit_count()} "
                    f"caso(s) (1º caso: {self._first_case(bad)})")
            s[t] = cur ^ prod
        elif name == "x":
            q, = qs
            s[q] = get(q, 0) ^ self.mask
        elif name == "swap":
            a, b = qs
            s[a], s[b] = get(b, 0), get(a, 0)
        elif name == "cswap":
            c, a, b = qs
            va, vb = get(a, 0), get(b, 0)
            d = (va ^ vb) & get(c, 0)
            s[a] = va ^ d
            s[b] = vb ^ d
        elif name.startswith(MBU_PREFIX) and len(qs) == 1:
            key = name[len(MBU_PREFIX):]
            if not key:
                raise ValueError(f"porta desconhecida {name!r}")
            if key in self.measured:
                raise OracleCheckError(f"mbu #{pos}: chave {key!r} medida duas vezes")
            q, = qs
            self.measured[key] = get(q, 0)
            s[q] = 0
        elif name.startswith(ZFIX_PREFIX) and len(qs) == 1:
            key = name[len(ZFIX_PREFIX):]
            if not key:
                raise ValueError(f"porta desconhecida {name!r}")
            if key not in self.measured:
                raise OracleCheckError(f"zfix #{pos}: chave {key!r} sem mbu anterior")
            if key in self.fixed:
                raise OracleCheckError(f"zfix #{pos}: chave {key!r} corrigida duas vezes")
            cur = get(qs[0], 0)
            if cur != self.measured[key]:
                bad = cur ^ self.measured[key]
                raise OracleCheckError(
                    f"zfix #{pos} (chave {key!r}): qubit != valor medido no mbu em "
                    f"{bad.bit_count()} caso(s) (1º caso: {self._first_case(bad)})")
            self.fixed.add(key)
        else:
            raise ValueError(f"porta desconhecida {name!r} com {len(qs)} qubit(s)")
        self.gate_index = pos + 1


def stream_metrics(fn: Callable, *args, **kwargs) -> tuple[dict, object]:
    """Executa ``fn(CountingBuilder(), *args, **kwargs)``; devolve (métricas, retorno de fn).

    ``métricas['qubits']`` = qubits tocados (o chamador soma registradores intocados e
    usa ``pool.num_created`` para a contagem física).
    """
    b = CountingBuilder()
    ret = fn(b, *args, **kwargs)
    return b.metrics(), ret
