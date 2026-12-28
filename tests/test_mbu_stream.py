"""Testes das primitivas ``mbu``/``zfix`` (§6 de docs/DIVSTEPS.md) e dos construtores streaming.

1. Semântica e erros: formato das ops, chaves únicas, ``inverse_of``/``extend_inverse`` com
   medição, ``revsim`` (mbu zera, zfix no-op), ``shor.simulate_checked`` e
   ``stream.StreamSimBuilder`` (zfix com valor errado, chave pendente, chave repetida),
   métricas e exportação ``to_qiskit``.
2. Equivalência em circuitos aleatórios VÁLIDOS (x/cx/ccx/swap/cswap, pares and_c/and_u,
   padrões mbu ... zfix, sub-blocos via ``inverse_of``/``record``): CountingBuilder ==
   ``metrics.builder_metrics`` e StreamSimBuilder == ``revsim`` == ``simulate_checked``.
3. Blocos reais (adição de pontos n = 3, multiplicação in-place q = 13 e seu inverso)
   emitidos diretamente nos construtores streaming.
4. Aer (statevector, 7 qubits): o modo dinâmico de mbu/zfix reproduz o circuito ideal com
   fidelidade 1 em entrada de superposição aleatória (amplitudes complexas); com o zfix no
   qubit errado (ou sem zfix) a fidelidade cai nos ramos com medição 1.
"""
from __future__ import annotations

import random

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister

from ecdlp_opt import revsim
from ecdlp_opt.classical import Curve
from ecdlp_opt.core import AncillaPool, RevBuilder, op_key, op_kind
from ecdlp_opt.inplace_mul import inplace_mul
from ecdlp_opt.metrics import builder_metrics
from ecdlp_opt.point_add import window_point_add
from ecdlp_opt.shor import OracleCheckError, simulate_checked
from ecdlp_opt.stream import (CompactRecorder, CountingBuilder, StreamSimBuilder,
                              pack_columns, stream_metrics, unpack_columns)

O = (0, 0)


def regs(nd: int = 7, na: int = 3):
    return list(QuantumRegister(nd, "d")), list(QuantumRegister(na, "a"))


def mbu_pattern(b, D, A, wrong: bool = False, skip_fix: bool = False):
    """b = AND(d0,d1) em a0, usado (CX em d2), mbu(a0); portas em d2..d4; b' em a1, zfix, desfaz."""
    b.and_c(D[0], D[1], A[0])
    b.cx(A[0], D[2])
    k = b.mbu(A[0])
    b.ccx(D[2], D[3], D[4])
    b.cx(D[0], D[3])
    b.cswap(D[1], D[2], D[4])
    b.ccx(D[0], D[1], A[1])
    if not skip_fix:
        b.zfix(D[4] if wrong else A[1], k)
    b.ccx(D[0], D[1], A[1])
    return k


# ===========================================================================
# 1. Semântica e erros
# ===========================================================================
def test_ops_format_and_unique_keys():
    D, A = regs()
    b1, b2 = RevBuilder(), RevBuilder()
    k1 = b1.mbu(A[0])
    k2 = b2.mbu(A[0])
    k3 = b1.new_key()
    assert len({k1, k2, k3}) == 3                       # contador global
    assert all(isinstance(k, int) for k in (k1, k2, k3))
    b1.zfix(A[1], k1)
    assert b1.ops == [(f"mbu:{k1}", (A[0],)), (f"zfix:{k1}", (A[1],))]
    assert [op_kind(nm) for nm, _ in b1.ops] == ["mbu", "zfix"]
    assert [op_key(nm) for nm, _ in b1.ops] == [str(k1), str(k1)]
    assert op_kind("ccx") == "ccx" and op_key("ccx") is None
    assert b1.mbu(A[2], key="div_7") == "div_7"         # chave textual explícita
    with pytest.raises(TypeError):
        b1.mbu(A[0], key=1.5)
    with pytest.raises(ValueError):
        b1.mbu(A[0], key=-1)
    with pytest.raises(TypeError):
        b1.zfix(A[0], "com espaço")


def test_inverse_with_measurement_raises():
    D, A = regs()

    def blk(b):
        b.cx(D[0], D[1])
        k = b.mbu(A[0])
        b.zfix(A[0], k)

    for B in (RevBuilder, CountingBuilder, StreamSimBuilder):
        b = B()
        b.x(D[0])
        before = b.gate_index if hasattr(b, "gate_index") else len(b.ops)
        with pytest.raises(ValueError, match="mbu/zfix"):
            b.inverse_of(blk)
        ops, _ = b.record(blk)                           # gravar é permitido
        with pytest.raises(ValueError, match="mbu/zfix"):
            b.extend_inverse(ops)
        after = b.gate_index if hasattr(b, "gate_index") else len(b.ops)
        assert after == before                           # nada emitido
        b.extend(ops)                                    # emitir direto é permitido


def test_revsim_mbu_resets_zfix_noop():
    D, A = regs(3, 2)
    b = RevBuilder()
    b.cx(D[0], A[0])
    k = b.mbu(A[0])
    b.cx(D[0], A[1])
    b.zfix(A[1], k)
    b.cx(D[0], A[1])
    flat = revsim.flatten_builder_ops(b.ops, {q: i for i, q in enumerate(D + A)})
    assert [f[0] for f in flat] == ["mcx", "reset", "mcx", "mcx"]
    res = revsim.simulate(b, D + A, inputs=[(D, list(range(8)))])
    assert res.read(D) == list(range(8))
    assert not res.dirty_cases(A)


def test_simulate_checked_keys():
    D, A = regs(5, 2)
    U, vals = D + A, list(range(32))
    b = RevBuilder()
    k = mbu_pattern(b, D, A)
    sim = simulate_checked(b, U, inputs=[(D, vals)])
    ref = revsim.simulate(b, U, inputs=[(D, vals)])
    assert sim.state == ref.state
    assert sim.dirty_cases(A).size == 0
    exp_and = [((v & 1) & (v >> 1)) for v in vals]
    meas = sim.measured[str(k)]
    assert [(meas >> j) & 1 for j in range(32)] == exp_and
    # zfix no qubit errado
    bw = RevBuilder()
    mbu_pattern(bw, D, A, wrong=True)
    with pytest.raises(OracleCheckError, match=r"zfix #\d+ .*valor medido"):
        simulate_checked(bw, U, inputs=[(D, vals)])
    # chave pendente (sem zfix)
    bp = RevBuilder()
    mbu_pattern(bp, D, A, skip_fix=True)
    with pytest.raises(OracleCheckError, match="sem zfix"):
        simulate_checked(bp, U, inputs=[(D, vals)])
    simulate_checked(bp, U, inputs=[(D, vals)], require_fixed=False)   # trecho parcial
    # chave medida duas vezes
    br = RevBuilder()
    br.cx(D[0], A[0])
    k = br.mbu(A[0])
    br.cx(D[0], A[0])
    br.mbu(A[0], key=k)
    with pytest.raises(OracleCheckError, match="medida duas vezes"):
        simulate_checked(br, U, inputs=[(D, vals)])
    # zfix sem mbu e zfix duplicado
    bz = RevBuilder()
    bz.zfix(A[0], bz.new_key())
    with pytest.raises(OracleCheckError, match="sem mbu"):
        simulate_checked(bz, U, inputs=[(D, vals)])
    bd = RevBuilder()
    k = bd.mbu(A[0])
    bd.zfix(A[0], k)
    bd.zfix(A[0], k)
    with pytest.raises(OracleCheckError, match="duas vezes"):
        simulate_checked(bd, U, inputs=[(D, vals)])
    # valor constante 0 em todos os casos: zfix válido em qualquer qubit limpo
    b0 = RevBuilder()
    k = b0.mbu(A[0])
    b0.zfix(A[1], k)
    simulate_checked(b0, U, inputs=[(D, vals)])


def test_stream_sim_errors():
    D, A = regs(5, 2)
    vals = list(range(32))

    def run(fn, check=True):
        b = StreamSimBuilder()
        b.set_inputs(D, vals)
        fn(b)
        if check:
            b.check_all_keys_fixed()
        return b

    b = run(lambda b: mbu_pattern(b, D, A))
    assert b.read(D) == simulate_checked(_rev(lambda r: mbu_pattern(r, D, A)), D + A,
                                         inputs=[(D, vals)]).values(D).tolist()
    assert b.dirty(A) == [] and b.pending_keys() == []
    with pytest.raises(OracleCheckError, match="valor medido"):
        run(lambda b: mbu_pattern(b, D, A, wrong=True))
    bp = run(lambda b: mbu_pattern(b, D, A, skip_fix=True), check=False)
    assert len(bp.pending_keys()) == 1
    with pytest.raises(OracleCheckError, match="sem zfix"):
        bp.check_all_keys_fixed()

    def twice(b):
        k = b.mbu(A[0])
        b.mbu(A[1], key=k)

    with pytest.raises(OracleCheckError, match="medida duas vezes"):
        run(twice)
    with pytest.raises(OracleCheckError, match="sem mbu"):
        run(lambda b: b.zfix(A[0], b.new_key()))
    with pytest.raises(OracleCheckError, match="and_c #0"):
        run(lambda b: b.and_c(D[0], D[1], D[2]))         # alvo d2 != 0 em alguns casos
    with pytest.raises(OracleCheckError, match="and_u #0"):
        run(lambda b: b.and_u(D[0], D[1], A[0]))
    # lote, entradas e leitura
    s = StreamSimBuilder()
    with pytest.raises(ValueError):
        s.set_inputs(D[:2], [0, 4])                       # 4 não cabe em 2 bits
    s = StreamSimBuilder(batch=3)
    with pytest.raises(ValueError):
        s.set_inputs(D[:2], [0, 1])
    s.set_inputs(D[:2], [0, 1, 3])
    s.x(D[2])
    assert s.read(D[:3]) == [4, 5, 7] and s.read_bit(D[1]) == [0, 0, 1]
    assert s.dirty(D[:1]) == [1, 2]


def _rev(fn):
    b = RevBuilder()
    fn(b)
    return b


def test_metrics_count_measurements():
    D, A = regs(5, 2)
    b = RevBuilder()
    mbu_pattern(b, D, A)
    m = builder_metrics(b, D + A)
    assert m["measurements"] == 1 and m["phase_fixes"] == 1
    assert m["toffoli"] == 1 + 1 + 1 + 2                 # and_c, ccx, cswap, 2 ccx
    assert m["gate_counts"]["mbu"] == 1 and m["gate_counts"]["zfix"] == 1
    assert m["gates"] == len(b.ops)
    # profundidade: mbu/zfix como portas de 1 qubit (peso 1, 0 Toffoli)
    b2 = RevBuilder()
    k = b2.mbu(A[0])
    b2.zfix(A[0], k)
    b2.x(A[0])
    m2 = builder_metrics(b2, D + A)
    assert (m2["depth"], m2["toffoli_depth"], m2["toffoli"]) == (3, 0, 0)
    # sem mbu/zfix: chaves novas valem 0 e gate_counts não ganha entradas
    b3 = RevBuilder()
    b3.ccx(D[0], D[1], D[2])
    m3 = builder_metrics(b3, D)
    assert m3["measurements"] == m3["phase_fixes"] == 0 and m3["gate_counts"] == {"ccx": 1}


def test_to_qiskit_modes():
    d, a = QuantumRegister(5, "d"), QuantumRegister(2, "a")
    b = RevBuilder()
    k = mbu_pattern(b, list(d), list(a))
    with pytest.raises(ValueError, match="dynamic"):
        b.to_qiskit([d, a], mode="unitary")
    with pytest.raises(ValueError, match="mode"):
        b.to_qiskit([d, a], mode="foo")
    qc = b.to_qiskit([d, a], mode="dynamic")
    assert [c.name for c in qc.cregs] == ["mbuk"] and qc.num_clbits == 1
    assert qc.metadata["mbu_key_clbits"] == {str(k): 0}
    names = [inst.operation.name for inst in qc.data]
    assert names.count("measure") == 1 and names.count("if_else") == 2
    # zfix antes do mbu (bit clássico inexistente) e mbu repetido
    bz = RevBuilder()
    kz = bz.new_key()
    bz.zfix(a[0], kz)
    bz.mbu(a[0], key=kz)
    with pytest.raises(ValueError, match="sem mbu anterior"):
        bz.to_qiskit([d, a], mode="dynamic")
    br = RevBuilder()
    kr = br.mbu(a[0])
    br.mbu(a[1], key=kr)
    with pytest.raises(ValueError, match="mais de um mbu"):
        br.to_qiskit([d, a], mode="dynamic")
    # and_u e mbu juntos: dois registradores clássicos
    bb = RevBuilder()
    bb.and_c(d[0], d[1], a[0])
    bb.and_u(d[0], d[1], a[0])
    kk = bb.mbu(a[1])
    bb.zfix(a[1], kk)
    qc2 = bb.to_qiskit([d, a], mode="dynamic")
    assert [c.name for c in qc2.cregs] == ["mbu", "mbuk"]


def test_streaming_builders_keep_no_ops():
    D, A = regs()
    for B in (CountingBuilder, StreamSimBuilder):
        b = B()
        mbu_pattern(b, D, A)
        assert b.ops == [] and len(b.ops) == 0
        with pytest.raises(RuntimeError):
            b.ops.append(("x", (D[0],)))
        with pytest.raises(NotImplementedError):
            b.to_qiskit([])
        with pytest.raises(ValueError, match="repetidos"):
            b.cx(D[0], D[0])
        with pytest.raises(ValueError, match="desconhecida"):
            b.extend([("foo", (D[0],))])
    cb = CountingBuilder()
    mbu_pattern(cb, D, A)
    assert builder_metrics(cb, D + A) == cb.metrics(D + A)
    with pytest.raises(ValueError):
        builder_metrics(StreamSimBuilder(), D)
    with pytest.raises(ValueError, match="fora do universo"):
        cb.metrics(D)


def test_pack_unpack_roundtrip():
    rng = random.Random(3)
    for nbits in (1, 5, 62, 63, 256, 300):
        vals = [rng.getrandbits(nbits) for _ in range(41)] + [0, (1 << nbits) - 1]
        cols = pack_columns(vals, nbits)
        assert len(cols) == nbits
        assert unpack_columns(cols, len(vals)) == vals
        for i in (0, nbits - 1):
            assert [(cols[i] >> j) & 1 for j in range(len(vals))] == [(v >> i) & 1 for v in vals]
    with pytest.raises(ValueError):
        pack_columns([-1], 4)


def test_snapshot_delta():
    D, A = regs()
    b = CountingBuilder()
    s0 = b.snapshot()
    b.ccx(D[0], D[1], D[2])
    b.and_c(D[0], D[1], A[0])
    s1 = b.snapshot()
    b.and_u(D[0], D[1], A[0])
    k = b.mbu(D[3])
    b.zfix(D[4], k)
    d1, d2 = b.delta(s0, s1), b.delta(s1)
    assert d1["toffoli"] == 2 and d1["gate_counts"] == {"ccx": 1, "and_c": 1}
    assert d2["toffoli"] == 0 and d2["toffoli_unitary"] == 1
    assert (d2["measurements"], d2["phase_fixes"]) == (1, 1)
    assert d1["gates"] + d2["gates"] == b.gates == 5
    assert b.qubits_touched == 6 and set(b.qubits_used()) == {*D[:5], A[0]}


def test_compact_recorder():
    """Gravação compacta usada por inverse_of nos construtores streaming."""
    D, A = regs()
    prog = gen_program(random.Random(11), D, A, 80, allow_mbu=False)
    ref = RevBuilder()
    emit(ref, prog)
    rec = CompactRecorder()
    emit(rec, prog)
    assert rec.ops == [] and rec.num_ops == len(ref.ops)
    assert rec.nbytes <= 13 * rec.num_ops                # ~1 B de código + 4 B por qubit
    assert set(rec.qubits_used()) == set(ref.qubits_used())
    out = RevBuilder()
    rec.replay_inverse(out)                              # alvo não streaming: via extend
    inv = RevBuilder()
    inv.extend_inverse(ref.ops)
    assert out.ops == inv.ops
    rec2 = CompactRecorder()
    k = rec2.mbu(A[0])
    rec2.zfix(A[0], k)
    with pytest.raises(ValueError, match="mbu/zfix"):
        rec2.replay_inverse(RevBuilder())


# ===========================================================================
# 2. Circuitos aleatórios válidos
# ===========================================================================
def gen_program(rng: random.Random, D, A, steps: int, protected=None, allow_mbu=True,
                depth: int = 0):
    """Programa aleatório VÁLIDO (lista de passos reemitível em qualquer builder).

    Passos: ('g', nome, qubits) | ('mbu', q, slot) | ('zfix', q, slot) |
    ('inv', subprograma) | ('rec', subprograma).  Qubits de dados lidos por uma chave
    pendente ficam protegidos (não são alterados até o zfix); ancillas voltam limpas.
    """
    prog, pending = [], []
    prot = dict(protected or {})
    slot = [0]

    def free():
        return [q for q in D if not prot.get(q)]

    def g(name, *qs):
        prog.append(("g", name, qs))

    def close(item):
        sl, srcs, var = item
        if var == "cx" and rng.random() < 0.5:
            prog.append(("zfix", srcs[0], sl))          # o próprio qubit de dados
        else:
            t = rng.choice(A)
            comp = (lambda: g("cx", srcs[0], t)) if var == "cx" else \
                (lambda: g("ccx", srcs[0], srcs[1], t))
            comp()
            prog.append(("zfix", t, sl))
            comp()
        for q in srcs:
            prot[q] -= 1

    kinds = ["x", "cx", "ccx", "swap", "cswap", "and"]
    if allow_mbu:
        kinds += ["mbu", "mbu", "close"]
    if depth < 2:
        kinds += ["inv", "rec"]                          # sub-blocos (aninhados até 2 níveis)
    for _ in range(steps):
        kind = rng.choice(kinds)
        F = free()
        if kind == "x" and F:
            g("x", rng.choice(F))
        elif kind == "cx" and F:
            t = rng.choice(F)
            g("cx", rng.choice([q for q in D if q != t]), t)
        elif kind == "ccx" and F:
            t = rng.choice(F)
            c1, c2 = rng.sample([q for q in D if q != t], 2)
            g("ccx", c1, c2, t)
        elif kind == "swap" and len(F) >= 2:
            g("swap", *rng.sample(F, 2))
        elif kind == "cswap" and len(F) >= 2:
            a, c = rng.sample(F, 2)
            g("cswap", rng.choice([q for q in D if q not in (a, c)]), a, c)
        elif kind == "and" and F:
            tgt = rng.choice(F)
            c1, c2 = rng.sample([q for q in D if q != tgt], 2)
            t = rng.choice(A)
            g("and_c", c1, c2, t)
            g("cx", t, tgt)
            g("and_u", c1, c2, t)
        elif kind == "mbu" and len(pending) < 2 and len(F) >= 4:
            var = rng.choice(["cx", "and", "ccx"])
            srcs = tuple(rng.sample(D, 1 if var == "cx" else 2))
            t = rng.choice(A)
            if var == "cx":
                g("cx", srcs[0], t)
            elif var == "and":
                g("and_c", srcs[0], srcs[1], t)
            else:
                g("ccx", srcs[0], srcs[1], t)
            others = [q for q in F if q not in srcs]
            if others and rng.random() < 0.5:
                g("cx", t, rng.choice(others))           # usa o valor antes de medir
            prog.append(("mbu", t, slot[0]))
            for q in srcs:
                prot[q] = prot.get(q, 0) + 1
            pending.append((slot[0], srcs, var))
            slot[0] += 1
        elif kind == "close" and pending:
            close(pending.pop(rng.randrange(len(pending))))
        elif kind in ("inv", "rec"):
            prog.append((kind, gen_program(rng, D, A, rng.randint(2, 6), prot, False,
                                           depth + 1)))
    while pending:
        close(pending.pop())
    return prog


def emit(b, prog, keys=None):
    """Reemite o programa em ``b`` (chaves novas a cada emissão)."""
    keys = {} if keys is None else keys
    for step in prog:
        if step[0] == "g":
            getattr(b, step[1])(*step[2])
        elif step[0] == "mbu":
            keys[step[2]] = b.mbu(step[1])
        elif step[0] == "zfix":
            b.zfix(step[1], keys[step[2]])
        elif step[0] == "inv":
            b.inverse_of(emit, step[1])
        else:  # rec
            ops, _ = b.record(emit, step[1])
            b.extend(ops)


@pytest.mark.parametrize("seed", range(25))
def test_random_programs_equivalence(seed):
    rng = random.Random(seed)
    D, A = regs()
    U = D + A
    prog = gen_program(rng, D, A, 60)
    ref = RevBuilder()
    emit(ref, prog)
    vals = list(range(1 << len(D)))
    rs = revsim.simulate(ref, U, inputs=[(D, vals)])
    chk = simulate_checked(ref, U, inputs=[(D, vals)])
    assert chk.state == rs.state
    assert not rs.dirty_cases(A)
    m_ref = builder_metrics(ref, U)
    # emissão direta (passa por _add, inverse_of, record/extend) e replay das ops
    for how in ("emit", "extend"):
        sb, cb = StreamSimBuilder(), CountingBuilder()
        sb.set_inputs(D, vals)
        for b in (sb, cb):
            if how == "emit":
                emit(b, prog)
            else:
                b.extend(ref.ops)
        sb.check_all_keys_fixed()
        assert [sb.state.get(q, 0) for q in U] == rs.state
        assert sb.dirty(A) == []
        assert sb.read(D) == rs.read(D)
        assert cb.metrics(U) == m_ref
        assert cb.gate_index == sb.gate_index == len(ref.ops)
    if m_ref["measurements"]:
        # o inverso do bloco inteiro é recusado; e o revsim confere com o checked no inverso
        # de um programa sem medições (sub-blocos de and_c/and_u trocam de papel)
        with pytest.raises(ValueError):
            RevBuilder().extend_inverse(ref.ops)
    plain = gen_program(rng, D, A, 40, allow_mbu=False)
    inv = RevBuilder()
    inv.inverse_of(emit, plain)
    sb = StreamSimBuilder()
    sb.set_inputs(D, vals)
    sb.inverse_of(emit, plain)
    rs2 = revsim.simulate(inv, U, inputs=[(D, vals)])
    assert simulate_checked(inv, U, inputs=[(D, vals)]).state == rs2.state
    assert [sb.state.get(q, 0) for q in U] == rs2.state
    assert stream_metrics(lambda b: b.inverse_of(emit, plain))[0] == builder_metrics(
        inv, inv.qubits_used())


# ===========================================================================
# 3. Blocos reais emitidos nos construtores streaming
# ===========================================================================
def _point_add_build(B, C, points):
    w = (len(points) - 1).bit_length()
    addr = list(QuantumRegister(w, "a"))
    X, Y = list(QuantumRegister(C.n, "X")), list(QuantumRegister(C.n, "Y"))
    pool, b = AncillaPool(), B()
    return b, addr, X, Y, pool


@pytest.mark.parametrize("spec,w", [((3, 2, 5, (1, 1)), 1), ((3, 2, 5, (1, 1)), 2),
                                    ((0, 3, 7, (1, 2)), 1)])
def test_point_add_streaming(spec, w):
    a, bb, p, P = spec
    C = Curve(a, bb, p)
    r = C.order(P)
    sub = [C.mul(k, P) for k in range(r)]
    points = [O] + [C.mul(i, P) for i in range(1, 1 << w)]
    N = len(points)
    As = [i for i in range(N) for _ in sub]
    Xs = [R[0] for _ in range(N) for R in sub]
    Ys = [R[1] for _ in range(N) for R in sub]
    exp = [C.add((x, y), points[i]) for i, x, y in zip(As, Xs, Ys)]
    built = {}
    for B in (RevBuilder, CountingBuilder, StreamSimBuilder):
        b, addr, X, Y, pool = _point_add_build(B, C, points)
        if B is StreamSimBuilder:
            b.set_inputs(addr, As)
            b.set_inputs(X, Xs)
            b.set_inputs(Y, Ys)
        window_point_add(b, addr, X, Y, points, C, pool)
        built[B] = (b, addr + X + Y + pool.qubits, pool, addr, X, Y)
    ref, U, pool, addr, X, Y = built[RevBuilder]
    sim = simulate_checked(ref, U, [(addr, As), (X, Xs), (Y, Ys)])
    assert sim.values(X).tolist() == [e[0] for e in exp]
    sb, Us, pool_s, addr_s, X_s, Y_s = built[StreamSimBuilder]
    sb.check_all_keys_fixed()
    assert sb.read(addr_s) == As
    assert sb.read(X_s) == [e[0] for e in exp] and sb.read(Y_s) == [e[1] for e in exp]
    assert sb.dirty(pool_s.qubits) == []
    assert [sb.state.get(q, 0) for q in Us] == sim.state      # estado idêntico, qubit a qubit
    cb, Uc, pool_c, *_ = built[CountingBuilder]
    assert pool_c.num_created == pool_s.num_created == pool.num_created
    assert cb.metrics(Uc) == builder_metrics(ref, U)
    assert cb.gate_index == sb.gate_index == len(ref.ops)


@pytest.mark.parametrize("adder", ["cdkm", "lean"])
def test_inplace_mul_streaming(adder):
    q = 13
    n = q.bit_length()
    xs = [x for x in range(q) for _ in range(q)]
    ys = [y for _ in range(q) for y in range(q)]
    for inverse in (False, True):
        out = {}
        for B in (RevBuilder, CountingBuilder, StreamSimBuilder):
            x, y = list(QuantumRegister(n, "x")), list(QuantumRegister(n, "y"))
            pool, b = AncillaPool(), B()
            if B is StreamSimBuilder:
                b.set_inputs(x, xs)
                b.set_inputs(y, ys)
            if inverse:
                b.inverse_of(inplace_mul, x, y, q, pool, adder=adder)
            else:
                inplace_mul(b, x, y, q, pool, adder=adder)
            out[B] = (b, x, y, pool)
        ref, x, y, pool = out[RevBuilder]
        U = x + y + pool.qubits
        sim = simulate_checked(ref, U, [(x, xs), (y, ys)])
        sb, xs_q, ys_q, pool_s = out[StreamSimBuilder]
        if inverse:
            exp = [yy * pow(xx, -1, q) % q if xx else yy for xx, yy in zip(xs, ys)]
        else:
            exp = [xx * yy % q if xx else yy for xx, yy in zip(xs, ys)]
        assert sim.values(y).tolist() == exp
        assert sb.read(ys_q) == exp and sb.read(xs_q) == xs
        assert sb.dirty(pool_s.qubits) == []
        assert [sb.state.get(qq, 0) for qq in xs_q + ys_q + pool_s.qubits] == sim.state
        cb, xc, yc, pool_c = out[CountingBuilder]
        assert cb.metrics(xc + yc + pool_c.qubits) == builder_metrics(ref, U)


# ===========================================================================
# 4. Aer: modo dinâmico de mbu/zfix
# ===========================================================================
def _aer_fidelities(wrong: bool = False, skip_fix: bool = False, seeds=range(12)):
    """(bit medido, fidelidade com o ideal) por execução de 1 shot (sementes distintas)."""
    import qiskit_aer  # noqa: F401  (registra save_statevector)
    from qiskit import transpile
    from qiskit.quantum_info import Statevector, state_fidelity

    from ecdlp_opt.shor import make_aer_simulator

    d, a = QuantumRegister(5, "d"), QuantumRegister(2, "a")
    D, A = list(d), list(a)
    rng = np.random.default_rng(2026)
    psi = rng.normal(size=32) + 1j * rng.normal(size=32)
    psi /= np.linalg.norm(psi)
    full = np.zeros(1 << 7, dtype=complex)
    full[:32] = psi                                      # ancillas (a0, a1) em |0>
    # ideal: mbu -> descomputação unitária do AND; b' computado e descomputado se cancela
    ideal_b = RevBuilder()
    ideal_b.and_c(D[0], D[1], A[0])
    ideal_b.cx(A[0], D[2])
    ideal_b.and_u(D[0], D[1], A[0])
    ideal_b.ccx(D[2], D[3], D[4])
    ideal_b.cx(D[0], D[3])
    ideal_b.cswap(D[1], D[2], D[4])
    ideal = Statevector(full).evolve(ideal_b.to_qiskit([d, a], mode="unitary"))
    b = RevBuilder()
    mbu_pattern(b, D, A, wrong=wrong, skip_fix=skip_fix)
    dyn = b.to_qiskit([d, a], mode="dynamic")
    qc = QuantumCircuit(d, a, *dyn.cregs)
    qc.initialize(full, qc.qubits)
    qc.compose(dyn, inplace=True)
    qc.save_statevector()
    assert qc.num_qubits <= 12
    sim = make_aer_simulator("statevector", num_qubits=qc.num_qubits, shot_branching=False)
    tqc = transpile(qc, sim, optimization_level=0)
    out = []
    for seed in seeds:
        res = sim.run(tqc, shots=1, seed_simulator=seed, memory=True).result()
        sv = res.data(0)["statevector"]
        out.append((int(res.get_memory()[0]), state_fidelity(sv, ideal)))
    return out


def test_aer_dynamic_mbu_zfix_fidelity():
    res = _aer_fidelities()
    assert {m for m, _ in res} == {0, 1}                 # os dois resultados ocorreram
    for m, f in res:
        assert f == pytest.approx(1.0, abs=1e-9), (m, f)


@pytest.mark.parametrize("variant", ["wrong", "skip"])
def test_aer_dynamic_wrong_zfix_breaks_fidelity(variant):
    res = _aer_fidelities(wrong=variant == "wrong", skip_fix=variant == "skip")
    ones = [f for m, f in res if m == 1]
    zeros = [f for m, f in res if m == 0]
    assert ones and zeros
    assert max(ones) < 0.9                               # fase (-1)^{m·b} não cancelada
    assert all(f == pytest.approx(1.0, abs=1e-9) for f in zeros)
