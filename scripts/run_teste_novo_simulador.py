#!/usr/bin/env python3
"""Integração e teste de estresse do ``SimuladorClassico`` (``simulador_classico.py``) com os
circuitos reversíveis do projeto ``ecdlp_opt``.

O que este script faz
---------------------
1. Exporta os nossos circuitos (adição de pontos controlada do ECDLP, multiplicação modular
   in-place e a adição de pontos do SOTA por *divsteps*) para ``QuantumCircuit`` do Qiskit e os
   executa no ``SimuladorClassico`` (uma entrada da base por execução).
2. Executa os MESMOS circuitos e entradas pelos métodos que já usávamos:
   ``shor.simulate_checked`` (bit-sliced, lista de portas em memória), ``stream.StreamSimBuilder``
   (bit-sliced *streaming*, n = 256) e o Qiskit Aer (MPS / statevector) nas instâncias pequenas.
3. Confere a saída contra a aritmética clássica (``Curve.add`` / ``x·y mod q``), ancillas em 0,
   fase 0 e, no SOTA, a condição de cancelamento de fase de cada par ``mbu``/``zfix``.
4. Mede tempo e pico de memória de cada método em um SUBPROCESSO separado (via ``scripts/py``,
   com teto de memória por cgroup), grava ``resultados/novo_simulador.json`` e o relatório
   ``resultados/relatorio_novo_simulador.md``.

Exportações para o simulador novo
---------------------------------
* ``unitario``: a mesma de ``RevBuilder.to_qiskit(mode='unitary')`` — ``and_c``/``and_u`` viram
  CCX.  Serve para os modos ``lean`` e ``cdkm`` (Euclides + Bézout).
* ``certificacao``: para o SOTA (divsteps), que usa medição na base X com correção de fase
  adiada (``mbu``/``zfix``).  A exportação física (``mode='dynamic'``) começa cada ``mbu`` com um
  ``H``, que o simulador recusa (superposição).  Aqui ``mbu`` vira ``measure`` + ``reset`` e
  ``zfix`` vira ``measure``; ao final exige-se, para cada chave, que os dois clbits sejam iguais —
  exatamente a condição de cancelamento de fase verificada por ``shor.simulate_checked``.  Opcional:
  ``measure`` extra em cada ``and_c`` (alvo deve ser 0 antes) e ``and_u`` (alvo deve ser 0 depois).
  É um circuito de *teste* (substituto clássico), não o circuito físico.

Uso
---
    python scripts/run_teste_novo_simulador.py            # tudo (orquestra subprocessos)
    python scripts/run_teste_novo_simulador.py --rapido   # só as instâncias pequenas e médias
    python scripts/run_teste_novo_simulador.py --exp NOME # um experimento (uso interno)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
try:  # Windows não tem o módulo POSIX `resource`: o pico de RAM sai como None
    import resource
except ImportError:
    resource = None
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WRAPPER = os.path.join(ROOT, "scripts", "py")
VENV_PY = os.environ.get("ECDLP_PYTHON", "/usr/bin/python3")   # interpretador do projeto (com Qiskit)


def _garantir_ambiente() -> None:
    try:
        import qiskit  # noqa: F401
    except ImportError:
        if os.environ.get("NOVO_SIM_REEXEC") == "1":
            raise SystemExit("Qiskit indisponível mesmo no venv do projeto.")
        os.environ["NOVO_SIM_REEXEC"] = "1"
        alvo = WRAPPER if os.access(WRAPPER, os.X_OK) else VENV_PY
        os.execv(alvo, [alvo, os.path.abspath(__file__), *sys.argv[1:]])


_garantir_ambiente()
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "simulador_classico"))

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister  # noqa: E402
from qiskit.circuit import CircuitInstruction, Clbit, Qubit  # noqa: E402
from qiskit.circuit.library import (CCXGate, CSwapGate, CXGate, Measure, Reset,  # noqa: E402
                                    SwapGate, XGate)

from ecdlp_opt.classical import INF, Curve  # noqa: E402
from ecdlp_opt.core import AncillaPool, RevBuilder, op_key, op_kind  # noqa: E402
from ecdlp_opt.inplace_mul import inplace_mul  # noqa: E402
from ecdlp_opt.point_add import controlled_point_add  # noqa: E402
from ecdlp_opt.stream import StreamingBuilder, StreamSimBuilder  # noqa: E402
from simulador_classico import SimuladorClassico, SuperposicaoError  # noqa: E402

SAIDA_JSON = os.path.join(ROOT, "resultados", "novo_simulador.json")
SAIDA_MD = os.path.join(ROOT, "resultados", "relatorio_novo_simulador.md")


# ===========================================================================
# Utilidades de medição
# ===========================================================================
def pico_mb() -> float | None:
    """Pico de memória residente (RSS) do processo até agora, em MB (None onde não há `resource`)."""
    if resource is None:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


class Cronometro:
    def __init__(self):
        self.etapas: dict = {}

    def medir(self, nome, fn, *a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        self.etapas[nome] = {"s": round(time.perf_counter() - t, 4), "pico_mb": pico_mb()}
        return r


# ===========================================================================
# Exportação streaming RevBuilder -> QuantumCircuit (sem guardar a lista de portas)
# ===========================================================================
_GATE = {"x": XGate(), "cx": CXGate(), "ccx": CCXGate(), "swap": SwapGate(),
         "cswap": CSwapGate(), "and_c": CCXGate(), "and_u": CCXGate()}
_MEDIR, _RESET = Measure(), Reset()


class QiskitStreamBuilder(StreamingBuilder):
    """Emite cada porta diretamente num ``QuantumCircuit`` (qubits novos entram sob demanda).

    ``modo='unitario'``: and_c/and_u -> CCX; mbu/zfix -> erro.
    ``modo='certificacao'``: mbu -> measure + reset; zfix -> measure (clbits pareados por chave);
    com ``checar_and`` também mede o alvo antes de cada and_c e depois de cada and_u (deve dar 0).
    """

    def __init__(self, registradores, modo="unitario", checar_and=False):
        super().__init__()
        self.qc = QuantumCircuit(*registradores)
        self._conhecidos = set(self.qc.qubits)
        self.modo = modo
        self.checar_and = checar_and
        self.pares: dict = {}       # chave -> [clbit mbu, clbit zfix]
        self.zeros: list = []       # clbits que devem terminar em 0 (checagem de and_c/and_u)
        self.portas = 0
        self._livres: list = []     # clbits já adicionados ao circuito e ainda não usados

    # -- infraestrutura -----------------------------------------------------------------
    def _q(self, q):
        if q not in self._conhecidos:
            self.qc.add_bits([q])
            self._conhecidos.add(q)
        return q

    def _novo_clbit(self):
        # add_bits é caro por chamada: aloca em blocos (os não usados ficam ociosos no fim).
        if not self._livres:
            bloco = [Clbit() for _ in range(4096)]
            self.qc.add_bits(bloco)
            self._livres = bloco[::-1]
        return self._livres.pop()

    def _emitir(self, op, qs, cs=()):
        self.qc._append(CircuitInstruction(op, tuple(self._q(q) for q in qs), tuple(cs)))
        self.portas += 1

    # -- tradução ------------------------------------------------------------------------
    def _apply(self, name, qs):
        tipo = op_kind(name)
        if tipo in ("mbu", "zfix"):
            if self.modo != "certificacao":
                raise ValueError(f"{name}: medição com correção de fase só no modo 'certificacao'")
            c = self._novo_clbit()
            self.pares.setdefault(op_key(name), [None, None])[0 if tipo == "mbu" else 1] = c
            self._emitir(_MEDIR, qs, (c,))
            if tipo == "mbu":
                self._emitir(_RESET, qs)
            return
        if self.checar_and and tipo == "and_c":
            c = self._novo_clbit(); self.zeros.append(c)
            self._emitir(_MEDIR, (qs[2],), (c,))
        self._emitir(_GATE[tipo], qs)
        if self.checar_and and tipo == "and_u":
            c = self._novo_clbit(); self.zeros.append(c)
            self._emitir(_MEDIR, (qs[2],), (c,))


def certificar(res, builder: QiskitStreamBuilder) -> list[str]:
    """Falhas da certificação mbu/zfix e and_c/and_u num ResultadoSimulacao."""
    idx = {c: i for i, c in enumerate(builder.qc.clbits)}
    falhas = []
    for k, (cm, cf) in builder.pares.items():
        if cm is None or cf is None:
            falhas.append(f"chave {k} sem par mbu/zfix")
        elif res.clbits[idx[cm]] != res.clbits[idx[cf]]:
            falhas.append(f"chave {k}: valor medido != valor recomputado (fase não cancela)")
    for c in builder.zeros:
        if res.clbits[idx[c]]:
            falhas.append("and_c/and_u inválida")
    return falhas


# ===========================================================================
# Instâncias
# ===========================================================================
def subgrupo(curva, P):
    pts, R = [INF], P
    while R != INF:
        pts.append(R)
        R = curva.add(R, P)
    return pts


SECP_P = 2**256 - 2**32 - 977
SECP_G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
          0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)

CURVAS = {   # nome: (a, b, p, P) — subgrupo de ordem prima >= 5
    "p5":    (3, 2, 5, (1, 1)),         # curva do notebook original
    "p13":   (0, 2, 13, (1, 4)),
    "p251":  (1, 4, 251, None),         # ponto escolhido em tempo de execução (x != 0)
    "p1021": (0, 10, 1021, None),
}
MODOS_PA = {"lean": {"adder": "lean"}, "cdkm": {"adder": "cdkm"},
            "divsteps": {"adder": "lean", "inversion": "divsteps"}}
PRIMOS_MUL = {32: 2**32 - 5, 64: 2**64 - 59, 128: 2**128 - 159, 256: SECP_P}


def curva_e_ponto(nome):
    a, b, p, P = CURVAS[nome]
    c = Curve(a, b, p)
    if P is None:
        P = next(Q for Q in c.points()[1:] if Q[0] != 0 and c.order(Q) == len(c.points()))
    return c, P


def casos_ponto_add(curva, P, n_amostras, semente):
    """Exaustivo (ctrl × subgrupo) se couber, senão amostra aleatória."""
    G = subgrupo(curva, P)
    todos = [(c, R) for c in (0, 1) for R in G]
    if n_amostras is None or len(todos) <= n_amostras:
        return todos
    rng = random.Random(semente)
    return rng.sample(todos, n_amostras)


# ===========================================================================
# Experimentos (cada um roda num subprocesso; imprime JSON numa linha)
# ===========================================================================
def exp_ponto_add(metodo, nome_curva, modo, n_amostras, semente=1):
    """Adição de pontos controlada w=1 (oráculo do ECDLP)."""
    cron = Cronometro()
    if nome_curva == "secp256k1":
        from ecdlp_opt.divsteps import DivstepsPlan
        from ecdlp_opt.modbackend import SparseBackend
        curva, P = Curve(0, 7, SECP_P), SECP_G
        extra = {"backend": SparseBackend.secp256k1(budget=True), "dv_plan": DivstepsPlan.secp256k1()}
        rng = random.Random(semente)
        casos = []
        for i in range(n_amostras):
            R = curva.mul(rng.randrange(2, 2**255), P)
            casos.append((1 if i % 4 else 0, R))
    else:
        curva, P = curva_e_ponto(nome_curva)
        extra = {}
        casos = casos_ponto_add(curva, P, n_amostras, semente)
    kw = dict(MODOS_PA[modo], **extra)
    n = curva.n
    esperado = [curva.add(R, P) if c else R for c, R in casos]
    reg_c, reg_x, reg_y = QuantumRegister(1, "c"), QuantumRegister(n, "x"), QuantumRegister(n, "y")
    pool = AncillaPool("anc")
    out = {"metodo": metodo, "circuito": f"adição de pontos ({modo})", "instancia": nome_curva,
           "n": n, "entradas": len(casos)}

    if metodo == "novo":
        modo_exp = "certificacao" if modo == "divsteps" else "unitario"
        b = QiskitStreamBuilder([reg_c, reg_x, reg_y], modo=modo_exp,
                                checar_and=(modo == "divsteps" and n <= 16))
        cron.medir("construir_qc", controlled_point_add, b, reg_c[0], list(reg_x), list(reg_y),
                   P, curva, pool, **kw)
        sim = cron.medir("compilar", SimuladorClassico, b.qc)
        anc_idx = [b.qc.find_bit(q).index for q in pool.qubits]
        ok, falhas = 0, []
        t = time.perf_counter()
        for (cv, R), exp in zip(casos, esperado):
            r = sim.executar({"c": cv, "x": R[0], "y": R[1]})
            f = certificar(r, b)
            if r.fase != 0.0:
                f.append(f"fase {r.fase}")
            if any(r.bits[i] for i in anc_idx):
                f.append("ancilla suja")
            if (r.registrador("x"), r.registrador("y")) != exp or r.registrador("c") != cv:
                f.append("saída errada")
            ok += not f
            falhas += f
        te = time.perf_counter() - t
        cron.etapas["executar"] = {"s": round(te, 4), "pico_mb": pico_mb()}
        out.update(qubits=b.qc.num_qubits, portas=b.portas, clbits=b.qc.num_clbits,
                   corretos=ok, falhas=sorted(set(falhas))[:5],
                   s_por_entrada=round(te / len(casos), 5),
                   portas_por_s=round(b.portas * len(casos) / te) if te else None,
                   exportacao=modo_exp)
    elif metodo in ("revsim", "stream"):
        from ecdlp_opt.shor import simulate_checked
        vals_c = [c for c, _ in casos]
        vals_x = [R[0] for _, R in casos]
        vals_y = [R[1] for _, R in casos]
        if metodo == "revsim":
            b = RevBuilder()
            cron.medir("construir", controlled_point_add, b, reg_c[0], list(reg_x), list(reg_y),
                       P, curva, pool, **kw)
            universo = list(reg_c) + list(reg_x) + list(reg_y) + pool.qubits
            sim = cron.medir("simular", simulate_checked, b.ops, universo,
                             [(list(reg_c), vals_c), (list(reg_x), vals_x), (list(reg_y), vals_y)])
            xs = sim.values(list(reg_x)).tolist()       # n <= 62 nas instâncias com revsim
            ys = sim.values(list(reg_y)).tolist()
            sujos = set(sim.dirty_cases(pool.qubits).tolist())
            portas = len(b.ops)
        else:
            b = StreamSimBuilder()
            b.set_inputs(list(reg_c), vals_c); b.set_inputs(list(reg_x), vals_x)
            b.set_inputs(list(reg_y), vals_y)
            cron.medir("construir+simular", controlled_point_add, b, reg_c[0], list(reg_x),
                       list(reg_y), P, curva, pool, **kw)
            b.check_all_keys_fixed()
            xs, ys = b.read(list(reg_x)), b.read(list(reg_y))
            sujos = set(b.dirty(pool.qubits))
            portas = b.gate_index
        ok = sum(1 for j, exp in enumerate(esperado) if (xs[j], ys[j]) == exp and j not in sujos)
        total = sum(v["s"] for v in cron.etapas.values())
        out.update(qubits=2 * n + 1 + pool.num_created, portas=portas, corretos=ok,
                   s_por_entrada=round(total / len(casos), 5))
    elif metodo.startswith("aer"):
        from ecdlp_opt.shor import make_aer_simulator
        from qiskit import transpile
        b = RevBuilder()
        controlled_point_add(b, reg_c[0], list(reg_x), list(reg_y), P, curva, pool, **kw)
        modo_q = "dynamic" if modo == "divsteps" else "unitary"
        base = b.to_qiskit([reg_c, reg_x, reg_y], pool, mode=modo_q)
        nq = base.num_qubits
        metodo_aer = "statevector" if metodo == "aer_sv" else "matrix_product_state"
        aer = make_aer_simulator(method=metodo_aer, num_qubits=nq)
        ok, t = 0, time.perf_counter()
        for cv, R in casos:
            qc = QuantumCircuit(*base.qregs, *base.cregs)
            for reg, v in ((reg_c, cv), (reg_x, R[0]), (reg_y, R[1])):
                for i, q in enumerate(reg):
                    if (v >> i) & 1:
                        qc.x(q)
            qc.compose(base, inplace=True)
            cr = ClassicalRegister(nq, "saida")
            qc.add_register(cr)
            qc.measure(qc.qubits, cr)
            tq = transpile(qc, aer, optimization_level=0)
            bits = list(aer.run(tq, shots=1).result().get_counts())[0].split()[0]
            val = int(bits, 2)
            idx = {q: i for i, q in enumerate(qc.qubits)}
            ler = lambda reg: sum(((val >> idx[q]) & 1) << k for k, q in enumerate(reg))  # noqa: E731
            anc = sum((val >> idx[q]) & 1 for q in pool.qubits)
            exp = curva.add(R, P) if cv else R
            ok += (ler(reg_x), ler(reg_y)) == exp and anc == 0
        te = time.perf_counter() - t
        cron.etapas["executar"] = {"s": round(te, 4), "pico_mb": pico_mb()}
        out.update(qubits=nq, portas=len(base.data), corretos=ok,
                   s_por_entrada=round(te / len(casos), 5), aer=metodo_aer)
    out["etapas"] = cron.etapas
    out["pico_mb"] = pico_mb()
    out["s_total"] = round(sum(v["s"] for v in cron.etapas.values()), 3)
    return out


def exp_mul(metodo, n, n_entradas, semente=7):
    """Multiplicação modular in-place y <- x·y mod q (Euclides + Bézout, modo lean)."""
    q = PRIMOS_MUL[n]
    rng = random.Random(semente)
    casos = [(rng.randrange(1, q), rng.randrange(q)) for _ in range(n_entradas)]
    X, Y = QuantumRegister(n, "x"), QuantumRegister(n, "y")
    pool = AncillaPool("anc")
    cron = Cronometro()
    out = {"metodo": metodo, "circuito": "multiplicação modular in-place (lean)",
           "instancia": f"q={'secp256k1' if n == 256 else f'2^{n}-…'}", "n": n,
           "entradas": n_entradas}
    if metodo == "novo":
        b = QiskitStreamBuilder([X, Y])
        cron.medir("construir_qc", inplace_mul, b, list(X), list(Y), q, pool, adder="lean")
        gc.collect()
        sim = cron.medir("compilar", SimuladorClassico, b.qc)
        anc_idx = [b.qc.find_bit(qq).index for qq in pool.qubits]
        ok, t = 0, time.perf_counter()
        for x, y in casos:
            r = sim.executar({"x": x, "y": y})
            ok += (r.registrador("y") == x * y % q and r.registrador("x") == x
                   and not any(r.bits[i] for i in anc_idx) and r.fase == 0.0)
        te = time.perf_counter() - t
        cron.etapas["executar"] = {"s": round(te, 4), "pico_mb": pico_mb()}
        out.update(qubits=b.qc.num_qubits, portas=b.portas, corretos=ok,
                   s_por_entrada=round(te / n_entradas, 5),
                   portas_por_s=round(b.portas * n_entradas / te) if te else None)
    else:  # stream (bit-sliced streaming, método antigo para n grande)
        b = StreamSimBuilder()
        b.set_inputs(list(X), [x for x, _ in casos]); b.set_inputs(list(Y), [y for _, y in casos])
        cron.medir("construir+simular", inplace_mul, b, list(X), list(Y), q, pool, adder="lean")
        ys, xs = b.read(list(Y)), b.read(list(X))
        sujos = set(b.dirty(pool.qubits))
        ok = sum(1 for j, (x, y) in enumerate(casos)
                 if ys[j] == x * y % q and xs[j] == x and j not in sujos)
        out.update(qubits=2 * n + pool.num_created, portas=b.gate_index, corretos=ok,
                   s_por_entrada=round(cron.etapas["construir+simular"]["s"] / n_entradas, 5))
    out["etapas"] = cron.etapas
    out["pico_mb"] = pico_mb()
    out["s_total"] = round(sum(v["s"] for v in cron.etapas.values()), 3)
    return out


def exp_compat():
    """Quais exportações do projeto o simulador novo aceita (p=13)."""
    curva, P = curva_e_ponto("p13")
    res = []
    for modo, kw in MODOS_PA.items():
        c, X, Y = QuantumRegister(1, "c"), QuantumRegister(4, "x"), QuantumRegister(4, "y")
        b, pool = RevBuilder(), AncillaPool("anc")
        controlled_point_add(b, c[0], list(X), list(Y), P, curva, pool, **kw)
        for mode in ("unitary", "dynamic"):
            item = {"modo": modo, "exportacao": mode}
            try:
                qc = b.to_qiskit([c, X, Y], pool, mode=mode)
                SimuladorClassico(qc).executar({"c": 1, "x": P[0], "y": (-P[1]) % 13})
                item["resultado"] = "aceito"
            except ValueError as e:
                item["resultado"] = f"exportação recusada pelo projeto: {str(e)[:60]}"
            except SuperposicaoError as e:
                item["resultado"] = f"SuperposicaoError na porta {e.nome!r} (medição na base X)"
            res.append(item)
    return {"metodo": "compat", "itens": res}


EXPERIMENTOS = {}


def _reg(nome, fn, *a, **k):
    EXPERIMENTOS[nome] = (fn, a, k)


_reg("compat", exp_compat)
for _c in ("p5", "p13"):
    for _m in ("lean", "cdkm", "divsteps"):
        for _met in ("novo", "revsim"):
            _reg(f"pa:{_c}:{_m}:{_met}", exp_ponto_add, _met, _c, _m, None)
    for _m in ("lean", "cdkm"):
        _reg(f"pa:{_c}:{_m}:aer_mps", exp_ponto_add, "aer_mps", _c, _m, None)
    _reg(f"pa:{_c}:divsteps:aer_mps", exp_ponto_add, "aer_mps", _c, "divsteps", 6)
_reg("pa:p5:lean:aer_sv", exp_ponto_add, "aer_sv", "p5", "lean", None)
_reg("pa:p5:cdkm:aer_sv", exp_ponto_add, "aer_sv", "p5", "cdkm", None)
_reg("pa:p251:lean:aer_mps", exp_ponto_add, "aer_mps", "p251", "lean", 4)
_reg("pa:p251:divsteps:aer_mps", exp_ponto_add, "aer_mps", "p251", "divsteps", 4)
for _c in ("p251", "p1021"):
    for _m in ("lean", "cdkm", "divsteps"):
        for _met in ("novo", "revsim"):
            _reg(f"pa:{_c}:{_m}:{_met}", exp_ponto_add, _met, _c, _m, 32)
for _n in (32, 64, 128, 256):
    _reg(f"mul:{_n}:novo", exp_mul, "novo", _n, 4)
    _reg(f"mul:{_n}:stream", exp_mul, "stream", _n, 4)
    _reg(f"mul:{_n}:stream64", exp_mul, "stream", _n, 64)
_reg("pa:secp256k1:divsteps:novo", exp_ponto_add, "novo", "secp256k1", "divsteps", 4)
_reg("pa:secp256k1:divsteps:stream", exp_ponto_add, "stream", "secp256k1", "divsteps", 4)
_reg("pa:secp256k1:divsteps:stream64", exp_ponto_add, "stream", "secp256k1", "divsteps", 64)


# ===========================================================================
# Orquestração
# ===========================================================================
def rodar_subprocesso(nome, mem="4G", timeout=3600):
    env = dict(os.environ, MEM=mem, NOVO_SIM_REEXEC="1")
    t = time.perf_counter()
    try:
        p = subprocess.run([WRAPPER, os.path.abspath(__file__), "--exp", nome], env=env,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"experimento": nome, "erro": f"tempo esgotado ({timeout} s)", "mem_limite": mem}
    parede = round(time.perf_counter() - t, 2)
    linha = next((l for l in reversed(p.stdout.splitlines()) if l.startswith("{")), None)
    if p.returncode != 0 or linha is None:
        motivo = ("estouro de memória (morto pelo cgroup, código 137)" if p.returncode in (137, -9)
                  else f"código {p.returncode}: {(p.stderr or p.stdout).strip()[-300:]}")
        return {"experimento": nome, "erro": motivo, "mem_limite": mem, "s_parede": parede}
    r = json.loads(linha)
    r.update(experimento=nome, mem_limite=mem, s_parede_processo=parede)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--so", nargs="*", help="prefixos de experimentos a rodar")
    ap.add_argument("--mem", default="4G")
    args = ap.parse_args()
    if args.exp:
        fn, a, k = EXPERIMENTOS[args.exp]
        print(json.dumps(fn(*a, **k), ensure_ascii=False))
        return 0
    nomes = list(EXPERIMENTOS)
    if args.rapido:
        nomes = [n for n in nomes if not n.startswith(("mul:", "pa:secp"))]
    if args.so:
        nomes = [n for n in nomes if n.startswith(tuple(args.so))]
    resultados = []
    if os.path.exists(SAIDA_JSON):
        with open(SAIDA_JSON, encoding="utf-8") as fh:
            resultados = [r for r in json.load(fh).get("experimentos", []) if r.get("experimento") not in nomes]
    for nome in nomes:
        print(f"[{time.strftime('%H:%M:%S')}] {nome} ...", flush=True)
        r = rodar_subprocesso(nome, mem=args.mem)
        resultados.append(r)
        resumo = r.get("erro") or (f"{r.get('corretos')}/{r.get('entradas')} corretos, "
                                    f"{r.get('portas')} portas, total {r.get('s_total')} s, "
                                    f"pico {r.get('pico_mb')} MB")
        print(f"    -> {resumo}", flush=True)
        with open(SAIDA_JSON, "w", encoding="utf-8") as fh:
            json.dump({"gerado_em": time.strftime("%Y-%m-%d %H:%M:%S"), "experimentos": resultados},
                      fh, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
