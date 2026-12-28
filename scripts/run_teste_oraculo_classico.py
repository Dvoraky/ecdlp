#!/usr/bin/env python3
"""Teste estritamente CLÁSSICO (booleano) do oráculo de adição de pontos do ECDLP.

O oráculo é tratado como uma rede reversível pura: X = NOT, CX = XOR, CCX/Toffoli = AND
acumulado por XOR, SWAP/CSWAP = permutações (condicionais) de fios.  Não há Hadamard, QFT,
fases nem superposição: só entram estados da base computacional (palavras de bits)
que codificam pontos válidos da curva, simulados com o ``revsim`` bit-sliced do projeto
(cada qubit é um inteiro Python cujo bit j é o valor do fio no caso de teste j).

Modos: ``lean`` e ``cdkm`` (inversão de Euclides) e ``divsteps`` (inversão por divsteps,
``window_point_add(..., inversion='divsteps')``).  O modo divsteps usa também as duas
operações com chave de docs/DIVSTEPS.md §6, cujo modelo clássico é: ``mbu:<chave>``
(medição na base X + reset) REGISTRA o valor do fio em cada caso sob a chave e o ZERA;
``zfix:<chave>`` (Z condicionado ao bit medido) não altera o estado, mas EXIGE que o fio
valha exatamente o valor registrado, em todos os casos — é isso que garante que a fase
pendente (−1)^{m·b} do mbu é cancelada.  Cada chave: exatamente um mbu seguido de um zfix.

Verificações estritas (todas levantam exceção explícita, imunes a ``python -O``):

a) a saída booleana coincide com a soma de pontos calculada classicamente (``Curve.add``)
   e os registradores de controle/endereço são preservados;
b) TODAS as ancillas terminam exatamente em 0 em TODOS os casos;
c) só há simulação clássica bit-sliced: o conjunto de portas é restrito a
   {x, cx, ccx, swap, cswap, and_c, and_u} (+ mbu:<chave>, zfix:<chave> no modo divsteps),
   nenhum módulo do Qiskit Aer é carregado e nenhuma matriz/vetor de estado complexo é usado.

Além disso, um segundo motor bit-sliced independente (escrito aqui) refaz cada simulação,
confere a validade de cada ``and_c`` (alvo = 0) e ``and_u`` (alvo = AND dos controles —
pré-condição da descomputação por medição), de cada ``mbu``/``zfix`` (chave única, zfix
depois do mbu, valor idêntico em todos os casos, nenhuma chave aberta no fim) e exige
estado final idêntico ao do ``revsim``.  Testes de mutação confirmam que as verificações não
são vácuas.

Uso:  python run_teste_oraculo_classico.py
(se o Python chamado não tiver o Qiskit, o script se re-executa no venv do projeto via
``scripts/py``, que impõe o limite de memória por cgroup.)
Ao final grava ``resultado_oraculo_classico.md`` com o comprovante do teste.
"""
from __future__ import annotations

import os
import sys
import time

T_PROCESSO = time.perf_counter()     # antes de importar Qiskit/ecdlp_opt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_PY = os.environ.get("ECDLP_PYTHON", "/usr/bin/python3")   # interpretador do projeto (com Qiskit)
WRAPPER = os.path.join(ROOT, "scripts", "py")


def _garantir_ambiente() -> None:
    """Re-executa no venv do projeto (com limite de memória) se faltar o Qiskit."""
    try:
        import qiskit  # noqa: F401  (só fornece os objetos Qubit usados como rótulos de fio)
    except ImportError:
        if os.environ.get("ORACULO_REEXEC") == "1":
            raise SystemExit("Qiskit indisponível mesmo no venv do projeto.")
        os.environ["ORACULO_REEXEC"] = "1"
        alvo = WRAPPER if os.access(WRAPPER, os.X_OK) else VENV_PY
        print(f"[ambiente] Python sem Qiskit ({sys.executable}); re-executando via {alvo}",
              flush=True)
        args = [alvo, os.path.abspath(__file__), *sys.argv[1:]]
        os.execv(alvo, args)


_garantir_ambiente()
sys.path.insert(0, ROOT)

import platform  # noqa: E402
import random  # noqa: E402
from collections import Counter  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

from qiskit import QuantumRegister  # noqa: E402

from ecdlp_opt import revsim  # noqa: E402
from ecdlp_opt.classical import INF, Curve  # noqa: E402
from ecdlp_opt.core import AncillaPool, RevBuilder  # noqa: E402
from ecdlp_opt.point_add import window_point_add  # noqa: E402

PORTAS_PERMITIDAS = {"x", "cx", "ccx", "swap", "cswap", "and_c", "and_u"}
#: Operações com chave (nome ``'<tipo>:<chave>'``; só no modo divsteps).
PORTAS_COM_CHAVE = ("mbu", "zfix")
SAIDA_MD = os.path.join(ROOT, "resultados", "resultado_oraculo_classico.md")
# Objetos de simulação quântica (vetores de estado / matrizes complexas) bloqueados durante
# todo o teste.  ``qiskit.quantum_info`` é carregado transitivamente por ``qiskit.circuit``
# (de onde vêm os objetos Qubit usados como rótulos de fio), mas nada dele pode ser instanciado.
CLASSES_BLOQUEADAS = ("Statevector", "DensityMatrix", "Operator", "SuperOp", "Choi", "Kraus",
                      "Chi", "PTM", "Stinespring")


class FalhaOraculo(Exception):
    """Falha de verificação do oráculo clássico."""


MODULOS_BLOQUEADOS = ("qiskit_aer", "qiskit.providers.basic_provider", "qiskit_ibm_runtime")


class ImportBloqueado(FalhaOraculo, ImportError):
    """Tentativa de importar um simulador/serviço quântico durante o teste."""


class _BloqueiaSimuladores:
    """Import hook: importar o Aer, o BasicSimulator do Qiskit ou o IBM Runtime falha."""

    def find_spec(self, nome, caminho=None, alvo=None):
        for m in MODULOS_BLOQUEADOS:
            if nome == m or nome.startswith(m + "."):
                raise ImportBloqueado(f"import de {nome} bloqueado: o teste do oráculo é "
                                      "estritamente clássico")
        return None


def bloquear_simulacao_quantica() -> list[str]:
    """Bloqueia o Aer (import) e a instanciação de estados/operadores complexos."""
    ja = [m for m in sys.modules
          if any(m == b or m.startswith(b + ".") for b in MODULOS_BLOQUEADOS)]
    if ja:
        raise FalhaOraculo(f"simuladores já carregados antes do teste: {ja}")
    sys.meta_path.insert(0, _BloqueiaSimuladores())
    import qiskit.quantum_info as qi
    from qiskit.circuit import Gate, Instruction

    def _proibido(self, *a, **k):
        raise FalhaOraculo(f"{type(self).__name__} instanciado: simulação não-clássica proibida")

    bloqueadas = []
    for nome in CLASSES_BLOQUEADAS:
        cls = getattr(qi, nome, None)
        if cls is not None:
            cls.__init__ = _proibido
            bloqueadas.append(nome)

    def _matriz_proibida(self, *a, **k):
        raise FalhaOraculo(f"matriz de {getattr(self, 'name', self)} pedida: simulação "
                           "não-clássica proibida")

    for cls in (Gate, Instruction):            # Gate.to_matrix / np.asarray(gate)
        for metodo in ("to_matrix", "__array__"):
            if hasattr(cls, metodo):
                setattr(cls, metodo, _matriz_proibida)
    bloqueadas += ["Gate.to_matrix", "Gate.__array__"]
    return bloqueadas


# ---------------------------------------------------------------------------
# Instâncias de teste (n = 3 e n = 4)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Instancia:
    nome: str
    a: int
    b: int
    p: int
    P: tuple[int, int]


INSTANCIAS = [
    Instancia("notebook", 3, 2, 5, (1, 1)),     # curva do ECDLP.ipynb
    Instancia("p7", 0, 3, 7, (1, 2)),
    Instancia("p11", 1, 6, 11, (2, 7)),          # exemplo clássico, ordem 13
    Instancia("p13", 0, 2, 13, (1, 4)),
]
MODOS = ("lean", "cdkm", "divsteps")
#: modo -> argumentos de ``window_point_add``
ARGS_MODO = {"lean": {"adder": "lean"}, "cdkm": {"adder": "cdkm"},
             "divsteps": {"adder": "lean", "inversion": "divsteps"}}


def tipo_porta(nome: str) -> str:
    """Tipo de uma porta gravada: ``'mbu:17'`` -> ``'mbu'``; nomes simples inalterados.

    Um nome com prefixo ``mbu:``/``zfix:`` sem chave (ou com espaço) é devolvido inteiro e,
    portanto, reprovado como porta não permitida.
    """
    tipo, sep, chave = nome.partition(":")
    if sep and tipo in PORTAS_COM_CHAVE and chave and not any(c.isspace() for c in chave):
        return tipo
    return nome


# ---------------------------------------------------------------------------
# Motor bit-sliced independente, com conferência das portas MBU
# ---------------------------------------------------------------------------
def motor_bitsliced_estrito(ops, qubits, entradas, lote: int, rotulo: str = "") -> list[int]:
    """Simulação bit-sliced própria (X=NOT, CX=XOR, CCX=AND), conferindo and_c/and_u e as
    operações com chave: ``mbu:<k>`` registra o valor do fio sob k e o zera; ``zfix:<k>``
    exige o valor registrado em TODOS os casos (estado inalterado).  Erro também se uma
    chave for medida duas vezes, corrigida sem medição, corrigida duas vezes ou ficar aberta.
    """
    idx = {q: i for i, q in enumerate(qubits)}
    mask = (1 << lote) - 1
    s = [0] * len(qubits)
    medidos: dict[str, int] = {}
    corrigidos: set[str] = set()
    for reg, valores in entradas:
        for j, v in enumerate(valores):
            for i, q in enumerate(reg):
                if (v >> i) & 1:
                    s[idx[q]] |= 1 << j
    for pos, (nome, qs) in enumerate(ops):
        ii = [idx[q] for q in qs]
        if nome == "x":
            s[ii[0]] ^= mask
        elif nome == "cx":
            s[ii[1]] ^= s[ii[0]]
        elif nome in ("ccx", "and_c", "and_u"):
            e = s[ii[0]] & s[ii[1]]
            if nome == "and_c" and s[ii[2]] != 0:
                raise FalhaOraculo(f"{rotulo}: and_c #{pos}: alvo != 0 em {s[ii[2]].bit_count()} caso(s)")
            if nome == "and_u" and s[ii[2]] != e:
                raise FalhaOraculo(f"{rotulo}: and_u #{pos}: alvo != AND em {(s[ii[2]] ^ e).bit_count()}"
                                   " caso(s)")
            s[ii[2]] ^= e
        elif nome == "swap":
            s[ii[0]], s[ii[1]] = s[ii[1]], s[ii[0]]
        elif nome == "cswap":
            d = (s[ii[1]] ^ s[ii[2]]) & s[ii[0]]
            s[ii[1]] ^= d
            s[ii[2]] ^= d
        elif tipo_porta(nome) == "mbu" and len(ii) == 1:
            chave = nome.partition(":")[2]
            if chave in medidos:
                raise FalhaOraculo(f"{rotulo}: mbu #{pos}: chave {chave!r} medida duas vezes")
            medidos[chave] = s[ii[0]]
            s[ii[0]] = 0
        elif tipo_porta(nome) == "zfix" and len(ii) == 1:
            chave = nome.partition(":")[2]
            if chave not in medidos:
                raise FalhaOraculo(f"{rotulo}: zfix #{pos}: chave {chave!r} sem mbu anterior")
            if chave in corrigidos:
                raise FalhaOraculo(f"{rotulo}: zfix #{pos}: chave {chave!r} corrigida duas vezes")
            if s[ii[0]] != medidos[chave]:
                raise FalhaOraculo(f"{rotulo}: zfix #{pos}: valor != medido no mbu em "
                                   f"{(s[ii[0]] ^ medidos[chave]).bit_count()} caso(s)")
            corrigidos.add(chave)
        else:
            raise FalhaOraculo(f"{rotulo}: porta não clássica/não permitida: {nome}")
    abertas = sorted(set(medidos) - corrigidos)
    if abertas:
        raise FalhaOraculo(f"{rotulo}: {len(abertas)} chave(s) de mbu sem zfix: {abertas[:5]}")
    return s


# ---------------------------------------------------------------------------
# Construção do oráculo e execução de um caso de teste
# ---------------------------------------------------------------------------
@dataclass
class Oraculo:
    builder: RevBuilder
    enderecos: list          # bits de controle/endereço (preservados)
    X: list
    Y: list
    pool: AncillaPool

    @property
    def universo(self) -> list:
        return list(self.enderecos) + list(self.X) + list(self.Y) + self.pool.qubits


def construir_oraculo(curva: Curve, janelas: list[tuple[int, list]], modo: str) -> Oraculo:
    """Encadeia adições janeladas: cada janela = (w, tabela de 2^w pontos, tabela[0] = O)."""
    n = curva.n
    X = list(QuantumRegister(n, "x"))
    Y = list(QuantumRegister(n, "y"))
    pool = AncillaPool("anc")
    b = RevBuilder()
    enderecos: list = []
    for k, (w, tabela) in enumerate(janelas):
        addr = list(QuantumRegister(w, f"a{k}"))
        enderecos += addr
        window_point_add(b, addr, X, Y, tabela, curva, pool, **ARGS_MODO[modo])
    return Oraculo(b, enderecos, X, Y, pool)


@dataclass
class Resultado:
    instancia: str
    p: int
    n: int
    r: int
    tipo: str
    modo: str
    casos: int
    portas: int
    toffolis: int
    qubits: int
    ancillas: int
    segundos: float
    medicoes: int = 0
    detalhe: str = ""
    histograma: dict = field(default_factory=dict)


def executar(curva: Curve, oraculo: Oraculo, entradas_enderecos: list[int],
             entradas_R: list[tuple[int, int]], esperado: list[tuple[int, int]],
             rotulo: str) -> tuple[int, Counter]:
    """Roda revsim + motor estrito e aplica as verificações (a), (b), (c)."""
    ops = oraculo.builder.ops
    hist = Counter(tipo_porta(nome) for nome, _ in ops)
    proibidas = set(hist) - PORTAS_PERMITIDAS - set(PORTAS_COM_CHAVE)
    if proibidas:                                                  # (c)
        raise FalhaOraculo(f"{rotulo}: portas não clássicas {sorted(proibidas)}")
    if hist["mbu"] != hist["zfix"]:
        raise FalhaOraculo(f"{rotulo}: {hist['mbu']} mbu e {hist['zfix']} zfix")
    for R in entradas_R:                                           # só pontos válidos
        if not curva.on_curve(R):
            raise FalhaOraculo(f"{rotulo}: entrada {R} não é ponto da curva")
    lote = len(entradas_R)
    universo = oraculo.universo
    entradas = [(oraculo.enderecos, entradas_enderecos),
                (oraculo.X, [R[0] for R in entradas_R]),
                (oraculo.Y, [R[1] for R in entradas_R])]

    res = revsim.simulate(ops, universo, inputs=entradas, batch=lote)
    X_out, Y_out = res.read(oraculo.X), res.read(oraculo.Y)
    A_out = res.read(oraculo.enderecos)
    for j in range(lote):                                          # (a)
        if (X_out[j], Y_out[j]) != esperado[j]:
            raise FalhaOraculo(f"{rotulo}: caso {j}: endereço {entradas_enderecos[j]}, "
                               f"R={entradas_R[j]} -> {(X_out[j], Y_out[j])}, "
                               f"esperado {esperado[j]}")
        if A_out[j] != entradas_enderecos[j]:
            raise FalhaOraculo(f"{rotulo}: caso {j}: controle/endereço alterado")
    sujos = res.dirty_cases(oraculo.pool.qubits)                   # (b)
    if sujos:
        raise FalhaOraculo(f"{rotulo}: {len(sujos)} caso(s) com ancilla suja "
                           f"(1º: R={entradas_R[sujos[0]]})")

    estado_estrito = motor_bitsliced_estrito(ops, universo, entradas, lote, rotulo)
    if estado_estrito != res.state:                                # motores concordam
        raise FalhaOraculo(f"{rotulo}: revsim e motor estrito divergem")
    return lote, hist


def subgrupo(curva: Curve, P) -> list[tuple[int, int]]:
    pts, R = [INF], P
    while R != INF:
        pts.append(R)
        R = curva.add(R, P)
    return pts


def testar_instancia(inst: Instancia, modo: str) -> list[Resultado]:
    curva = Curve(inst.a, inst.b, inst.p)
    n = curva.n
    G = subgrupo(curva, inst.P)
    r = curva.order(inst.P)
    if len(G) != r:                       # G = {O, P, 2P, ..., (r-1)P}
        raise FalhaOraculo("subgrupo inconsistente")
    t = n + 1
    resultados = []

    def registrar(tipo, oraculo, lote, hist, t0, detalhe):
        toffolis = hist["ccx"] + hist["cswap"] + hist["and_c"]
        resultados.append(Resultado(inst.nome, inst.p, n, r, tipo, modo, lote,
                                    sum(hist.values()), toffolis, len(oraculo.universo),
                                    oraculo.pool.num_created, time.perf_counter() - t0,
                                    hist["mbu"], detalhe, dict(hist)))

    # (1) Oráculo CONTROLADO (w = 1): |c>|R> -> |c>|R + c·[2^j]P>, para todo c, R e j < t
    for j in range(t):
        Pj = curva.mul(1 << j, inst.P)
        t0 = time.perf_counter()
        orc = construir_oraculo(curva, [(1, [INF, Pj])], modo)
        ctrl = [c for c in (0, 1) for _ in G]
        Rs = [R for _ in (0, 1) for R in G]
        esp = [curva.add(R, Pj) if c else R for c, R in zip(ctrl, Rs)]
        lote, hist = executar(curva, orc, ctrl, Rs, esp, f"{inst.nome}/{modo}/ctrl j={j}")
        registrar("controlado w=1", orc, lote, hist, t0, f"P_c = [2^{j}]P = {Pj}")

    # (2) Oráculo JANELADO (w = 2): |i>|R> -> |i>|R + [i·2^lo]P>, para todo i e R
    for lo in (0, t - 2):
        tabela = [curva.mul(i << lo, inst.P) for i in range(4)]
        t0 = time.perf_counter()
        orc = construir_oraculo(curva, [(2, tabela)], modo)
        ii = [i for i in range(4) for _ in G]
        Rs = [R for _ in range(4) for R in G]
        esp = [curva.add(R, tabela[i]) for i, R in zip(ii, Rs)]
        lote, hist = executar(curva, orc, ii, Rs, esp, f"{inst.nome}/{modo}/w2 lo={lo}")
        registrar("janelado w=2", orc, lote, hist, t0, f"tabela [i·2^{lo}]P")

    # (3) Oráculo COMPLETO de Shor sem QFT: |k,l>|O> -> |k,l>|[k]P + [l]Q>, todo (k, l)
    m = (r // 2) + 1
    Q = curva.mul(m, inst.P)
    janelas = []
    for base in (inst.P, Q):
        for lo in reversed(range(t)):                    # mesma ordem do circuito de Shor
            janelas.append((1, [INF, curva.mul(1 << lo, base)]))
    t0 = time.perf_counter()
    orc = construir_oraculo(curva, janelas, modo)
    # enderecos = [bit_{t-1}(k), ..., bit_0(k), bit_{t-1}(l), ..., bit_0(l)] (um por janela)
    kl = [(k, l) for k in range(1 << t) for l in range(1 << t)]
    def palavra(k, l):
        bits = [(k >> lo) & 1 for lo in reversed(range(t))] + \
               [(l >> lo) & 1 for lo in reversed(range(t))]
        return sum(bit << i for i, bit in enumerate(bits))
    enderecos = [palavra(k, l) for k, l in kl]
    Rs = [INF] * len(kl)
    esp = [curva.add(curva.mul(k, inst.P), curva.mul(l, Q)) for k, l in kl]
    lote, hist = executar(curva, orc, enderecos, Rs, esp, f"{inst.nome}/{modo}/shor")
    registrar("Shor completo (sem QFT)", orc, lote, hist, t0,
              f"t={t}, Q=[{m}]P={Q}, {len(janelas)} adições")
    return resultados


# ---------------------------------------------------------------------------
# Teste de mutação: as verificações não são vácuas
# ---------------------------------------------------------------------------
def teste_mutacao(n_mutacoes: int = 40, semente: int = 2026, modo: str = "lean") -> dict:
    """Remove uma porta de cada vez do oráculo controlado (p=5) e reverifica.

    Posições: ``n_mutacoes`` sorteadas; no modo divsteps também a 1ª, a do meio e a última
    ``mbu`` e ``zfix`` (removê-las tem de ser detectado pelo motor estrito: zfix sem mbu ou
    chave aberta) — o sorteio raramente cai nelas.
    """
    inst = INSTANCIAS[0]
    curva = Curve(inst.a, inst.b, inst.p)
    G = subgrupo(curva, inst.P)
    orc = construir_oraculo(curva, [(1, [INF, inst.P])], modo)
    ctrl = [c for c in (0, 1) for _ in G]
    Rs = [R for _ in (0, 1) for R in G]
    esp = [curva.add(R, inst.P) if c else R for c, R in zip(ctrl, Rs)]
    original = list(orc.builder.ops)
    rng = random.Random(semente)
    posicoes = set(rng.sample(range(len(original)), n_mutacoes))
    com_chave = 0
    for tipo in PORTAS_COM_CHAVE:
        idx = [k for k, (nm, _) in enumerate(original) if tipo_porta(nm) == tipo]
        if idx:
            extra = {idx[0], idx[len(idx) // 2], idx[-1]}
            com_chave += len(extra - posicoes)
            posicoes |= extra
    posicoes = sorted(posicoes)
    detectadas = equivalentes = 0
    estado_ref = revsim.simulate(original, orc.universo,
                                 inputs=[(orc.enderecos, ctrl), (orc.X, [R[0] for R in Rs]),
                                         (orc.Y, [R[1] for R in Rs])]).state
    for pos in posicoes:
        orc.builder.ops = original[:pos] + original[pos + 1:]
        try:
            executar(curva, orc, ctrl, Rs, esp, "mutante")
        except FalhaOraculo:
            detectadas += 1
            continue
        estado = revsim.simulate(orc.builder.ops, orc.universo,
                                 inputs=[(orc.enderecos, ctrl), (orc.X, [R[0] for R in Rs]),
                                         (orc.Y, [R[1] for R in Rs])]).state
        if estado != estado_ref:
            raise FalhaOraculo(f"mutação na porta {pos} mudou o estado e NÃO foi detectada")
        equivalentes += 1
    orc.builder.ops = original
    return {"modo": modo, "mutacoes": len(posicoes), "sorteadas": n_mutacoes,
            "com_chave": com_chave, "detectadas": detectadas, "equivalentes": equivalentes,
            "portas": len(original)}


# ---------------------------------------------------------------------------
# Relatório
# ---------------------------------------------------------------------------
def fmt(x: int) -> str:
    return f"{x:,}".replace(",", ".")


def fseg(x: float) -> str:
    """Segundos com vírgula decimal (pt-BR)."""
    return f"{x:.2f}".replace(".", ",")


def fcurva(a: int, b: int) -> str:
    termos = "y² = x³"
    if a:
        termos += " + x" if a == 1 else f" + {a}x"
    return termos + f" + {b}"


def gravar_markdown(resultados: list[Resultado], muts: list[dict], total_s: float,
                    bloqueadas: list[str], processo_s: float) -> None:
    casos = sum(r.casos for r in resultados)
    aval = sum(r.casos * r.portas for r in resultados)
    medicoes = sum(r.medicoes for r in resultados)
    cfg_dv = sum(1 for r in resultados if r.modo == "divsteps")
    linhas = [
        "# Comprovante — teste clássico (booleano) do oráculo ECDLP",
        "",
        f"Gerado por `run_teste_oraculo_classico.py` em {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"(Python {platform.python_version()}, {platform.system()}).",
        "",
        "## Resultado",
        "",
        f"**APROVADO** — {len(resultados)} configurações de oráculo ({cfg_dv} no modo "
        f"`divsteps`), **{fmt(casos)} entradas clássicas** (estados da base computacional) "
        f"validadas pelo `revsim` bit-sliced, {fmt(aval)} avaliações porta × caso, 0 falhas; "
        f"{fmt(medicoes)} pares `mbu`/`zfix` conferidos (todas as chaves fechadas com o valor "
        f"medido em todos os casos). Tempo de verificação: **{fseg(total_s)} s** (processo "
        f"completo, incluindo importação do Qiskit: {fseg(processo_s)} s).",
        "",
        "## Metodologia",
        "",
        "- O oráculo é tratado como rede reversível pura: X = NOT, CX = XOR, Toffoli (CCX) = "
        "AND acumulado por XOR, SWAP/CSWAP = permutações de fios. Não há Hadamard, QFT, fases "
        "ou superposição.",
        "- Modo `divsteps` (inversão por divsteps, docs/DIVSTEPS.md §5–§6): além das portas "
        "acima, as operações com chave `mbu:<k>` (medição na base X + reset) e `zfix:<k>` "
        "(correção de fase condicionada ao bit medido). Modelo clássico: `mbu:<k>` REGISTRA o "
        "valor do fio em cada caso sob a chave k e o ZERA; `zfix:<k>` não altera o estado mas "
        "EXIGE que o fio valha exatamente o valor registrado, em todos os casos (é o que "
        "garante que a fase pendente do mbu é cancelada). Cada chave: um mbu e depois um zfix.",
        "- Entradas: apenas palavras de bits que codificam pontos válidos R ∈ ⟨P⟩ ∪ {O} "
        "(O codificado como (0,0), b ≠ 0) e todos os valores dos bits de controle/endereço.",
        "- Simulação: `ecdlp_opt.revsim` (cada qubit é um inteiro Python cujo bit j é o valor "
        "do fio no caso j; todas as entradas de uma configuração em uma única passada; `mbu` "
        "zera o fio e `zfix` é no-op).",
        "- (a) Saída (X, Y) comparada com `Curve.add` calculado classicamente; controle/endereço "
        "preservados.",
        "- (b) Todas as ancillas criadas pelo `AncillaPool` conferidas em 0 em todos os casos.",
        "- (c) Conjunto de portas restrito a {x, cx, ccx, swap, cswap, and_c, and_u} "
        "(+ `mbu:<k>`, `zfix:<k>` no modo divsteps, com nº de mbu = nº de zfix). Durante "
        "toda a execução, a importação de "
        f"{', '.join('`' + m + '`' for m in MODULOS_BLOQUEADOS)} fica bloqueada por um *import "
        f"hook* e {', '.join('`' + c + '`' for c in bloqueadas)} levantam erro se usados "
        "(nenhum foi chamado). `qiskit.quantum_info` é apenas carregado transitivamente por "
        "`qiskit.circuit`, de onde vêm os objetos `Qubit` usados como rótulos de fio.",
        "- Conferência cruzada: um segundo motor bit-sliced independente (no próprio script) "
        "refaz cada simulação, exige estado final idêntico ao do `revsim` e confere cada `and_c` "
        "(alvo = 0) e `and_u` (alvo = AND dos controles), pré-condição da descomputação por "
        "medição, e cada `mbu`/`zfix` (chave única, zfix depois do mbu e com o MESMO valor em "
        "todos os casos, nenhuma chave aberta no fim).",
        "",
        "## Curvas testadas",
        "",
        "| Instância | Curva | p | n | P | ordem r |",
        "|---|---|---|---|---|---|",
    ]
    vistos = set()
    for inst in INSTANCIAS:
        c = Curve(inst.a, inst.b, inst.p)
        if inst.nome in vistos:
            continue
        vistos.add(inst.nome)
        linhas.append(f"| {inst.nome} | {fcurva(inst.a, inst.b)} | {inst.p} | {c.n} | "
                      f"{inst.P} | {c.order(inst.P)} |")
    linhas += [
        "",
        "## Configurações validadas",
        "",
        "Modos: `lean` (Euclides, Gidney/MBU), `cdkm` (Euclides, rede de Toffolis pura) e "
        "`divsteps` (inversão por divsteps com plano e aritmética exatos: "
        "`window_point_add(..., inversion='divsteps')`). Tipos: oráculo controlado "
        "|c⟩|R⟩ → |c⟩|R + c·[2^j]P⟩ (todo j < t = n+1), janelado w = 2 "
        "|i⟩|R⟩ → |i⟩|R + [i·2^lo]P⟩, e oráculo completo de Shor sem QFT "
        "|k,ℓ⟩|O⟩ → |k,ℓ⟩|[k]P + [ℓ]Q⟩ sobre todos os 2^{2t} pares (k, ℓ).",
        "",
        "| Instância | n | Modo | Tipo | Entradas | Portas | Toffolis | mbu/zfix | Qubits | "
        "Ancillas | Limpas | Tempo (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    agreg: dict = {}
    for r in resultados:
        chave = (r.instancia, r.n, r.modo, r.tipo)
        a = agreg.setdefault(chave, [0, 0, 0, 0, 0, 0.0, 0, 0])
        a[0] += r.casos
        a[1] = max(a[1], r.portas)
        a[2] = max(a[2], r.toffolis)
        a[3] = max(a[3], r.qubits)
        a[4] = max(a[4], r.ancillas)
        a[5] += r.segundos
        a[6] += 1
        a[7] = max(a[7], r.medicoes)
    for (nome, n, modo, tipo), a in agreg.items():
        rotulo = tipo + (f" (×{a[6]})" if a[6] > 1 else "")
        linhas.append(f"| {nome} | {n} | {modo} | {rotulo} | {fmt(a[0])} | {fmt(a[1])} | "
                      f"{fmt(a[2])} | {fmt(a[7])} | {a[3]} | {a[4]} | sim | {fseg(a[5])} |")
    por_n = Counter()
    for r in resultados:
        por_n[r.n] += r.casos
    linhas += [
        "",
        "(Portas, Toffolis, mbu/zfix, qubits e ancillas: máximo entre as variantes agrupadas; "
        "Toffolis contam ccx + cswap + and_c; mbu/zfix = nº de pares medição/correção.)",
        "",
        "## Resumo",
        "",
        f"- Entradas clássicas validadas: **{fmt(casos)}** (n = 3: {fmt(por_n[3])}; "
        f"n = 4: {fmt(por_n[4])}).",
        f"- Avaliações porta × caso: {fmt(aval)} (no bit-slicing cada porta é avaliada uma "
        "única vez para todas as entradas do lote, como operação sobre inteiros).",
        "- Saídas: 100% iguais à adição de pontos clássica, nos três modos; bits de "
        "controle/endereço preservados em 100% dos casos.",
        "- Ancillas: todas terminaram exatamente em 0 em 100% dos casos.",
        "- `and_c`/`and_u`: todas válidas em todos os casos; `revsim` e o motor independente "
        "produziram estados finais idênticos.",
        f"- `mbu`/`zfix` (modo divsteps): {fmt(medicoes)} chaves, todas medidas uma única vez e "
        "corrigidas uma única vez com o valor medido em todos os casos.",
        "- Sem Aer e sem matrizes complexas: nenhum simulador quântico (Aer, BasicSimulator) "
        "foi importado (import bloqueado) e nenhum vetor de estado, operador ou matriz de "
        "porta foi criado (construtores e `to_matrix` bloqueados).",
    ]
    for mut in muts:
        extra = (f" + {mut['com_chave']} remoções dirigidas de `mbu`/`zfix` (1ª, do meio e "
                 "última de cada tipo)" if mut["com_chave"] else "")
        linhas.append(
            f"- Teste de mutação, modo `{mut['modo']}` (remoção de 1 porta, {mut['mutacoes']} "
            f"posições — {mut['sorteadas']} aleatórias{extra} — do oráculo controlado p = 5, "
            f"{fmt(mut['portas'])} portas): {mut['detectadas']} detectadas, "
            f"{mut['equivalentes']} equivalentes no domínio válido (estado final idêntico em "
            "todas as entradas), 0 não detectadas.")
    linhas += [
        f"- Tempo de execução: {fseg(total_s)} s de verificação (construção dos circuitos + "
        f"simulações + mutação); {fseg(processo_s)} s para o processo completo.",
        "",
        "Reprodução: `python run_teste_oraculo_classico.py` (re-executa no venv do projeto via "
        "`scripts/py` se o Python chamado não tiver o Qiskit).",
        "",
    ]
    with open(SAIDA_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(linhas))


def main() -> int:
    inicio = time.perf_counter()
    print("Teste clássico (bit-sliced) do oráculo de adição de pontos — ECDLP")
    print(f"Python {platform.python_version()} em {sys.executable}")
    bloqueadas = bloquear_simulacao_quantica()
    print(f"Bloqueados: import de {', '.join(MODULOS_BLOQUEADOS)}; "
          f"uso de {', '.join(bloqueadas)}\n")
    resultados: list[Resultado] = []
    for inst in INSTANCIAS:
        for modo in MODOS:
            for r in testar_instancia(inst, modo):
                resultados.append(r)
                print(f"[OK] p={r.p:>2} n={r.n} {r.modo:<8} {r.tipo:<24} "
                      f"entradas={r.casos:>5}  portas={r.portas:>6}  "
                      f"toffolis={r.toffolis:>5}  mbu={r.medicoes:>4}  qubits={r.qubits:>3}  "
                      f"{r.segundos:6.2f}s  {r.detalhe}", flush=True)
    muts = [teste_mutacao(modo="lean"), teste_mutacao(modo="divsteps")]
    for mut in muts:
        print(f"\n[OK] mutação ({mut['modo']}): {mut['detectadas']} detectadas, "
              f"{mut['equivalentes']} equivalentes, 0 não detectadas (de {mut['mutacoes']})")
    if any(m == b or m.startswith(b + ".") for m in sys.modules for b in MODULOS_BLOQUEADOS):
        raise FalhaOraculo("um simulador quântico foi carregado durante o teste")
    total = time.perf_counter() - inicio
    casos = sum(r.casos for r in resultados)
    processo = time.perf_counter() - T_PROCESSO
    gravar_markdown(resultados, muts, total, bloqueadas, processo)
    print(f"\nSUCESSO: {len(resultados)} configurações, {casos} entradas clássicas, "
          f"0 falhas, ancillas limpas, chaves mbu/zfix fechadas, sem Aer. Tempo: "
          f"{fseg(total)} s (processo completo: {fseg(processo)} s)")
    print(f"Comprovante: {SAIDA_MD}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FalhaOraculo as exc:
        print(f"\nFALHA: {exc}", file=sys.stderr)
        sys.exit(1)
