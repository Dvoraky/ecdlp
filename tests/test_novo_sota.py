"""Consistência de ``resultados/novo_sota.json`` (gerado por ``scripts/novo_sota.py``) e
reprodução barata de alguns números (fórmula exata de ``cost_point_add`` e uma etapa contada
por ``CountingBuilder``).  Rápido (≈ 2 s): nada aqui reconstrói a adição de pontos inteira.
"""
from __future__ import annotations

import json
import math
import os

import pytest
from qiskit.circuit import Qubit

from ecdlp_opt import point_add as pa
from ecdlp_opt.classical import Curve
from ecdlp_opt.core import AncillaPool
from ecdlp_opt.divsteps import DivstepsPlan
from ecdlp_opt.modbackend import SparseBackend
from ecdlp_opt.stream import CountingBuilder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON = os.path.join(ROOT, "resultados", "novo_sota.json")
P = 2 ** 256 - 2 ** 32 - 977
CURVE = Curve(0, 7, P)
G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
     0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)
O = pa.O


@pytest.fixture(scope="module")
def data():
    with open(JSON, encoding="utf-8") as fh:
        return json.load(fh)


def test_principal_consistente(data):
    pr = data["principal"]
    plan = data["plano_divsteps"]
    assert pr["w"] == 1 and pr["variante"] == "orcamentada"
    assert pr["qubits"] == pr["qubits_formula"] < 1000
    assert data["meta"]["qubits_lt_1000"] and data["meta"]["dentro_da_faixa"]
    assert 843 <= pr["qubits"] <= 935
    assert pr["toffoli"] == pr["toffoli_formula"]
    assert set(pr["toffoli_por_etapa"]) == set(pa.STAGES_DV)
    assert sum(pr["toffoli_por_etapa"].values()) == pr["toffoli"]
    assert pr["toffoli_por_categoria"]["total"] == pr["toffoli"]
    walks = pr["toffoli_por_categoria"]["caminhadas"]
    assert walks["total"] == sum(v for k, v in walks.items() if k.startswith(("D.", "M.")))
    assert pr["medicoes_mbu"] == pr["correcoes_zfix"] == 2 * (plan["T"] + 256)
    assert pr["toffoli_depth"] <= pr["toffoli"] and pr["depth"] >= pr["toffoli_depth"]
    assert pr["TQ"] == pr["toffoli"] * pr["qubits"]
    assert all(pr["checks"].values())
    # fases internas de D/M somam as etapas
    ph = pr["fases_por_etapa"]
    for st in ("divsteps_div", "divsteps_mul"):
        assert sum(v["toffoli"] for k, v in ph.items() if k.startswith(st + ":")) \
            == ph[st]["toffoli"] == pr["toffoli_por_etapa"][st]


def test_pico_decomposicao(data):
    pk = data["principal"]["pico"]
    total = data["principal"]["qubits"]
    assert pk["total"] == total
    assert sum(pk["fisico"].values()) == total
    g = pk["pico_global (produto escalado)"]
    w = pk["pico_da_caminhada"]
    assert sum(g["decomposicao"].values()) == g["total"]
    assert sum(w["decomposicao"].values()) == w["total"]
    assert max(g["total"], w["total"]) == total
    assert w["decomposicao"]["RA/RB (campos g, fv | f, gv)"] <= 2 * data["plano_divsteps"]["R"]
    assert pk["registradores_caminhada_2R+K+Wz"] == data["plano_divsteps"][
        "registradores_2R+K+Wz"]


def test_falha_uniao(data):
    f = data["falha"]
    wt = f["caminhadas_total"]
    assert math.isclose(wt["por_adicao"], 2 * wt["por_inversao"])
    assert math.isclose(f["aritmetica_total"], sum(f["aritmetica_por_componente"].values()))
    assert math.isclose(f["uniao_por_adicao"], wt["por_adicao"] + f["aritmetica_total"])
    assert math.isclose(f["uniao_por_adicao_upper95"],
                        wt["por_adicao_upper95"] + f["aritmetica_total"])
    comps = f["caminhadas_por_componente"]
    assert sum(c["por_adicao"] for c in comps.values()) >= wt["por_adicao"] - 1e-15
    assert f["uniao_por_adicao_upper95"] <= f["orcamento_por_adicao"] == 2e-4
    assert f["dentro_do_orcamento"]
    assert f["gu_et_al_tabela_S4"]["uniao"] == pytest.approx(1.599e-4)


def test_validacao_e_controle_negativo(data):
    vals = data["validacao"]
    assert vals, "JSON gerado sem validação"
    for v in vals:
        assert v["aleatorios_ctrl1"] >= 64 and v["ctrl0"] >= 1
        assert v["casos"] >= 64 + v["ctrl0"] - 2
        assert v["sucessos"] == v["casos"] and v["falhas"] == 0
        assert not v["falhas_detectadas"] and not v["falhas_silenciosas"]
        assert v["qubits_simulados"] == data["principal"]["qubits"] or "exata" in v["variante"]
    neg = data["controle_negativo"]
    assert neg["ok"] and neg["detectadas"] == neg["previstas_pelo_modelo"] and neg["detectadas"]


def test_variantes_tradeoffs_janelas(data):
    nomes = [v["variante"] for v in data["variantes"]]
    assert nomes[0] == "orcamentada" and "exata" in nomes
    for v in data["variantes"]:
        assert v["qubits"] < 1000 and all(v["checks"].values())
    ex = next(v for v in data["variantes"] if v["variante"] == "exata")
    assert ex["toffoli"] > data["principal"]["toffoli"]
    chosen = [t for t in data["tradeoffs"] if t["escolhida"]]
    assert len(chosen) == 1 and chosen[0]["qubits"] == data["principal"]["qubits"]
    assert chosen[0]["toffoli"] == data["principal"]["toffoli"]
    assert len(data["tradeoffs"]) == 12
    jan = {j["w"]: j for j in data["janelas"]}
    assert jan[1]["qubits"] == data["principal"]["qubits"]
    assert jan[1]["adicoes_por_shor"] == 2 * 257
    for w, j in jan.items():
        assert j["qubits"] == jan[1]["qubits"] + (w - 1)
        assert j["toffoli_por_shor"] == j["adicoes_por_shor"] * j["toffoli_por_adicao"]
    w4 = next(v for v in data["variantes"] if "w=4" in v["variante"])
    assert w4["toffoli"] == jan[4]["toffoli_por_adicao"] and w4["qubits"] == jan[4]["qubits"]


def test_comparacao(data):
    comp = data["comparacao"]
    ours = comp[0]
    assert ours["qubits"] == data["principal"]["qubits"]
    qubits = {row["trabalho"]: row["qubits"] for row in comp}
    assert any("Gu et al." in k and v == 935 for k, v in qubits.items())
    assert any("Roetteler" in k and v == 2330 for k, v in qubits.items())
    assert {1192, 1446, 843, 838, 1626, 1879} <= set(qubits.values())
    assert ours["qubits"] < 935


def test_reproduz_formula(data):
    """cost_point_add (fórmula exata, < 1 s) reproduz qubits, Toffolis e etapas do JSON."""
    c = pa.cost_point_add(CURVE, 1, [O, G], inversion="divsteps")
    pr = data["principal"]
    assert c["qubits"] == pr["qubits"]
    assert c["toffoli"] == pr["toffoli"]
    assert c["toffoli_breakdown"] == pr["toffoli_por_etapa"]
    assert c["measurements"] == pr["medicoes_mbu"]
    ex = pa.cost_point_add(CURVE, 1, [O, G], inversion="divsteps", budgeted=False)
    v = next(v for v in data["variantes"] if v["variante"] == "exata")
    assert (ex["qubits"], ex["toffoli"]) == (v["qubits"], v["toffoli"])


def test_reproduz_contagem_quadrado(data):
    """CountingBuilder (barato, ≈ 1 s) na etapa d (quadrado controlado, SparseBackend
    orçamentado, somador híbrido com o ``spare`` da adição de pontos): Toffolis e pico = JSON."""
    be = SparseBackend.secp256k1(budget=True)
    spare = pa._square_spare(P, be, DivstepsPlan.secp256k1())
    n = 256
    Y = [Qubit() for _ in range(n)]
    X = [Qubit() for _ in range(n)]
    cg = Qubit()
    pool = AncillaPool()
    b = CountingBuilder()
    be.mod_square_sub(b, Y, X, pool, ctrl=cg, spare=spare)
    pr = data["principal"]
    assert b.toffoli == pr["toffoli_por_etapa"]["mod_square_sub"]
    assert 1 + pool.num_created == pr["pico"]["pico_por_etapa_ancillas"]["mod_square_sub"]


def test_plano_do_json(data):
    plan = DivstepsPlan.secp256k1()
    pd = data["plano_divsteps"]
    assert (plan.T, plan.jstore, plan.R, plan.K, plan.Wz) == (pd["T"], pd["jstore"], pd["R"],
                                                              pd["K"], pd["Wz"])
    assert hex(plan.wstar) == pd["wstar"]
