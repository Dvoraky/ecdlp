"""Testes do modelo clássico de divsteps sem congelamento (ecdlp_opt/divsteps_model.py).

Cobertura: recorrência e inverso, recuperação de TODAS as decisões pelo estado atualizado
(exaustivo em p ∈ {5, …, 1021} e amostras de secp256k1), identidade de escala com T fixo,
decodificadores ANF (Möbius) × regra direta para j = 2..8 e × Eqs. 56a–56d do artigo,
coerência de ``exact_params`` com caminhadas explícitas, contabilidade de falhas da
amostragem (inclusive > 32 layouts), conferência de entradas individuais (``walk_failures``),
substituto do ramo w = 0 (``zero_substitute``; w = 1 falha nos layouts amostrados de
secp256k1) e consistência do JSON gerado por ``scripts/divsteps_params.py``.

Tempo medido da suíte rápida (Python 3.14, 1 núcleo): ≈ 7 s (o exaustivo de p = 65521,
2,4·10^6 passos conferidos, ≈ 1,5 s).  ``-m slow``: ``exact_params`` exaustivo para um primo de
20 bits (≈ 17 s).
"""
from __future__ import annotations

import itertools
import json
import os
import random

import pytest

from ecdlp_opt import divsteps_model as dm
from ecdlp_opt.divsteps_model import (SECP256K1_P, anf_eval, anf_term_count, anf_truth_table,
                                      decode, decoder_anf, decoder_inputs, decoder_rule,
                                      decoder_truth_table, divstep, exact_params, final_state,
                                      mobius, paper_decoder_secp256k1, range_width, scale_check,
                                      scale_inverse, signed_width, state_widths, stop_time,
                                      t_max, undo_divstep, walk)

SMALL_PRIMES = [5, 7, 11, 13, 17, 31, 61, 127, 251, 509, 1021]
P = SECP256K1_P
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JSON_PATH = os.path.join(ROOT, "resultados", "divsteps_params_secp256k1.json")


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def test_signed_width_and_bits():
    for u in range(-300, 300):
        W = signed_width(u)
        assert -(1 << (W - 1)) <= u < (1 << (W - 1))
        if W > 1:
            assert not (-(1 << (W - 2)) <= u < (1 << (W - 2)))
        for i in range(12):
            assert dm.bit(u, i) == ((u % (1 << 12)) >> i) & 1
    assert signed_width(P) == 257 and signed_width(-P) == 257
    assert range_width(-28, 36) == 7 and range_width(-32, 31) == 6
    assert dm.v2(12) == 2 and dm.v2(-8) == 3
    with pytest.raises(ValueError):
        dm.v2(0)


def test_divstep_three_cases_and_undo():
    # troca (z ≥ 0, g ímpar)
    st = (2, 13, 5, 4, 3)
    new, s, b = divstep(st)
    assert (s, b) == (1, 1) and new == (-2, 5, (5 - 13) // 2, 6, 3 - 4)
    assert undo_divstep(new, s, b) == st
    # nonswap com g ímpar (z < 0)
    st = (-1, 13, 5, 4, 3)
    new, s, b = divstep(st)
    assert (s, b) == (0, 1) and new == (0, 13, 9, 8, 7)
    assert undo_divstep(new, s, b) == st
    # g par
    st = (-1, 13, 6, 4, 3)
    new, s, b = divstep(st)
    assert (s, b) == (0, 0) and new == (0, 13, 3, 8, 3)
    assert undo_divstep(new, s, b) == st


@pytest.mark.parametrize("p", SMALL_PRIMES)
def test_t_max_and_stop_time(p):
    tm = t_max(p)
    assert tm == max(stop_time(p, w) for w in range(1, p))
    assert stop_time(p, 0) == 0
    assert all(stop_time(p, w, limit=tm) >= 0 for w in range(1, p))
    assert t_max(P) == 590
    with pytest.raises(ValueError):
        t_max((1 << 61) - 1)


# ---------------------------------------------------------------------------
# Decodificação exaustiva (todo w, todo passo, T = t_max e pós-término)
# ---------------------------------------------------------------------------
def _check_records(p, w, rec, T, anf_jmax=8):
    """Confere tipos/profundidades, invariantes e os decodificadores ANF de cada passo."""
    pushes = {js: 0 for js in (0, 3, 5, 7)}
    for r in rec:
        z, f, g, fv, gv = r.after
        assert f * gv - g * fv == p                      # determinante (Lema A.1)
        assert f & 1 and gv & 1 and not fv & 1
        assert fv * w % p == pow(2, r.k + 1, p) * f % p  # Prop. A.2 (também pós-término)
        if r.kind == "swap":
            assert r.s == 1 and r.b == 1 and r.j == 1 and fv & 3 == 2
        elif r.kind == "zpos":
            assert r.s == 0 and r.b == 0 and z >= 1 and r.j is None
        else:
            assert r.s == 0 and z <= 0 and r.j == dm.v2(fv) >= 2
            if r.j <= anf_jmax:
                for form in ("f", "gv"):
                    j, u, q = decoder_inputs(r.after, form)
                    assert anf_eval(decoder_anf(p, j, form), u, q) == r.b
                    assert decoder_rule(p, j, u, q, form) == r.b
        for js in pushes:
            s2, b2, kind2, j2 = decode(r.after, p, js)
            assert (s2, b2) == (r.s, r.b)
            if kind2 == "stored":
                pushes[js] += 1
                assert r.j >= max(js, 2)
            elif kind2 == "decoded":
                assert 2 <= r.j < js
    return pushes


@pytest.mark.parametrize("p", SMALL_PRIMES)
def test_decode_exhaustive_all_steps(p):
    """walk(check=True) confere decode e undo_divstep em TODOS os passos de todo w."""
    T = t_max(p)
    for TT in (T, T + 4):                    # inclui passos pós-término (sem congelar)
        for w in range(1, p):
            rec = walk(p, w, TT, 5, check=True)
            assert len(rec) == TT
            _check_records(p, w, rec, TT)
            assert scale_check(p, w, rec[-1].after, TT)
            assert scale_inverse(p, rec[-1].after, TT) == pow(w, -1, p)


def test_decode_secp256k1_samples():
    """Amostras de secp256k1: 120 caminhadas de 590 passos (cota de Wuille) + 533."""
    rng = random.Random(20261017)
    for _ in range(120):
        w = rng.randrange(1, P)
        rec = walk(P, w, 590, 7, check=True)
        _check_records(P, w, rec, 590)
        assert scale_check(P, w, rec[-1].after, 590)
        if stop_time(P, w) <= 533:
            assert scale_check(P, w, rec[532].after, 533)
    # casos de borda
    for w in (1, 2, P - 1, P - 2, 1 << 255, (1 << 255) - 1):
        rec = walk(P, w, 590, 5, check=True)
        assert scale_check(P, w, rec[-1].after, 590)


def test_decode_secp256k1_many_samples():
    rng = random.Random(7)
    for _ in range(1000):
        w = rng.randrange(1, P)
        rec = walk(P, w, 590, 5, check=True)
        assert scale_check(P, w, rec[-1].after, 590)


def test_decode_exhaustive_65521():
    p = 65521
    T = t_max(p)
    for w in range(1, p):
        rec = walk(p, w, T, 5, check=True)
        assert scale_check(p, w, rec[-1].after, T)


@pytest.mark.slow
def test_exact_params_20_bits():
    p = 1048573                                   # maior primo < 2^20
    ep = exact_params(p, 5)
    assert ep["nonterminating"] == 0 and ep["T"] == t_max(p)
    W, V = ep["Wfg"], ep["Wv"]
    assert W[0] == 21 and V[0] == 2
    assert all(x >= y for x, y in zip(W, W[1:]))
    assert all(V[k] <= k + 2 for k in range(len(V)))
    assert ep["qubits_walk"] == 2 * ep["R"] + ep["K"] + ep["Wz"]


def test_decode_rejects_unreachable_state():
    with pytest.raises(ValueError):
        decode((0, 7, 3, 0, 1), 7, 5)       # nonswap com z' ≤ 0 e fv' = 0


# ---------------------------------------------------------------------------
# Decodificadores ANF
# ---------------------------------------------------------------------------
def test_mobius_is_involution():
    rng = random.Random(3)
    for nv in range(0, 9):
        tt = bytearray(rng.randrange(2) for _ in range(1 << nv))
        assert mobius(mobius(tt)) == tt


@pytest.mark.parametrize("p", [P, 5, 7, 251, 1021, 65521])
def test_anf_equals_direct_rule_all_inputs(p):
    """ANF (Möbius) == regra direta do Teorema A.6 em TODAS as entradas, j = 2..8."""
    for j in range(2, 9):
        for form in ("f", "gv"):
            mons = decoder_anf(p, j, form)
            tt = decoder_truth_table(p, j, form)
            assert anf_truth_table(mons, j, form) == tt
            # a tabela-verdade é a regra direta (indexação documentada)
            h = j - 1
            names = dm.decoder_variables(j, form)
            assert len(names) == 2 * h
            xs = range(len(tt)) if j <= 5 else random.Random(j).sample(range(len(tt)), 300)
            for x in xs:
                u = 1 | ((x & ((1 << h) - 1)) << 1)
                q = 1 | ((x >> h) << 1)
                assert tt[x] == decoder_rule(p, j, u, q, form)
                if j <= 6 or x % 7 == 0:
                    assert anf_eval(mons, u, q) == tt[x]
                    # bits acima de j−1 não importam
                    assert anf_eval(mons, u + (5 << j), q - (3 << j)) == tt[x]


def test_paper_equations_56_secp256k1():
    """Eqs. 56a–56d (p. 12 do artigo) e contagens de termos 3, 3, 11, 26, 79, 268, 1092."""
    for j in range(2, 6):
        for u in range(1, 1 << j, 2):
            for q in range(1, 1 << j, 2):
                assert paper_decoder_secp256k1(j, u, q) == decoder_rule(P, j, u, q, "f")
    counts = {j: anf_term_count(decoder_anf(P, j, "f")) for j in range(2, 9)}
    assert counts == {2: 3, 3: 3, 4: 11, 5: 26, 6: 79, 7: 268, 8: 1092}
    # formas explícitas: 56a/56b e o Corolário A.8 (b = gv'[1] ⊕ fv'[3])
    assert decoder_anf(P, 2, "f") == [(), (("f", 1),), (("q", 1),)]
    assert decoder_anf(P, 3, "f") == [(), (("f", 2),), (("q", 2),)]
    assert decoder_anf(P, 2, "gv") == [(("gv", 1),), (("q", 1),)]
    gv_counts = {j: anf_term_count(decoder_anf(P, j, "gv")) for j in range(2, 9)}
    assert gv_counts == {2: 2, 3: 2, 4: 8, 5: 22, 6: 74, 7: 266, 8: 1000}
    cost = dm.decoder_cost_proxy(P, 7)
    assert cost["nonconst_terms"] == 2 + 2 + 8 + 22 + 74


def test_gv_form_independent_of_p():
    for j in range(2, 7):
        assert decoder_anf(5, j, "gv") == decoder_anf(P, j, "gv") == decoder_anf(1021, j, "gv")


# ---------------------------------------------------------------------------
# Parâmetros exatos
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("p", SMALL_PRIMES)
@pytest.mark.parametrize("jstore", [0, 5])
def test_exact_params_coherent(p, jstore):
    ep = exact_params(p, jstore)
    T = ep["T"]
    assert T == t_max(p) and ep["nonterminating"] == 0
    assert len(ep["Wfg"]) == len(ep["Wv"]) == T + 1
    wfg = [0] * (T + 1)
    wv = [0] * (T + 1)
    zlo = zhi = 0
    K = 0
    kinds = {k: 0 for k in dm.KINDS}
    for w in range(1, p):
        rec = walk(p, w, T, jstore, check=False)
        states = [rec[0].before] + [r.after for r in rec]
        for k, st in enumerate(states):
            a, b = state_widths(st)
            assert a <= ep["Wfg"][k] and b <= ep["Wv"][k]   # larguras cobrem todos os estados
            wfg[k] = max(wfg[k], a)
            wv[k] = max(wv[k], b)
        lo, hi = dm.z_range([st[0] for st in states])
        zlo, zhi = min(zlo, lo), max(zhi, hi)
        n_st = sum(r.kind == "stored" for r in rec)
        K = max(K, n_st)
        for r in rec:
            kinds[r.kind] += 1
    assert wfg == ep["Wfg"] and wv == ep["Wv"]              # e são justas (máximos reais)
    assert ep["R"] == max(a + b for a, b in zip(wfg, wv))
    assert ep["K"] == K                                     # K = máximo real
    assert (ep["zlo"], ep["zhi"]) == (zlo, zhi)
    assert ep["Wz"] == range_width(zlo, zhi)
    assert ep["kind_counts"] == kinds
    assert ep["qubits_walk"] == 2 * ep["R"] + ep["K"] + ep["Wz"]
    if jstore <= 2:
        assert ep["kind_counts"]["decoded"] == 0
    assert sum(ep["push_hist"].values()) == p - 1
    json.dumps(ep)                                          # serializável
    # Wfg não cresce; cotas determinísticas
    assert all(x >= y for x, y in zip(wfg, wfg[1:]))
    assert all(wv[k] <= k + 2 for k in range(T + 1)) and wfg[0] == signed_width(p)


def test_exact_params_longer_T_and_errors():
    ep = exact_params(127, 5, T=t_max(127) + 6)
    assert ep["nonterminating"] == 0 and ep["T"] == t_max(127) + 6
    ep2 = exact_params(127, 5, T=t_max(127) - 2)
    assert ep2["nonterminating"] > 0
    with pytest.raises(ValueError):
        exact_params(1 << 20 | 1, 5)
    with pytest.raises(ValueError):
        exact_params(10, 5)


def test_exact_params_jstore_monotone():
    Ks = [exact_params(1021, js)["K"] for js in (0, 3, 5, 7, 9)]
    assert all(a >= b for a, b in zip(Ks, Ks[1:]))
    assert exact_params(1021, 0)["K"] == exact_params(1021, 2)["K"]


@pytest.mark.parametrize("p", [5, 13, 61, 509])
def test_scale_identity_fixed_T(p):
    """f·fv·2^{−T}·w ≡ 1 para todo w e vários T ≥ t_max (escala fixa, sem congelamento)."""
    for T in (t_max(p), t_max(p) + 1, t_max(p) + 9):
        for w in range(1, p):
            assert scale_check(p, w, final_state(p, w, T), T)


# ---------------------------------------------------------------------------
# Estatística e amostragem
# ---------------------------------------------------------------------------
def test_binomial_bounds():
    assert abs(dm.binom_upper(0, 100_000) - 2.9957e-5) < 1e-8
    assert dm.binom_lower(0, 1000) == 0.0
    stats = pytest.importorskip("scipy.stats")
    for k, n in [(1, 1000), (5, 10_000), (15, 500_000), (40, 1_000_000)]:
        assert abs(dm.binom_upper(k, n) - stats.beta.ppf(0.95, k + 1, n - k)) < 1e-9
        assert abs(dm.binom_lower(k, n) - stats.beta.ppf(0.05, k, n - k + 1)) < 1e-9
    assert dm.max_allowed_failures(500_000, 5e-5) == 16
    assert dm.max_allowed_failures(1000, 5e-5) == -1
    assert dm.max_allowed_failures(1000, 5e-3, criterion="point") == 5


def test_walk_profile_matches_walk():
    rng = random.Random(5)
    for p, T in [(1021, 30), (P, 540)]:
        for _ in range(5):
            w = rng.randrange(1, p)
            sfg, sv, zs, jd, ts = dm._walk_profile(p, w, T)
            rec = walk(p, w, T, 5, check=False)
            states = [rec[0].before] + [r.after for r in rec]
            assert [state_widths(st)[0] for st in states] == sfg
            assert [state_widths(st)[1] for st in states] == sv
            assert [st[0] for st in states] == zs
            assert list(jd) == [1 if r.kind == "swap" else (r.j or 0) for r in rec]
            assert ts == (stop_time(p, w) if stop_time(p, w) <= T else -1)


def test_summaries_failure_accounting():
    """Resumos em blocos == contas diretas caminhada a caminhada (falha de largura, pilha, z)."""
    np = pytest.importorskip("numpy")
    p, T, N, seed = 65521, 40, 300, 11
    ep = exact_params(p, 5, T=T)
    tight = (np.array(ep["Wfg"]), np.array(ep["Wv"]))
    narrow = (np.array(ep["Wfg"]) - 1, np.array(ep["Wv"]))
    summ = dm._summarize(p, N, seed, T, [T, T - 6], [3, 5], {T: [tight, narrow]}, chunk=128)
    rng = random.Random(seed)
    ws = [rng.randrange(1, p) for _ in range(N)]
    for i, w in enumerate(ws):
        rec = walk(p, w, T, 5, check=False)
        states = [rec[0].before] + [r.after for r in rec]
        wid = [state_widths(st) for st in states]
        bad_narrow = any(a > narrow[0][k] or b > narrow[1][k] for k, (a, b) in enumerate(wid))
        assert summ.wfail[T].shape == (N, 2)
        assert list(summ.wfail[T][i]) == [False, bad_narrow]
        if bad_narrow:
            k0 = next(k for k, (a, b) in enumerate(wid) if a > narrow[0][k] or b > narrow[1][k])
            assert summ.first_fail[T][i, 1] == k0
        for TT in (T, T - 6):
            lo, hi = dm.z_range([st[0] for st in states[:TT + 1]])
            assert (summ.zlo[TT][i], summ.zhi[TT][i]) == (lo, hi)
            for js in (3, 5):
                n_st = sum(1 for r in rec[:TT] if r.kind != "zpos" and (r.j or 0) >= max(js, 2)
                           and r.kind != "swap")
                assert summ.pushes[(TT, js)][i] == n_st
        st = stop_time(p, w)
        assert summ.tstop[i] == (st if st <= T else -1)


def test_summaries_more_than_32_layouts():
    """Regressão: a máscara uint32 perdia os layouts de índice ≥ 32 (contados como sem falha)."""
    np = pytest.importorskip("numpy")
    p, T, N = 65521, 36, 200
    ep = exact_params(p, 5, T=T)
    narrow = (np.array(ep["Wfg"]) - 3, np.array(ep["Wv"]))
    tight = (np.array(ep["Wfg"]), np.array(ep["Wv"]))
    lays = [narrow] * 39 + [tight]
    summ = dm._summarize(p, N, 1, T, [T], [5], {T: lays}, chunk=64)
    wf = summ.wfail[T]
    assert wf.shape == (N, 40) and wf.dtype == bool
    assert wf[:, 0].sum() == N                               # estreito: toda caminhada estoura
    for i in range(39):
        assert (wf[:, i] == wf[:, 0]).all()
        assert ((summ.first_fail[T][:, i] >= 0) == wf[:, i]).all()
    assert not wf[:, 39].any()                               # exato: nenhuma estoura
    # a seleção enxerga as 40 colunas (índice 39 é o único sem falha de largura)
    R_list = list(range(100, 140))
    c = dm._select(summ, T, 5, R_list, target=0.0, conf=0.95, criterion="point")
    assert c["layout_index"] == 39 and c["R"] == 139 and c["tune_failures"] == 0
    with pytest.raises(ValueError):
        dm._select(summ, T, 5, R_list[:-1], target=0.0, conf=0.95, criterion="point")


# ---------------------------------------------------------------------------
# Entradas individuais, ramo w = 0 e orçamento de qubits
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("p", [13, 61, 509, 1021])
def test_walk_failures_exact_layout_fits_every_w(p):
    """Parâmetros exatos cabem em TODO w ∈ [1, p) (por definição) e zero_substitute = 1."""
    ep = exact_params(p, 5)
    assert all(dm.walk_failures(p, w, ep) == [] for w in range(1, p))
    assert dm.zero_substitute(p, ep) == 1
    assert dm.zero_substitute(p, [ep, exact_params(p, 0)]) == 1
    with pytest.raises(ValueError):
        dm.walk_failures(p, 0, ep)


def test_walk_failures_each_mode():
    """Cada modo de falha dispara exatamente no limiar (contra um layout exato encolhido)."""
    p = 1021
    ep = exact_params(p, 3)
    T = ep["T"]
    prof = {w: dm._walk_profile(p, w, T) for w in range(1, p)}
    # pilha: o w que atinge K falha com K − 1
    wK = next(w for w in range(1, p) if sum(1 for j in prof[w][3] if j >= 3) == ep["K"])
    assert dm.walk_failures(p, wK, dict(ep, K=ep["K"] - 1)) == ["stack"]
    # z: o w que atinge zhi falha com Wz − 1 (se zhi define Wz)
    small_z = dict(ep, Wz=ep["Wz"] - 1)
    assert any("z" in dm.walk_failures(p, w, small_z) for w in range(1, p))
    # largura: diminuir Wfg no passo k_R pega quem a atinge
    k = ep["k_R"]
    W2 = list(ep["Wfg"])
    W2[k] -= 1
    hit = [w for w in range(1, p) if prof[w][0][k] == ep["Wfg"][k]]
    assert hit and all(dm.walk_failures(p, w, dict(ep, Wfg=W2)) == ["width"] for w in hit)
    # não terminação: T curto (layout truncado)
    Ts = T - 3
    short = dict(ep, T=Ts, Wfg=ep["Wfg"][:Ts + 1], Wv=ep["Wv"][:Ts + 1])
    nts = [w for w in range(1, p) if "nonterminating" in dm.walk_failures(p, w, short)]
    assert len(nts) == exact_params(p, 3, T=Ts)["nonterminating"] > 0
    # audit_inputs == walk_failures
    inputs = {str(w): w for w in range(1, p, 7)}
    aud = dm.audit_inputs(p, [ep, short, dict(ep, K=ep["K"] - 1)], inputs)
    for cfg, a in zip([ep, short, dict(ep, K=ep["K"] - 1)], aud):
        exp = [dm.walk_failures(p, w, cfg) for w in inputs.values()]
        assert a["N"] == len(inputs) and a["failures"] == sum(bool(e) for e in exp)
        for m in dm.FAILURE_MODES:
            assert a["by_mode"][m] == sum(m in e for e in exp)
    with pytest.raises(ValueError):
        dm.walk_failures(p, 5, dict(ep, Wv=ep["Wv"][:-1]))


def test_zero_substitute_search_and_errors():
    p = 65521
    ep = exact_params(p, 5)
    # layout em que w = 1 não cabe: pilha uma posição menor que os pushes de w = 1 (jstore 0)
    sfg, sv, zs, jd, ts = dm._walk_profile(p, 1, ep["T"])
    pushes_w1 = sum(1 for j in jd if j >= 2)
    assert pushes_w1 >= 1
    cfg = dict(ep, jstore=0, K=pushes_w1 - 1)
    assert "stack" in dm.walk_failures(p, 1, cfg)
    w = dm.zero_substitute(p, cfg, seed=4)
    assert w != 1 and dm.walk_failures(p, w, cfg) == []
    assert dm.zero_substitute(p, cfg, seed=4) == w                 # determinístico
    impossible = dict(ep, K=-1)                                    # nada cabe
    with pytest.raises(ValueError):
        dm.zero_substitute(p, impossible, max_tries=20)
    with pytest.raises(ValueError):
        dm.zero_substitute(p, [])


def test_structured_inputs_and_budget():
    ins = dm.structured_inputs(P, kmax=16)
    vals = list(ins.values())
    assert len(set(vals)) == len(vals) and all(1 <= v < P for v in vals)
    assert ins["1"] == 1 and ins["p-1"] == P - 1 and ins["1/2"] == (P + 1) // 2
    b = dm.walk_qubit_budget({"R": 292, "K": 32, "Wz": 7, "jstore": 7})
    assert b["registers"] == 623 and b["sign_extension"] == 4 and b["depth_flags"] == 5
    assert b["total_lower_bound"] == 623 + 4 + 2 + 2 + 5 + 1 + 1


def test_zero_branch_semantics_with_substitute():
    """Com w*: D(0, a) = a·w*⁻¹, M(0, λ) = λ·w*, M∘D = id (escala fixa 2^{−T})."""
    rng = random.Random(1)
    for p in (1021, 65521):
        T = t_max(p)
        for wstar in (1, 3, rng.randrange(2, p)):
            inv = scale_inverse(p, final_state(p, wstar, T), T)
            assert inv == pow(wstar, -1, p)
            for a in (0, 1, rng.randrange(p)):
                d = a * inv % p
                assert d * wstar % p == a


def test_sample_params_small_run():
    """Execução curta (3 × 1500 caminhadas de secp256k1, ≈ 3 s): estrutura e coerência."""
    res = dm.sample_params(P, 7, 533, N=1500, seed=99, target=1e-2, criterion="point")
    assert res["input_assumption"].startswith("w uniforme")
    wstar = res["zero_substitute"]
    assert wstar is not None and wstar != 1
    assert dm.walk_failures(P, wstar, res) == []
    assert dm.walk_failures(P, 1, res) != []                # w = 1 falha (baixa entropia)
    assert res["feasible"] and res["T"] == 533 and res["jstore"] == 7
    W, V = res["Wfg"], res["Wv"]
    assert len(W) == len(V) == 534
    assert res["R"] == res["R_check"] == max(a + b for a, b in zip(W, V))
    assert res["qubits_walk"] == 2 * res["R"] + res["K"] + res["Wz"]
    assert W[0] == 257 and V[0] == 2                       # estado inicial (p, w; 0, 1)
    assert all(V[k] <= k + 2 for k in range(534)) and max(W) <= 257
    for part in ("failure_test", "failure_tune"):
        comp = res[part]
        tot = comp["total"]
        assert tot["N"] == 1500
        assert tot["count"] <= sum(comp[c]["count"] for c in
                                   ("nonterminating", "width_overflow", "stack_overflow",
                                    "z_overflow"))
        assert tot["count"] >= max(comp[c]["count"] for c in comp)
        assert tot["lower"] <= tot["rate"] <= tot["upper"]
    assert res["failure_tune"]["total"]["count"] <= 15        # critério 'point' 1e-2·1500
    json.dumps(res)


# ---------------------------------------------------------------------------
# JSON gerado por scripts/divsteps_params.py
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not os.path.exists(JSON_PATH), reason="rode scripts/divsteps_params.py")
def test_params_json_consistent():
    d = json.load(open(JSON_PATH, encoding="utf-8"))
    c = d["chosen"]
    T = c["T"]
    W, V = c["Wfg"], c["Wv"]
    assert int(d["p"], 16) == P
    assert len(W) == len(V) == T + 1
    assert c["R"] == max(a + b for a, b in zip(W, V))
    assert c["qubits_walk"] == 2 * c["R"] + c["K"] + c["Wz"]
    assert W[0] == 257 and V[0] == 2
    assert all(V[k] <= k + 2 for k in range(T + 1)) and max(W) <= 257
    tot = c["failure_test"]["total"]
    assert tot["N"] == d["N"]["test"]
    assert c["meets_target_test_upper"] == (tot["upper"] <= d["criterio"]["target_per_walk"])
    feas = [a for a in d["alternatives"] if a.get("feasible")]
    assert c["qubits_walk"] == min(a["qubits_walk"] for a in feas)
    assert {(a["T"], a["jstore"]) for a in d["alternatives"]} >= {
        (T_, js) for T_ in (533, 545, 560, 590) for js in (5, 6, 7)}
    assert d["decoder_terms"]["f"] == {"2": 3, "3": 3, "4": 11, "5": 26, "6": 79, "7": 268,
                                       "8": 1092}
    assert c["qubit_budget"] == dm.walk_qubit_budget(c)


@pytest.mark.skipif(not os.path.exists(JSON_PATH), reason="rode scripts/divsteps_params.py")
def test_params_json_zero_substitute_and_assumption():
    """Regressão (revisão): w = 1 (truque X(w[0]) do ramo w = 0) falha deterministicamente nos
    layouts amostrados; o JSON documenta a hipótese de w uniforme e exporta w* conferido."""
    d = json.load(open(JSON_PATH, encoding="utf-8"))
    c = d["chosen"]
    assert "UNIFORME" in d["hipotese_entrada"]
    assert any("UNIFORME" in nota for nota in d["notas"])
    feas = [x for x in d["configs_full"] if x.get("feasible")]
    assert len(feas) == 12
    assert set(dm.walk_failures(P, 1, c)) >= {"width", "stack", "z"}
    # mecanismo (cabeçalho do módulo): w = 1 leva z a ±192 e empilha ≈ 200 decisões
    sfg, sv, zs1, jd, ts = dm._walk_profile(P, 1, c["T"])
    assert dm.z_range(zs1) == (-193, 192) and 0 < ts <= c["T"]
    assert sum(1 for j in jd if j >= max(c["jstore"], 2)) > 6 * c["K"]
    assert c["zero_substitute"]["walk_failures_w1_chosen"] == dm.walk_failures(P, 1, c)
    zs = c["zero_substitute"]
    wstar = int(zs["w_hex"], 16)
    assert 1 < wstar < P and zs["popcount"] == bin(wstar).count("1")
    assert sorted(map(tuple, zs["checked_configs"])) == sorted((x["T"], x["jstore"]) for x in feas)
    for x in feas:
        assert dm.walk_failures(P, wstar, x) == [], (x["T"], x["jstore"])
        assert dm.walk_failures(P, 1, x) != []
    assert dm.zero_substitute(P, feas) == wstar                   # reprodutível
    assert scale_inverse(P, final_state(P, wstar, c["T"]), c["T"]) == pow(wstar, -1, P)
    # auditoria de entradas estruturadas: todas falham em todas as configurações
    si = d["structured_inputs"]
    assert si["N"] == len(dm.structured_inputs(P, si["kmax"]))
    assert all(a["failures"] == a["N"] == si["N"] for a in si["por_config"])
    scan = d["low_entropy_scan"]
    assert scan["magnitude_bits"]["64"] == scan["N_each"] and scan["v2"]["40"] == scan["N_each"]
    assert scan["magnitude_bits"]["144"] == 0 and scan["v2"]["16"] == 0


def test_script_rapido_writes_outside_repo():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "divsteps_params_script", os.path.join(ROOT, "scripts", "divsteps_params.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not os.path.abspath(mod.OUT_RAPIDO).startswith(ROOT + os.sep)
    assert os.path.abspath(mod.OUT).startswith(os.path.join(ROOT, "resultados"))
