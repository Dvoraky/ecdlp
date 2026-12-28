# Especificação da implementação otimizada (`ecdlp_opt`)

Este documento é a **fonte de verdade** para todos os módulos. Leia-o inteiro antes de
escrever código. Python do projeto: o do venv do projeto (variável `PY` em `scripts/py`)
(Qiskit 2.3.1, qiskit-aer 0.17.2, pytest 9). **Não instale nem altere pacotes nesse venv.**
Rode testes com `PY -m pytest` a partir da raiz do projeto (esta pasta).

Comentários e docstrings em **português** (como o notebook original). Código limpo, tipado
de forma leve, sem dependências novas.

### Regras de memória (obrigatórias)

A máquina tem 32 GB compartilhados com o usuário; uma execução anterior foi morta por OOM.

* Todo Python/pytest roda via `scripts/py` (cgroup `ecdlp.slice`: teto **total** 12 GB,
  4 GB por processo, sem swap; threads limitadas). Ex.: `scripts/py -m pytest tests/...`.
  Código 137 = estourou o limite: reduza o problema, não aumente `MEM` acima de 4G.
* Um processo Python pesado por vez. Aer sempre com `max_parallel_threads=2,
  max_memory_mb=2048`; *statevector* só até ~22 qubits (acima disso, MPS).
* Não transpilar/decompor o circuito original para n ≥ 4.

## 0. Infraestrutura já pronta (não reescrever; pode estender com cuidado)

* `ecdlp_opt/core.py` — `RevBuilder` (grava portas `x, cx, ccx, swap, cswap, and_c, and_u`;
  `inverse_of(fn, ...)`, `record`, `extend_inverse`, `x_const`, `cx_const`, `copy`,
  `swap_regs`, `cswap_regs`, `to_qiskit(registers, pool, mode)`), `AncillaPool`
  (`get(k)`, `get1()`, `put(qs)`, `lend(qs)`, `reclaim(qs)`, `high_water`, `qubits`,
  `register()`), `mcx(b, controls, target, pool, ctrl_state=None, mbu=False)`.
* `ecdlp_opt/revsim.py` — `simulate(builder_or_ops_or_qc, qubits, inputs=[(reg, values)], batch)`
  → `SimResult.read(reg)`, `.read_bit(q)`, `.dirty_cases(qubits)`. Simulação bit-sliced:
  passe TODAS as entradas de uma vez (testes exaustivos).
* `ecdlp_opt/metrics.py` — `builder_metrics(builder, qubits)` → dict com `qubits, toffoli,
  toffoli_depth, depth, gates, gate_counts`; `circuit_toffoli_metrics(qc)`; `transpiled_metrics(qc)`.
* `ecdlp_opt/classical.py` — `Curve(a,b,p)` (O = (0,0), exige b≠0), `euclid_step`,
  `euclid_trace`, `euclid_max_iterations(q)`, `euclid_width_profile(q, L)`,
  `bezout_reconstruct`, `inplace_mul_reference`, `valid_garbage_words`,
  `shor_candidates`, `shor_recover`.
* `ecdlp_original.py` — código original do notebook (baseline, não modificar).

## 1. Convenções obrigatórias

1. Registrador = `list[Qubit]` little-endian. Valores modulares em `[0, q)`, `n = q.bit_length()`.
2. Todo bloco é uma função `f(b: RevBuilder, ..., pool: AncillaPool, ...)` que **só** emite
   portas primitivas via `b.x/cx/ccx/swap/cswap/and_c/and_u` ou chamando outros blocos.
   **Proibido** usar `.control()`, `QuantumCircuit.mcx`, `to_gate()` ou portas não-clássicas
   nesses blocos (foi isso que fez o código original explodir para 3,3 M portas).
3. Ancillas: obtenha com `pool.get(k)`, devolva **limpas** com `pool.put(...)` no fim do
   bloco (ordem LIFO ajuda o dimensionamento exato). Nunca guarde ancilla suja entre blocos.
4. Inverso de um bloco: `b.inverse_of(f, args...)` (lista de portas invertida; `and_c`↔`and_u`).
   Por isso, um bloco que use `and_c` deve descomputar com `and_u` **no mesmo bloco** ou o
   inverso inteiro continua válido (o par troca de papel).
5. Controle opcional: parâmetro `ctrl: Qubit | None`. Com `ctrl=0` o bloco deve ser a
   identidade **exata** (inclusive ancillas) para entradas válidas.
6. Constantes clássicas carregadas em registradores limpos via `x_const` (sem controle) ou
   `cx_const(ctrl, ...)` (controlado — custo Clifford, 0 Toffoli).
7. Cada função pública documenta: semântica, pré-condições, ancillas usadas e custo Toffoli
   esperado. Os testes conferem a contagem de Toffolis contra a fórmula documentada.

## 2. Aritmética (`ecdlp_opt/arith.py`)

Somadores CDKM (Cuccaro et al.) sem ancillas além de 1 carry; constantes carregadas por CX.
Custos-alvo para n bits (podem ser ligeiramente diferentes; documente o exato):

| função | semântica | Toffolis |
|---|---|---|
| `add(b, a, y, pool, cout=None)` | y ← y + a mod 2^n; `cout ^= carry` | 2n (+0 com cout via CX no topo) |
| `sub(b, a, y, pool, bout=None)` | y ← y − a mod 2^n; `bout ^= [y<a]` | 2n |
| `cadd(b, ctrl, a, y, pool, cout=None)` | y ← y + ctrl·a | 3n (+1 se cout) |
| `csub` | inverso de `cadd` | 3n |
| `lt(b, x, y, out, pool, ctrl=None)` | out ^= ctrl ∧ [x < y] | 2n (+1 se ctrl) |
| `lt_const(b, x, C, out, pool, ctrl=None)` | out ^= ctrl ∧ [x < C] | ≈2n |
| `add_const(b, C, y, pool, ctrl=None)` | y ← y + ctrl·C mod 2^len(y) | 2·len(y) (carregar C com cx_const) |
| `mod_add(b, x, y, q, pool, ctrl=None)` | y ← y + ctrl·x mod q (x,y∈[0,q)) exato | ≈8n (≈9n controlado) |
| `mod_sub` | inverso de `mod_add` | idem |
| `mod_add_const(b, C, y, q, pool, ctrl=None)` | y ← y + ctrl·C mod q | ≈6n |
| `mod_dbl(b, x, q, pool)` | x ← 2x mod q **no lugar** (shift via SWAPs) | ≈4n |
| `mod_halve` | inverso de `mod_dbl` | ≈4n |
| `mod_neg(b, x, q, pool, ctrl=None)` | x ← −ctrl·x mod q (0 ↦ 0) exato | O(n) |
| `mod_square_sub(b, y, acc, q, pool, ctrl=None)` | acc ← acc − ctrl·y² mod q, y preservado | ≈n·cmod_sub + 2(n−1)·dbl |
| `mod_mul_add(b, a, y, acc, q, pool, ctrl=None)` (opcional) | acc ← acc + ctrl·a·y mod q | O(n²) |
| `is_zero(b, reg, out, pool, ctrl=None)` | out ^= ctrl ∧ [reg == 0] | via `mcx` |

Detalhes obrigatórios:

* **CDKM**: MAJ(c,b,a)=CX(a→b),CX(a→c),CCX(c,b→a); UMA de 2 CNOTs. Soma controlada (3n):
  MAJ normais e UMA controlada: após CCX(c,b→a) faça CCX(ctrl,c→b), CX(a→b), CX(a→c).
  Confirme exaustivamente.
* **Comparador**: carry-out de (¬x + y) com carry-in 0 ⇒ [y > x]; com carry-in 1 ⇒ [y ≥ x].
  Saída controlada: CCX(ctrl, carry, out).
* **Redução modular exata (Alg. 9 de Schrottenloher com comparações completas)**:
  `mod_add`: (c)add com carry-out em `ay` (registrador n+1 bits y‖ay); `anc ← [y‖ay ≥ q]`
  (lt_const + X); se anc: y‖ay −= q (sub de constante carregada controlada por anc); por fim
  `anc ^= ctrl ∧ [y < x]` limpa anc. Deve funcionar inclusive quando x + y = q.
* **Duplicação modular exata (Alg. 6)**: estende com 1 ancilla como MSB, desloca (SWAPs) de
  forma que o valor seja 2x em n+1 bits **nas mesmas posições físicas de x + [a1]**;
  `anc ← [2x ≥ q]`; se anc subtrai q; `CX(x[0] → anc)` limpa anc (resultado ímpar ⇔ houve
  subtração); o MSB volta a 0 e é devolvido ao pool.
* **Negação modular controlada exata**: p.ex. T←0; T ← T − ctrl·x (mod_sub controlado);
  x ← x + T (mod_add); cswap(ctrl, x, T). Ou outra construção exata O(n).
* **mod_square_sub** (passo 10 do Alg. 1 do artigo novo): copie y em T (CX); para i=0..n−1:
  `t_i = T_i ∧ ctrl` (ancilla; se ctrl=None use T_i direto), acc ← acc − t_i·y_cur (mod_sub
  controlado), e se i<n−1: y ← 2y mod q; depois desfaça as n−1 duplicações (mod_halve) e
  descopie T. Deve ser identidade exata quando ctrl=0 (mesmo que y seja inválido — explique).
* **Variante portas-otimizada (opcional, só se sobrar tempo e sem quebrar nada)**: somador de
  Gidney (2018) com `and_c`/`and_u` usando n−1 ancillas limpas: n−1 Toffolis por soma. Exponha
  por parâmetro `adder='cdkm'|'gidney'` nas funções mod_*.

## 3. Garbage, lookup e utilidades (`ecdlp_opt/garbage.py`, `ecdlp_opt/lookup.py`)

* `compress3(b, bits6)`: in-place sobre 6 qubits `[b0_0, b01_0, b0_1, b01_1, b0_2, b01_2]`.
  Para as 27 palavras válidas (`classical.valid_garbage_words()`), após o bloco o qubit
  `bits6[5]` fica em |0> (pode ser reutilizado) e o mapa é injetivo. `decompress3` = inverso.
  Minimize Toffolis (o artigo reporta 5; aceitável até ~10). Pode usar busca computacional
  (BFS/SAT) para achar o circuito; documente o mapeamento.
* `lookup_xor(b, addr, table, targets, pool, ctrl=None)`: QROM. `addr`: registrador de w bits;
  `table`: lista de 2^w entradas; cada entrada é uma tupla de inteiros, um por registrador em
  `targets` (lista de registradores). Efeito: targets ^= table[addr] (se ctrl). Iteração unária
  (Babbush et al. 2018) com ≈2^w Toffolis (≤ 2·2^w aceitável). Para w=1 sem ctrl: só CX/X (0
  Toffoli). Auto-inverso (XOR).
* `is_nonzero_flag` / igualdade a constante: helpers com `mcx` e ctrl_state.

## 4. Multiplicação in-place (`ecdlp_opt/inplace_mul.py`) — Algs. 2–4 de Schrottenloher

`inplace_mul(b, x, y, q, pool, L=None, trim=True, compress=True) -> None`

Semântica **exata para todo x, y ∈ [0, q)**: y ← x·y mod q se x ≠ 0; y inalterado se x = 0;
x preservado; todas as ancillas limpas. O inverso (`b.inverse_of(inplace_mul, ...)`) faz
y ← y·x⁻¹ (x≠0). O resultado termina **nos mesmos qubits de y**.

Estrutura:
1. `z ← [x == 0]` (ancilla); `CX(z → x[0])` (x=0 vira 1 ⇒ multiplicar por 1).
2. **Euclides (Alg. 2)**: u ← q (`x_const` em registrador `u` de n qubits do pool); v = qubits
   de x. Para j = 0..L−1 (L = `euclid_max_iterations(q)` por padrão; W_j de
   `euclid_width_profile` se `trim`, senão n), operando em `u[:W_j]`, `v[:W_j]`:
   `CX(v[0] → g_b0)`; `lt(v, u, out=g_b01, ctrl=g_b0)` (b01 = b0 ∧ [u>v]);
   `cswap_regs(g_b01, u, v)`; `csub(g_b0, u, v)` (v ← v−u, nunca negativo);
   `v ← v/2` (v par: rotação cíclica à direita por SWAPs em `v[:W_j]`).
   Bits g alocados do pool; a cada 3 iterações completas, `compress3` e devolve o 6º qubit.
   Ao final u = 1, v = 0.
3. `X(u[0])` ⇒ u = 0. Registrador B := u (limpo). `pool.lend(x)` (x=v=0 está limpo) para
   servir de registrador de constantes da aritmética modular.
4. **Bézout (Alg. 3)**: (r, s) = (y, B). Para j = L−1..0: obtenha (b0_j, b01_j) (descomprima o
   grupo de 3 ao entrar nele, recomprima ao sair; precisa de 1 ancilla temporária);
   `mod_dbl(s)`; `mod_add(r → s, ctrl=b0_j)`; `cswap_regs(b01_j, r, s)`. Fim: r = 0, s = x·y.
5. `pool.reclaim(x)`; `swap_regs(y, B)` (resultado volta aos qubits de y; B = 0); `X(u[0])`.
6. Euclides inverso (`inverse_of` do passo 2) ⇒ v = x, u = q; `x_const(u, q)` ⇒ u = 0; devolve
   u e g ao pool.
7. `CX(z → x[0])`; descomputa z.

Qubits esperados: x(n) + y(n) + u(n) + G + O(1), G = 5⌊L/3⌋ + 2(L mod 3) (+1 temporário).
Toffolis ≈ 2·Σ_j(6W_j+1) + L·(Toffolis de mod_dbl + mod_add controlado + n) + O(n).

## 5. Adição de pontos janelada e controlada (`ecdlp_opt/point_add.py`) — Alg. 1 de Schrottenloher + casos excepcionais exatos

`window_point_add(b, addr, X, Y, points, curve, pool, L=None) -> None`

* `addr`: w qubits; `points[i]` = P_i (P_0 = O = (0,0)); `(X, Y)`: acumulador R (n qubits cada).
* Semântica **exata** para todo R ∈ ⟨P⟩ ∪ {O} e todo i: R ← R + P_i. Pré-condições: todos os
  P_i num subgrupo de ordem prima r ≥ 5; b ≠ 0.
* `c = [addr ≠ 0]` (para w=1, c = addr[0]; senão 1 ancilla via mcx).
* **Classificação** (ancillas `f0, f1, cg`): `cg ← c`; para cada caso k com tabela de comparação
  `In_k(P_i)` ∈ {O, P_i, −P_i, −2P_i} e código {00, 01, 10, 11}: `e ← c ∧ [R == In_k(P_i)]`
  (XOR da tabela em (X,Y) via lookup, `is_zero`, desfaz o XOR), `CX(e→cg)`, XOR do código em
  (f0,f1) controlado por e, descomputa e. Resultado: cg = c ∧ caso geral.
* **Caminho geral** (controlado por cg; quando cg=0 é identidade exata — argumente no código):
  a. lookup P_i em L (2n) com ctrl=cg; `mod_sub(Lx → X)`; `mod_sub(Ly → Y)`; unlookup.
  b. `inverse_of(inplace_mul, X, Y)` ⇒ Y = λ.
  c. lookup 3·x(P_i) mod q com ctrl=cg; `mod_add(L → X)`; unlookup.
  d. `mod_square_sub(Y, X, ctrl=cg)`.
  e. `inplace_mul(X, Y)` ⇒ Y = y3 + y1.
  f. `mod_neg(X, ctrl=cg)`.
  g. lookup P_i com ctrl=cg; `mod_sub(Ly → Y)`; `mod_add(Lx → X)`; unlookup.
* **Transições especiais**: para cada caso k: `t ← c ∧ ¬cg ∧ (f == código_k)` (mcx);
  `lookup_xor(addr, Out_k(P_i) ⊕ In_k(P_i), (X, Y), ctrl=t)`; descomputa t, com
  Out ∈ {P_i, 2P_i, O, −P_i} para In ∈ {O, P_i, −P_i, −2P_i}.
* **Descomputação das flags pela saída**: repita a classificação com as tabelas `Out_k(P_i)`
  (as saídas especiais são distintas entre si e nunca produzidas pelo caso geral); depois
  `CX(c → cg)`; descomputa c.
* Também exponha `controlled_point_add(b, ctrl, X, Y, Pconst, curve, pool)` = caso w = 1.

## 6. Shor (`ecdlp_opt/shor.py`) e simulação esparsa

* `build_shor_circuit(curve, P, Q, t=None, w=1)` → `QuantumCircuit` **dinâmico** semiclássico
  (Griffiths–Niu): w qubits de controle reciclados; para k (de P) e depois ℓ (de Q), janelas da
  mais significativa para a menos: `H^w`, adição janelada de `[i·2^{jw}]P` (ou Q), correções de
  fase condicionadas aos bits já medidos (`if_test`), `H`, medição, `reset`. t = bits de cada
  expoente (padrão n+1). Ordem dos bits medidos documentada; c, d são inteiros de t bits.
* `exact_distribution(curve, P, Q, t, w=1)`: probabilidade exata de cada (c, d) obtida pela
  permutação reversível simulada (revsim) sobre todas as 2^{2t} entradas + FFT 2D numpy; deve
  conferir que as ancillas terminam limpas para todas as entradas.
* `run_shor_aer(...)`: `AerSimulator(method='matrix_product_state')`, pós-processamento com
  `classical.shor_recover`, voto majoritário.
* Para testar o pipeline de Shor independentemente da curva, aceite um "somador de grupo"
  genérico (p.ex. o grupo aditivo Z_r com `mod_add_const`) com a mesma interface de adição
  janelada.

## 7. Testes (`tests/`)

pytest, exaustivos via `revsim` sempre que possível (todas as entradas válidas, n=3..5;
amostras aleatórias para n até ~10). Todo teste verifica também que **todas as ancillas
terminam em 0** e que a contagem de Toffolis bate com a fórmula. Marque testes lentos com
`@pytest.mark.slow`. Valide a equivalência revsim × Qiskit/Aer em blocos pequenos
(`qiskit.quantum_info.Operator` ou Aer statevector) para provar que o simulador e a exportação
`to_qiskit` concordam.
