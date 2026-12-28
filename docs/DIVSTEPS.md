# Especificação: inversão modular por *divsteps* com decodificação de ramo (`ecdlp_opt`)

Fonte: Gu, Kemeny, Yelin, Lukin, *Discovering state-of-the-art quantum circuits with large
language models*, arXiv:2610.22367v1 — seção "Reversible modular inversion" (pp. 4–6),
SI II.1 "Divsteps" (pp. 27–30 do PDF), Tabelas S3/S4 e Apêndice A (pp. 44–46).
Texto extraído: `.../scratchpad/sota.txt`
(páginas separadas em `.../scratchpad/sota_pages/p<N>.txt`).

Leia também `docs/ARQUITETURA.md` (convenções, **regras de memória**, `scripts/py`).
Objetivo: adição de pontos para secp256k1 (n = 256) com **< 1000 qubits** (meta 843–935),
mantendo **exatidão total** nos testes clássicos exaustivos de n pequeno
(`run_teste_oraculo_classico.py`, testes pytest).

## 1. Recorrência e fatos provados (Apêndice A)

Estado (z, f, g, fv, gv), início (0, p, w, 0, 1), w ∈ [1, p):

* s = 1 (troca) se z ≥ 0 e g ímpar: (−z, g, (g−f)/2, 2gv, gv−fv)
* s = 0, b = 1 (g ímpar, z < 0):       (z+1, f, (g+f)/2, 2fv, gv+fv)
* s = 0, b = 0 (g par):                 (z+1, f, g/2, 2fv, gv)

Invariantes: f·gv − g·fv = p; f, gv ímpares; fv par; fv·w ≡ 2^t f (mod p) após t passos.
Recuperação de (s, b) a partir do estado ATUALIZADO (z', f', g', fv', gv'):

1. s = 1 ⇔ fv' ≡ 2 (mod 4) ⇔ bit 1 de fv' (bit 0 é sempre 0); s = 1 ⇒ b = 1.
2. s = 0 e z' ≥ 1 ⇒ b = 0.
3. Caso contrário (*nonswap com contador negativo*, "ambíguo"): j = v2(fv') ≥ 2,
   q = fv'/2^j (ímpar), b = bit_{j−1}( gv'·q⁻¹ mod 2^j ) = bit_{j−1}( p·(f'q)⁻¹ mod 2^j ).
   É função booleana de f'[1..j−1] e q[1..j−1] (q[i] = fv'[j+i]); bits além da largura do
   campo valem o bit de sinal (complemento de dois).

## 2. Simplificação adotada: **sem congelamento** (validada)

O artigo congela a caminhada em g = 0 (flag + registrador de índice + testes g = 0 + escala
2^t variável). Aqui **não congelamos**: após g = 0 os passos seguem a regra (6c) (g par:
z+1, fv dobra). O Teorema A.6 vale para todo *nonswap* com contador negativo, inclusive o
passo terminal (b = 1) e os pós-terminais (b = 0); portanto TODAS as decisões continuam
recuperáveis pelas regras 1–3 (protótipo: exaustivo para p = 5…65521 e 2.000 caminhadas
aleatórias de secp256k1 — `.../scratchpad/divsteps/proto.py`). Consequências:

* T passos fixos, escala fixa: f·fv ≡ 2^T·w⁻¹ (mod p) ⇒ correção por T *halvings*
  modulares incondicionais (ou equivalente).
* Sem flag/índice/testes de zero. Custos: z cresce até ~T − t (largura de z), passos
  pós-terminais com z' ≤ 0 podem empilhar decisões (≤ 5 extra observado), e fv continua
  dobrando (largura dos campos — ver §4).
* Exato (n pequeno): T = t_max(p) exaustivo. Orçamentado (n = 256): T escolhido com
  P(t_stop > T) estimado por amostragem (ex.: 533 → ~10⁻⁵; 590 → 0 pelo limite de Wuille).

## 3. Circuito de um passo (registradores empacotados, *relabeling*)

Dois registradores lógicos com o MESMO layout por passo k: RA = [campo g | campo fv],
RB = [campo f | campo gv]; larguras Wfg(k) (f e g, com sinal) e Wv(k) (fv e gv, com sinal).
RA começa nos qubits de X (w) + qubits extras do pool; RB vem do pool (f = p, gv = 1).
Campos são listas Python de qubits (complemento de dois); estender = CX do bit de sinal num
qubit novo; encolher = CX do novo topo no topo antigo (redundante) e devolver o qubit.

**Passo direto (F)**, a partir do layout do passo k:

1. b ← g[0] (CX num qubit novo); s ← b ∧ (z ≥ 0) (bit de sinal de z negado).
2. Núcleo reversível U_k (controlado por s, b):
   cswap(s; RA, RB) inteiro (troca f↔g e fv↔gv); CX(s → bits de z) (z ← ¬z = −z−1);
   CX(s → campo g); CX(s → campo gv); estender g, f, gv, fv em 1 bit de sinal;
   g ← g + b·f + s (soma controlada com *carry-in* s); gv ← gv + b·fv + s;
   halving de g e doubling de fv num só *relabel* (o LSB de g, que vale 0, vira o novo LSB
   de fv); z ← z + 1; ajustar larguras para o layout do passo k+1.
   (Verifique: com s = 1 isto dá exatamente (−z, g, (g−f)/2, 2gv, gv−fv).)
3. b ← b ⊕ s; s ← s ⊕ fv'[1] (zera s). Agora b = amb ∧ b_original.
4. cond ← amb ∧ (fv'[1..jstore−1] = 0); push controlado de b na pilha (registrador de
   deslocamento de K qubits: K cswaps); descomputa cond e amb.
5. `mbu(b, chave_k)`: medição na base X + reset (0 Toffoli); fase pendente.

**Passo reverso (R)**, no estado atualizado do passo k (ordem k = T−1 … 0):
s ← fv'[1]; calcula amb, cond, flags de profundidade j (2 ≤ j < jstore) e e_j = amb ∧ ¬cond ∧
flag_j; b ← pop controlado por cond; d ← ⊕_j e_j ∧ regra_j(f', q) (ANF sintetizada para o p
dado; para secp256k1 confira com as Eqs. 56a–56d); `zfix(d, chave_k)`; b ← b ⊕ d ⊕ s;
descomputa temporários; aplica U_k⁻¹; limpa s com s ⊕= b ∧ (z ≥ 0) e depois b com CX(g[0]).

Pilha: tamanho K = máximo exaustivo de *pushes* (exato) ou quantil amostrado (orçamentado;
estouro = falha). jstore é parâmetro (padrão 5; 0 = armazena todas as ambíguas).

## 4. Larguras por passo

Exato: Wfg(k), Wv(k) = máximos exaustivos sobre w ∈ [1, p) (com sinal, incluindo
pós-terminação até T). Orçamentado: quantis amostrados por passo com margem; registrador
lógico R = max_k(Wfg(k) + Wv(k)) (+1 transitório). Medido (n = 256, máximos em 1.500
amostras, layout simétrico): R = 293 (T = 533), 317 (T = 560), 346 (T = 590). Ajustar por
quantis para aproximar 256–275 (falha estimada e reportada).

## 5. Blocos de alto nível (qubits de pico ≈ 2R + n + K + O(log n))

**D (divisão in-place)** |w⟩|a⟩ → |w⟩|a·w⁻¹⟩ (w = 0 ⇒ identidade via truque z = [w==0]):
F(w); σ ← sinal de f; zera RB (f = ±1, gv = ±p, padrões controlados por σ);
acc ← a·fv (Horner sobre os bits com sinal de fv) no espaço liberado; se σ: acc ← −acc;
acc ← acc·2^{−T} (T halvings); `mbu` em cada bit de a (Y) com chaves; Y passa a ser acc
(relabel); restaura RB a partir de σ; limpa σ; R; zera as constantes de RB;
correção de fase: T' ← λ·w, `zfix` bit a bit, descomputa T'.

**M (multiplicação in-place)** |e⟩|λ⟩ → |e⟩|λ·e⟩ (e = 0 ⇒ identidade):
T' ← λ·e; `mbu` nos bits de λ; Y passa a ser T'; F(e); σ; zera RB;
acc ← Y·fv (·(−1)^σ ·2^{−T}) = λ; `zfix` bit a bit em acc; desfaz acc (inverso exato);
restaura RB; R.

Na adição de pontos (modo `inversion='divsteps'`): passo b = D, passo e = M (não
`inverse_of`). Com cg = 0, M∘D = identidade (X inalterado entre eles). Cargas de
coordenadas (lookups) uma de cada vez em registrador de n qubits (não 2n).

## 6. Novas primitivas (core/revsim/metrics/export)

* `mbu:<chave>` (1 qubit): mede na base X e reseta. Modelo clássico: registra o valor por
  caso sob a chave e zera o qubit. 0 Toffoli; conta 1 medição.
* `zfix:<chave>` (1 qubit): Z condicionado ao resultado. Modelo: exige que o valor atual
  do qubit seja igual ao registrado (em TODOS os casos); estado inalterado. Cada chave deve
  ser usada por exatamente um mbu e um zfix (conferido ao fim).
* `inverse_of` de bloco com mbu/zfix ⇒ erro explícito.
* `to_qiskit(mode='dynamic')`: mbu → H, measure, if(c) X; zfix → if(c) Z.
  `mode='unitary'` com mbu/zfix ⇒ erro.
* Construtores *streaming*: contagem (Toffolis, profundidade Toffoli, profundidade,
  qubits, medições) e simulação bit-sliced com conferência de and_c/and_u/mbu/zfix,
  sem guardar a lista de portas (n = 256).

## 7. Aritmética para n = 256 (secp256k1, p = 2^256 − c, c = 2^32 + 977)

Back-end de aritmética modular selecionável: `generic` (arith existente, exato) e `sparse`
(pseudo-Mersenne: reduções somam c nos bits baixos; poucos ancillas). Modo exato (carry
completo) testável em primos pseudo-Mersenne pequenos; modo orçamentado (carry truncado em
~58 bits, comparação nos ~27 bits mais significativos, como no artigo) com taxa de falha
medida.

## 8. Falha orçamentada (n = 256)

Como no artigo (Tabela S4): orçamento ≲ 2·10⁻⁴ por adição de pontos (união de não
terminação até T, estouro de largura, estouro da pilha, estouro de z, truncamentos de
carry/comparação). Estimar por amostragem clássica e validar com simulação streaming do
circuito completo em entradas aleatórias.

## 9. Otimizações do loop SOTA (17/11/2026; ver `SOTA_ATINGIDO.md`)

Ponto de partida: 903 qubits, 4 554 430 Toffolis.  Resultado: **903 qubits, 3 960 191
Toffolis** (secp256k1, adição controlada, falha por adição ≤ 1,51·10⁻⁴ com cota de 95 %).
Cada item foi uma iteração (implementar → testes exaustivos → medir com
`scripts/medir_sota.py` → validar por simulação em n = 256).

1. **Somador controlado híbrido** (`sparse_arith.cadd_hybrid`, `divsteps._cadd_cin_sext` com
   `tmp`): nos L bits baixos, os carries da soma SEM controle a + y (+ cin) vão para L ancillas
   (1 `and_c` por bit, descomputados por `and_u` a 0 Toffoli) e o bit de soma é
   y_i ^= ctrl·(a_i ⊕ c_i) (1 CCX); acima, CDKM com *carry-in* c_L.  Custo 3m − L (+2 na
   caminhada) com L ancillas.  L vem das ancillas livres sob o pico SIMPLES do bloco
   (`_plain_peak`): multiplicações n×n L = 131, produto escalado L = 57 (as ancillas da dobra
   de W bits estão livres durante a soma), quadrado L = n (`point_add._square_spare`), núcleo
   da caminhada L_k ≥ 17 por passo (`_walk_lows`).  O pico não muda.
2. **Produto escalado LSB-first** (`ModBackend.mod_mul_scaled_signed`): acc ← (acc ± t_i·y)/2
   para i = 0..m−1 e depois T − m metades: as T metades fazem o papel das m − 1 dobras do Horner
   MSB-first.  `zero_safe`: offset inicial K·2^T (X/CX), removido no fim.
3. **Dobra de fv** (`fold_spec`, `_fold`): fv = H·2^n + L ≡ L + H·c (mod p), feita in-place em
   L por 7 somas de Gidney (bits de c = 2^32 + 977) em janelas de 64 bits (falha ≈ 2^−64 por
   soma) ANTES de alocar acc; o produto passa a ter n = 256 termos sem sinal em vez de
   Wv(T) = 290; a desdobra (inverso exato) restaura fv para a caminhada reversa.
4. **Larguras por passo justas**: `divsteps_params.py --margin 3 --target 7e-5` (cada campo
   limitado ao máximo do ajuste + 3 bits): Σ larguras 155 074 → 152 812; com o item 1 cada bit a
   menos poupa ≈ 8 Toffolis por passo (4 no núcleo + 2·2 a mais de L_k).
5. **Decodificadores por mudança de base** (`GV_BASIS_OPS`, `basis_program`): na forma 'gv'
   (independente de p) uma transformação linear inversível das variáveis, feita por CX no
   lugar e desfeita no fim (0 Toffoli), é escolhida por busca local para minimizar
   [parte linear ≠ ∅] + nós da trie da parte NÃO linear; a parte linear vira um único CCX.
   Custo por passo reverso para j = 2..7: 1, 1, 3, 5, 11, 35 (trie direta: 2, 2, 8, 22, 74,
   ≈ 270).  Com saturação (campos estreitos) volta-se à trie direta.

Validação: 1710 testes rápidos + testes lentos de divsteps; `run_teste_oraculo_classico.py`
(90 configurações, 10 272 entradas, 0 falhas); `SimuladorClassico` do colega com certificação
mbu/zfix em secp256k1 (4/4) e nas curvas pequenas; `novo_sota.py` (95/95 orçamentada e 95/95
exata em n = 256).

6. (Avaliado, não adotado em secp256k1) **Capacidade da pilha por passo** (`DivstepsPlan.Kcap`,
   `divsteps_params.py --stack-margin`): o *push*/*pop* do passo k desloca só Kcap[k] posições.
   Exata nos planos exaustivos (máximo enumerado).  Amostrada em secp256k1 os empilhamentos vêm
   em rajadas: margem 3 sobre o máximo do ajuste → 87 falhas/500 mil; margem 9 → −10 148
   Toffolis com +2·10⁻⁶ de falha por caminhada — não compensa.
