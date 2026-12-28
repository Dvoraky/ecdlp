# SOTA atingido — inversão modular por divsteps na adição de pontos do ECDLP (secp256k1)

**Resultado:** adição de pontos **controlada** em secp256k1 (n = 256), com os casos excepcionais
tratados de forma exata, em **903 qubits** e **3 960 191 Toffolis**. A referência é o circuito de
divsteps de Gu et al. (arXiv:2610.22367, Tabela S3): 935 qubits e 4,0·10⁶ Toffolis numa adição
**não** controlada.

* **Qubits:** 32 a menos.
* **T·Q:** 3,58·10⁹, abaixo de qualquer valor compatível com a tabela deles (≥ 3,69·10⁹).
* **Toffolis:** 1,0% abaixo do valor nominal 4,0·10⁶. Como o artigo dá só dois algarismos
  significativos, isso é um empate técnico (ver §2).

O circuito foi validado por simulação clássica estrita, inclusive no simulador independente do
colega (`simulador_classico/simulador_classico.py`), e passou por uma revisão adversarial
independente (§5).

## 1. Números finais (secp256k1, n = 256, janela w = 1)

| Métrica | Valor |
|---|---|
| **Qubits de pico (Q)** | **903** (= 2n + 1 de controle + 390 ancillas) |
| **Portas Toffoli (T)** | **3 960 191** (ccx + cswap + `and_c`; `and_u` = 0, descomputação por medição) |
| **Razão T/Q** | **4 385,6** Toffolis por qubit |
| **Produto T·Q** | **3,576·10⁹** (Gu et al., divsteps: 3,7·10⁹; ≥ 3,69·10⁹ pelos algarismos da Tabela S3) |
| Profundidade Toffoli | 3 953 685 |
| Portas no total / profundidade total | 12 169 505 / 10 748 185 |
| Medições na base X (`mbu`), todas corrigidas por `zfix` | 1 578 = 2(T + n) |
| Falha por adição de pontos (união, entradas uniformes) | 1,14·10⁻⁴ (cota de 95 %: 1,51·10⁻⁴; orçamento: 2·10⁻⁴) |
| Plano da caminhada | T = 533 passos, jstore = 7, R = 292, pilha K = 32, Wz = 7 |
| Back-end aritmético | pseudo-Mersenne orçamentado (carry W = 58, comparação K = 27) |

Toffolis por categoria:

| Categoria | Toffolis | % |
|---|---|---|
| 4 caminhadas de divsteps (D.F, D.R, M.F, M.R) | 2 456 958 | 62,0 |
| 3 produtos escalados a·fv (fv dobrado, 256 termos) + dobra/desdobra | 618 304 | 15,6 |
| 3 multiplicações n×n (correção de fase de D ×2, T' de M ×1) | 600 597 | 15,2 |
| 3 × 533 metades modulares (escala 2^−T) | 91 143 | 2,3 |
| Quadrado λ² controlado | 183 572 | 4,6 |
| Demais (classificação, somas, mod_neg, truque w = 0) | 9 617 | 0,2 |

Metas do prompt: Q < 1000 e na faixa 843–935 ✔ (903); T entre ~4,0·10⁶ e 21·10⁶ ✔ (3,96·10⁶,
no limite inferior); todos os testes passando ✔; ancillas devolvidas limpas ✔.

## 2. Comparação com o estado da arte

| Trabalho | Qubits | Toffolis | T·Q |
|---|---|---|---|
| **Este trabalho, final (adição controlada)** | **903** | **3 960 191** | **3,58·10⁹** |
| Este trabalho, início do loop (iteração 0) | 903 | 4 554 430 | 4,11·10⁹ |
| Gu et al. 2026, divsteps com decodificação (SI II.1) | 935 | 4,0·10⁶ | 3,7·10⁹ |
| Gu et al. 2026, Euclides especializado (SI II.2) | 843 | 2,1·10⁷ | 1,77·10¹⁰ |
| Luo et al. (Euclides empacotado, via Gu et al.) | 838 | 7,0·10⁷ | 5,87·10¹⁰ |
| Schrottenloher 2026, otimizado em espaço | 1 192 | 2,39·10⁶ | 2,85·10⁹ |
| Schrottenloher 2026, otimizado em portas | 1 446 | 1,86·10⁶ | 2,70·10⁹ |
| Roetteler et al. 2017 (por adição controlada) | 2 330 | 2,46·10⁸ | 5,73·10¹¹ |

Contra o circuito de divsteps de Gu et al., que é a referência de mesma arquitetura:

* **32 qubits a menos (−3,4 %).** É robusto, e a comparação até favorece Gu: os 903 incluem o
  qubit de controle, e a nossa adição é controlada e trata exatamente os casos excepcionais
  (R = O, R = ±P, R = −2P).
* **T·Q de 3,576·10⁹.** Com Q = 935, o T = 4,0·10⁶ e o T·Q = 3,7·10⁹ da Tabela S3 (dois
  algarismos significativos) limitam o T de Gu ao intervalo [3 950 000; 4 010 695). O menor T·Q
  compatível é 3,69·10⁹, e o nosso fica pelo menos 3,2 % abaixo.
* **Toffolis: empate técnico.** Os nossos 3 960 191 estão 1,0 % abaixo do nominal, mas dentro
  desse intervalo, então a vitória em Toffolis não é estrita. Atenção: na tabela de iterações e
  em `medir_sota.py`, "domina Gu" usa o valor nominal.

A convenção de contagem é a mesma do artigo (eqs. 11–12): AND temporário = 1 Toffoli,
descomputação por medição = 0, cswap = 1.

Os circuitos de Schrottenloher têm T·Q menor, mas pagam 289 a 543 qubits a mais. O Euclides
especializado de Gu et al. tem 60 qubits a menos, mas custa 5,3× mais Toffolis.

## 3. A arquitetura matemática que dispensa o histórico

**Recorrência.** É a de *divsteps* de Bernstein–Yang na variante de meio-delta. O estado é
(z, f, g, fv, gv) e começa em (0, p, w, 0, 1). Cada passo tem duas decisões: b = g mod 2 e
s = b ∧ (z ≥ 0).

* s = 1: (−z, g, (g − f)/2, 2·gv, gv − fv)
* s = 0, b = 1: (z + 1, f, (g + f)/2, 2·fv, gv + fv)
* s = 0, b = 0: (z + 1, f, g/2, 2·fv, gv)

São T = 533 passos fixos, sem congelamento. Os invariantes f·gv − g·fv = p e fv·w ≡ 2^t·f (mod p)
dão w⁻¹ ≡ f·fv·2^−T.

**Por que quase nada precisa ser guardado** (Teorema A.6 de Gu et al.): toda decisão pode ser
recalculada a partir do estado JÁ ATUALIZADO.

* Troca: s = 1 ⇔ fv' ≡ 2 (mod 4). Em toda troca, b = 1.
* Contador positivo: s = 0 com z' ≥ 1 implica b = 0.
* Decisão ambígua (não troca com contador negativo), com profundidade j = v2(fv') e
  q = fv'/2^j: b = bit_{j−1}(gv'·q⁻¹ mod 2^j). É uma função booleana de 2(j − 1) bits do estado.

No passo direto, b é apagado por **medição na base X** (MBU, 0 Toffoli) e deixa uma fase
pendente. O passo reverso RECALCULA b pelos testes acima e aplica a correção de fase (`zfix`).
Só as decisões ambíguas de profundidade j ≥ jstore = 7 vão para uma pilha. Elas são raras (média
de 5,3 por caminhada), então a pilha tem K = 32 qubits. Para comparar: guardar todas as decisões
ambíguas exigiria 198 qubits, e Gu et al. usam 60. O resto do "histórico" vive no próprio estado
aritmético.

**Decodificadores baratos (novidade deste loop).** A regra de profundidade j é avaliada na forma
'gv', que não depende de p, depois de uma **mudança de base linear** das variáveis.

* A mudança de base é feita por CNOTs no lugar e desfeita no fim, a custo zero em Toffolis.
* A base foi escolhida por busca local para minimizar 1 Toffoli pela parte linear inteira mais
  os nós da trie da parte não linear.
* Custo por passo reverso para j = 2..6: **1, 1, 3, 5, 11 Toffolis**, total 21. Antes eram 2, 2,
  8, 22 e 74 (≈ 108).
* Para j = 7 o custo seria 35, o que viabiliza jstore = 8 numa variante de menos qubits.

**Blocos de inversão.**

* **D:** |w⟩|a⟩ → |w⟩|a·w⁻¹⟩. Caminhada direta; produto a·fv·(−1)^σ·2^−T no espaço liberado;
  MBU do numerador; caminhada reversa; correção de fase por T' = λ·w.
* **M:** |e⟩|λ⟩ → |e⟩|λ·e⟩. Calcula T' = λ·e e faz MBU de λ. A fase pendente é corrigida
  recalculando λ = T'·e⁻¹ com uma caminhada.
* f, g, fv e gv vivem em dois registradores empacotados (RA = [g | fv], RB = [f | gv]), com
  larguras fixadas por passo.
* A adição de pontos usa D para formar a inclinação λ e M para apagá-la: 4 caminhadas no total.

### O que mudou nas 6 iterações

1. **Somador controlado híbrido.**
   * Nos L bits baixos, os carries da soma *sem controle* vão para L ancillas por `and_c` e
     são descomputados por `and_u` (medição, 0 Toffoli). O bit de soma vira
     y_i ⊕ ctrl·(a_i ⊕ c_i), com 1 CCX.
   * Nos bits altos, CDKM com carry-in c_L.
   * Custo: **3m − L Toffolis com L ancillas** (CDKM puro: 3m).
   * L sai das ancillas livres sob o pico *simples* do bloco, então o pico não muda: 131 nas
     multiplicações n×n, 57 no produto escalado, 256 no quadrado e ≥ 17 por passo na caminhada.
2. **O mesmo somador no núcleo de cada passo da caminhada**, com L_k calculado passo a passo.
3. **Produto escalado por Horner LSB-first (estilo Montgomery).** O passo é
   acc ← (acc ± t_i·y)/2, e as T metades da escala 2^−T substituem as m − 1 dobras.
4. **Dobra de fv.** Como fv = H·2²⁵⁶ + L ≡ L + H·c (mod p), com c = 2³² + 977, L recebe H·c em
   7 somas de Gidney (janelas de 64 bits, falha ≈ 2⁻⁶⁴) antes do produto. O produto passa a ter
   256 termos sem sinal em vez de 290, e fv é restaurado depois.
5. **Larguras por passo justas.** Margem de 3 bits sobre o máximo do ajuste: Σ larguras cai de
   155 074 para 152 812. Com o item 1, cada bit a menos poupa ≈ 8 Toffolis por passo.
6. **Decodificadores por mudança de base** (descritos acima).

## 4. Loop de busca: iterações, tempo e comprovação

| Iteração | Mudança | Qubits | Toffolis | ΔT | T·Q | Validação n = 256 |
|---|---|---|---|---|---|---|
| 0 | estado inicial | 903 | 4 554 430 | — | 4,11·10⁹ | 27/27 |
| 1 | somador híbrido (n×n, produto, quadrado) | 903 | 4 338 696 | −215 734 | 3,92·10⁹ | 27/27; 95/95 + 95/95 |
| 2 | somador híbrido no núcleo da caminhada | 903 | 4 262 380 | −76 316 | 3,85·10⁹ | 27/27 |
| 3 | produto escalado LSB-first | 903 | 4 212 961 | −49 419 | 3,80·10⁹ | 27/27 |
| 4 | dobra de fv | 903 | 4 136 147 | −76 814 | 3,73·10⁹ | 37/37 |
| 5 | larguras por passo justas (margem 3) | 903 | 4 064 411 | −71 736 | 3,67·10⁹ | 47/47 |
| 6 | decodificadores por mudança de base | **903** | **3 960 191** | −104 220 | **3,58·10⁹** | 47/47; 95/95 + 95/95 |

Em todas as iterações a contagem medida porta a porta (`CountingBuilder`) bateu exatamente com
a fórmula de custo (`scripts/medir_sota.py` aborta se não bater). O pool terminou limpo e a
simulação bit-sliced estrita (`StreamSimBuilder`) conferiu `and_c`/`and_u` e todos os pares
mbu/zfix.

**Tempo e esforço.**

* Relógio total: 7 h 06 (16:43 → 23:49 de 17/11/2026), incluindo ~4 h de pausa forçada por
  limite de uso. Tempo ativo: ≈ 3 h.
* **6 iterações de otimização** mescladas, cada uma com implementação, testes, medição e commit
  (`git log` do repositório de trabalho).
* **Iteração 7, avaliada e não adotada em secp256k1:** capacidade da pilha por passo.
  * É exata e foi incorporada nos planos exaustivos dos primos pequenos. Em secp256k1 fica
    disponível como opção `--stack-margin` de `divsteps_params.py`.
  * Com margem 3, deu 87 falhas por 500 mil caminhadas, muito acima do alvo. Com margem 9 dá
    −10 148 Toffolis e +2·10⁻⁶ de falha por caminhada: ganho de 0,3 %, que não compensa.
* **Revisão adversarial** com 3 agentes independentes (§5): 1 correção aplicada.
* 1 rodada paralela inicial de 5 agentes, interrompida pelo limite de uso. Dela foi aproveitado
  o somador híbrido.
* Experimentos de apoio:
  * 2 avaliações de margens de largura com 1,2 M caminhadas amostradas cada;
  * 1 regeneração do plano de parâmetros com 1,2 M caminhadas;
  * buscas da mudança de base dos decodificadores (≈ 30 000 avaliações);
  * 9 medições completas em n = 256.

## 5. Validação final (no diretório do projeto)

* `pytest -m "not slow"`: **1710 passaram**, incluindo os 316 testes do simulador do colega e
  54 testes novos (exaustivos nos primos pequenos). Os testes lentos de divsteps, inclusive a
  simulação de secp256k1, também passaram.
* `scripts/run_teste_oraculo_classico.py` (teste estritamente booleano, com motor bit-sliced
  independente e testes de mutação): **90 configurações, 10 272 entradas clássicas, 0 falhas**.
  Ancillas limpas, chaves mbu/zfix fechadas e mutações detectadas.
* `scripts/run_teste_novo_simulador.py` (o **`SimuladorClassico` do colega**, com exportação de
  certificação):

  | Instância | Corretos |
  |---|---|
  | p = 5 | 10/10 |
  | p = 13 | 38/38 |
  | p = 251 | 32/32 |
  | p = 1021 | 32/32 |
  | **secp256k1, n = 256** (12 171 083 portas com as medidas de certificação, 53 s, 1,8 GB) | **4/4** |
  | streaming bit-sliced, n = 256 | 4/4 e 64/64 |

* `scripts/novo_sota.py`: validação em n = 256 com 95/95 (aritmética orçamentada) e 95/95
  (aritmética exata), cobrindo pontos aleatórios, controle = 0 e todos os casos excepcionais. O
  controle negativo detectou exatamente as entradas estruturadas que o modelo prevê como falha.

**Revisão adversarial independente.** Foram 3 agentes, com lentes de exatidão, de contagem de
recursos e de orçamento de falha. Cada achado precisava vir com uma reprodução.

* **Exatidão:** nenhum defeito nos caminhos exatos. Foram ~15 mil configurações:
  * D, M, M∘D e D∘M exaustivos em 29 primos × 9 valores de jstore × 2 back-ends;
  * a adição de pontos completa em 6 curvas;
  * o somador híbrido para todo L e o Horner LSB-first exaustivo (12 096 casos);
  * os decodificadores contra a regra do Teorema A.6 para j = 2..9 e 13 primos, inclusive na
    fronteira de saturação.
* **Recursos:** 903 qubits e 3 960 191 Toffolis reproduzidos por instrumentação independente:
  * nenhum qubit fora do pool;
  * as portas são só x, cx, ccx, swap, cswap, and_c, and_u, mbu e zfix;
  * os orçamentos "auto" nunca sobem o pico.
* **Falha:** a união foi reproduzida, e uma amostra NOVA de 1 milhão de caminhadas deu
  4,3·10⁻⁵ por caminhada (declarado: 4,2·10⁻⁵).
* **Achado corrigido** (regressão menor, só em entradas estruturadas no modo orçamentado):
  * No Horner LSB-first, o offset K do `zero_safe` (que tem 160 bits 1 seguidos) ficava no
    acumulador durante as metades finais. Com isso, M(X = 0 → w*, λ pequeno) passou a falhar
    em silêncio.
  * Correção: o offset agora sai antes dessas metades, sem custo extra. O comportamento voltou
    a ser idêntico ao da base: λ = 1, 2, 3, 5, 7 e 12345 passam, e λ ≡ −pequeno falha antes e
    depois, uma limitação já documentada da comparação truncada.
  * Ganhou teste de regressão em n = 256.
* **Achado incorporado:** a comparação de Toffolis com Gu et al. agora considera os dois
  algarismos significativos do artigo (§2). As docstrings foram atualizadas.

## 6. Orçamento de falha (por adição de pontos, união)

| Componente | Taxa | Cota de 95 % |
|---|---|---|
| Caminhadas: não termina em T | 3,6·10⁻⁵ | 6,3·10⁻⁵ |
| Caminhadas: estouro de largura | 5,6·10⁻⁵ | 8,8·10⁻⁵ |
| Caminhadas: estouro da pilha | 1,2·10⁻⁵ | 3,1·10⁻⁵ |
| Caminhadas: estouro de z | 0 | 1,2·10⁻⁵ |
| Caminhadas (união, 2 inversões) | 8,4·10⁻⁵ | 1,21·10⁻⁴ |
| Aritmética truncada (carry/comparação; dobra 2⁻⁶⁴) | 3,0·10⁻⁵ | — |
| **Total** | **1,14·10⁻⁴** | **1,51·10⁻⁴** ≤ 2·10⁻⁴ ✔ |

As taxas valem para entradas uniformes, como na Tabela S4 de Gu et al. Entradas de baixa
entropia falham de forma determinística em todos os layouts; o ramo w = 0 usa a constante w*
conferida.

## 7. Como reproduzir

```bash
scripts/setup_slice.sh                                        # limite de memória (após reboot)
MEM=3G scripts/py scripts/medir_sota.py --validar 32 --ctrl0 8   # números + validação (~40 s)
MEM=3G scripts/py scripts/novo_sota.py                         # resultados/novo_sota.json (~2,5 min)
MEM=3G scripts/py -m pytest -m "not slow"                      # 1710 testes (~2,5 min)
python scripts/run_teste_oraculo_classico.py                   # oráculo clássico estrito
python scripts/run_teste_novo_simulador.py --so pa:secp256k1:divsteps   # simulador do colega
```

Arquivos alterados:

* `ecdlp_opt/divsteps.py`: somador híbrido do núcleo, dobra, produto LSB-first, decodificadores
  por mudança de base, fórmulas de custo e qubits.
* `ecdlp_opt/modbackend.py`: `spare`, `mod_mul_scaled_signed`, `fold_constant`.
* `ecdlp_opt/sparse_arith.py`: `cadd_hybrid`.
* `ecdlp_opt/point_add.py`: `_square_spare`.
* `resultados/divsteps_params_secp256k1.json` (margem 3) e `resultados/novo_sota.json`.
* `scripts/medir_sota.py` (novo) e `scripts/novo_sota.py`.
* `tests/test_cadd_hybrid.py` (novo), `tests/test_divsteps.py`, `tests/test_modbackend.py` e
  `tests/test_novo_sota.py`.
* `docs/DIVSTEPS.md` (§9).
