# Comprovante — teste clássico (booleano) do oráculo ECDLP

Gerado por `run_teste_oraculo_classico.py` em 2026-11-17 23:41:46 (Python 3.14.9, Linux).

## Resultado

**APROVADO** — 90 configurações de oráculo (30 no modo `divsteps`), **10.272 entradas clássicas** (estados da base computacional) validadas pelo `revsim` bit-sliced, 503.080.986 avaliações porta × caso, 0 falhas; 1.292 pares `mbu`/`zfix` conferidos (todas as chaves fechadas com o valor medido em todos os casos). Tempo de verificação: **1,75 s** (processo completo, incluindo importação do Qiskit: 1,92 s).

## Metodologia

- O oráculo é tratado como rede reversível pura: X = NOT, CX = XOR, Toffoli (CCX) = AND acumulado por XOR, SWAP/CSWAP = permutações de fios. Não há Hadamard, QFT, fases ou superposição.
- Modo `divsteps` (inversão por divsteps, docs/DIVSTEPS.md §5–§6): além das portas acima, as operações com chave `mbu:<k>` (medição na base X + reset) e `zfix:<k>` (correção de fase condicionada ao bit medido). Modelo clássico: `mbu:<k>` REGISTRA o valor do fio em cada caso sob a chave k e o ZERA; `zfix:<k>` não altera o estado mas EXIGE que o fio valha exatamente o valor registrado, em todos os casos (é o que garante que a fase pendente do mbu é cancelada). Cada chave: um mbu e depois um zfix.
- Entradas: apenas palavras de bits que codificam pontos válidos R ∈ ⟨P⟩ ∪ {O} (O codificado como (0,0), b ≠ 0) e todos os valores dos bits de controle/endereço.
- Simulação: `ecdlp_opt.revsim` (cada qubit é um inteiro Python cujo bit j é o valor do fio no caso j; todas as entradas de uma configuração em uma única passada; `mbu` zera o fio e `zfix` é no-op).
- (a) Saída (X, Y) comparada com `Curve.add` calculado classicamente; controle/endereço preservados.
- (b) Todas as ancillas criadas pelo `AncillaPool` conferidas em 0 em todos os casos.
- (c) Conjunto de portas restrito a {x, cx, ccx, swap, cswap, and_c, and_u} (+ `mbu:<k>`, `zfix:<k>` no modo divsteps, com nº de mbu = nº de zfix). Durante toda a execução, a importação de `qiskit_aer`, `qiskit.providers.basic_provider`, `qiskit_ibm_runtime` fica bloqueada por um *import hook* e `Statevector`, `DensityMatrix`, `Operator`, `SuperOp`, `Choi`, `Kraus`, `Chi`, `PTM`, `Stinespring`, `Gate.to_matrix`, `Gate.__array__` levantam erro se usados (nenhum foi chamado). `qiskit.quantum_info` é apenas carregado transitivamente por `qiskit.circuit`, de onde vêm os objetos `Qubit` usados como rótulos de fio.
- Conferência cruzada: um segundo motor bit-sliced independente (no próprio script) refaz cada simulação, exige estado final idêntico ao do `revsim` e confere cada `and_c` (alvo = 0) e `and_u` (alvo = AND dos controles), pré-condição da descomputação por medição, e cada `mbu`/`zfix` (chave única, zfix depois do mbu e com o MESMO valor em todos os casos, nenhuma chave aberta no fim).

## Curvas testadas

| Instância | Curva | p | n | P | ordem r |
|---|---|---|---|---|---|
| notebook | y² = x³ + 3x + 2 | 5 | 3 | (1, 1) | 5 |
| p7 | y² = x³ + 3 | 7 | 3 | (1, 2) | 13 |
| p11 | y² = x³ + x + 6 | 11 | 4 | (2, 7) | 13 |
| p13 | y² = x³ + 2 | 13 | 4 | (1, 4) | 19 |

## Configurações validadas

Modos: `lean` (Euclides, Gidney/MBU), `cdkm` (Euclides, rede de Toffolis pura) e `divsteps` (inversão por divsteps com plano e aritmética exatos: `window_point_add(..., inversion='divsteps')`). Tipos: oráculo controlado |c⟩|R⟩ → |c⟩|R + c·[2^j]P⟩ (todo j < t = n+1), janelado w = 2 |i⟩|R⟩ → |i⟩|R + [i·2^lo]P⟩, e oráculo completo de Shor sem QFT |k,ℓ⟩|O⟩ → |k,ℓ⟩|[k]P + [ℓ]Q⟩ sobre todos os 2^{2t} pares (k, ℓ).

| Instância | n | Modo | Tipo | Entradas | Portas | Toffolis | mbu/zfix | Qubits | Ancillas | Limpas | Tempo (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| notebook | 3 | lean | controlado w=1 (×4) | 40 | 1.952 | 416 | 0 | 19 | 12 | sim | 0,01 |
| notebook | 3 | lean | janelado w=2 (×2) | 40 | 2.163 | 447 | 0 | 20 | 12 | sim | 0,01 |
| notebook | 3 | lean | Shor completo (sem QFT) | 256 | 15.592 | 3.328 | 0 | 26 | 12 | sim | 0,02 |
| notebook | 3 | cdkm | controlado w=1 (×4) | 40 | 2.270 | 703 | 0 | 19 | 12 | sim | 0,01 |
| notebook | 3 | cdkm | janelado w=2 (×2) | 40 | 2.481 | 765 | 0 | 20 | 12 | sim | 0,01 |
| notebook | 3 | cdkm | Shor completo (sem QFT) | 256 | 18.136 | 5.624 | 0 | 26 | 12 | sim | 0,03 |
| notebook | 3 | divsteps | controlado w=1 (×4) | 40 | 5.659 | 1.260 | 16 | 30 | 23 | sim | 0,03 |
| notebook | 3 | divsteps | janelado w=2 (×2) | 40 | 5.864 | 1.293 | 16 | 31 | 23 | sim | 0,02 |
| notebook | 3 | divsteps | Shor completo (sem QFT) | 256 | 45.240 | 10.080 | 128 | 37 | 23 | sim | 0,07 |
| p7 | 3 | lean | controlado w=1 (×4) | 104 | 2.821 | 474 | 0 | 21 | 14 | sim | 0,01 |
| p7 | 3 | lean | janelado w=2 (×2) | 104 | 3.077 | 512 | 0 | 22 | 14 | sim | 0,01 |
| p7 | 3 | lean | Shor completo (sem QFT) | 256 | 22.544 | 3.792 | 0 | 28 | 14 | sim | 0,03 |
| p7 | 3 | cdkm | controlado w=1 (×4) | 104 | 2.659 | 777 | 0 | 21 | 14 | sim | 0,01 |
| p7 | 3 | cdkm | janelado w=2 (×2) | 104 | 2.915 | 853 | 0 | 22 | 14 | sim | 0,01 |
| p7 | 3 | cdkm | Shor completo (sem QFT) | 256 | 21.248 | 6.216 | 0 | 28 | 14 | sim | 0,03 |
| p7 | 3 | divsteps | controlado w=1 (×4) | 104 | 7.841 | 1.463 | 18 | 30 | 23 | sim | 0,04 |
| p7 | 3 | divsteps | janelado w=2 (×2) | 104 | 8.109 | 1.505 | 18 | 31 | 23 | sim | 0,02 |
| p7 | 3 | divsteps | Shor completo (sem QFT) | 256 | 62.716 | 11.704 | 144 | 37 | 23 | sim | 0,10 |
| p11 | 4 | lean | controlado w=1 (×5) | 130 | 4.796 | 856 | 0 | 27 | 18 | sim | 0,03 |
| p11 | 4 | lean | janelado w=2 (×2) | 104 | 5.072 | 898 | 0 | 28 | 18 | sim | 0,01 |
| p11 | 4 | lean | Shor completo (sem QFT) | 1.024 | 47.855 | 8.539 | 0 | 36 | 18 | sim | 0,07 |
| p11 | 4 | cdkm | controlado w=1 (×5) | 130 | 4.740 | 1.429 | 0 | 27 | 18 | sim | 0,03 |
| p11 | 4 | cdkm | janelado w=2 (×2) | 104 | 5.016 | 1.513 | 0 | 28 | 18 | sim | 0,01 |
| p11 | 4 | cdkm | Shor completo (sem QFT) | 1.024 | 47.295 | 14.248 | 0 | 36 | 18 | sim | 0,06 |
| p11 | 4 | divsteps | controlado w=1 (×5) | 130 | 11.922 | 2.319 | 24 | 35 | 26 | sim | 0,08 |
| p11 | 4 | divsteps | janelado w=2 (×2) | 104 | 12.214 | 2.365 | 24 | 36 | 26 | sim | 0,03 |
| p11 | 4 | divsteps | Shor completo (sem QFT) | 1.024 | 119.127 | 23.169 | 240 | 44 | 26 | sim | 0,18 |
| p13 | 4 | lean | controlado w=1 (×5) | 190 | 4.796 | 856 | 0 | 27 | 18 | sim | 0,03 |
| p13 | 4 | lean | janelado w=2 (×2) | 152 | 4.998 | 883 | 0 | 28 | 18 | sim | 0,01 |
| p13 | 4 | lean | Shor completo (sem QFT) | 1.024 | 47.836 | 8.539 | 0 | 36 | 18 | sim | 0,08 |
| p13 | 4 | cdkm | controlado w=1 (×5) | 190 | 4.740 | 1.429 | 0 | 27 | 18 | sim | 0,03 |
| p13 | 4 | cdkm | janelado w=2 (×2) | 152 | 4.942 | 1.483 | 0 | 28 | 18 | sim | 0,01 |
| p13 | 4 | cdkm | Shor completo (sem QFT) | 1.024 | 47.276 | 14.248 | 0 | 36 | 18 | sim | 0,07 |
| p13 | 4 | divsteps | controlado w=1 (×5) | 190 | 11.978 | 2.331 | 24 | 35 | 26 | sim | 0,08 |
| p13 | 4 | divsteps | janelado w=2 (×2) | 152 | 12.178 | 2.360 | 24 | 36 | 26 | sim | 0,03 |
| p13 | 4 | divsteps | Shor completo (sem QFT) | 1.024 | 119.704 | 23.289 | 240 | 44 | 26 | sim | 0,19 |

(Portas, Toffolis, mbu/zfix, qubits e ancillas: máximo entre as variantes agrupadas; Toffolis contam ccx + cswap + and_c; mbu/zfix = nº de pares medição/correção.)

## Resumo

- Entradas clássicas validadas: **10.272** (n = 3: 2.400; n = 4: 7.872).
- Avaliações porta × caso: 503.080.986 (no bit-slicing cada porta é avaliada uma única vez para todas as entradas do lote, como operação sobre inteiros).
- Saídas: 100% iguais à adição de pontos clássica, nos três modos; bits de controle/endereço preservados em 100% dos casos.
- Ancillas: todas terminaram exatamente em 0 em 100% dos casos.
- `and_c`/`and_u`: todas válidas em todos os casos; `revsim` e o motor independente produziram estados finais idênticos.
- `mbu`/`zfix` (modo divsteps): 1.292 chaves, todas medidas uma única vez e corrigidas uma única vez com o valor medido em todos os casos.
- Sem Aer e sem matrizes complexas: nenhum simulador quântico (Aer, BasicSimulator) foi importado (import bloqueado) e nenhum vetor de estado, operador ou matriz de porta foi criado (construtores e `to_matrix` bloqueados).
- Teste de mutação, modo `lean` (remoção de 1 porta, 40 posições — 40 aleatórias — do oráculo controlado p = 5, 1.946 portas): 27 detectadas, 13 equivalentes no domínio válido (estado final idêntico em todas as entradas), 0 não detectadas.
- Teste de mutação, modo `divsteps` (remoção de 1 porta, 46 posições — 40 aleatórias + 6 remoções dirigidas de `mbu`/`zfix` (1ª, do meio e última de cada tipo) — do oráculo controlado p = 5, 5.649 portas): 36 detectadas, 10 equivalentes no domínio válido (estado final idêntico em todas as entradas), 0 não detectadas.
- Tempo de execução: 1,75 s de verificação (construção dos circuitos + simulações + mutação); 1,92 s para o processo completo.

Reprodução: `python run_teste_oraculo_classico.py` (re-executa no venv do projeto via `scripts/py` se o Python chamado não tiver o Qiskit).
