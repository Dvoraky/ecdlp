# ECDLP / Shor — Adição de Pontos com *Divsteps* em `secp256k1`

Implementação e otimização em Python/Qiskit de circuitos reversíveis para o algoritmo de Shor aplicado ao Problema do Logaritmo Discreto em Curvas Elípticas (**ECDLP**), com foco em **adição de pontos controlada** em `secp256k1` ($n = 256$) usando inversão modular por *divsteps* sem congelamento e decodificação de ramo por mudança de base.

## Principais resultados (`secp256k1`, $n = 256$, $w = 1$)

A construção realiza adição de pontos **controlada** ($|c\rangle|R\rangle \mapsto |c\rangle|R + c \cdot P\rangle$) com tratamento exato dos casos excepcionais ($R = \mathcal{O}$, $R = \pm P$, $R = -2P$):

| Métrica | Valor |
| --- | --- |
| **Qubits de pico ($Q$)** | **903** ($2n + 1$ de controle + $390$ ancillas) |
| **Portas Toffoli ($T$)** | **3 960 191** (`ccx`, `cswap`, `and_c`; descomputação por medição = 0) |
| **Produto $T \cdot Q$** | **3,58 · 10⁹** |
| **Profundidade Toffoli** | 3 953 685 |
| **Total de portas / profundidade** | 12 169 505 / 10 748 185 |
| **Medições na base $X$ (`mbu`/`zfix`)** | 1 578 |
| **Taxa de falha por adição (entradas uniformes)** | $1{,}14 \cdot 10^{-4}$ (cota de 95 %: $1{,}51 \cdot 10^{-4} \le 2 \cdot 10^{-4}$) |

### Comparação com a literatura

| Trabalho | Qubits ($Q$) | Toffolis ($T$) | $T \cdot Q$ |
| --- | ---: | ---: | ---: |
| **Este repositório (adição controlada, *divsteps*)** | **903** | **3 960 191** | **3,58 · 10⁹** |
| Gu et al. (2026), *divsteps* com decodificação (não controlada) | 935 | 4,0 · 10⁶ | 3,7 · 10⁹ |
| Gu et al. (2026), Euclides especializado | 843 | 2,1 · 10⁷ | 1,77 · 10¹⁰ |
| Schrottenloher (2026), otimizado em espaço | 1 192 | 2,39 · 10⁶ | 2,85 · 10⁹ |
| Schrottenloher (2026), otimizado em portas | 1 446 | 1,86 · 10⁶ | 2,70 · 10⁹ |
| Roetteler et al. (2017), por adição controlada | 2 330 | 2,46 · 10⁸ | 5,73 · 10¹¹ |

Em relação ao circuito de *divsteps* de Gu et al. (arXiv:2610.22367, Tabela S3), este projeto utiliza **32 qubits a menos** (−3,4 %), atinge menor produto $T \cdot Q$ ($3{,}58 \cdot 10^9$ frente a $\ge 3{,}69 \cdot 10^9$) e fica em empate técnico em contagem de Toffolis (1,0 % abaixo do valor nominal $4{,}0 \cdot 10^6$, dentro do intervalo de arredondamento de dois algarismos significativos do artigo).

Detalhes da arquitetura matemática, das 6 iterações de otimização, do orçamento de falhas e da validação completa estão em [`SOTA_ATINGIDO.md`](SOTA_ATINGIDO.md).

---

## Estrutura do repositório

```text
.
├── ecdlp_opt/             # Pacote principal de circuitos reversíveis, Shor e simuladores
├── simulador_classico/    # Simulador clássico de estados de base para QuantumCircuit (Qiskit)
├── tests/                 # Suíte pytest (1 746 testes: 1 710 rápidos + 36 lentos)
├── scripts/               # Scripts de medição, geração de parâmetros, validação e execução
├── resultados/            # JSONs e relatórios Markdown produzidos pelos scripts
├── docs/                  # Especificações técnicas da arquitetura e do algoritmo divsteps
├── SOTA_ATINGIDO.md       # Resumo consolidado dos resultados, otimizações e validações
├── NOTICE.md              # Notas de autoria, verificação, limitações conhecidas e licença
├── requirements.txt       # Dependências Python
└── pytest.ini             # Configuração e marcadores do pytest
```

### Pacote `ecdlp_opt/`

| Módulo | Descrição |
| --- | --- |
| `core.py` | Construtor reversível (`RevBuilder`), gerenciador de ancillas (`AncillaPool`), `mcx` e exportação para Qiskit |
| `arith.py` | Aritmética reversível e modular genérica (somadores CDKM e Gidney, comparadores, duplicação, negação e quadrado modular) |
| `sparse_arith.py` | Aritmética modular esparsa para primos pseudo-Mersenne ($q = 2^n - c$, como `secp256k1`) e somador controlado híbrido (`cadd_hybrid`) |
| `modbackend.py` | Interface de back-ends modulares selecionáveis (`GenericBackend` e `SparseBackend`, modos exato e orçamentado) |
| `divsteps.py` | Circuito de inversão modular por *divsteps* com decodificação de ramo por mudança de base, dobra de $f_v$ e produto escalado LSB-first |
| `divsteps_model.py` | Modelo clássico da caminhada *divsteps* sem congelamento, amostragem de parâmetros, auditoria de entradas e estimativa de falhas |
| `inplace_mul.py` | Multiplicação modular in-place baseada em Euclides binário e Bézout (Schrottenloher, 2026) |
| `garbage.py` | Compressão reversível de *garbage* do algoritmo de Euclides binário (3 pares $\to$ 5 bits) |
| `lookup.py` | QROM por iteração unária (`lookup_xor`) e testes de igualdade |
| `point_add.py` | Adição de pontos controlada (`w = 1`) e janelada (`window_point_add`) com casos excepcionais exatos |
| `shor.py` | Pipeline do algoritmo de Shor semiclássico/dinâmico para ECDLP, distribuição exata via FFT 2D e execução no Qiskit Aer (MPS) |
| `classical.py` | Aritmética clássica de curvas elípticas, referência de Euclides/Bézout e pós-processamento de Shor |
| `revsim.py` | Simulador clássico *bit-sliced* em memória para verificação exaustiva em lote |
| `stream.py` | Construtores *streaming* (`CountingBuilder` e `StreamSimBuilder`) para contagem e simulação em $n = 256$ sem armazenar a lista de portas |
| `metrics.py` | Cálculo de métricas de circuito (qubits, Toffolis, profundidade Toffoli e profundidade total) |

### Documentação e resultados

- **`docs/ARQUITETURA.md`** — convenções de registradores, contratos dos blocos, política de ancillas e especificações dos módulos de `ecdlp_opt/`.
- **`docs/DIVSTEPS.md`** — especificação da inversão modular por *divsteps*, primitivas `mbu`/`zfix`, aritmética esparsa e resumo das otimizações.
- **`resultados/`** — saídas salvas das execuções:
  - `novo_sota.json` — métricas detalhadas em $n = 256$, variantes, janelas $w = 1\dots8$, tabela de falhas, *tradeoffs* e validação;
  - `divsteps_params_secp256k1.json` — parâmetros da caminhada *divsteps* e auditoria de falhas para `secp256k1`;
  - `shor_ec.json` — distribuição exata, métricas e execuções no Aer (MPS) do algoritmo de Shor em curvas pequenas ($p = 5$ e $p = 11$);
  - `resultado_oraculo_classico.md` — comprovante da validação booleana estrita (90 configurações, 10 272 entradas, 0 falhas);
  - `novo_simulador.json` e `relatorio_novo_simulador.md` — benchmark e validação cruzada usando o `simulador_classico/`.
- **`simulador_classico/`** — `simulador_classico.py` (simulador clássico de estados de base para circuitos Qiskit, autoria de Francisco de Lima Ramos) e `desempenho_simulador_classico.csv`.

---

## Instalação

Requer Python 3.11+ (testado em Python 3.11 no Windows e Python 3.14 no Linux).

```bash
python3 -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dependências principais (`requirements.txt`): `qiskit>=2.3`, `qiskit-aer>=0.17`, `numpy`, `pytest>=9` e `scipy` (opcional, usado em dois testes estatísticos).

---

## Como executar

### Controle de memória no Linux (opcional, recomendado)

Os scripts em `scripts/` podem ser executados diretamente com `python3` ou através do *wrapper* `scripts/py`, que impõe limites rígidos de RAM via `systemd-run` (`cgroup v2`, slice `ecdlp.slice`, sem swap):

```bash
scripts/setup_slice.sh                             # define o teto global (padrão TOTAL=12G; rodar após reboot)
export PY="$PWD/.venv/bin/python"                  # interpretador usado por scripts/py
```

Em ambientes sem `systemd` (como Windows), execute os comandos diretamente com `python` / `pytest` no ambiente virtual ativado.

### Testes (`tests/`)

```bash
# Suíte rápida (1 710 testes, ~2–3 min)
scripts/py -m pytest -m "not slow"
# ou diretamente:
pytest -m "not slow"

# Suíte completa, incluindo testes marcados com @pytest.mark.slow (Aer/MPS e n = 256; 1 746 testes)
pytest
```

### Scripts principais (`scripts/`)

```bash
# 1. Medição rápida de qubits/Toffolis em secp256k1 + validação streaming opcional
MEM=3G scripts/py scripts/medir_sota.py --validar 32 --ctrl0 8

# 2. Geração completa de resultados/novo_sota.json (métricas, variantes, tradeoffs e validação)
MEM=3G scripts/py scripts/novo_sota.py

# 3. Estimação dos parâmetros da caminhada divsteps (resultados/divsteps_params_secp256k1.json)
MEM=3G scripts/py scripts/divsteps_params.py --rapido   # versão rápida; sem --rapido roda a amostragem completa

# 4. Validação booleana estrita do oráculo (motor bit-sliced independente + testes de mutação)
scripts/py scripts/run_teste_oraculo_classico.py

# 5. Validação independente no SimuladorClassico (gera resultados/novo_simulador.json e relatório)
scripts/py scripts/run_teste_novo_simulador.py
# Para um único experimento (também funciona no Windows):
python scripts/run_teste_novo_simulador.py --exp pa:secp256k1:divsteps:novo

# 6. Algoritmo de Shor completo em curvas pequenas (p = 5 e p = 11)
MEM=2G scripts/py scripts/run_shor_ec.py exata
MEM=2G scripts/py scripts/run_shor_ec.py metricas
MEM=3G scripts/py scripts/run_shor_ec.py aer --indice 0
MEM=1G scripts/py scripts/run_shor_ec.py resumo
```

---

## Limitações conhecidas

- **Apenas simulação:** todas as validações foram executadas em simuladores clássicos (*bit-sliced* e `SimuladorClassico`) e no Qiskit Aer (MPS); o código não foi executado em hardware quântico.
- **Falha probabilística em $n = 256$:** o orçamento de falha de $1{,}14 \cdot 10^{-4}$ por adição de pontos vale para entradas uniformes; entradas de baixa entropia falham de forma determinística (detalhes em `SOTA_ATINGIDO.md` §6 e `resultados/divsteps_params_secp256k1.json`).
- **Portabilidade:** o modo orquestrado de `scripts/run_teste_novo_simulador.py` depende de `scripts/py` (`bash` + `systemd-run`); no Windows, execute experimentos individuais via `--exp NOME` (o campo de pico de RAM nos JSONs sai como `null` fora de sistemas POSIX).

## Referências bibliográficas

- Roetteler, Naehrig, Svore, Lauter — *Quantum Resource Estimates for Computing Elliptic Curve Discrete Logarithms* (ASIACRYPT 2017).
- Schrottenloher — arXiv:2606.02235 (2026).
- Gu, Kemeny, Yelin, Lukin — *Discovering state-of-the-art quantum circuits with large language models*, arXiv:2610.22367 (2026).

## Autoria e licença

- **`ecdlp_opt/`, testes, scripts e documentação:** Yohanna Dvorak (UFF).
- **`simulador_classico/` e `tests/test_simulador_classico.py`:** Francisco de Lima Ramos.

Para informações adicionais sobre verificação, histórico de documentos e status de licenciamento, consulte [`NOTICE.md`](NOTICE.md).
