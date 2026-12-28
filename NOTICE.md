# Autoria, origem, verificação, alterações e licença

## Origem e autoria

Esta pasta é uma cópia do pacote `ecdlp_opt`, entregue ao projeto em 23/11/2026 por **Yohanna Dvorak**
(mestrado, UFF): adição de pontos **controlada** em secp256k1 com inversão modular por *divsteps* e
decodificação de ramo, o pipeline de Shor para o ECDLP que usa essa adição, e a bateria de testes. Segundo
o relatório do próprio pacote ([`SOTA_ATINGIDO.md`](SOTA_ATINGIDO.md)), o resultado final foi obtido em
17/11/2026 com agentes de IA (6 iterações de otimização e uma revisão adversarial por 3 agentes). O
relatório compara o resultado com Roetteler et al. (2017), Schrottenloher (arXiv:2606.02235) e Gu et al.
(arXiv:2610.22367); esses artigos não estão incluídos.

O `simulador_classico/` (simulador clássico de estados de base para circuitos do Qiskit, usado na validação
independente descrita nos relatórios) é de **Francisco de Lima Ramos**, segundo Luis Kowada (23/11/2026);
o arquivo não traz autoria. Francisco deu o OK para a redistribuição (informado por Luis Kowada em
23/11/2026) e subiu a versão original, que é a **cópia de referência**, em `simulador_classico/`, na raiz
deste repositório. A cópia que está aqui, em `ecdlp-opt/simulador_classico/`, difere dela só por um ajuste
feito do lado do pacote (`_parametros_de_laco`, 23 linhas): as variáveis de laço de um `for_loop` deixam de
ser confundidas com parâmetros livres. Segundo `resultados/relatorio_novo_simulador.md`, sem o ajuste um
teste falhava no Qiskit 2.3.1; na máquina de Luis Kowada (Qiskit 2.4.1) a cópia original passa os 316
testes. O teste (`tests/test_simulador_classico.py`) é idêntico ao da raiz. O repositório de origem de
Francisco não declara licença (ver "Licença").

A montagem deste recorte e a verificação independente descrita abaixo foram feitas por Luis Kowada, com
assistência de IA (Claude Code, Anthropic). O `SOTA_ATINGIDO.md` foi lido por Luis Kowada em 23/11/2026;
**a revisão técnica detalhada do código, do artigo longo e da comparação com a literatura continua
pendente.** O histórico de desenvolvimento do pacote não foi trazido: esta pasta é um snapshot.

## Resultado declarado e o que foi verificado

Declarado pelo pacote: 903 qubits e 3 960 191 Toffolis por adição de pontos controlada em secp256k1
(n = 256), contra 935 qubits e 4,0·10⁶ Toffolis do circuito de divsteps de Gu et al., que é uma adição
não controlada. O próprio relatório diz que a vantagem robusta é em qubits (32 a menos) e no produto
T·Q, e que em Toffolis é um **empate técnico**, porque Gu et al. só dão dois algarismos significativos.

Verificado por nós em 23/11/2026, por execução (Python 3.11.4 no Windows, Qiskit 2.4.1, qiskit-aer
0.17.2, numpy 2.4.4, scipy 1.17.1, pytest 9.1.1):

- A suíte completa do pacote **como foi recebido** (1 746 testes, rápidos e lentos) passou toda. Os
  arquivos do pacote não foram alterados (conferido por hash contra o zip); foram necessárias duas
  acomodações externas por causa de duas diferenças Windows × Linux, que o item 4 de "Alterações" agora
  corrige.
- Na primeira versão desta pasta (antes das correções de portabilidade), rodada numa cópia com `-X utf8` e
  o módulo `resource` falso (19 min): **1 746 testes passaram**, todos, rápidos e lentos, incluindo os
  316 do simulador.
- Depois das correções de portabilidade (item 4 de "Alterações"), numa cópia da pasta, **sem** `-X utf8`
  e **sem** o módulo `resource` falso (Windows, Python 3.11.4, pytest 9.1.1; 40 min): **1 746 testes
  passaram**, todos, rápidos e lentos, com 13 avisos, todos de depreciação de classes do Qiskit.
- Isso inclui os testes que recomputam a fórmula de custo, a contagem de Toffolis e o plano de
  parâmetros a partir de `resultados/*.json`, e a simulação da adição de pontos completa em secp256k1.
  Ou seja: os números declarados são consistentes com o código. **Não** valida o enquadramento da
  comparação com os artigos de referência, que é julgamento científico, não teste automático.
- Validação independente com o simulador do Francisco, repetida por nós numa cópia da pasta
  (`python -X utf8 scripts/run_teste_novo_simulador.py --exp pa:secp256k1:divsteps:novo`, com o `resource`
  falso): a adição de pontos em secp256k1 (903 qubits, 12 171 083 portas na exportação de certificação)
  deu **4/4 corretas** em 124 s e 1,7 GB de pico, como nos relatórios (53 s em Linux). A bateria completa
  do script não foi repetida: o modo completo precisa de Linux (`scripts/py`).

## Alterações em relação ao pacote recebido

Fora os itens abaixo, todo o resto (código de `ecdlp_opt/`, testes, resultados, relatórios, simulador) é idêntico, byte a byte, ao
zip; os três arquivos do simulador e do seu teste (`simulador_classico/simulador_classico.py`,
`simulador_classico/desempenho_simulador_classico.csv` e `tests/test_simulador_classico.py`) têm finais de
linha CRLF (Windows), como foram recebidos.

1. **Caminhos pessoais do ambiente de desenvolvimento retirados:** `scripts/py` (o interpretador passa
   a ser a variável `PY`, padrão `python3`), `scripts/run_teste_oraculo_classico.py` e
   `scripts/run_teste_novo_simulador.py` (`VENV_PY` passa a ser a variável `ECDLP_PYTHON`, padrão
   `/usr/bin/python3`), `docs/ARQUITETURA.md` e `docs/DIVSTEPS.md` (referências a pastas da máquina de
   origem, trocadas por descrições genéricas).
2. **Aviso no topo do `README.md`**, apontando para este arquivo.
3. **Acrescentados:** `NOTICE.md`, `requirements.txt` e `.gitignore`.
4. **Dois problemas de portabilidade Windows × Linux corrigidos** (23/11/2026), sem mudar o comportamento
   em Linux:
   - o `import resource` dos 5 scripts (`run_shor_ec.py`, `divsteps_params.py`, `novo_sota.py`,
     `medir_sota.py` e `run_teste_novo_simulador.py`) passou a ser opcional (`try`/`except ImportError`).
     O módulo só existe em POSIX e só serve para registrar o pico de RAM; onde ele não existe (Windows), o
     campo de pico de RAM dos relatórios e JSONs sai `null`;
   - os 7 `open()` de texto sem `encoding` agora usam `encoding="utf-8"`: `ecdlp_opt/divsteps.py`,
     `scripts/divsteps_params.py` (escrita), `scripts/novo_sota.py`, `scripts/run_teste_novo_simulador.py`
     (leitura e escrita) e `tests/test_divsteps_model.py` (2 leituras). No Windows o Python abria esses
     arquivos como `cp1252` e falhava ao ler o JSON gravado em Linux.

## O que não foi incluído

- `referencias/` (PDFs dos três artigos citados acima, que são literatura de terceiros). O texto do
  pacote ainda cita essa pasta.

## Datas dos documentos

- `documentos/relatorio/relatorio_comparativo.{tex,pdf}` (PDF de 22/11/2026): descreve a versão final
  (3 960 191 Toffolis).
- `documentos/relatorio/relatorio_novo_sota.{tex,pdf}`: o artigo técnico completo. **Não é o do
  pacote recebido** (exceção à cópia byte a byte): a versão recebida, de 18/10/2026, descrevia o estado
  anterior ao loop de otimização de 17/11 (903 qubits e 4 554 430 Toffolis, o "4,6 M" do deck de
  OUT/26). Em 23/11/2026 Luis Kowada a atualizou, com assistência de IA, para o estado final (903 qubits
  e 3 960 191 Toffolis), a partir de `resultados/novo_sota.json`, de
  `resultados/divsteps_params_secp256k1.json`, de `SOTA_ATINGIDO.md` e das fórmulas de custo do código.
  A revisão pela autora do pacote está pendente.
- `resultados/shor_ec.json` é de 04/10/2026 (simulações do Shor completo no Aer).
- `resultados/novo_simulador.json` e `resultados/relatorio_novo_simulador.md` são de 17/11/2026. O
  relatório é uma avaliação do simulador do Francisco feita do lado do pacote (desempenho e sugestões
  de melhoria), com as medições em Linux.

## Limitações conhecidas

- **Só simulação.** Nada neste pacote foi executado em hardware quântico: as validações são simuladores
  clássicos bit a bit e o Aer (MPS). O pipeline `ecdlp_opt/shor.py` simula o Shor completo para o ECDLP
  em curvas pequenas; não é o código das execuções em hardware do projeto.
- **Falha probabilística.** O circuito de n = 256 tem um orçamento de falha de 1,14·10⁻⁴ por adição de
  pontos, válido para entradas uniformes; entradas de baixa entropia falham de forma determinística
  (`SOTA_ATINGIDO.md` §6).
- **Portabilidade Windows × Linux.** O pacote foi desenvolvido e testado em Linux. Os dois problemas que
  só afetavam o Windows (`import resource` incondicional e `open()` sem `encoding`) foram corrigidos
  nesta versão (item 4 de "Alterações"). Continua valendo: o modo completo de
  `scripts/run_teste_novo_simulador.py` mede cada experimento num subprocesso via `scripts/py` (bash e
  `systemd-run`) e, no Windows, só funciona um experimento por vez, com `--exp NOME`; e o pico de RAM
  dos relatórios sai `null` no Windows. Os arquivos de texto do simulador (e do seu teste) têm finais de
  linha CRLF, como foram recebidos.

## Licença

O pacote recebido **não declara licença**, e este recorte também não. Ele é compartilhado com o
ICTi/Itaú para avaliação, no âmbito do projeto de pesquisa IC-UFF × ICTi/Itaú. Nenhuma licença de uso,
modificação ou redistribuição é concedida por este arquivo: a licença será definida pelos autores.
Consulte-os antes de reutilizar ou redistribuir. O simulador clássico é de Francisco, que deu o OK para a
redistribuição dele aqui (informado por Luis Kowada em 23/11/2026); o repositório de origem dele também
não declara licença, e o OK não é uma licença.
