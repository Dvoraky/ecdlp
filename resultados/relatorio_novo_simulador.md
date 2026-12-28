# Relatório — `SimuladorClassico` nos circuitos pesados do projeto

Script: `scripts/run_teste_novo_simulador.py` · dados brutos: `resultados/novo_simulador.json`
Ambiente: Qiskit 2.3.1, Python 3.14, cada medição num subprocesso separado com teto de memória
de 4 GB (cgroup via `scripts/py`). O pico de RAM inclui ~82 MB de base (Python + Qiskit importados).

## Resposta curta

**Sim, o simulador rodou os circuitos pesados do projeto, com 100% de acerto.** Os maiores foram:

| Circuito (n = 256) | Portas | Entradas | Corretas | Tempo total | Pico de RAM |
|---|---|---|---|---|---|
| Multiplicação modular in-place (Euclides, `lean`) | 15,1 M | 4 | 4/4 | 61,5 s | 2,2 GB |
| Adição de pontos do SOTA (divsteps, secp256k1, 903 qubits) | 12,3 M | 4 | 4/4 | 52,7 s | 1,8 GB |

Na adição de pontos do SOTA, cada saída foi conferida contra `Curve.add`, junto com as ancillas
em 0, a fase 0 e a condição de cancelamento de fase de todos os 1 578 pares `mbu`/`zfix`.

**Mas, para o nosso uso, ele não substitui o nosso simulador.** A execução em si é rápida:
cerca de 7–7,8 M portas por segundo, por entrada. O custo está em duas etapas que acontecem uma
vez por circuito: montar o `QuantumCircuit` e compilar. Em n = 256 elas levam ~45–55 s e
1,8–2,2 GB. O nosso simulador bit-sliced em streaming (`StreamSimBuilder`) faz o mesmo
trabalho em ~10 s, com 82–400 MB, e simula 64 entradas quase pelo mesmo custo de 4.

## O que foi integrado

* **Exportação streaming.** Os blocos do projeto são emitidos direto num `QuantumCircuit`, sem
  guardar a lista de portas antes. Sem isso, n = 256 exigiria uma cópia extra de ~1,5 GB.
* **Modo `unitario`** (`lean` e `cdkm`): é a mesma exportação do projeto
  (`to_qiskit(mode='unitary')`). O simulador aceitou sem mudanças.
* **Modo `certificacao`** (SOTA divsteps). O SOTA usa medição na base X com correção de fase
  adiada (`mbu`/`zfix`). A exportação física começa com um `H`, que o simulador recusa
  corretamente (`SuperposicaoError`). Para testar, cada `mbu` vira `measure` + `reset` e cada
  `zfix` vira `measure`. Ao final, exige-se que os dois clbits de cada chave coincidam. Essa é a
  mesma condição que o nosso verificador estrito usa para provar que a fase cancela. Nas
  instâncias de n ≤ 16, também se mede o alvo de cada `and_c` (antes) e `and_u` (depois), que
  deve ser 0. É um circuito de teste, não o circuito físico.

**Ajuste feito no `simulador_classico/simulador_classico.py`:** um teste do próprio colega falhava no nosso Qiskit
2.3.1 (`test_for_while_switch_expr`). Nessa versão, `QuantumCircuit.parameters` também lista a
variável de um `for_loop`, e o construtor a confundia com um parâmetro livre. Agora as
variáveis de laço são excluídas dessa checagem. Os 316 testes do colega passam. Nenhuma porta
precisou ser adicionada para os nossos circuitos.

### Compatibilidade das exportações (p = 13)

| Modo | `to_qiskit(unitary)` | `to_qiskit(dynamic)` |
|---|---|---|
| `lean` | aceito | `SuperposicaoError` no `h` (medição na base X do `and_u`) |
| `cdkm` | aceito | aceito (não tem medições) |
| `divsteps` (SOTA) | recusado pelo projeto (`mbu` não é unitário) | `SuperposicaoError` no `h` → usar `certificacao` |

## Comparação de desempenho

"Novo" = `SimuladorClassico` (total = montar + compilar + executar).
"Antigo (bit-sliced)" = `shor.simulate_checked` com a lista de portas nas instâncias pequenas e
médias, e `StreamSimBuilder` (streaming, sem guardar portas) nas grandes. Aer = Qiskit Aer.

### Pequenas e médias (oráculo do ECDLP, adição de pontos controlada)

| Instância | Modo | Portas | Entradas | Novo: total | Antigo: total | Aer MPS | Aer statevector |
|---|---|---|---|---|---|---|---|
| p = 5 (n = 3) | lean | 1 946 | 10 | 0,011 s | 0,002 s | 0,067 s/entrada, 159 MB | 1,15 s/entrada, 164 MB |
| p = 5 (n = 3) | divsteps | 5 757 | 10 | 0,041 s | 0,005 s | 0,24 s/entrada, 247 MB | — (30 qubits) |
| p = 13 (n = 4) | lean | 4 772 | 38 | 0,044 s | 0,003 s | 0,086 s/entrada, 190 MB | — |
| p = 13 (n = 4) | divsteps | 12 540 | 38 | 0,15 s | 0,009 s | 0,44 s/entrada, 315 MB | — |
| p = 251 (n = 8) | lean | 26 388 | 32 | 0,21 s | 0,015 s | 0,44 s/entrada, 262 MB | — |
| p = 251 (n = 8) | divsteps | 60 316 | 32 | 0,62 s | 0,036 s | 2,1 s/entrada, 683 MB | — |
| p = 1021 (n = 10) | lean | 43 474 | 32 | 0,35 s | 0,029 s | — | — |
| p = 1021 (n = 10) | divsteps | 98 798 | 32 | 1,0 s | 0,073 s | — | — |

Até n = 10 todos os métodos usam ≤ 105 MB, exceto o Aer. Comparando o tempo total por
entrada, o simulador novo é **~55 a 110× mais rápido que o Aer MPS** (e ~1 000× mais rápido
que o statevector em p = 5). Ao mesmo tempo, é 5 a 17× mais lento que o nosso bit-sliced.

O número de portas da tabela é o do circuito do projeto. Na exportação de certificação do
SOTA o circuito do simulador novo é maior, por causa das medições extras.

### Escalada (multiplicação modular in-place, 4 entradas) e o SOTA em n = 256

| Circuito | n | Portas | Novo: montar / compilar / executar | Novo: total, RAM | Antigo (streaming): 4 entradas | Antigo: 64 entradas |
|---|---|---|---|---|---|---|
| Multiplicação | 32 | 0,23 M | — | 0,87 s, 112 MB | 0,11 s, 86 MB | 0,12 s, 87 MB |
| Multiplicação | 64 | 0,91 M | — | 3,6 s, 209 MB | 0,49 s, 101 MB | 0,52 s, 101 MB |
| Multiplicação | 128 | 3,7 M | 6,1 / 6,7 / 2,0 s | 14,7 s, 603 MB | 2,1 s, 161 MB | 2,2 s, 161 MB |
| Multiplicação | 256 | 15,1 M | 26,8 / 26,9 / 7,8 s | 61,5 s, 2 205 MB | 10,0 s, 399 MB | 10,2 s, 400 MB |
| **Adição SOTA (secp256k1)** | 256 | 12,3 M | 22,4 / 23,2 / 7,1 s | **52,7 s, 1 828 MB** | **8,9 s, 82 MB** | **9,6 s, 82 MB** |

Todas as linhas deram 100% de acerto. O Aer não foi executado em n = 256: o statevector é
impossível com 903 qubits, e o MPS exigiria materializar e transpilar o circuito de 12,3 M
portas.

### Leitura dos números

* **Tempo de execução por entrada** (só a etapa "executar"): cerca de 1,8–1,9 s em n = 256, ou
  7–7,8 M portas/s. Por entrada, isso é comparável ao nosso streaming quando há só 4 entradas.
  O número de "milhões de portas em frações de segundo" do CSV do colega mede só essa etapa.
* **Custo fixo por circuito:** montar e compilar custam ~4 µs e ~140 bytes por porta. Isso
  domina tudo e cresce linearmente: 0,6 GB em 3,7 M portas e 2,2 GB em 15 M portas. Um circuito
  de ~25–30 M portas não caberia no teto de 4 GB.
* **Muitas entradas:** o simulador processa uma entrada por execução. O nosso bit-sliced avalia
  cada porta uma vez para o lote inteiro, de modo que 64 entradas custam o mesmo que 4.
  Exemplo em n = 256: 0,15 s/entrada (custo total dividido por 64) contra 1,8 s por entrada
  adicional no simulador novo.

## Conclusão e recomendações

1. **Funciona e é correto** nos nossos circuitos, inclusive os de 12–15 M portas e ~900–1 900
   qubits. Também é muito mais rápido que o Qiskit Aer para circuitos reversíveis.
2. **Valor principal para o projeto: verificação independente.** É uma implementação
   totalmente separada da nossa (`revsim`/`StreamSimBuilder`), que lê o `QuantumCircuit` do
   Qiskit. Ela confirmou de forma independente a adição de pontos do SOTA em n = 256 e as
   nossas exportações para Qiskit.
3. **Não vale trocar o nosso simulador** nos testes exaustivos nem nas validações em lote em
   n = 256. Ali o nosso streaming bit-sliced é ~6× mais rápido com 4 entradas e ~17× mais
   rápido com 64. Este último é estimado: ~46 s de custo fixo + 64 × 1,8 s ≈ 160 s, contra
   9,6 s medidos. Além disso, usa 5–22× menos memória.
4. **Sugestões ao colega**, que tornariam a ferramenta competitiva nas instâncias grandes:
   * aceitar um iterador de portas (compilação em streaming), sem exigir o `QuantumCircuit`
     completo;
   * um modo em lote bit-sliced (cada qubit como inteiro de *k* bits);
   * suporte opcional à medição na base X (H + measure com resultado escolhido e fase
     registrada), para rodar a exportação física com MBU.

Reprodução:

```bash
python scripts/run_teste_novo_simulador.py            # tudo (~5 min)
python scripts/run_teste_novo_simulador.py --rapido   # só pequenas e médias
```
