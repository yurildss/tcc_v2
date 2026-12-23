# Calibração por paciente e FAN

Branch criada a partir de `correcoes-consolidadas`. Acrescenta a pasta `src/extensao/` e uma linha no `.gitignore`. A KAN principal, o pipeline e o código do ESP32 continuam iguais.

## Antes de rodar

O pipeline precisa ter gerado `data/processed/split/` com os `.npy` e as pastas de CSV (`cv_orig`, `test`, `train_full`). Rode os comandos na raiz do repositório.

## Sequência

| Ordem | Comando | O que faz | Tempo (4 núcleos) |
|---|---|---|---|
| 1 | `python -m src.extensao.calibracao` | Calibração nos 22 pacientes de treino | 15 min |
| 2 | Copiar a regra abaixo para o `EXPERIMENTO.md` e fazer o commit | Registra a escolha antes do teste | |
| 3 | `python -m src.extensao.calibracao --teste` | Execução única no DS2 | cerca de 5 min |
| 4 | `python -m src.extensao.fan`, depois `--teste` | FAN e MLP de mesmas larguras, com as 66 features | 1 min |
| 5 | `python -m src.extensao.sinal --curva` | FAN e CNN1D sobre o sinal | 25 min |

As etapas 4 e 5 são exploratórias. O passo 1 deve reproduzir a tabela abaixo, com pequenas diferenças entre computadores. Se a diferença for grande, fale com o orientador antes do passo 3.

## Estratégia da calibração e por que foi adotada

| Escolha | Por quê |
|---|---|
| 5 primeiros minutos anotados do paciente | É o período de aprendizado usado nas ferramentas de avaliação do WFDB e no trabalho de Assiri (2026) |
| Avaliar o restante do registro, com e sem calibração | Os dois modelos são comparados nos mesmos batimentos |
| Ajuste no computador | O ESP32 recebe apenas novos pesos, com o mesmo tamanho e o mesmo código |
| Anotações da própria base | São a referência já usada no treino e no teste do TCC |
| Memória de 240 batimentos de pacientes de treino (30 por classe) | Mantém exemplos de todas as classes durante o ajuste; a sensibilidade a V ausente subiu de 62% para 90% |
| KAN de referência (66-16-8-8, 10 épocas) | É o modelo escolhido pela validação cruzada e medido na placa |

## Resultado de referência (passo 1, média de 3 sementes)

| Opção | Macro-F1 | F1 médio de N, S e V | Ganho em N, S e V [IC95] | Se de V ausente | Se de S ausente |
|---|---|---|---|---|---|
| Sem calibração | 51,2 | 66,7 | | 88 | 24 |
| Última camada | 81,9 | 84,1 | +17,4 [+7,1; +28,5] | 39 | 0 |
| Última camada + memória | 76,0 | 80,7 | +14,0 [+6,7; +19,8] | 82 | 10 |
| Todas as camadas | 84,2 | 84,3 | +17,6 [+8,6; +27,3] | 62 | 4 |
| Todas as camadas + memória | 81,1 | 82,9 | +16,2 [+9,1; +21,4] | 90 | 10 |

"Ausente": a arritmia apareceu somente depois dos 5 minutos. São 3 pacientes e 200 batimentos em V (198 do registro 201) e 8 pacientes e 158 batimentos em S.

## Regra para o `EXPERIMENTO.md`

> Opção principal: todas as camadas + memória, taxa 1e-3, 50 passos, 5 minutos. Foi escolhida nos pacientes de treino porque teve ganho próximo ao das demais e a maior sensibilidade a V ausente na calibração. O DS2 será usado uma vez, e as quatro opções serão relatadas. Medida principal: diferença do F1 médio de N, S e V em relação à KAN sem calibração, com intervalo de 95% por paciente. Medida secundária: sensibilidade a S e V nos pacientes em que a classe apareceu somente depois da calibração.

## FAN: por que testar e o que foi observado

A FAN (Dong et al., 2025) substitui parte das ativações por seno e cosseno de combinações das entradas. O teste verifica se essa forma periódica ajuda na classificação de batimentos. Cada FAN é comparada a uma rede com as mesmas larguras.

Validação cruzada nos pacientes de treino, F1 médio de N, S e V, 3 sementes:

| Entrada | Rede de controle | FAN | Diferença [IC95 por paciente] |
|---|---|---|---|
| 66 features, 3 épocas | MLP: 61,7 (6.632 parâmetros) | 65,9 (5.040 parâmetros) | +4,3 [+1,6; +7,9] |
| Sinal, 1 época | CNN1D: 61,0 | 64,1 | +3,0 [+0,5; +5,8] |
| Sinal, 3 épocas | CNN1D: 63,6 | 64,5 | +0,9 [-2,1; +2,7] |
| Sinal, 5 épocas | CNN1D: 62,8 | 64,8 | +1,9 [-2,8; +4,9] |

Na mesma validação, a KAN de referência teve 65,8, com 17.472 parâmetros. Nas 66 features, o seno e o cosseno agem sobre os valores das features. No sinal, agem sobre as saídas das convoluções.

## Como relatar

- Informar que as features usam o RR médio e a amplitude do registro inteiro do paciente.
- Apresentar a calibração em tabela própria, porque ela usa dados do paciente avaliado.
- Informar qual amostra foi usada na validação cruzada: o README traz 58,8% para a KAN com 5.000 batimentos N; com todos os 38.230 batimentos N, o macro-F1 é cerca de 50%. Os números deste arquivo usam todos os batimentos.
