# Medição no ESP32

O sketch `medicao_esp32.ino` roda um modelo por vez no ESP32 e mede:

- **fidelidade:** a previsão de cada uma das 400 amostras do `dataset.h`, comparada com a do Python, amostra por amostra;
- **tempo de inferência** por batimento;
- **memória:** flash do sketch, RAM estática, heap e pilha.

Para separar o custo do modelo do custo do resto do sketch, compile também o `MODELO 0`. É o mesmo sketch, sem modelo nenhum. A flash e a RAM do modelo são a diferença entre os dois.

## 1. Pegar os headers do run

1. No GitHub, abra **Actions** e entre no run 46732109344 (o run final). O run 46762601528 também serve: o KAN dele é idêntico.
2. Em **Artifacts**, baixe o `kaggle-output`.
3. Dentro do zip, na pasta `firmware/generated_headers/`, estão os headers.
4. Copie estes arquivos para esta pasta (`firmware/medicao_esp32/`):
   - `dataset.h`: 400 batimentos do teste, 50 de cada classe, já padronizados;
   - `kan_model.h`;
   - `xgboost_model.h`;
   - `rf_model.h`: opcional, porque são 12 MB de texto e é provável que não caibam na flash.

Os headers gerados antes de 2/12/2026 têm dois defeitos de exportação, já corrigidos no código:
- o wrapper do `rf_model.h` não compila;
- o `xgboost_model.h` pode ter literais como `3f`, que também não compilam.

Corrija os dois de uma vez:

```
python3 scripts/verificar_esp32.py --corrigir firmware/medicao_esp32
```

O comando não muda nenhum número, só a sintaxe do C++.

## 2. Configurar a Arduino IDE

- **Placa:** pacote "esp32 by Espressif Systems". Escolha a sua placa, por exemplo "ESP32 Dev Module".
- **Partition Scheme:** "Huge APP (3MB No OTA/1MB SPIFFS)". O XGBoost pode não caber na partição padrão de 1,2 MB. Use a mesma partição em todas as compilações, para a comparação ser justa.
- **CPU Frequency:** 240 MHz.
- **Core Debug Level:** None.

## 3. Compilar, gravar e salvar a saída (uma vez por modelo)

Faça isto para `MODELO 0` (base), `1` (KAN), `2` (XGBoost) e, se quiser, `3` (Random Forest):

1. No topo do `.ino`, troque o `#define MODELO`.
2. Clique em **Verificar** e anote as duas linhas do fim da compilação:
   - `Sketch uses X bytes (Y%) of program storage space`;
   - `Global variables use Z bytes`.
   O XGBoost tem 800 funções de árvore e pode levar alguns minutos para compilar.
3. Grave na placa e abra o **Monitor Serial** em 115200.
4. Aperte o botão EN/RST da placa e espere aparecer `FIM`.
5. Copie todo o texto do monitor para um arquivo: `saida_base.txt`, `saida_kan.txt`, `saida_xgboost.txt` (e `saida_rf.txt`, se rodar o RF).

Se o RF der "Sketch too big", esse já é o resultado: o RF não cabe no ESP32. Anote o tamanho que a IDE informou.

## 4. Conferir a fidelidade

```
python3 scripts/verificar_esp32.py --log saida_kan.txt
python3 scripts/verificar_esp32.py --log saida_xgboost.txt
```

O script lê os mesmos headers e recalcula no PC a previsão de cada amostra:
- para o KAN, usa o espelho em NumPy, que o export confere contra o PyTorch;
- para o XGBoost, percorre as árvores.

Ele mostra a concordância ESP32 × Python e lista as amostras que diferirem. Só precisa de NumPy.

No teste em PC deste sketch, com um compilador de PC no lugar do ESP32, a concordância deu 100% para KAN e XGBoost.

O Random Forest fica só com a acurácia. O C++ do micromlgen vota por maioria, e o scikit-learn faz a média das probabilidades. As duas regras discordam em parte das amostras, e o log do export passa a medir essa diferença.

## 5. O que preencher

| | Sketch (bytes) | Flash do modelo (sketch − base) | RAM global (bytes) | RAM do modelo (− base) | Tempo médio (µs) | Tempo máximo (µs) | Concordância com o Python |
|---|---|---|---|---|---|---|---|
| base | | — | | — | | | — |
| KAN | | | | | | | |
| XGBoost | | | | | | | |
| RF | | | | | | | — |

A linha `RESUMO,...` no fim de cada saída já traz acurácia, tempos, tamanho do sketch, heap livre e pilha livre mínima.

**Leitura:**
- A acurácia nessas 400 amostras não é o resultado do TCC. As classes estão balanceadas, 50 de cada, e elas servem só para conferir a fidelidade. Os números do TCC continuam sendo os do teste completo.
- O tempo inclui ler os pesos da flash (com cache). O máximo pega interrupções e falhas de cache; para o texto, o mais representativo é o tempo médio.
- Nenhum modelo usa heap: os pesos ficam na flash, e os buffers são globais.

## E3: o XGBoost do tamanho da KAN (MODELO 4)

O run da branch `e3-xgboost-pequeno` gera também o `xgboost_pequeno_model.h`: um XGBoost reduzido para caber no orçamento da KAN, escolhido pela validação cruzada por paciente (`src/models/xgb_pequeno.py`). Para medir:

1. Baixe o artefato `kaggle-output` desse run e copie desta vez **todos** os headers dele para esta pasta: `dataset.h`, `kan_model.h`, `xgboost_model.h` e `xgboost_pequeno_model.h`. Use o `dataset.h` do mesmo run.
2. Grave e salve a saída de `MODELO 0` (base) e `MODELO 4` (XGBoost pequeno), com as mesmas opções da IDE de antes (Huge APP, 240 MHz). Anote as linhas `Sketch uses ...` e `Global variables use ...` das duas compilações. A flash do modelo é a diferença entre elas; a estimativa do pipeline está no log do run.
3. Confira a fidelidade: `python3 scripts/verificar_esp32.py --log saida_xgboost_pequeno.txt`.
