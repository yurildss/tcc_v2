# Teste inteiro no ESP32, pela serial

O teste inter-paciente tem dezenas de milhares de batimentos, e as features deles não cabem na flash. Por isso o PC manda as features de cada batimento pela serial, o ESP32 roda o modelo e devolve a classe prevista. Com essas previsões, feitas na placa, o script calcula as mesmas métricas do TCC (AAMI sem marcapasso, AAMI com todos os registros e 8 classes). Ele também confere, batimento por batimento, se o ESP32 previu o mesmo que o Python.

## 1. Arquivos

1. Baixe o artefato `kaggle-output` do run que gerou o `teste_completo.npz`. É um run a partir de 2/12/2026; os anteriores não têm esse arquivo.
2. Dentro do zip, em `firmware/generated_headers/`, estão:
   - `teste_completo.npz`: as features do teste, os rótulos, os registros e as previsões do Python;
   - `kan_model.h` e `xgboost_model.h`: copie os dois para esta pasta (`firmware/teste_serial_esp32/`).
3. No PC, instale as dependências: `pip install pyserial numpy`.

Use o `kan_model.h` e o `xgboost_model.h` do mesmo run do `teste_completo.npz`. Os do run final também servem, porque o KAN e o XGBoost são idênticos. Mesmo assim, a conferência batimento por batimento é o que garante.

## 2. Gravar a placa

Na Arduino IDE, use as mesmas opções da medição:
- Partition Scheme "Huge APP (3MB No OTA/1MB SPIFFS)";
- CPU a 240 MHz.

No topo do `teste_serial_esp32.ino`, escolha `#define MODELO 1` (KAN) ou `2` (XGBoost) e grave. Não abra o Monitor Serial: quem usa a porta é o script.

## 3. Rodar

Na raiz do repositório:

```
python3 scripts/teste_serial_esp32.py --porta COM5 --dados caminho/teste_completo.npz
```

No Linux, a porta é algo como `/dev/ttyUSB0`; no Mac, `/dev/cu.usbserial-...`. Na Arduino IDE, ela aparece em Ferramentas → Porta.

- **Teste rápido:** comece com `--limite 500` para ver se a conexão funciona.
- **Tempo:** o teste inteiro leva uns 10 minutos para o KAN e uns 15 para o XGBoost.
- **Previsões:** vão para `previsoes_esp32_kan.csv` (ou `_xgboost`). Se a conexão cair, rode o mesmo comando de novo e ele continua de onde parou.
- **Erros na serial:** se aparecerem muitos, use `--baud 460800` e mude o `BAUD` no `.ino` para o mesmo valor.

Depois, regrave a placa com `MODELO 2` e rode de novo para o XGBoost.

## 4. O que sai

- **Tabelas AAMI** (sem marcapasso e com todos os registros), com Se, +P e F1 por classe, calculadas com as previsões do ESP32 pela mesma função do pipeline (`src/analysis/aami.py`).
- **8 classes:** acurácia e macro-F1.
- **Concordância ESP32 × Python, batimento por batimento:** o número que mostra a fidelidade no teste inteiro. Ao lado sai o resultado do Python no mesmo teste, para comparar.
- **Tempo de inferência na placa:** média, mínimo e máximo no teste inteiro.

Guarde a saída inteira e o CSV; eles são a evidência para o texto.

## E3: o XGBoost do tamanho da KAN (MODELO 4)

Use o `teste_completo.npz` e o `xgboost_pequeno_model.h` do run da branch `e3-xgboost-pequeno` (o `.npz` desse run traz as previsões do Python para ele, em `pred_xgb_pequeno`). Copie o header para esta pasta, grave com `#define MODELO 4` e rode o mesmo comando:

```
python3 scripts/teste_serial_esp32.py --porta COM5 --dados caminho/teste_completo.npz
```

As previsões vão para `previsoes_esp32_xgboost-pequeno.csv`. A concordância ESP32 x Python e o tempo por batimento saem como para os outros modelos.
