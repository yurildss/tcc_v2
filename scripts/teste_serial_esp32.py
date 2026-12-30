#!/usr/bin/env python3
# =============================================================================
# scripts/teste_serial_esp32.py — roda o teste inteiro no ESP32 pela serial
# =============================================================================
# Manda as features de cada batimento do teste (teste_completo.npz, gerado pelo
# pipeline em firmware/generated_headers) para o ESP32 com o
# firmware/teste_serial_esp32 gravado, recebe a classe prevista pela placa e
# calcula as métricas do TCC com essas previsões:
#   - AAMI sem marcapasso (protocolo principal) e com todos os registros,
#     com a mesma função do pipeline (src/analysis/aami.py);
#   - 8 classes (acurácia e macro-F1);
#   - concordância ESP32 x Python, batimento por batimento;
#   - tempo de inferência na placa (média, mínimo, máximo).
#
# As previsões vão sendo gravadas num CSV: se a conexão cair, rodar de novo
# continua de onde parou.
#
# Uso (na raiz do repositório):
#   pip install pyserial numpy
#   python3 scripts/teste_serial_esp32.py --porta COM5 --dados caminho/teste_completo.npz
#   (Linux/Mac: --porta /dev/ttyUSB0 ou /dev/cu.usbserial-...)
# =============================================================================
import argparse
import os
import struct
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from src.analysis.aami import avaliar_aami, relatorio_aami  # noqa: E402


def conectar(porta, baud):
    import serial   # pyserial
    from serial.tools import list_ports
    try:
        s = serial.Serial(porta, baud, timeout=5)
    except serial.SerialException as e:
        portas = [f"  {p.device}  ({p.description})" for p in list_ports.comports()]
        raise SystemExit(f"Não consegui abrir a porta {porta}: {e}\n"
                         + ("Portas encontradas neste computador:\n" + "\n".join(portas) if portas
                            else "Nenhuma porta serial encontrada: a placa está conectada pelo USB?")
                         + "\nSe a porta certa aparece mas dá 'acesso negado', feche o Monitor Serial da Arduino IDE.")
    time.sleep(2.0)                 # abrir a porta reinicia a maioria das placas
    s.reset_input_buffer()
    for _ in range(5):
        s.write(b"?")
        linha = s.readline().decode("ascii", errors="replace").strip()
        while linha and not linha.startswith("PRONTO"):
            linha = s.readline().decode("ascii", errors="replace").strip()
        if linha.startswith("PRONTO"):
            _, modelo, n_feat, max_lote, mhz = linha.split(",")
            return s, modelo, int(n_feat), int(max_lote), int(mhz)
        time.sleep(1.0)
    raise SystemExit("O ESP32 não respondeu. Confira a porta, o baud (921600) e se o "
                     "firmware/teste_serial_esp32 está gravado na placa.")


def ler_exato(s, n):
    buf = s.read(n)
    if len(buf) != n:
        raise TimeoutError(f"esperava {n} bytes, chegaram {len(buf)}")
    return buf


def enviar_lote(s, X):
    n = len(X)
    s.write(struct.pack("<BBB", 0xAA, 0x55, n) + np.ascontiguousarray(X, dtype="<f4").tobytes())
    cab = ler_exato(s, 2)
    if cab[0] == 0xEE:
        raise IOError(f"o ESP32 recusou o lote (código {cab[1]})")
    if cab[0] != 0xCC or cab[1] != n:
        raise IOError(f"resposta inesperada: {cab.hex()}")
    corpo = ler_exato(s, 5 * n)
    pred = [corpo[5 * k] for k in range(n)]
    ciclos = [struct.unpack_from("<I", corpo, 5 * k + 1)[0] for k in range(n)]
    return pred, ciclos


def f1_macro(y, p, n_classes):
    f1 = []
    for c in range(n_classes):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return 100.0 * float(np.mean(f1))


def main():
    ap = argparse.ArgumentParser(description="Teste inteiro no ESP32 pela serial")
    ap.add_argument("--porta", required=True, help="porta serial do ESP32 (ex.: COM5, /dev/ttyUSB0)")
    ap.add_argument("--dados", required=True, help="teste_completo.npz (artefato do run)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--lote", type=int, default=16, help="batimentos por mensagem (até o max_lote da placa)")
    ap.add_argument("--saida", help="CSV das previsões (padrão: previsoes_esp32_<modelo>.csv)")
    ap.add_argument("--limite", type=int, help="só os primeiros N batimentos (para testar a conexão)")
    a = ap.parse_args()

    if not os.path.exists(a.dados):
        raise SystemExit(f"Arquivo não encontrado: {a.dados}\n"
                         "Use o caminho do teste_completo.npz que veio no zip do artefato, por exemplo:\n"
                         "  --dados firmware/teste_serial_esp32/teste_completo.npz  (se você o copiou para lá)")
    d = np.load(a.dados)
    X, y, r = d["X"].astype(np.float32), d["y"].astype(np.int64), d["r"].astype(str)
    classes = np.array([str(c) for c in d["classes"]])
    n_total = len(y) if not a.limite else min(a.limite, len(y))

    s, modelo, n_feat, max_lote, mhz = conectar(a.porta, a.baud)
    print(f"ESP32 pronto: {modelo}, {n_feat} features, lotes de até {max_lote}, CPU {mhz} MHz")
    if n_feat != X.shape[1]:
        raise SystemExit(f"o modelo da placa espera {n_feat} features e o npz tem {X.shape[1]}")
    lote = max(1, min(a.lote, max_lote))

    saida = a.saida or f"previsoes_esp32_{modelo.lower()}.csv"
    feitos = {}
    if os.path.exists(saida):
        for linha in open(saida, encoding="utf-8").read().splitlines()[1:]:
            i, _, p, c = linha.split(",")
            feitos[int(i)] = (int(p), int(c))
        print(f"Continuando: {len(feitos)} batimentos já estavam em {saida}")
    else:
        with open(saida, "w", encoding="utf-8") as f:
            f.write("indice,rotulo,previsao_esp32,ciclos\n")

    faltam = [i for i in range(n_total) if i not in feitos]
    t0, n_feitos_agora = time.time(), 0
    with open(saida, "a", encoding="utf-8") as f:
        for ini in range(0, len(faltam), lote):
            idx = faltam[ini:ini + lote]
            for tentativa in range(3):
                try:
                    pred, ciclos = enviar_lote(s, X[idx])
                    break
                except (IOError, TimeoutError) as e:
                    print(f"  aviso: {e}; reenviando (tentativa {tentativa + 2}/3)")
                    time.sleep(0.5)
                    s.reset_input_buffer()
            else:
                raise SystemExit("A conexão falhou 3 vezes seguidas. Rode de novo para continuar de onde parou.")
            for i, p, c in zip(idx, pred, ciclos):
                feitos[i] = (p, c)
                f.write(f"{i},{y[i]},{p},{c}\n")
            n_feitos_agora += len(idx)
            if n_feitos_agora % 2000 < lote or ini + lote >= len(faltam):
                f.flush()
                dt = time.time() - t0
                resta = (len(faltam) - n_feitos_agora) * dt / n_feitos_agora
                print(f"  {len(feitos)}/{n_total} batimentos | {n_feitos_agora / dt:.0f}/s | "
                      f"faltam ~{resta / 60:.1f} min", flush=True)
    s.close()

    # ---- métricas com as previsões da placa ----
    idx = np.arange(n_total)
    p = np.array([feitos[i][0] for i in idx])
    ciclos = np.array([feitos[i][1] for i in idx], dtype=np.float64)
    yy, rr = y[idx], r[idx]
    print("\n" + "=" * 70)
    print(f"{modelo} NO ESP32 — {n_total} batimentos do teste")
    print("=" * 70)
    res = avaliar_aami(classes[yy], classes[p], rr)
    print(relatorio_aami(f"{modelo} (ESP32)", res))
    print(f"8 classes: acurácia {100.0 * np.mean(p == yy):.2f}% | macro-F1 {f1_macro(yy, p, len(classes)):.2f}%")

    chave = {"KAN": "pred_kan", "XGBoost": "pred_xgb", "XGBoost-pequeno": "pred_xgb_pequeno"}.get(modelo)
    if chave in d:
        py = d[chave].astype(np.int64)[idx]
        dif = np.flatnonzero(py != p)
        print(f"Concordância ESP32 x Python, batimento por batimento: {100.0 * (1 - len(dif) / n_total):.3f}% "
              f"({n_total - len(dif)} de {n_total})")
        for i in dif[:10]:
            print(f"  batimento {i} (registro {rr[i]}): rótulo {classes[yy[i]]}, Python {classes[py[i]]}, "
                  f"ESP32 {classes[p[i]]}")
        res_py = avaliar_aami(classes[yy], classes[py], rr)["sem_marcapasso"]
        print(f"Python, mesmo teste: AAMI sem marcapasso acurácia {res_py['acc']:.2f}% | "
              f"macro-F1 {res_py['macro_f1']:.2f}%")
    us = ciclos / mhz
    print(f"Tempo de inferência na placa: médio {us.mean():.1f} us | mínimo {us.min():.1f} us | "
          f"máximo {us.max():.1f} us ({n_total} batimentos, {mhz} MHz)")
    print(f"Previsões em {saida}")


if __name__ == "__main__":
    main()
