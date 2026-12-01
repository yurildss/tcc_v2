# =============================================================================
# src/export/generate_scaler_h.py
# =============================================================================
# Gera scaler.h (média e desvio do StandardScaler do treino) para o ESP32.
# Restaurado da versão original (gerar_scaler_h.py, commit 123a194).
# =============================================================================
import os

# Nomes das 66 features: 63 de src/features/extract.py + 3 escores de Huang
# (src/features/huang.py, acrescentados em src/models/pipeline_kan.py). Com
# USAR_HUANG=0 o scaler tem só as 63 primeiras (os escores são as últimas).
FEATURE_NAMES = [
    # Bloco 1 — RR Intervals [0-4]
    "RR_pre / RR medio do paciente",
    "RR_post / RR medio do paciente",
    "Razao RR post/pre",
    "RR_pre (s)",
    "RR_post (s)",
    # Bloco 2 — Amplitudes [5-10]
    "Amp pico anterior (rel. baseline) / amp_ref",
    "Amp pico central (rel. baseline) / amp_ref",
    "Amp pico posterior (rel. baseline) / amp_ref",
    "QRS pico-a-pico / amp_ref",
    "(Amp central - anterior) / amp_ref",
    "(Amp central - posterior) / amp_ref",
    # Bloco 3 — Morfologia QRS [11-14]
    "Largura QRS medida (s)",
    "QRS: inicio ate pico (s)",
    "QRS: pico ate fim (s)",
    "QRS: fracao antes do pico",
    # Bloco 4 — Segmento pre-QRS [15-19]
    "Pre-QRS: mean - baseline / amp_ref",
    "Pre-QRS: std / amp_ref",
    "Pre-QRS: max (onda P?) / amp_ref",
    "Pre-QRS: skewness",
    "Pre-QRS: kurtosis",
    # Bloco 5 — Segmento pos-QRS [20-24]
    "Pos-QRS: mean - baseline / amp_ref",
    "Pos-QRS: std / amp_ref",
    "Pos-QRS: max (onda T?) / amp_ref",
    "Pos-QRS: skewness",
    "Pos-QRS: kurtosis",
    # Bloco 6 — Areas [25-27]
    "Area segmento pre / amp_ref",
    "Area segmento QRS / amp_ref",
    "Area segmento pos / amp_ref",
    # Bloco 7 — Variancia [28-30]
    "Variancia isoeletrica pre / amp_ref^2",
    "Variancia QRS / amp_ref^2",
    "Variancia isoeletrica pos / amp_ref^2",
    # Bloco 8 — FFT do QRS [31-34]
    "FFT <5 Hz / amp_ref",
    "FFT 5-15 Hz / amp_ref",
    "FFT 15-40 Hz / amp_ref",
    "FFT >40 Hz / amp_ref",
    # Bloco 9 — Wavelet do QRS [35-39]
    "Wavelet energia lv1 (detalhe) / amp_ref^2",
    "Wavelet energia lv2 (detalhe) / amp_ref^2",
    "Wavelet energia lv3 (detalhe) / amp_ref^2",
    "Wavelet energia lv4 (detalhe) / amp_ref^2",
    "Wavelet energia approx / amp_ref^2",
    # Bloco 10 — Onda P [40-42]
    "Onda P: pico da P -> inicio do QRS (s)",
    "Onda P: amplitude / amp_ref",
    "Onda P: variancia da janela / amp_ref^2",
    # Bloco 11 — QRS pela inclinacao e S terminal [43-44]; curtose [45]
    "Largura QRS pela inclinacao MLII (s)",
    "S terminal em MLII: duracao (s)",
    "Kurtosis QRS central",
    # Bloco 12 — RR local (media dos 10 RR anteriores) [46-48]
    "RR_pre / RR local medio",
    "RR_post / RR local medio",
    "RR local medio / RR medio do paciente",
    # Bloco 13 — 2a derivacao (V1) [49-62]; sem V1: mediana do treino
    "V1: largura QRS (s)",
    "Largura QRS combinada MLII+V1 (s)",
    "Maior largura QRS entre MLII e V1 (s)",
    "V1: area do QRS / amp_ref_1",
    "V1: maior deflexao positiva / amp_ref_1",
    "V1: maior deflexao negativa / amp_ref_1",
    "V1: no de picos positivos no QRS (rSR')",
    "V1: posicao do maior pico positivo (0-1)",
    "V1: area dos ultimos 40 ms / amp_ref_1",
    "V1: fracao da energia na 2a metade do QRS",
    "V1: fracao do QRS abaixo da linha de base",
    "V1: inicio do QRS -> pico do R (s)",
    "V1: largura QRS pela inclinacao (s)",
    "Largura QRS pela inclinacao MLII+V1 (s)",
    # Bloco 14 — escores lineares de Huang et al. (2014) [63-65]; sem canal 1: mediana
    "Huang N x L (centroide)",
    "Huang N x R (ICA + LDA)",
    "Huang L x R (SVM linear)",
]

assert len(FEATURE_NAMES) == 66


def generate_scaler_h(scaler, encoder, output_path="firmware/generated_headers/scaler.h"):
    means, stds = scaler.mean_, scaler.scale_
    num_features = len(means)
    class_names  = list(encoder.classes_)
    num_classes  = len(class_names)
    assert num_features in (len(FEATURE_NAMES) - 3, len(FEATURE_NAMES)), (
        f"scaler tem {num_features} features, esperado {len(FEATURE_NAMES) - 3} ou {len(FEATURE_NAMES)}")
    nomes = FEATURE_NAMES[:num_features]

    class_map = ", ".join(f"{i}={c}" for i, c in enumerate(class_names))
    lines = [
        "// scaler.h — gerado automaticamente por src/export/generate_scaler_h.py",
        "// NAO edite manualmente.",
        f"// Features: {num_features}  |  Classes: {num_classes}",
        "",
        "#ifndef SCALER_H",
        "#define SCALER_H",
        "",
        f"#define NUM_FEATURES {num_features}",
        f"#define NUM_CLASSES  {num_classes}",
        "",
        f"// Classes: {class_map}",
        "",
        "const float SCALER_MEAN[] = {",
    ]
    lines += [f"    {v:.8f}f,  // [{i:2d}] {n}" for i, (v, n) in enumerate(zip(means, nomes))]
    lines += ["};", "", "const float SCALER_STD[] = {"]
    lines += [f"    {v:.8f}f,  // [{i:2d}] {n}" for i, (v, n) in enumerate(zip(stds, nomes))]
    lines += ["};", ""]
    # Corte das caudas aplicado DEPOIS da padronização (pipeline_kan.py):
    # x = clamp((x - MEAN) / STD, CLIP_LO, CLIP_HI)
    if hasattr(scaler, "clip_lo_"):
        lines += ["#define SCALER_TEM_CLIP 1", "const float SCALER_CLIP_LO[] = {"]
        lines += [f"    {v:.8f}f,  // [{i:2d}] {n}" for i, (v, n) in enumerate(zip(scaler.clip_lo_, nomes))]
        lines += ["};", "", "const float SCALER_CLIP_HI[] = {"]
        lines += [f"    {v:.8f}f,  // [{i:2d}] {n}" for i, (v, n) in enumerate(zip(scaler.clip_hi_, nomes))]
        lines += ["};", ""]
    lines += ["#endif // SCALER_H", ""]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  scaler.h gerado em {output_path} ({num_features} features, classes: {class_map})")
    return output_path
