# =============================================================================
# features_estruturais.py (moved to src/features/extract.py)
# =============================================================================
import numpy as np
import pandas as pd
import pywt
from scipy.stats import skew as _scipy_skew, kurtosis as _scipy_kurtosis


# Segmentos (quase) constantes fazem skew/kurtosis do scipy devolverem NaN
# ou valores sem sentido (cancelamento catastrófico). Por convenção, a
# distribuição de um segmento constante tem assimetria e curtose em excesso = 0.
_STD_MIN = 1e-6   # mV — muito abaixo da resolução do MIT-BIH (0,005 mV)

def skew(x):
    x = np.asarray(x, dtype=np.float64)
    if np.std(x) < _STD_MIN:
        return 0.0
    v = _scipy_skew(x)
    return float(v) if np.isfinite(v) else 0.0

def kurtosis(x):
    x = np.asarray(x, dtype=np.float64)
    if np.std(x) < _STD_MIN:
        return 0.0
    v = _scipy_kurtosis(x)
    return float(v) if np.isfinite(v) else 0.0
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks

FS = 360  # frequência de amostragem em Hz

# =============================================================================
# NORMALIZAÇÃO POR PACIENTE
# =============================================================================
# Referências de cada registro geradas por src/data/prepare.py:
#   rr_ref  (amostras) — mediana dos intervalos RR do paciente
#   amp_ref (mV)       — mediana da amplitude pico-a-pico do QRS do paciente
# Intervalos RR são divididos por rr_ref; tudo que está em mV é dividido por
# amp_ref; variâncias e energias (mV²) por amp_ref². Assim as features
# descrevem o batimento RELATIVO ao padrão do próprio paciente, em vez de
# carregarem a "impressão digital" dele (frequência habitual, ganho do eletrodo).
import json
import os
import re

STATS_FILE = os.environ.get("RECORD_STATS_FILE", "data/processed/record_stats.json")
# Derivação efetiva do channel_1 por registro (gravada pelo prepare.py). Sem o
# arquivo (cortes antigos), vale o comportamento anterior: canal 1 sem NaN = V1.
CANAL1_FILE = os.environ.get("CANAL1_FILE", "data/processed/canal1_derivacao.json")
_canal1_cache = None


def canal1_eh_v1(record):
    global _canal1_cache
    if _canal1_cache is None:
        _canal1_cache = {}
        if os.path.exists(CANAL1_FILE):
            with open(CANAL1_FILE) as f:
                _canal1_cache = json.load(f)
    return _canal1_cache.get(str(record), "V1") == "V1"
_REC_PAT   = re.compile(r"_(\d{3})_labeled\.csv$|_src(\d{3})\.csv$")
_stats_cache = None
N_FEATURES    = 60
IDX_V1        = 49    # [49-59]: features da 2ª derivação (V1)
N_FEATURES_V1 = N_FEATURES - IDX_V1
_AMP_MIN = 1e-3   # mV — proteção contra divisão por zero


def record_stats(record):
    global _stats_cache
    if _stats_cache is None:
        with open(STATS_FILE) as f:
            _stats_cache = json.load(f)
    return _stats_cache[record]


def record_from_filename(path):
    m = _REC_PAT.search(os.path.basename(path))
    if m is None:
        raise ValueError(f"Registro (paciente) não identificado no nome: {path}")
    return m.group(1) or m.group(2)


def load_signal_with_structure(file_path):
    df = pd.read_csv(file_path)
    signal  = df['channel_0'].values.astype(np.float32)
    samples = df['sample #'].values.astype(np.int64)
    types   = df['type'].values
    # RR local gravado pelo prepare.py (NaN se o arquivo for antigo ou se o
    # batimento for o 1º do registro)
    rr_local = float(df['rr_local'].iloc[0]) if 'rr_local' in df.columns else float('nan')
    # 2ª derivação: as features de V1 só usam o canal 1 quando ele é V1. O
    # sinal bruto do canal 1 fica em 'canal1' (qualquer derivação) para a
    # linha de base de Huang et al. (2014).
    canal1 = df['channel_1'].values.astype(np.float32) if 'channel_1' in df.columns else None
    if canal1 is not None and not np.isfinite(canal1).all():
        canal1 = None
    record = record_from_filename(file_path)
    v1 = canal1 if (canal1 is not None and canal1_eh_v1(record)) else None

    peak_indices = np.where(types != 'NC')[0]

    if len(peak_indices) != 3:
        return None

    p_prev    = peak_indices[0]
    p_central = peak_indices[1]
    p_next    = peak_indices[2]

    return {
        'signal':    signal,
        'samples':   samples,
        'p_prev':    p_prev,
        'p_central': p_central,
        'p_next':    p_next,
        'record':    record,
        'rr_local':  rr_local,
        'v1':        v1,
        'canal1':    canal1,
    }


def extract_features(signal_data, fs=FS):
    sig       = signal_data['signal']
    samples   = signal_data['samples']
    p_prev    = signal_data['p_prev']
    p_central = signal_data['p_central']
    p_next    = signal_data['p_next']

    n = len(sig)
    features = []

    ref    = record_stats(signal_data['record'])
    RR_REF = float(ref['rr_ref'])
    A      = max(float(ref['amp_ref']), _AMP_MIN)

    rr_pre  = float(samples[p_central] - samples[p_prev])
    rr_post = float(samples[p_next]    - samples[p_central])
    rr_mean = (rr_pre + rr_post) / 2.0

    # [0-1] RR relativo ao ritmo habitual do paciente (1.0 = típico; <1 = prematuro)
    features.append(rr_pre  / RR_REF)
    features.append(rr_post / RR_REF)
    features.append(rr_post / (rr_pre + 1e-6))
    # [3-4] RR absoluto em segundos. Tempo é fisiológico e comparável entre
    # pessoas (não depende do eletrodo), e o RR relativo sozinho falha quando a
    # arritmia domina o registro (ex.: 232, quase todo A: o "típico" é o A).
    features.append(rr_pre  / fs)
    features.append(rr_post / fs)

    amp_prev    = float(sig[p_prev])
    amp_central = float(sig[p_central])
    amp_next    = float(sig[p_next])

    margin = int(0.05 * fs)
    seg_iso_pre  = sig[p_prev  + margin : p_central - margin]
    seg_iso_post = sig[p_central + margin : p_next   - margin]
    baseline     = linha_de_base(sig, p_prev, p_central, p_next, fs)

    amp_central_rel = amp_central - baseline
    amp_prev_rel    = amp_prev    - baseline
    amp_next_rel    = amp_next    - baseline

    # ---- Delimitação do QRS (início/fim medidos, polaridade indiferente) ----
    # Antes: janela fixa de ±60 ms (120 ms) -> a largura nunca passava de
    # 120 ms, justamente o limiar clínico do bloqueio de ramo (L/R), e
    # subida/descida valiam sempre 60 ms. Agora o QRS é delimitado pelo
    # desvio |sinal - baseline| numa busca de ±150 ms.
    qrs_start, qrs_end, pk = delimitar_qrs(sig, baseline, p_prev, p_central, p_next, fs)
    qrs_seg = sig[qrs_start : qrs_end + 1]

    # [5-10] amplitudes sem o nível DC e relativas à amplitude típica do paciente
    features.append(amp_prev_rel    / A)
    features.append(amp_central_rel / A)
    features.append(amp_next_rel    / A)
    features.append(float(np.ptp(qrs_seg)) / A)               # QRS pico-a-pico relativo
    features.append((amp_central_rel - amp_prev_rel) / A)     # central vs anterior
    features.append((amp_central_rel - amp_next_rel) / A)     # central vs posterior

    # [11-14] largura do QRS em segundos (absoluta: >0,12 s = bloqueio de ramo),
    # tempo de subida e de descida, e fração da largura antes do pico
    qrs_width     = float(qrs_end - qrs_start + 1) / fs
    upstroke      = float(pk - qrs_start) / fs
    downstroke    = float(qrs_end - pk) / fs
    qrs_asymmetry = upstroke / qrs_width

    features.append(qrs_width)
    features.append(upstroke)
    features.append(downstroke)
    features.append(qrs_asymmetry)

    pre_seg = sig[p_prev + margin : qrs_start]

    if len(pre_seg) > 5:
        pre_mean   = float(np.mean(pre_seg))
        pre_std    = float(np.std(pre_seg))
        pre_max    = float(np.max(pre_seg))
        pre_skew   = float(skew(pre_seg))
        pre_kurt   = float(kurtosis(pre_seg))
    else:
        pre_mean = pre_std = pre_max = pre_skew = pre_kurt = 0.0

    features.append((pre_mean - baseline) / A)
    features.append(pre_std / A)
    features.append((pre_max  - baseline) / A)
    features.append(pre_skew)
    features.append(pre_kurt)

    post_seg = sig[qrs_end + 1 : p_next - margin]

    if len(post_seg) > 5:
        post_mean  = float(np.mean(post_seg))
        post_std   = float(np.std(post_seg))
        post_max   = float(np.max(post_seg))
        post_skew  = float(skew(post_seg))
        post_kurt  = float(kurtosis(post_seg))
    else:
        post_mean = post_std = post_max = post_skew = post_kurt = 0.0

    features.append((post_mean - baseline) / A)
    features.append(post_std / A)
    features.append((post_max  - baseline) / A)
    features.append(post_skew)
    features.append(post_kurt)

    def area_above_baseline(seg, base):
        if len(seg) == 0:
            return 0.0
        return float(np.sum(seg - base)) / fs

    features.append(area_above_baseline(pre_seg,  baseline) / A)
    features.append(area_above_baseline(qrs_seg,  baseline) / A)
    features.append(area_above_baseline(post_seg, baseline) / A)

    features.append((float(np.var(seg_iso_pre))  if len(seg_iso_pre)  > 5 else 0.0) / A**2)
    features.append(float(np.var(qrs_seg)) / A**2)
    features.append((float(np.var(seg_iso_post)) if len(seg_iso_post) > 5 else 0.0) / A**2)

    win_size = int(0.25 * fs)
    cen_start = max(0,   p_central - win_size)
    cen_end   = min(n,   p_central + win_size)
    cen_seg   = sig[cen_start : cen_end]

    # Sem o nível DC (baseline) e na escala do paciente: FFT ~ A, energia ~ A²
    cen_norm = (cen_seg.astype(np.float64) - baseline) / A
    yf = np.abs(rfft(cen_norm))
    xf = rfftfreq(len(cen_seg), 1 / fs)

    features.append(float(yf[(xf >= 0)  & (xf < 5)].sum()))
    features.append(float(yf[(xf >= 5)  & (xf < 15)].sum()))
    features.append(float(yf[(xf >= 15) & (xf < 40)].sum()))
    features.append(float(yf[(xf >= 40)].sum()))

    coeffs = pywt.wavedec(cen_norm, 'db4', level=4)
    for c in coeffs:
        features.append(float(np.sum(c ** 2)))

    p_wave_window = sig[p_prev + margin : p_central - int(0.04 * fs)]

    if len(p_wave_window) > 10:
        p_wave_max     = float(np.max(p_wave_window) - baseline) / A
        p_wave_present = 1.0 if p_wave_max > 0.05 else 0.0   # 5% da amplitude típica do QRS
        local_max_idx  = int(np.argmax(p_wave_window))
        p_wave_pos_rel = float(local_max_idx) / (len(p_wave_window) + 1e-6)
    else:
        p_wave_max = p_wave_present = p_wave_pos_rel = 0.0

    features.append(p_wave_present)
    features.append(p_wave_max)
    features.append(p_wave_pos_rel)

    features.append(float(skew(pre_seg))     if len(pre_seg)  > 5 else 0.0)
    features.append(float(skew(post_seg))    if len(post_seg) > 5 else 0.0)
    features.append(float(kurtosis(cen_seg)) if len(cen_seg)  > 5 else 0.0)

    # [46-48] RR relativo ao ritmo LOCAL (mediana dos 10 RR anteriores), como nos
    # trabalhos clássicos inter-paciente (de Chazal et al., 2004). Sem RR local
    # disponível, usa o RR de referência do paciente.
    rr_loc = signal_data.get('rr_local', float('nan'))
    if not (np.isfinite(rr_loc) and rr_loc > 0):
        rr_loc = RR_REF
    features.append(rr_pre  / rr_loc)
    features.append(rr_post / rr_loc)
    features.append(rr_loc  / RR_REF)

    # [49-59] 2ª derivação (V1). Sem V1 no registro: NaN, preenchido depois
    # com um valor neutro (mediana do treino) em src/models/pipeline_kan.py.
    v1 = signal_data.get('v1')
    if v1 is not None:
        A1 = max(float(ref.get('amp_ref_1', np.ptp(v1))), _AMP_MIN)
        features += features_v1(v1, p_prev, p_central, p_next,
                                qrs_start, qrs_end, A1, fs)
    else:
        features += [float('nan')] * N_FEATURES_V1

    assert len(features) == N_FEATURES, f"Esperado {N_FEATURES} features, obtido {len(features)}"
    nao_finitas = [i for i, v in enumerate(features) if not np.isfinite(v)
                   and not (v1 is None and i >= IDX_V1)]
    if nao_finitas:
        raise ValueError(f"Features não finitas nos índices {nao_finitas}")
    return features


V1_TERMINAL_S = 0.040   # parte final do QRS (R' do bloqueio direito, S do esquerdo)
V1_SUSTENT_S  = 0.016   # em V1 o QRS é multifásico (r-S-R'): nas trocas de sinal o
                        # desvio passa perto de zero; 8 ms (o do MLII) cortava o r inicial


def features_v1(v1, p_prev, p_central, p_next, qrs_start0, qrs_end0, A1, fs=FS):
    """11 features do QRS em V1, a derivação clássica do bloqueio de ramo.

    Bloqueio de ramo direito (R): QRS largo com rSR' (R terminal positivo,
    "orelha de coelho"). Bloqueio de ramo esquerdo (L): QS ou rS largo,
    predominantemente negativo. Amplitudes relativas a amp_ref_1 (V1 típico
    do paciente). A largura combinada usa o início mais cedo e o fim mais
    tarde entre MLII e V1, como na medição clínica com várias derivações.
    """
    base = linha_de_base(v1, p_prev, p_central, p_next, fs)
    s1, e1, _ = delimitar_qrs(v1, base, p_prev, p_central, p_next, fs, sustent_s=V1_SUSTENT_S)
    q = (np.asarray(v1[s1:e1 + 1], dtype=np.float64) - base) / A1
    m = len(q)

    w1 = float(m) / fs
    w0 = float(qrs_end0 - qrs_start0 + 1) / fs
    wc = float(max(qrs_end0, e1) - min(qrs_start0, s1) + 1) / fs

    r_max = max(float(q.max()), 0.0)          # maior onda positiva (R ou R')
    s_max = max(float(-q.min()), 0.0)         # maior onda negativa (Q/S)
    ptp   = r_max + s_max

    # picos positivos dentro do QRS: 2 ou mais sugere rSR'
    if ptp > 0 and m >= 3:
        picos, _ = find_peaks(q, height=0.10 * ptp, prominence=0.10 * ptp,
                              distance=max(1, int(0.008 * fs)))
        n_picos = float(len(picos))
    else:
        n_picos = 0.0
    pos_r = float(np.argmax(q)) / max(m - 1, 1) if r_max > 0 else 0.0

    t0 = max(0, m - int(V1_TERMINAL_S * fs))
    area_terminal = float(np.sum(q[t0:])) / fs
    abs_q = np.abs(q)
    frac_2a_metade = float(np.sum(abs_q[m // 2:])) / (float(np.sum(abs_q)) + 1e-9)

    return [
        w1,                         # [49] largura do QRS em V1 (s)
        wc,                         # [50] largura combinada MLII+V1 (s)
        max(w0, w1),                # [51] maior largura entre as duas (s)
        float(np.sum(q)) / fs,      # [52] área do QRS em V1 (polaridade)
        r_max,                      # [53] maior deflexão positiva / amp_ref_1
        s_max,                      # [54] maior deflexão negativa / amp_ref_1
        n_picos,                    # [55] nº de picos positivos no QRS (rSR')
        pos_r,                      # [56] posição do maior pico positivo (0-1)
        area_terminal,              # [57] área dos últimos 40 ms (R' > 0, S < 0)
        frac_2a_metade,             # [58] fração da energia na 2ª metade do QRS
        float(np.mean(q < 0)),      # [59] fração do QRS abaixo da linha de base
    ]


def linha_de_base(sig, p_prev, p_central, p_next, fs=FS):
    """Média das medianas dos trechos entre os picos (afastados 50 ms deles)."""
    margin = int(0.05 * fs)
    pre  = sig[p_prev    + margin : p_central - margin]
    post = sig[p_central + margin : p_next    - margin]
    b_pre  = float(np.median(pre))  if len(pre)  > 5 else 0.0
    b_post = float(np.median(post)) if len(post) > 5 else 0.0
    return (b_pre + b_post) / 2.0


QRS_BUSCA_S   = 0.150   # busca ±150 ms em torno da anotação
QRS_PICO_S    = 0.050   # pico principal: maior desvio a até ±50 ms da anotação
QRS_LIMIAR    = 0.15    # fim do QRS: desvio < 15% do desvio do pico...
QRS_SUSTENT_S = 0.008   # ...por pelo menos 8 ms seguidos (ignora entalhes)


def delimitar_qrs(sig, baseline, p_prev, p_central, p_next, fs=FS, sustent_s=QRS_SUSTENT_S):
    """Início, fim e pico do QRS (índices em sig), sem depender da polaridade.

    Usa o desvio d = |sig - baseline|. O pico é o maior desvio perto da
    anotação; a partir dele caminha para os dois lados até d ficar abaixo de
    15% do pico por 8 ms seguidos. A busca não invade os batimentos vizinhos.
    """
    n = len(sig)
    margem = int(0.05 * fs)
    busca  = int(QRS_BUSCA_S * fs)
    lo = max(0,     p_prev + margem, p_central - busca)
    hi = min(n - 1, p_next - margem, p_central + busca)
    if hi - lo < 4:                       # batimentos muito colados
        lo, hi = max(0, p_central - 2), min(n - 1, p_central + 2)

    d = np.abs(np.asarray(sig[lo:hi + 1], dtype=np.float64) - baseline)
    c = p_central - lo
    w = int(QRS_PICO_S * fs)
    k0, k1 = max(0, c - w), min(len(d) - 1, c + w)
    pk = k0 + int(np.argmax(d[k0:k1 + 1]))
    limiar = QRS_LIMIAR * d[pk]
    sustent = max(2, int(round(sustent_s * fs)))

    def andar(passo):
        ultimo_acima, abaixo, i = pk, 0, pk
        while 0 <= i + passo < len(d):
            i += passo
            if d[i] >= limiar:
                ultimo_acima, abaixo = i, 0
            else:
                abaixo += 1
                if abaixo >= sustent:
                    break
        return ultimo_acima

    return lo + andar(-1), lo + andar(+1), lo + pk


def extract_from_file(args):
    """(caminho, fs) -> (features, erro). Função de módulo para poder rodar em
    processos paralelos (ProcessPoolExecutor) em src/models/pipeline_kan.py."""
    path, fs = args
    data = load_signal_with_structure(path)
    if data is None:
        return None, f"{os.path.basename(path)}: não tem exatamente 3 picos"
    try:
        return extract_features(data, fs), None
    except Exception as e:
        return None, f"{os.path.basename(path)}: {e}"


def build_dataset(root_dir, fs=FS):
    import os
    X, y = [], []
    skipped = 0

    for class_name in sorted(os.listdir(root_dir)):
        class_path = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        loaded = 0
        for file in os.listdir(class_path):
            if not file.endswith('.csv'):
                continue

            data = load_signal_with_structure(os.path.join(class_path, file))
            if data is None:
                skipped += 1
                continue

            try:
                feat = extract_features(data, fs)
                X.append(feat)
                y.append(class_name)
                loaded += 1
            except Exception as e:
                skipped += 1

        print(f"  {class_name}: {loaded} amostras carregadas")

    if skipped > 0:
        print(f"  (ignorados: {skipped} arquivos sem 3 picos ou com erro)")

    return np.array(X, dtype=np.float32), np.array(y)
