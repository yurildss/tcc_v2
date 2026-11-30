# =============================================================================
# augmentation_ecg.py (moved to src/data/augment.py)
# =============================================================================
import os
import random
import shutil
import numpy as np
import pandas as pd
from collections import defaultdict

# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

# Roda DEPOIS do split: lê apenas os originais dos registros de TREINO.
# Val e test nunca passam por aqui.
INPUT_DIR  = os.environ.get("AUG_INPUT",  "data/processed/train_orig")
OUTPUT_DIR = os.environ.get("AUG_OUTPUT", "data/processed/split/train")
# Roda 2 vezes no pipeline: treino da fase 1 (20 pacientes) e treino final da
# fase 2 (24 pacientes: AUG_INPUT=train_full_orig, AUG_OUTPUT=split/train_full).
SEED       = 42
FS         = 360

# Bases extras (EXTRA_DB no ingest.py, ex.: SVDB) — só aparecem no treino.
# FRAC_EXTRA = fração MÁXIMA de cada classe que pode vir da base extra. Com a
# mesma fração em N, A e V, a base de origem deixa de "dizer" a classe (senão
# quase todo A viria da SVDB e quase todo N do MIT-BIH, e o modelo poderia
# aprender a reconhecer a base em vez do batimento). O augmentation usa só
# originais do MIT-BIH quando existem.
EXTRA_JSON = "data/raw/extra_records.json"
FRAC_EXTRA = float(os.environ.get("FRAC_EXTRA", "0.5"))


def _carregar_extras():
    if not os.path.exists(EXTRA_JSON):
        return set()
    import json
    with open(EXTRA_JSON) as f:
        return {str(r) for recs in json.load(f).values() for r in recs}


REGISTROS_EXTRA = _carregar_extras()

# Derivação efetiva do channel_1 (prepare.py). O canal 1 entra no
# augmentation sempre que existe (qualquer derivação): os escores de Huang
# usam o canal 1 de todos os registros, e o esticamento no tempo muda o
# comprimento do batimento, então os dois canais precisam da mesma transformação.
CANAL1_JSON = "data/processed/canal1_derivacao.json"
if os.path.exists(CANAL1_JSON):
    import json as _json
    with open(CANAL1_JSON) as _f:
        CANAL1 = _json.load(_f)
else:
    CANAL1 = {}


def eh_extra(fname):
    return fname.rsplit('_', 2)[-2] in REGISTROS_EXTRA   # ..._<record>_labeled.csv

# Classes que recebem augmentation (as demais só copiam/subsamplelam)
# L entra: no treino inter-paciente sobram ~3.900 L (2 pacientes) e a meta é
# 8.075; sem augmentation a classe ficava com metade das amostras das outras.
CLASSES_AUG = {'A', 'B', 'F', 'L', 'R', 'V', 'f'}

# Metas finais por classe
METAS = {
    'A':  6000,
    'B':  8000,
    'F':  4000,
    'L':  8075,
    'N': 10000,
    'R':  8000,
    'V':  8000,
    'f':  4000,
}

# Parâmetros de cada técnica
PARAMS = {
    'esticamento':     {'fator_range':  (0.94, 1.06)},
    'jitter':          {'noise_factor': (0.002, 0.008)},
    'amplitude_scale': {'scale_range':  (0.85, 1.15)},
    'baseline_wander': {'freq_range':   (0.05, 0.5),
                        'amp_range':    (0.01, 0.05)},
    'smooth':          {'window_range': (2, 4)},
}

# =============================================================================
# TÉCNICAS INDIVIDUAIS
# =============================================================================
# Cada técnica recebe uma LISTA de canais (channel_0 e, se houver V1,
# channel_1) e aplica a MESMA transformação em todos: mesmo deslocamento,
# mesma escala, mesma oscilação de linha de base (frequência e fase), mesma
# janela de suavização. Só o ruído do jitter é independente por canal.
# Os sorteios do channel_0 usam os geradores de sempre (random/np.random) na
# mesma ordem de antes; o que o channel_1 precisa a mais vem de RNG_CANAL1.
# Assim o channel_0 aumentado é idêntico ao da linha de base com 1 derivação.
RNG_CANAL1 = np.random.default_rng(SEED + 1)


def t_esticamento(canais, samples, tipos, fator_range=(0.94, 1.06)):
    """Estica ou comprime o batimento inteiro no tempo (fator ±6%).

    Substitui o antigo 'timeshift', que só somava uma constante ao 'sample #':
    como RR e posições são diferenças, o batimento saía IDÊNTICO ao original.
    Aqui o segmento (pico anterior -> pico posterior) é reamostrado por
    interpolação linear: o RR, a largura do QRS e as ondas mudam pelo mesmo
    fator, como numa frequência cardíaca um pouco diferente. As anotações vão
    para a posição correspondente; o 'sample #' segue contínuo a 360 Hz.
    """
    fator = random.uniform(*fator_range)
    n = len(samples)
    m = int(round((n - 1) * fator)) + 1
    x_novo = np.linspace(0, n - 1, m)
    x_orig = np.arange(n)
    canais_novos = [np.interp(x_novo, x_orig, c).astype(np.float32) for c in canais]
    tipos_novos = np.full(m, 'NC', dtype=object)
    for i in np.flatnonzero(tipos != 'NC'):
        tipos_novos[int(round(i * (m - 1) / (n - 1)))] = tipos[i]
    samples_novos = samples[0] + np.arange(m, dtype=np.int64)
    return canais_novos, samples_novos, tipos_novos, fator

def t_jitter(canais, samples, noise_factor=(0.002, 0.008)):
    factor = random.uniform(*noise_factor)
    saida = []
    for k, c in enumerate(canais):
        gerar = np.random.normal if k == 0 else RNG_CANAL1.normal
        noise = gerar(0, np.std(c) * factor, size=len(c)).astype(np.float32)
        saida.append(c + noise)
    return saida, samples

def t_amplitude_scale(canais, samples, scale_range=(0.85, 1.15)):
    escala = random.uniform(*scale_range)
    return [c * escala for c in canais], samples

def t_baseline_wander(canais, samples,
                      freq_range=(0.05, 0.5), amp_range=(0.01, 0.05)):
    amp_rel = random.uniform(*amp_range)          # fração do pico-a-pico de cada canal
    freq    = random.uniform(*freq_range)
    phase   = random.uniform(0, 2 * np.pi)
    onda    = np.sin(2 * np.pi * freq * (samples / FS) + phase)
    return [c + (amp_rel * np.ptp(c) * onda).astype(np.float32) for c in canais], samples

def t_smooth(canais, samples, window_range=(2, 4)):
    w      = random.randint(*window_range)
    kernel = np.ones(w, dtype=np.float32) / w
    saida = []
    for c in canais:
        padded = np.pad(c, (w // 2, w - w // 2 - 1), mode='edge')
        saida.append(np.convolve(padded, kernel, mode='valid').astype(np.float32))
    return saida, samples

TECNICAS_FN = {
    'esticamento':     t_esticamento,
    'jitter':          t_jitter,
    'amplitude_scale': t_amplitude_scale,
    'baseline_wander': t_baseline_wander,
    'smooth':          t_smooth,
}

# =============================================================================
# APLICADOR COM COMBINAÇÃO ALEATÓRIA
# =============================================================================

def aplicar_combinacao(canais, samples, tipos):
    """Aplica 1 a 3 técnicas sorteadas. Devolve canais, sample #, tipos (o
    esticamento muda o comprimento e a posição das anotações) e o fator de
    tempo aplicado (1.0 sem esticamento), usado para escalar o RR local."""
    todas = list(TECNICAS_FN.keys())

    n_tec = random.choices([1, 2, 3], weights=[0.3, 0.5, 0.2])[0]
    escolhidas = random.sample(todas, n_tec)

    sig_aug  = [c.copy().astype(np.float32) for c in canais]
    smp_aug  = samples.copy()
    tip_aug  = tipos.copy()
    fator    = 1.0

    for tec in escolhidas:
        fn     = TECNICAS_FN[tec]
        params = PARAMS[tec]
        if tec == 'esticamento':
            sig_aug, smp_aug, tip_aug, fator = fn(sig_aug, smp_aug, tip_aug, **params)
        else:
            sig_aug, smp_aug = fn(sig_aug, smp_aug, **params)

    return sig_aug, smp_aug, tip_aug, fator, escolhidas

# =============================================================================
# CARREGAMENTO DOS ORIGINAIS
# =============================================================================

def carregar_originais(classe):
    path = os.path.join(INPUT_DIR, classe)
    if not os.path.exists(path):
        return []
    result = []
    for fname in sorted(os.listdir(path)):
        if not fname.endswith('.csv'):
            continue
        try:
            df = pd.read_csv(os.path.join(path, fname))
            if 'channel_0' not in df.columns or 'sample #' not in df.columns:
                continue
            if 'type' not in df.columns:
                df['type'] = 'NC'
            result.append({'fname': fname, 'df': df})
        except Exception:
            continue
    return result

# =============================================================================
# LOOP PRINCIPAL
# =============================================================================

random.seed(SEED)
np.random.seed(SEED)

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)   # evita misturar com execuções anteriores
for cls in METAS:
    os.makedirs(os.path.join(OUTPUT_DIR, cls), exist_ok=True)

print("=" * 65)
print("Data Augmentation — ECG MIT-BIH")
print("=" * 65)

resumo = {}

for cls in sorted(METAS.keys()):
    meta      = METAS[cls]
    originais = carregar_originais(cls)
    n_orig    = len(originais)

    if n_orig == 0:
        print(f"\n  {cls}: NENHUM ARQUIVO ORIGINAL — pulando")
        continue

    print(f"\n  Classe {cls}: {n_orig:,} originais → meta {meta:,}")

    out_path = os.path.join(OUTPUT_DIR, cls)

    # ---- Seleciona quantos originais copiar ----
    extras = [o for o in originais if eh_extra(o['fname'])]
    if not extras:
        # Comportamento original (só MIT-BIH): mesmo sorteio de sempre
        if n_orig >= meta:
            selecionados = random.sample(originais, meta)
            print(f"    Subsample: {n_orig:,} → {meta:,} originais")
        else:
            selecionados = originais
        pool_aug = selecionados
    else:
        mit = [o for o in originais if not eh_extra(o['fname'])]
        n_extra = min(len(extras), int(round(meta * FRAC_EXTRA)))
        # Classe sem augmentation e com MIT-BIH insuficiente: completa com extras
        if cls not in CLASSES_AUG and len(mit) < meta - n_extra:
            n_extra = min(len(extras), meta - len(mit))
        n_mit = meta - n_extra
        mit_sel   = random.sample(mit, n_mit) if len(mit) > n_mit else mit
        extra_sel = random.sample(extras, n_extra) if len(extras) > n_extra else extras
        selecionados = mit_sel + extra_sel
        pool_aug = mit_sel if mit_sel else extra_sel
        print(f"    MIT-BIH: {len(mit):,} originais → {len(mit_sel):,} | "
              f"extra: {len(extras):,} → {len(extra_sel):,} (máx. {FRAC_EXTRA:.0%} da meta)")

    # Copia originais selecionados
    for item in selecionados:
        dst = os.path.join(out_path, item['fname'])
        if not os.path.exists(dst):
            src = os.path.join(INPUT_DIR, cls, item['fname'])
            shutil.copy2(src, dst)

    n_copiados       = len(selecionados)
    n_aug_necessario = max(0, meta - n_copiados)

    print(f"    Originais copiados : {n_copiados:,}")
    print(f"    Aug necessário     : {n_aug_necessario:,}")

    # ---- Augmentation (só para classes deficitárias) ----
    if n_aug_necessario == 0 or cls not in CLASSES_AUG:
        resumo[cls] = {'originais': n_copiados, 'aug': 0, 'total': n_copiados}
        continue

    tec_counter  = defaultdict(int)
    aug_gerado   = 0
    tentativas   = 0
    max_tent     = n_aug_necessario * 15

    while aug_gerado < n_aug_necessario and tentativas < max_tent:
        tentativas += 1

        item    = random.choice(pool_aug)
        df_orig = item['df'].copy()
        signal  = df_orig['channel_0'].values.astype(np.float32)
        samples = df_orig['sample #'].values.astype(np.int64)
        tipos   = df_orig['type'].values.astype(object)
        canais  = [signal]
        # channel_1 entra sempre que existe e não é NaN (qualquer derivação)
        if 'channel_1' in df_orig.columns:
            c1 = df_orig['channel_1'].values.astype(np.float32)
            if np.isfinite(c1).all():
                canais.append(c1)

        try:
            sig_aug, smp_aug, tip_aug, fator, tecnicas_usadas = aplicar_combinacao(canais, samples, tipos)
        except Exception:
            continue

        # Validação
        if not all(np.all(np.isfinite(c)) for c in sig_aug):
            continue
        if any(len(c) != len(smp_aug) for c in sig_aug) or np.sum(tip_aug != 'NC') != 3:
            continue

        # Monta DataFrame (mesmas colunas e ordem do original; o comprimento
        # muda quando há esticamento)
        m = len(smp_aug)
        df_aug = pd.DataFrame({'channel_0': sig_aug[0]})
        if 'channel_1' in df_orig.columns:
            df_aug['channel_1'] = sig_aug[1] if len(sig_aug) > 1 else np.full(m, np.nan)
        df_aug['sample #'] = smp_aug
        df_aug['type']     = tip_aug
        for col in df_orig.columns:
            if col in df_aug.columns:
                continue
            if col in ('rr_local', 'rr_local_media'):
                # RR local acompanha o esticamento (mesma frequência, outro fator)
                df_aug[col] = float(df_orig[col].iloc[0]) * fator
            else:
                df_aug[col] = df_orig[col].iloc[0]
        df_aug = df_aug[list(df_orig.columns)]

        # Nome do arquivo com técnicas usadas no nome para rastreabilidade
        tec_tag  = '_'.join(tecnicas_usadas)
        # Registro de origem no nome -> rastreabilidade e checagem de vazamento
        src_rec  = item['fname'].rsplit('_', 2)[-2]   # ..._<record>_labeled.csv
        fname    = f"{cls}_aug_{tec_tag}_{aug_gerado + 1}_src{src_rec}.csv"
        df_aug.to_csv(os.path.join(out_path, fname), index=False)

        for t in tecnicas_usadas:
            tec_counter[t] += 1
        aug_gerado += 1

    # Log de distribuição de técnicas
    print(f"    Aug gerado         : {aug_gerado:,}")
    if tec_counter:
        print(f"    Uso das técnicas (amostras em que apareceu):")
        for tec in sorted(tec_counter, key=tec_counter.get, reverse=True):
            pct = 100 * tec_counter[tec] / aug_gerado
            print(f"      {tec:<20s}: {tec_counter[tec]:>5}  ({pct:.1f}%)")

    total_cls = n_copiados + aug_gerado
    resumo[cls] = {'originais': n_copiados, 'aug': aug_gerado, 'total': total_cls}

# =============================================================================
# RELATÓRIO FINAL
# =============================================================================

print("\n\n" + "=" * 65)
print("RELATÓRIO FINAL")
print("=" * 65)
print(f"\n{'Classe':<8} {'Meta':>7} {'Orig':>8} {'Aug':>7} {'Total':>8}  Status")
print("-" * 52)

for cls in sorted(METAS.keys()):
    if cls not in resumo:
        print(f"{cls:<8} {METAS[cls]:>7,}  {'—':>7} {'—':>6} {'—':>7}  SEM DADOS")
        continue
    r    = resumo[cls]
    meta = METAS[cls]
    diff = r['total'] - meta
    ok   = "✓" if abs(diff) <= 5 else (f"+{diff}" if diff > 0 else f"{diff}")
    print(f"{cls:<8} {meta:>7,}  {r['originais']:>7,} {r['aug']:>6,} "
          f"{r['total']:>7,}  {ok}")

total = sum(r['total'] for r in resumo.values())
print("-" * 52)
print(f"{'TOTAL':<8} {sum(METAS.values()):>7,}  {'':>7} {'':>6} {total:>7,}")
print(f"\nDataset salvo em: {OUTPUT_DIR}/")
