# =============================================================================
# cortar_batimentos.py (moved to src/data/prepare.py)
# =============================================================================
# Gera o dataset de batimentos cortados a partir do CSV completo da MIT-BIH.
#
# ESTRATÉGIA:
#   Em vez de usar find_peaks() (que falha para batimentos anômalos),
#   usamos as ANOTAÇÕES já presentes na coluna 'type' como âncoras.
#   Cada linha com type != 'NC' É um pico R confirmado pelo anotador.
#
# ESTRUTURA DO CORTE:
#   Para cada batimento anotado de interesse (A, B, F, L, N, R, V, f):
#     - Pico anterior  = anotação imediatamente anterior no registro
#     - Pico central   = a anotação de interesse
#     - Pico posterior = anotação imediatamente posterior no registro
#   O segmento salvo vai do sample do pico anterior ao do pico posterior,
#   incluindo ambas as extremidades (os picos vizinhos ficam nas bordas).
#
# SAÍDA:
#   data/processed/cut_beats/<classe>/<classe>_beat_<N>_<record>.csv
#   Colunas: channel_0, channel_1, sample #, type, rr_local, rr_local_media
#   channel_0 = MLII; channel_1 = 2ª derivação do MIT-BIH (V1 na maioria;
#   qual é cada uma fica em data/processed/canal1_derivacao.json). SVDB: NaN.
#   (ver "SEGUNDA DERIVAÇÃO" abaixo; branch lr-bloqueio-ramo)
#
# =============================================================================

import os
import pandas as pd
import numpy as np
from collections import defaultdict

# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

CSV_FILE     = "data/raw/mitbih_all_records_renumerada.csv"
OUTPUT_DIR   = "data/processed/cut_beats"

# Classes de interesse — apenas essas serão salvas como batimentos centrais
CLASSES_ALVO = {'A', 'B', 'F', 'L', 'N', 'R', 'V', 'f'}

# Para classes com muitos batimentos (ex: N), limita a quantidade salva
# por registro para não criar um dataset gigante e desbalanceado.
# Use None para salvar todos.
MAX_POR_CLASSE_POR_RECORD = {
    'N': 8000,    # Normal é muito abundante — limita
    'L': None,
    'R': None,
    'A': None,
    'V': None,
    'f': None,
    'F': None,
    'B': None,
}

# =============================================================================
# CARREGAMENTO
# =============================================================================

print("Carregando CSV...")
df = pd.read_csv(CSV_FILE)

# Limpa nomes de colunas (remove espaços e aspas extras)
df.columns = (
    df.columns
      .str.strip()
      .str.replace(r"^['\"]|['\"]$", "", regex=True)
)

# -----------------------------------------------------------------------------
# Bases extras (só treino): lista gravada pelo ingest.py (EXTRA_DB)
# -----------------------------------------------------------------------------
import json
EXTRA_JSON = "data/raw/extra_records.json"
EXTRA_CSV  = {"svdb": "data/raw/svdb_all_records.csv"}
REGISTROS_EXTRA = set()
if os.path.exists(EXTRA_JSON):
    with open(EXTRA_JSON) as f:
        extras = json.load(f)
    for base, recs in extras.items():
        if not recs:
            continue
        df_extra = pd.read_csv(EXTRA_CSV[base])
        print(f"Base extra '{base}': {df_extra['record'].nunique()} registros, {len(df_extra):,} linhas (360 Hz)")
        # O ECG2 da SVDB não é uma derivação padronizada: o canal 1 fica NaN
        df_extra['channel_1'] = np.nan
        df = pd.concat([df, df_extra[['channel_0', 'channel_1', 'sample #', 'type', 'record']]],
                       ignore_index=True)
        REGISTROS_EXTRA |= {str(r) for r in recs}
        del df_extra

# Na SVDB o N é abundante em todos os 78 registros. Limitamos o N extra por
# registro só para economizar disco e tempo: a proporção MIT/extra que entra no
# treino é decidida depois, no augment.py (FRAC_EXTRA).
SVDB_MAX_N = int(os.environ.get("SVDB_MAX_N", "500"))

# =============================================================================
# SEGUNDA DERIVAÇÃO (channel_1)
# =============================================================================
# data/raw/record_leads.json (gravado pelo ingest.py) diz qual derivação é cada
# canal. O bloqueio de ramo tem morfologia típica em V1 (rSR' no direito, QS/rS
# largo no esquerdo), e um aparelho real teria a 2ª derivação FIXA. Por isso:
#   - registros com MLII no canal 1 (114: V5/MLII) têm os canais trocados,
#     para o channel_0 ser MLII como nos demais;
#   - o channel_1 é mantido em todos os registros do MIT-BIH, seja qual for a
#     derivação (a linha de base de Huang et al. 2014 usa a 2ª derivação
#     como ela é). A derivação EFETIVA do channel_1 (depois da troca) vai para
#     CANAL1_JSON; a extração e o augment só tratam como V1 o que é V1. Nos
#     outros registros (V2, V4, V5) as features de V1 recebem um valor neutro
#     em src/models/pipeline_kan.py, como antes. SVDB: channel_1 = NaN.
LEADS_JSON  = "data/raw/record_leads.json"
CANAL1_JSON = "data/processed/canal1_derivacao.json"
with open(LEADS_JSON) as f:
    DERIVACOES = json.load(f)

# nome no CSV ("100_labeled") -> registro ("100"); evita split em 80 mi de strings
NOME_NO_CSV = {str(u).split('_')[0]: u for u in df['record'].unique()}
rec_arr_full = df['record'].to_numpy()
trocados, sem_v1, canal1 = [], [], {}
for rec, nomes in sorted(DERIVACOES.items()):
    if len(nomes) < 2 or rec not in NOME_NO_CSV:
        continue
    mask = rec_arr_full == NOME_NO_CSV[rec]
    if nomes[0] != 'MLII' and nomes[1] == 'MLII':
        df.loc[mask, ['channel_0', 'channel_1']] = df.loc[mask, ['channel_1', 'channel_0']].to_numpy()
        nomes = [nomes[1], nomes[0]]
        trocados.append(rec)
    canal1[rec] = nomes[1]
    if nomes[1] != 'V1':
        sem_v1.append(f"{rec}({nomes[1]})")
del rec_arr_full
os.makedirs(os.path.dirname(CANAL1_JSON), exist_ok=True)
with open(CANAL1_JSON, "w") as f:
    json.dump(canal1, f, indent=1, sort_keys=True)
print(f"Canais trocados (channel_0 passa a ser MLII): {' '.join(trocados) or 'nenhum'}")
print(f"Canal 1 não é V1 (mantido; features de V1 neutras): {' '.join(sem_v1) or 'nenhum'}"
      + (f" | SVDB sem canal 1: {len(REGISTROS_EXTRA)} registros" if REGISTROS_EXTRA else ""))
print(f"Derivação efetiva do channel_1 salva em {CANAL1_JSON}")
print()

# Substitui a anotação "/" por "B" — o caractere "/" quebra caminhos
# de arquivo no Windows e é interpretado como separador de diretório.
# Feito ANTES de qualquer processamento para garantir consistência.
df['type'] = df['type'].replace('/', 'B')

# Garante ordenação por sample dentro de cada record
df = df.sort_values(["record", "sample #"]).reset_index(drop=True)

print(f"Total de linhas  : {len(df):,}")
print(f"Registros únicos : {df['record'].nunique()}")
print(f"Colunas          : {list(df.columns)}")
print()

# Distribuição das anotações
type_counts = df[df['type'] != 'NC']['type'].value_counts()
print("Distribuição das anotações (type != NC):")
print(type_counts.to_string())
print()

# =============================================================================
# SÓ BATIMENTOS VIRAM PICOS
# =============================================================================
# Anotações que NÃO são batimentos (+ mudança de ritmo, ~ ruído, " comentário,
# | artefato, x onda P não conduzida, [ ] início/fim de flutter ...) eram
# tratadas como "pico vizinho", gerando intervalos RR errados. Elas passam a
# ser 'NC' (amostra comum). Símbolos de batimento segundo a PhysioNet
# ('/' já foi trocado por 'B'):
SIMBOLOS_BATIMENTO = set("NLRBAaJSVFejEfQ!")

nao_batimento = (df['type'] != 'NC') & (~df['type'].isin(SIMBOLOS_BATIMENTO))
print(f"Anotações que não são batimentos (viram 'NC'): {int(nao_batimento.sum()):,}")
print(df.loc[nao_batimento, 'type'].value_counts().to_string())
df.loc[nao_batimento, 'type'] = 'NC'
print()

# =============================================================================
# HARMONIZAÇÃO DE BANDA (opcional, HARMONIZAR_BANDA=1)
# =============================================================================
# A SVDB foi gravada a 128 Hz: depois de reamostrada para 360 Hz ela não tem
# conteúdo acima de 64 Hz, e o MIT-BIH tem. Como a SVDB entra quase só com
# N/A/V, o modelo poderia aprender "sinal sem alta frequência = A" (atalho de
# base, não de fisiologia). Com HARMONIZAR_BANDA=1 aplicamos o mesmo passa-baixa
# de 60 Hz (Butterworth de 4ª ordem, ida e volta, sem defasagem) em TODOS os
# registros das duas bases, treino e teste.
if os.environ.get("HARMONIZAR_BANDA", "0") == "1":
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, 60.0, btype='low', fs=360, output='sos')
    rec_arr = df['record'].to_numpy()
    cortes  = np.flatnonzero(rec_arr[1:] != rec_arr[:-1]) + 1
    for canal in ('channel_0', 'channel_1'):
        sig_arr = df[canal].to_numpy(dtype=np.float64).copy()
        for ini, fim in zip(np.r_[0, cortes], np.r_[cortes, len(df)]):
            if np.isfinite(sig_arr[ini:fim]).all():
                sig_arr[ini:fim] = sosfiltfilt(sos, sig_arr[ini:fim])
        df[canal] = sig_arr
    print("Harmonização de banda: passa-baixa de 60 Hz aplicado em todos os registros\n")

# =============================================================================
# ESTATÍSTICAS POR PACIENTE (normalização inter-paciente)
# =============================================================================
# Features absolutas (RR em amostras, amplitudes em mV) funcionam como uma
# "impressão digital" do paciente e não generalizam para pacientes novos.
# Para cada registro calculamos referências robustas (medianas) que o
# src/features/extract.py usa para normalizar as features:
#   rr_ref  : mediana dos intervalos RR entre batimentos consecutivos (amostras)
#   amp_ref : mediana da amplitude pico-a-pico do QRS (janela ±60 ms) em mV
#   amp_ref_1: o mesmo no canal 1 (V1), só nos registros que têm V1
#   rr_media: MÉDIA dos intervalos RR (amostras). A mediana descreve o ritmo
#            "típico"; quando a arritmia domina o registro (ex.: 232, ~80% A),
#            o típico É o batimento prematuro e o RR relativo à mediana dá ~1.
#            A média inclui as pausas longas e mantém o A prematuro (< 1).
# Não usam rótulo de classe, só a posição dos batimentos — no ESP32, em modo
# "grava e analisa", essas medianas são calculadas sobre o registro gravado.
STATS_FILE   = "data/processed/record_stats.json"
MEIA_JANELA_QRS = int(round(0.06 * 360))


def estatisticas_registro(df_record):
    samples = df_record['sample #'].to_numpy()
    sig     = df_record['channel_0'].to_numpy(dtype=np.float64)
    # posições (0..len-1) dos batimentos dentro do registro
    pos     = np.flatnonzero(df_record['type'].to_numpy() != 'NC')
    rr = np.diff(samples[pos])
    rr = rr[rr > 0]
    def amp_mediana(s):
        ptp = []
        for p in pos:
            ini, fim = max(0, p - MEIA_JANELA_QRS), min(len(s), p + MEIA_JANELA_QRS + 1)
            ptp.append(np.ptp(s[ini:fim]))
        return float(np.median(ptp))

    stats = {
        'rr_ref':    float(np.median(rr)),
        'rr_media':  float(np.mean(rr)),
        'amp_ref':   amp_mediana(sig),
        'n_batidas': int(len(pos)),
    }
    sig1 = df_record['channel_1'].to_numpy(dtype=np.float64)
    if np.isfinite(sig1).all():
        stats['amp_ref_1'] = amp_mediana(sig1)
    return stats


# =============================================================================
# FUNÇÃO PRINCIPAL DE CORTE
# =============================================================================

JANELA_RR_LOCAL = 10   # nº de intervalos RR anteriores usados no RR local


def extrair_batimentos(df_record, record_name):
    """
    Extrai todos os batimentos de um único registro.

    Recebe o DataFrame de UM registro já filtrado.
    Retorna lista de dicts: {classe, segment_df}
    """
    resultados = []

    samples_rec = df_record['sample #'].to_numpy()
    colunas_rec = df_record[['channel_0', 'channel_1', 'sample #', 'type']]

    # Todas as linhas anotadas (picos R) — em ordem de sample
    anotados = df_record[df_record['type'] != 'NC'].reset_index(drop=True)

    if len(anotados) < 3:
        return resultados   # impossível formar um corte completo

    # RR local: mediana dos até JANELA_RR_LOCAL intervalos RR ANTERIORES ao
    # RR_pre do batimento (só o passado, então dá para calcular em tempo real).
    # O RR relativo ao paciente inteiro (rr_ref) falha quando o ritmo muda ao
    # longo do registro; o batimento supraventricular é prematuro em relação
    # ao ritmo dos últimos segundos, não necessariamente ao do registro todo.
    # A mediana resiste a ectópicos isolados dentro da janela. A MÉDIA dos
    # mesmos intervalos (rr_local_media) vai junto: quando os prematuros são
    # maioria na janela, a mediana vira o RR deles e esconde a prematuridade.
    picos_rr = anotados['sample #'].to_numpy(dtype=np.int64)
    rr_todos = np.diff(picos_rr).astype(np.float64)      # rr_todos[i-1] = RR_pre do pico i

    # Itera por todas as anotações (exceto a primeira e a última,
    # que não têm pico anterior/posterior no mesmo registro)
    for i in range(1, len(anotados) - 1):
        tipo_central = anotados.loc[i, 'type']

        # Ignora se não é uma classe de interesse
        if tipo_central not in CLASSES_ALVO:
            continue

        # Samples dos três picos
        sample_prev    = int(anotados.loc[i - 1, 'sample #'])
        sample_central = int(anotados.loc[i,     'sample #'])
        sample_next    = int(anotados.loc[i + 1, 'sample #'])

        # Extrai o segmento: do pico anterior ao pico posterior (inclusive).
        # As amostras estão ordenadas: busca binária em vez de comparar as
        # ~650 mil amostras do registro para cada batimento (era o gargalo).
        ini = np.searchsorted(samples_rec, sample_prev, side='left')
        fim = np.searchsorted(samples_rec, sample_next, side='right')
        seg = colunas_rec.iloc[ini:fim].reset_index(drop=True)

        # Verificação de sanidade
        if len(seg) < 10:
            continue   # segmento muito curto — provavelmente erro nos dados

        # Confirma que o pico central está presente no segmento
        n_central = (seg['type'] == tipo_central).sum()
        if n_central == 0:
            continue

        # intervalos antes do RR_pre do pico i: rr_todos[i-1-JANELA : i-1]
        anteriores = rr_todos[max(0, i - 1 - JANELA_RR_LOCAL): i - 1]
        rr_local = float(np.median(anteriores)) if len(anteriores) else float('nan')
        rr_local_media = float(np.mean(anteriores)) if len(anteriores) else float('nan')

        resultados.append({
            'classe':   tipo_central,
            'segment':  seg,
            'record':   record_name,
            'rr_local': rr_local,
            'rr_local_media': rr_local_media,
        })

    return resultados


def salvar_segmento(seg, fpath, rr_local, rr_local_media=float('nan')):
    """Grava o segmento no mesmo formato do DataFrame.to_csv(index=False),
    mas ~10x mais rápido (o to_csv era o gargalo com ~109 mil arquivos).
    tolist() devolve float/int do Python, cujo repr é o mesmo que o pandas usa.
    A coluna rr_local (constante, em amostras) leva o RR local do batimento
    central até a extração de features: o segmento só tem 3 picos e não
    permite calculá-lo lá. O augment copia o DataFrame inteiro e a preserva."""
    ch = seg['channel_0'].tolist()
    c1 = seg['channel_1'].tolist()      # NaN (SVDB) é gravado como "nan"
    sm = seg['sample #'].tolist()
    tp = seg['type'].tolist()
    rl = repr(float(rr_local))
    rm = repr(float(rr_local_media))
    with open(fpath, 'w', newline='') as f:
        f.write('channel_0,channel_1,sample #,type,rr_local,rr_local_media\n')
        f.write(''.join(f'{c!r},{v!r},{s},{t},{rl},{rm}\n' for c, v, s, t in zip(ch, c1, sm, tp)))


# =============================================================================
# LOOP PRINCIPAL
# =============================================================================

# Contadores
contadores   = defaultdict(int)   # total salvo por classe
skipped_max  = defaultdict(int)   # pulados por limite por classe

# Cria diretórios de saída
for cls in CLASSES_ALVO:
    os.makedirs(os.path.join(OUTPUT_DIR, cls), exist_ok=True)

records = df['record'].unique()
print(f"Processando {len(records)} registros...\n")

stats_por_registro = {}

# groupby percorre o DataFrame uma vez só (antes: um filtro de 31 mi de linhas por registro)
for rec_idx, (record_name, df_record) in enumerate(df.groupby('record', sort=True)):
    stats_por_registro[str(record_name).split('_')[0]] = estatisticas_registro(df_record)

    batimentos = extrair_batimentos(df_record, record_name)

    # Conta por classe neste registro (para aplicar o limite)
    count_neste_record = defaultdict(int)

    for bat in batimentos:
        cls = bat['classe']

        # Aplica limite por record
        limite = MAX_POR_CLASSE_POR_RECORD.get(cls, None)
        if cls == 'N' and str(record_name).split('_')[0] in REGISTROS_EXTRA:
            limite = SVDB_MAX_N
        if limite is not None and count_neste_record[cls] >= limite:
            skipped_max[cls] += 1
            continue

        # Nome do arquivo
        n_global = contadores[cls] + 1
        fname    = f"{cls}_beat_{n_global}_{record_name}.csv"
        fpath    = os.path.join(OUTPUT_DIR, cls, fname)

        salvar_segmento(bat['segment'], fpath, bat['rr_local'], bat['rr_local_media'])

        contadores[cls]          += 1
        count_neste_record[cls]  += 1

    if (rec_idx + 1) % 10 == 0 or rec_idx == len(records) - 1:
        total_salvo = sum(contadores.values())
        print(f"  [{rec_idx+1:3d}/{len(records)}] {record_name:<20s} "
              f"| salvo até agora: {total_salvo:,}")

import json
os.makedirs(os.path.dirname(STATS_FILE), exist_ok=True)
with open(STATS_FILE, "w") as f:
    json.dump(stats_por_registro, f, indent=1, sort_keys=True)
rr_refs  = [v['rr_ref']  for v in stats_por_registro.values()]
amp_refs = [v['amp_ref'] for v in stats_por_registro.values()]
print(f"\nEstatísticas por paciente salvas em {STATS_FILE}")
print(f"  rr_ref : {min(rr_refs):.0f} a {max(rr_refs):.0f} amostras "
      f"({60*360/max(rr_refs):.0f} a {60*360/min(rr_refs):.0f} bpm)")
print(f"  amp_ref: {min(amp_refs):.2f} a {max(amp_refs):.2f} mV")

# =============================================================================
# RELATÓRIO FINAL
# =============================================================================

print("\n" + "=" * 55)
print("RELATÓRIO FINAL")
print("=" * 55)
print(f"\n{'Classe':<8} {'Salvo':>8} {'Pulado (limite)':>16}")
print("-" * 35)

total = 0
for cls in sorted(CLASSES_ALVO):
    salvo  = contadores[cls]
    pulado = skipped_max[cls]
    total += salvo
    print(f"{cls:<8} {salvo:>8,} {pulado:>16,}")

print("-" * 35)
print(f"{'TOTAL':<8} {total:>8,}")
print(f"\nArquivos em: {OUTPUT_DIR}/")

# Verificação rápida de um arquivo de cada classe
print("\nVerificação — primeiro arquivo de cada classe:")
for cls in sorted(CLASSES_ALVO):
    cls_dir = os.path.join(OUTPUT_DIR, cls)
    files   = sorted(os.listdir(cls_dir))
    if not files:
        print(f"  {cls}: NENHUM ARQUIVO GERADO")
        continue

    # Lê o primeiro arquivo e verifica estrutura
    fpath = os.path.join(cls_dir, files[0])
    df_test = pd.read_csv(fpath)
    tipos   = df_test[df_test['type'] != 'NC']['type'].unique()
    n_anot  = len(df_test[df_test['type'] != 'NC'])

    print(f"  {cls}: {files[0]}")
    print(f"       linhas={len(df_test)} | "
          f"picos anotados={n_anot} | "
          f"tipos presentes={sorted(tipos)}")
