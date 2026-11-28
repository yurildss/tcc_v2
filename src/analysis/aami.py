# =============================================================================
# src/analysis/aami.py — avaliação no padrão ANSI/AAMI EC57
# =============================================================================
# A norma agrupa os tipos de batimento do MIT-BIH em 5 classes:
#   N  normal e bloqueios de ramo ......... N, L, R (e, j)
#   S  ectópico supraventricular .......... A (a, J, S)
#   V  ectópico ventricular ............... V (E)
#   F  fusão ventricular + normal ......... F
#   Q  marcapasso / não classificável ..... / (B aqui), f, Q
#
# Dois protocolos são reportados:
#   1) "sem marcapasso" (PRINCIPAL, padrão da literatura inter-paciente,
#      ex. de Chazal et al., 2004): os registros com marcapasso
#      (102, 104, 107, 217) são excluídos da avaliação -> classes N, S, V, F.
#      Uma previsão "Q" para um batimento desses registros conta como erro.
#   2) "todos os registros": as 5 classes, incluindo Q.
#
# As previsões vêm de um modelo treinado com as 8 classes; aqui elas são só
# reagrupadas (não há novo treino).
#
# Métricas por classe, como na EC57: Se (sensibilidade), +P (valor preditivo
# positivo), FPR (taxa de falso positivo) e F1. As principais são Se e +P de
# S e de V.
# =============================================================================
import numpy as np

PARA_AAMI = {'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
             'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
             'V': 'V', 'E': 'V',
             'F': 'F',
             'B': 'Q', '/': 'Q', 'f': 'Q', 'Q': 'Q'}
CLASSES_AAMI = ['N', 'S', 'V', 'F', 'Q']
REGISTROS_MARCAPASSO = {'102', '104', '107', '217'}


def para_aami(rotulos):
    return np.array([PARA_AAMI[str(r)] for r in rotulos])


def _metricas(cm, classes_avaliadas):
    """cm: matriz quadrada nas CLASSES_AAMI (linhas = verdadeiro)."""
    total = cm.sum()
    por_classe = {}
    for c in classes_avaliadas:
        i = CLASSES_AAMI.index(c)
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        se  = tp / (tp + fn) if tp + fn else float('nan')
        ppv = tp / (tp + fp) if tp + fp else float('nan')
        fpr = fp / (fp + tn) if fp + tn else float('nan')
        f1  = 2 * se * ppv / (se + ppv) if (se + ppv) and not np.isnan(se + ppv) else 0.0
        por_classe[c] = {'n': int(tp + fn), 'Se': 100 * se, '+P': 100 * ppv,
                         'FPR': 100 * fpr, 'F1': 100 * f1}
    acc = 100 * np.trace(cm) / total
    macro_f1 = float(np.mean([v['F1'] for v in por_classe.values()]))
    return {'acc': acc, 'macro_f1': macro_f1, 'classes': por_classe, 'cm': cm}


def avaliar_aami(y_true8, y_pred8, registros=None):
    """y_true8/y_pred8: rótulos das 8 classes (strings: 'A','B',...).
    registros: paciente de cada linha (para o protocolo sem marcapasso)."""
    t, p = para_aami(y_true8), para_aami(y_pred8)

    def matriz(mask):
        cm = np.zeros((5, 5), dtype=np.int64)
        for a, b in zip(t[mask], p[mask]):
            cm[CLASSES_AAMI.index(a), CLASSES_AAMI.index(b)] += 1
        return cm

    tudo = np.ones(len(t), dtype=bool)
    out = {'todos': _metricas(matriz(tudo), CLASSES_AAMI)}
    if registros is not None:
        sem_mp = np.array([str(r).split('_')[0] not in REGISTROS_MARCAPASSO for r in registros])
        out['sem_marcapasso'] = _metricas(matriz(sem_mp), ['N', 'S', 'V', 'F'])
        out['sem_marcapasso']['n_batimentos'] = int(sem_mp.sum())
    out['todos']['n_batimentos'] = int(len(t))
    return out


def relatorio_aami(nome, res):
    linhas = []
    for chave, titulo in [('sem_marcapasso', 'AAMI — sem registros com marcapasso (principal)'),
                          ('todos', 'AAMI — todos os registros (5 classes, com Q)')]:
        if chave not in res:
            continue
        r = res[chave]
        linhas.append(f"{nome} — {titulo} — {r['n_batimentos']} batimentos")
        linhas.append(f"  {'Classe':<7}{'n':>8}{'Se %':>8}{'+P %':>8}{'FPR %':>8}{'F1 %':>8}")
        for c, m in r['classes'].items():
            linhas.append(f"  {c:<7}{m['n']:>8}{m['Se']:>8.1f}{m['+P']:>8.1f}{m['FPR']:>8.2f}{m['F1']:>8.1f}")
        linhas.append(f"  Acurácia: {r['acc']:.2f}%  |  Macro-F1: {r['macro_f1']:.2f}%")
        cls = [c for c in CLASSES_AAMI if c in r['classes']] if chave == 'sem_marcapasso' else CLASSES_AAMI
        linhas.append("  Matriz de confusão (linhas = verdadeiro, colunas = previsto):")
        linhas.append("        " + "".join(f"{c:>8}" for c in CLASSES_AAMI))
        for c in cls:
            i = CLASSES_AAMI.index(c)
            linhas.append(f"  {c:<6}" + "".join(f"{v:>8}" for v in r['cm'][i]))
        linhas.append("")
    return "\n".join(linhas)


# =============================================================================
# ANÁLISE POR PACIENTE (protocolo sem marcapasso)
# =============================================================================
# No MIT-BIH, cada classe de arritmia se concentra em poucos pacientes. No
# teste DS2, o paciente 232 tem ~80% dos batimentos S; o 213, quase todo o F.
# A sensibilidade agregada mede, na prática, o desempenho nesses pacientes.
# Aqui ela é separada por paciente, e o paciente dominante de cada classe é
# destacado (Se só nele e Se em todos os outros).
# =============================================================================
CLASSES_POR_PACIENTE = ['S', 'V', 'F']


def _paciente(r):
    return str(r).split('_')[0]


def analise_por_paciente(y_true8, y_pred8, registros, min_batimentos=1):
    """Devolve (linhas_por_paciente, resumo, alarmes_falsos)."""
    t, p = para_aami(y_true8), para_aami(y_pred8)
    pac = np.array([_paciente(r) for r in registros])
    ok = np.array([x not in REGISTROS_MARCAPASSO for x in pac])
    t, p, pac = t[ok], p[ok], pac[ok]

    linhas, resumo, alarmes = [], {}, {}
    for c in CLASSES_POR_PACIENTE:
        m_c = t == c
        if m_c.sum() == 0:
            continue
        pacientes = sorted(set(pac[m_c]), key=lambda x: -np.sum(m_c & (pac == x)))
        for x in pacientes:
            m = m_c & (pac == x)
            n = int(m.sum())
            if n < min_batimentos:
                continue
            det = int(np.sum(p[m] == c))
            destino = {d: int(np.sum(p[m] == d)) for d in CLASSES_AAMI if d != c}
            linhas.append({'classe': c, 'paciente': x, 'n': n, 'detectados': det,
                           'Se': 100 * det / n,
                           **{f'perdidos_para_{d}': v for d, v in destino.items()}})

        dominante = pacientes[0]
        m_dom = m_c & (pac == dominante)
        m_out = m_c & (pac != dominante)
        se = lambda m: 100 * np.sum(p[m] == c) / m.sum() if m.sum() else float('nan')
        # +P sem o dominante: tira também os alarmes falsos gerados nesse paciente
        pred_c = p == c
        tp_out = np.sum(pred_c & m_out)
        fp_out = np.sum(pred_c & ~m_c & (pac != dominante))
        resumo[c] = {
            'n_total': int(m_c.sum()), 'Se_total': se(m_c),
            'dominante': dominante, 'n_dominante': int(m_dom.sum()),
            'pct_dominante': 100 * m_dom.sum() / m_c.sum(),
            'Se_dominante': se(m_dom),
            'n_outros': int(m_out.sum()), 'Se_outros': se(m_out),
            '+P_outros': 100 * tp_out / (tp_out + fp_out) if tp_out + fp_out else float('nan'),
            'n_pacientes': len(pacientes),
        }
        # Alarmes falsos: batimentos de outra classe previstos como c, por paciente
        fp = pred_c & ~m_c
        cont = {x: int(np.sum(fp & (pac == x))) for x in set(pac[fp])}
        alarmes[c] = sorted(cont.items(), key=lambda kv: -kv[1])
    return linhas, resumo, alarmes


def relatorio_por_paciente(nome, linhas, resumo, alarmes, top_alarmes=5):
    L = [f"{nome} — AAMI POR PACIENTE (sem marcapasso)"]
    for c, r in resumo.items():
        L.append(f"\n  Classe {c}: {r['n_total']} batimentos em {r['n_pacientes']} pacientes | "
                 f"Se total = {r['Se_total']:.1f}%")
        L.append(f"    paciente dominante {r['dominante']}: {r['n_dominante']} batimentos "
                 f"({r['pct_dominante']:.0f}% da classe) -> Se = {r['Se_dominante']:.1f}%")
        L.append(f"    demais pacientes: {r['n_outros']} batimentos -> Se = {r['Se_outros']:.1f}%"
                 f" | +P = {r['+P_outros']:.1f}%")
        L.append(f"    {'paciente':<10}{'n':>6}{'detect.':>9}{'Se %':>8}   perdidos para: "
                 + " ".join(f"{d:>5}" for d in CLASSES_AAMI if d != c))
        for ln in [x for x in linhas if x['classe'] == c]:
            L.append(f"    {ln['paciente']:<10}{ln['n']:>6}{ln['detectados']:>9}{ln['Se']:>8.1f}"
                     f"{'':>17}" + " ".join(f"{ln['perdidos_para_' + d]:>5}" for d in CLASSES_AAMI if d != c))
        al = alarmes.get(c, [])
        if al:
            total = sum(v for _, v in al)
            L.append(f"    alarmes falsos de {c}: {total} | pacientes com mais: "
                     + ", ".join(f"{x} ({v})" for x, v in al[:top_alarmes]))
    return "\n".join(L) + "\n"


# =============================================================================
# MÉTRICA DE SELEÇÃO DE MODELO (validação entre pacientes)
# =============================================================================
def macro_f1_aami(y_true8, y_pred8, min_batimentos=10, classes=('N', 'S', 'V', 'F')):
    """Macro-F1 AAMI só sobre as classes com >= min_batimentos na validação.

    Os pacientes de validação não têm todas as classes (ex.: sem F suficiente),
    então classes ausentes ficam fora da média. Previsões em classes que não
    estão na validação (L/R viram N; B/f viram Q) contam como erro normalmente.
    Devolve (macro_f1, {classe: {'n', 'Se', '+P', 'F1'}}).
    """
    t, p = para_aami(y_true8), para_aami(y_pred8)
    por_classe = {}
    for c in classes:
        n = int(np.sum(t == c))
        if n < min_batimentos:
            continue
        tp = int(np.sum((t == c) & (p == c)))
        pp = int(np.sum(p == c))
        se  = tp / n
        ppv = tp / pp if pp else 0.0
        f1  = 2 * se * ppv / (se + ppv) if se + ppv else 0.0
        por_classe[c] = {'n': n, 'Se': 100 * se, '+P': 100 * ppv, 'F1': 100 * f1}
    macro = float(np.mean([v['F1'] for v in por_classe.values()])) if por_classe else 0.0
    return macro, por_classe
