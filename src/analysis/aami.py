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
