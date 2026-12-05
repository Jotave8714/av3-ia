"""Parte 2.2, item 7 - Análise estatística do AG do caixeiro viajante 3D.

1. Moda das gerações para obter uma solução aceitável (R rodadas independentes,
   sem elitismo).
2. Estudo do elitismo: Ne em {0, 1, 2, 5, 10}, mesmas sementes para todo Ne.

Usa a implementação de `src/parte2/tsp_ga.py` sem modificá-la. Para medir o
melhor indivíduo de CADA geração (e não só o melhor acumulado, que é o que
`historico_melhor` guarda), o worker "embrulha" a função interna `_custos_pop`
e registra o mínimo de cada população avaliada.

Uso:  python -m src.parte2.tsp_analise
"""
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.parte2 import tsp_ga
from src.parte2.tsp_ga import CRITERIO_PADRAO, carregar_pontos, custo_referencia, ga_tsp

RAIZ = tsp_ga.RAIZ
R_RODADAS = 100                 # rodadas independentes sem elitismo
SEMENTES = list(range(1000, 1000 + R_RODADAS))
NE_VALORES = [0, 1, 2, 5, 10]
N_SEMENTES_ELITE = 30           # primeiras 30 sementes, iguais para todo Ne
LARGURA_BIN = 250
PACIENCIA = CRITERIO_PADRAO["paciencia"]
PARAMS = dict(N=200, max_geracoes=5000, tam_torneio=3, p_crossover=0.9, p_mutacao=0.01)

_DADOS = {}


def _init():
    origem, pontos, _ = carregar_pontos(n_por_regiao=40)
    _DADOS["origem"], _DADOS["pontos"] = origem, pontos


def _rodar(args):
    """Executa uma rodada do AG e devolve um resumo (roda dentro do worker)."""
    seed, n_elite = args
    if not _DADOS:
        _init()
    melhores_geracao = []
    original = tsp_ga._custos_pop

    def instrumentada(pop, D):
        c = original(pop, D)
        melhores_geracao.append(float(c.min()))
        return c

    tsp_ga._custos_pop = instrumentada
    try:
        t0 = time.time()
        res = ga_tsp(_DADOS["origem"], _DADOS["pontos"], n_elite=n_elite,
                     criterio_aceitavel=dict(CRITERIO_PADRAO), seed=seed, **PARAMS)
        dt = time.time() - t0
    finally:
        tsp_ga._custos_pop = original

    hb = res["historico_melhor"]
    bg = np.array(melhores_geracao)                 # melhor da geração (pop. atual)
    perdas = bg > hb + 1e-9                         # geração cujo melhor é pior que o melhor já visto
    # piora do melhor da geração em relação à geração anterior
    piora = np.diff(bg) > 1e-9
    g = res["geracoes"]
    g_conv = g - PACIENCIA if res["parou_por"] == "estagnacao" else g
    return {
        "seed": seed, "n_elite": n_elite,
        "melhor_custo": res["melhor_custo"],
        "custo_final_populacao": float(bg[-1]),
        "geracoes_parada": int(g),
        "geracao_ultima_melhora": int(g_conv),
        "parou_por": res["parou_por"],
        "tempo_s": dt,
        "frac_geracoes_com_perda": float(perdas[1:].mean()) if g > 0 else 0.0,
        "n_pioras_melhor_geracao": int(piora.sum()),
        "historico_melhor": hb[::10].tolist(),       # subamostrado (1 a cada 10)
        "historico_melhor_geracao": bg[::10].tolist(),
    }


# ----------------------------------------------------------------------------
# Estatística (sem scipy)
# ----------------------------------------------------------------------------
def _phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def wilcoxon_pareado(x, y):
    """Teste de postos sinalizados de Wilcoxon (bilateral, aproximação normal,
    com correção de empates e de continuidade). Retorna (W+, z, p)."""
    d = np.asarray(x) - np.asarray(y)
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 0.0, 0.0, 1.0
    a = np.abs(d)
    ordem = np.argsort(a)
    postos = np.empty(n)
    postos[ordem] = np.arange(1, n + 1)
    for v in np.unique(a):                            # postos médios em empates
        m = a == v
        postos[m] = postos[m].mean()
    w_mais = postos[d > 0].sum()
    mu = n * (n + 1) / 4
    _, cont = np.unique(a, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (cont ** 3 - cont).sum() / 48
    z = (w_mais - mu - 0.5 * np.sign(w_mais - mu)) / math.sqrt(var)
    return float(w_mais), float(z), float(2 * (1 - _phi(abs(z))))


def teste_sinal(x, y):
    """Teste do sinal exato (binomial, bilateral). Retorna (n_x<y, n, p)."""
    d = np.asarray(x) - np.asarray(y)
    d = d[np.abs(d) > 1e-12]
    n, k = len(d), int((d < 0).sum())
    kk = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(kk + 1)) / 2 ** n * 2
    return k, n, float(min(1.0, p))


def t_pareado(x, y):
    """Estatística t pareada e p (aprox. normal p/ n >= 30; só indicativo)."""
    d = np.asarray(x) - np.asarray(y)
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return float(t), float(2 * (1 - _phi(abs(t))))


def moda_por_bins(valores, largura, inicio=0):
    valores = np.asarray(valores)
    fim = int(math.ceil((valores.max() + 1) / largura) * largura)
    bordas = np.arange(inicio, fim + largura, largura)
    cont, _ = np.histogram(valores, bins=bordas)
    i = int(np.argmax(cont))
    return {"largura": largura, "classe_modal": [int(bordas[i]), int(bordas[i + 1])],
            "centro": float((bordas[i] + bordas[i + 1]) / 2), "frequencia": int(cont[i]),
            "contagens": cont.tolist(), "bordas": bordas.tolist()}


def largura_freedman_diaconis(v):
    q1, q3 = np.percentile(v, [25, 75])
    return float(2 * (q3 - q1) / len(v) ** (1 / 3))


def resumo(v):
    v = np.asarray(v, float)
    return {"media": float(v.mean()), "dp": float(v.std(ddof=1)), "min": float(v.min()),
            "q1": float(np.percentile(v, 25)), "mediana": float(np.median(v)),
            "q3": float(np.percentile(v, 75)), "max": float(v.max())}


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
def _fig_hist(g_conv, g_parada, moda_c, moda_p, pasta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, v, m, tit, cor in [
            (axs[0], g_conv, moda_c, "Geração da última melhora (solução aceitável obtida)", "tab:blue"),
            (axs[1], g_parada, moda_p, "Geração de parada (= última melhora + 300)", "tab:gray")]:
        ax.hist(v, bins=m["bordas"], color=cor, edgecolor="k", alpha=0.8)
        a, b = m["classe_modal"]
        ax.axvspan(a, b, color="tab:red", alpha=0.15, label=f"classe modal [{a}, {b})")
        ax.axvline(np.median(v), color="k", ls="--", lw=1, label=f"mediana = {np.median(v):.0f}")
        ax.set_xlabel("geração"); ax.set_title(tit, fontsize=10)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    axs[0].set_ylabel(f"nº de rodadas (R = {len(g_conv)})")
    fig.suptitle(f"AG-TSP sem elitismo: distribuição das gerações (classes de {LARGURA_BIN})")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "tsp_hist_geracoes.png"), dpi=150)
    plt.close(fig)


def _fig_elitismo(por_ne, ref, pasta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    dados = [[r["melhor_custo"] for r in por_ne[ne]] for ne in NE_VALORES]
    axs[0].boxplot(dados, tick_labels=[str(ne) for ne in NE_VALORES], showmeans=True)
    for i, d in enumerate(dados, 1):
        axs[0].scatter(np.full(len(d), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)),
                       d, s=8, alpha=0.5, color="tab:blue")
    axs[0].set_xlabel("Ne (nº de indivíduos de elite)"); axs[0].set_ylabel("melhor custo final")
    axs[0].set_title("Custo final por Ne (mesmas 30 sementes)")
    axs[0].grid(alpha=0.3)
    dg = [[r["geracoes_parada"] for r in por_ne[ne]] for ne in NE_VALORES]
    axs[1].boxplot(dg, tick_labels=[str(ne) for ne in NE_VALORES], showmeans=True)
    axs[1].set_xlabel("Ne"); axs[1].set_ylabel("geração de parada")
    axs[1].set_title("Gerações até a parada por Ne"); axs[1].grid(alpha=0.3)
    fig.suptitle(f"Efeito do elitismo (referência 2-opt = {ref:.1f})")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "tsp_elitismo.png"), dpi=150)
    plt.close(fig)


def _fig_convergencia(por_ne, pasta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    L = max(len(r["historico_melhor"]) for ne in NE_VALORES for r in por_ne[ne])
    for ne in NE_VALORES:
        M = np.array([np.pad(r["historico_melhor"], (0, L - len(r["historico_melhor"])), mode="edge")
                      for r in por_ne[ne]])
        x = np.arange(L) * 10
        axs[0].plot(x, M.mean(0), label=f"Ne = {ne}")
    axs[0].set_xlabel("geração"); axs[0].set_ylabel("melhor custo acumulado (média de 30)")
    axs[0].set_title("Convergência média por Ne\n(rodadas encerradas mantêm o valor final)", fontsize=10)
    axs[0].set_ylim(top=6000); axs[0].legend(); axs[0].grid(alpha=0.3)

    # perda do melhor: (melhor da geração atual) - (melhor já encontrado), Ne=0 x Ne=2
    s = por_ne[0][0]["seed"]
    for ne, cor in [(0, "tab:red"), (2, "tab:green")]:
        r = next(r for r in por_ne[ne] if r["seed"] == s)
        x = np.arange(len(r["historico_melhor"])) * 10
        gap = np.array(r["historico_melhor_geracao"]) - np.array(r["historico_melhor"])
        axs[1].plot(x, gap, color=cor, lw=0.9, label=f"Ne = {ne}")
    axs[1].set_xlabel("geração (amostrada a cada 10)")
    axs[1].set_ylabel("melhor da geração − melhor já encontrado")
    axs[1].set_title(f"Semente {s}: perda do melhor indivíduo na população", fontsize=10)
    axs[1].legend(fontsize=8); axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "tsp_elitismo_convergencia.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    origem, pontos, _ = carregar_pontos(n_por_regiao=40)
    ref, _ = custo_referencia(origem, pontos)
    print(f"referência 2-opt = {ref:.1f}")
    tarefas = [(s, 0) for s in SEMENTES]
    tarefas += [(s, ne) for ne in NE_VALORES if ne > 0 for s in SEMENTES[:N_SEMENTES_ELITE]]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count(), initializer=_init) as ex:
        resultados = list(ex.map(_rodar, tarefas, chunksize=1))
    t_total = time.time() - t0
    print(f"{len(tarefas)} rodadas em {t_total:.0f} s")

    # ---------------- 1) moda das gerações (sem elitismo) ----------------
    sem = [r for r in resultados if r["n_elite"] == 0]
    g_conv = np.array([r["geracao_ultima_melhora"] for r in sem])
    g_par = np.array([r["geracoes_parada"] for r in sem])
    custos = np.array([r["melhor_custo"] for r in sem])
    moda_c = moda_por_bins(g_conv, LARGURA_BIN)
    moda_p = moda_por_bins(g_par, LARGURA_BIN)
    sens = {str(w): moda_por_bins(g_conv, w)["classe_modal"] for w in (200, 250, 500)}
    fd = largura_freedman_diaconis(g_conv)
    valores, cont = np.unique(g_conv, return_counts=True)
    parte1 = {
        "R": len(sem), "sementes": [SEMENTES[0], SEMENTES[-1]],
        "geracao_usada": "geracao_ultima_melhora = geracoes - paciencia(300)",
        "geracao_ultima_melhora": resumo(g_conv), "geracoes_parada": resumo(g_par),
        "moda_bins_ultima_melhora": moda_c, "moda_bins_parada": moda_p,
        "sensibilidade_largura": sens, "largura_freedman_diaconis": fd,
        "moda_valor_exato": {"valor": int(valores[np.argmax(cont)]), "frequencia": int(cont.max())},
        "custo_final": resumo(custos), "razao_ref": resumo(custos / ref),
        "parou_por": {k: int(sum(r["parou_por"] == k for r in sem)) for k in
                      ("estagnacao", "max_geracoes", "otimo_aceitavel")},
        "tempo_s": resumo([r["tempo_s"] for r in sem]),
        "frac_geracoes_com_perda_do_melhor": resumo([r["frac_geracoes_com_perda"] for r in sem]),
        "corr_geracao_custo": float(np.corrcoef(g_conv, custos)[0, 1]),
    }

    # ---------------- 2) elitismo ----------------
    sem_el = set(SEMENTES[:N_SEMENTES_ELITE])
    por_ne = {ne: sorted([r for r in resultados if r["n_elite"] == ne and r["seed"] in sem_el],
                         key=lambda r: r["seed"]) for ne in NE_VALORES}
    base = np.array([r["melhor_custo"] for r in por_ne[0]])
    tabela = {}
    for ne in NE_VALORES:
        rs = por_ne[ne]
        c = np.array([r["melhor_custo"] for r in rs])
        e = {"custo": resumo(c), "razao_ref_media": float(c.mean() / ref),
             "geracoes_parada": resumo([r["geracoes_parada"] for r in rs]),
             "geracao_ultima_melhora": resumo([r["geracao_ultima_melhora"] for r in rs]),
             "tempo_s": resumo([r["tempo_s"] for r in rs]),
             "parou_max_geracoes": int(sum(r["parou_por"] == "max_geracoes" for r in rs)),
             "frac_geracoes_com_perda": float(np.mean([r["frac_geracoes_com_perda"] for r in rs])),
             "n_pioras_melhor_geracao_media": float(np.mean([r["n_pioras_melhor_geracao"] for r in rs])),
             "custo_final_pop_menos_melhor_media": float(np.mean(
                 [r["custo_final_populacao"] - r["melhor_custo"] for r in rs]))}
        if ne > 0:
            d = c - base
            w, z, p = wilcoxon_pareado(c, base)
            k, n, ps = teste_sinal(c, base)
            t, pt = t_pareado(c, base)
            e["vs_Ne0"] = {"dif_media": float(d.mean()), "dif_dp": float(d.std(ddof=1)),
                           "dif_rel_media_pct": float(100 * (d / base).mean()),
                           "vitorias_elite": k, "n": n, "p_sinal": ps,
                           "wilcoxon_W+": w, "wilcoxon_z": z, "p_wilcoxon": p,
                           "t_pareado": t, "p_t": pt}
        tabela[str(ne)] = e
    parte2 = {"Ne": NE_VALORES, "n_sementes": N_SEMENTES_ELITE,
              "sementes": SEMENTES[:N_SEMENTES_ELITE], "por_Ne": tabela}

    saida = {"parametros": {**PARAMS, "criterio": dict(CRITERIO_PADRAO),
                            "largura_bin": LARGURA_BIN},
             "custo_referencia_2opt": ref, "tempo_total_s": t_total,
             "moda_geracoes": parte1, "elitismo": parte2,
             "rodadas": [{k: v for k, v in r.items() if not k.startswith("historico")}
                         for r in resultados]}
    with open(os.path.join(RAIZ, "results", "tsp_analise.json"), "w") as f:
        json.dump(saida, f, ensure_ascii=False, indent=1)

    pasta_fig = os.path.join(RAIZ, "figures")
    os.makedirs(pasta_fig, exist_ok=True)
    _fig_hist(g_conv, g_par, moda_c, moda_p, pasta_fig)
    _fig_elitismo(por_ne, ref, pasta_fig)
    _fig_convergencia(por_ne, pasta_fig)

    print(json.dumps({k: v for k, v in parte1.items() if "bins" not in k}, indent=1))
    for ne, e in tabela.items():
        print(ne, round(e["custo"]["media"], 1), round(e["custo"]["dp"], 1),
              round(e["custo"]["min"], 1), round(e["geracoes_parada"]["media"]),
              e["parou_max_geracoes"], round(e["tempo_s"]["media"], 2),
              round(e["frac_geracoes_com_perda"], 3), e.get("vs_Ne0"))
    return saida


if __name__ == "__main__":
    main()
