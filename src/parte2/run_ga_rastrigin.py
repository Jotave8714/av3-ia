"""Parte 2.3 — Experimentos do AG real (SBX η=1 + mutação gaussiana) na
Rastrigin modificada (n = 50): análise do tamanho da população.

Uso:  .venv/bin/python -m src.parte2.run_ga_rastrigin

Gera:
  figures/rastrigin_ga_convergencia.png  (melhor f × avaliações, por N)
  figures/rastrigin_ga_popsize.png       (f final e tempo × N)
  results/rastrigin_ga.json              (dados brutos/resumos p/ comparação)
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .ga_rastrigin import ga_real
from .rastrigin import LOWER, N_DIM, UPPER

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG = os.path.join(RAIZ, "figures")
RES = os.path.join(RAIZ, "results")

POPS = [20, 50, 100, 200, 400, 800]
SEEDS = list(range(20))
ORCAMENTO = 200_000          # orçamento de referência (avaliações de f)
MAX_GER_FIXO = 500           # cenário de nº fixo de gerações
PARAMS = dict(eta=1.0, sigma_mut=0.1, p_mut=1.0 / N_DIM, tam_torneio=2,
              n_elite=2, p_cross=0.9)
GRADE = np.arange(1000, ORCAMENTO + 1, 1000)  # grade comum de avaliações


def curva_na_grade(r):
    """Melhor-até-agora em função das avaliações, amostrado na GRADE."""
    av, hf = r["historico_avaliacoes"], r["historico_melhor"]
    idx = np.searchsorted(av, GRADE, side="right") - 1
    out = np.where(idx >= 0, hf[np.clip(idx, 0, None)], np.nan)
    return out


def resumo(rs):
    f = np.array([r["melhor_f"] for r in rs])
    return dict(f_media=float(f.mean()), f_std=float(f.std(ddof=1)),
                f_mediana=float(np.median(f)), f_melhor=float(f.min()),
                f_pior=float(f.max()),
                avaliacoes_media=float(np.mean([r["avaliacoes"] for r in rs])),
                geracoes_media=float(np.mean([r["geracoes"] for r in rs])),
                tempo_s_medio=float(np.mean([r["tempo_s"] for r in rs])),
                f_por_seed=[float(x) for x in f])


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    saida = {"funcao": "f(x)=10n+sum(x_i^2-10cos(pi x_i)), n=50",
             "dominio": [LOWER, UPPER], "n": N_DIM, "parametros": PARAMS,
             "seeds": SEEDS, "orcamento_avaliacoes": ORCAMENTO,
             "max_geracoes_cenario_fixo": MAX_GER_FIXO,
             "orcamento_fixo": {}, "geracoes_fixas": {}}
    curvas = {}

    # ---- Cenário A: orçamento fixo de avaliações ----
    print(f"== Cenário A: orçamento fixo = {ORCAMENTO} avaliações ==")
    for N in POPS:
        rs = [ga_real(N=N, max_geracoes=10**9, max_avaliacoes=ORCAMENTO,
                      seed=s, **PARAMS) for s in SEEDS]
        res = resumo(rs)
        C = np.array([curva_na_grade(r) for r in rs])
        curvas[N] = C
        res["curva_media"] = [None if np.isnan(v) else float(v)
                              for v in np.nanmean(C, axis=0)]
        saida["orcamento_fixo"][str(N)] = res
        print(f"N={N:4d}  f={res['f_media']:8.3f} ± {res['f_std']:7.3f}  "
              f"melhor={res['f_melhor']:7.3f}  ger={res['geracoes_media']:7.0f}"
              f"  t={res['tempo_s_medio']:.2f}s")

    # ---- Cenário B: nº fixo de gerações ----
    print(f"== Cenário B: {MAX_GER_FIXO} gerações fixas ==")
    for N in POPS:
        rs = [ga_real(N=N, max_geracoes=MAX_GER_FIXO, max_avaliacoes=None,
                      seed=s, **PARAMS) for s in SEEDS]
        res = resumo(rs)
        saida["geracoes_fixas"][str(N)] = res
        print(f"N={N:4d}  f={res['f_media']:8.3f} ± {res['f_std']:7.3f}  "
              f"melhor={res['f_melhor']:7.3f}  aval={res['avaliacoes_media']:8.0f}"
              f"  t={res['tempo_s_medio']:.2f}s")

    # ---- N recomendado: menor f médio com orçamento fixo ----
    N_rec = min(POPS, key=lambda N: saida["orcamento_fixo"][str(N)]["f_media"])
    saida["N_recomendado"] = N_rec

    # ---- Ablação: elitismo e σ no N recomendado ----
    abl = {}
    for nome, mud in [("sem_elitismo", dict(n_elite=0)),
                      ("elite_1", dict(n_elite=1)),
                      ("sigma_0.05", dict(sigma_mut=0.05)),
                      ("sigma_0.3", dict(sigma_mut=0.3)),
                      ("p_mut_0.05", dict(p_mut=0.05)),
                      ("torneio_3", dict(tam_torneio=3))]:
        p = dict(PARAMS); p.update(mud)
        rs = [ga_real(N=N_rec, max_geracoes=10**9, max_avaliacoes=ORCAMENTO,
                      seed=s, **p) for s in SEEDS]
        r = resumo(rs); r.pop("f_por_seed")
        abl[nome] = r
        print(f"ablação {nome:14s} f={r['f_media']:8.3f} ± {r['f_std']:7.3f}")
    saida["ablacao_N_recomendado"] = abl

    rec = saida["orcamento_fixo"][str(N_rec)]
    saida["comparacao"] = {
        "metodo": "AG real (SBX eta=1, mutação gaussiana, torneio, elitismo)",
        "N": N_rec, "orcamento_avaliacoes": ORCAMENTO,
        "f_final_por_seed": rec["f_por_seed"],
        "f_media": rec["f_media"], "f_std": rec["f_std"],
        "f_melhor": rec["f_melhor"], "tempo_s_medio": rec["tempo_s_medio"],
        "memoria_floats": N_rec * N_DIM,
        "curva_avaliacoes": [int(v) for v in GRADE],
        "curva_melhor_f_media": rec["curva_media"],
        "curva_melhor_f_mediana": [None if np.isnan(v) else float(v) for v in
                                   np.nanmedian(curvas[N_rec], axis=0)],
    }
    with open(os.path.join(RES, "rastrigin_ga.json"), "w") as fp:
        json.dump(saida, fp, indent=1, ensure_ascii=False)

    # ---- Figura 1: convergência ----
    fig, ax = plt.subplots(figsize=(8, 5))
    cores = plt.cm.viridis(np.linspace(0, 0.9, len(POPS)))
    for c, N in zip(cores, POPS):
        C = curvas[N]
        med = np.nanmedian(C, axis=0)
        q1, q3 = np.nanpercentile(C, [25, 75], axis=0)
        ax.plot(GRADE, med, color=c, lw=2 if N == N_rec else 1.2,
                label=f"N = {N}" + ("  (recomendado)" if N == N_rec else ""))
        ax.fill_between(GRADE, q1, q3, color=c, alpha=0.12)
    ax.set_yscale("log")
    ax.set_xlabel("Avaliações da função objetivo")
    ax.set_ylabel("Melhor f(x) encontrado (mediana, faixa IQR)")
    ax.set_title(f"AG real na Rastrigin (n={N_DIM}) — convergência por tamanho "
                 f"de população ({len(SEEDS)} seeds)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rastrigin_ga_convergencia.png"), dpi=150)
    plt.close(fig)

    # ---- Figura 2: f final e tempo × N ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for chave, rot, mk in [("orcamento_fixo", f"orçamento fixo ({ORCAMENTO:,} aval.)", "o"),
                           ("geracoes_fixas", f"{MAX_GER_FIXO} gerações fixas", "s")]:
        m = [saida[chave][str(N)]["f_media"] for N in POPS]
        s = [saida[chave][str(N)]["f_std"] for N in POPS]
        t = [saida[chave][str(N)]["tempo_s_medio"] for N in POPS]
        a1.errorbar(POPS, m, yerr=s, marker=mk, capsize=4, label=rot)
        a2.plot(POPS, t, marker=mk, label=rot)
    for a in (a1, a2):
        a.set_xscale("log"); a.minorticks_off()
        a.set_xticks(POPS); a.set_xticklabels(POPS)
        a.set_xlabel("Tamanho da população N"); a.grid(alpha=0.3); a.legend()
    a1.set_ylabel("f final (média ± desvio)")
    a1.set_title("Qualidade da solução final")
    a2.set_ylabel("Tempo médio por execução (s)")
    a2.set_title("Custo computacional")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rastrigin_ga_popsize.png"), dpi=150)
    plt.close(fig)
    print("N recomendado:", N_rec)


if __name__ == "__main__":
    sys.exit(main())
