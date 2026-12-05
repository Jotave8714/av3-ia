"""Parte 2.3 — Figura e tabela de comparação AG x SA x LRS (Rastrigin, n = 50).

Não executa nenhum algoritmo: apenas lê os resultados já gerados por
`run_ga_rastrigin.py` (results/rastrigin_ga.json, chave "comparacao", N = 200)
e `rastrigin_sa.py` (results/rastrigin_sa.json) e produz
figures/rastrigin_comparacao.png (melhor f médio x avaliações, escala log).

Execução (a partir da raiz do repositório):
    .venv/bin/python -m src.parte2.comparacao_rastrigin
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
RES = RAIZ / "results"
FIG = RAIZ / "figures"


def main():
    ga = json.loads((RES / "rastrigin_ga.json").read_text())["comparacao"]
    sa_json = json.loads((RES / "rastrigin_sa.json").read_text())["metodos"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    av_ga = np.array(ga["curva_avaliacoes"])
    ax.plot(av_ga, ga["curva_melhor_f_media"], color="#1f77b4", lw=2,
            label=f"AG real (N = {ga['N']}, SBX $\\eta$=1, mut. gaussiana) — média de "
                  f"{len(ga['f_final_por_seed'])} sementes")
    estilos = {"SA": ("#d62728", "Têmpera Simulada (1 coord./passo)"),
               "LRS": ("#2ca02c", "LRS ($\\sigma$ = 0,03)")}
    for nome, (cor, rot) in estilos.items():
        c = sa_json[nome]["curva_media"]
        av = np.array(c["avaliacoes"])
        m = np.array(c["melhor_f_medio"])
        d = np.array(c["desvio"])
        n_sem = len(sa_json[nome]["f_final_por_semente"])
        ax.plot(av, m, color=cor, lw=2, label=f"{rot} — média de {n_sem} sementes")
        ax.fill_between(av, np.maximum(m - d, 1e-6), m + d, color=cor, alpha=0.15)
    ax.set_yscale("log")
    ax.set_xlabel("avaliações da função objetivo")
    ax.set_ylabel("melhor f encontrado (escala log)")
    ax.set_title("Rastrigin modificada, n = 50 — orçamento de 200 000 avaliações")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    saida = FIG / "rastrigin_comparacao.png"
    fig.savefig(saida, dpi=150)
    print(f"figura salva em {saida}")

    print("\nMétodo | média | desvio | melhor | pior")
    print(f"AG N={ga['N']} | {ga['f_media']:.4g} | {ga['f_std']:.4g} | {ga['f_melhor']:.4g} | "
          f"{max(ga['f_final_por_seed']):.4g}")
    for nome in ("SA", "LRS"):
        r = sa_json[nome]["resumo"]
        print(f"{nome} | {r['media']:.4g} | {r['desvio']:.4g} | {r['melhor']:.4g} | {r['pior']:.4g}")


if __name__ == "__main__":
    main()
