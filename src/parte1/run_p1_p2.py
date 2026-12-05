"""Parte 1 — Problemas 1 (esfera, minimização) e 2 (duas gaussianas, maximização).

Executa, de forma reprodutível (sementes fixas):
  1. busca do menor hiperparâmetro (ε do Hill Climbing e σ do LRS) que encontra o ótimo;
  2. experimento final com 100 rodadas por algoritmo (HC, LRS, GRS) e cálculo da moda;
  3. análise de sensibilidade do critério de parada antecipada t;
  4. figuras (superfície, soluções finais, convergência, busca de hiperparâmetro);
  5. resultados em results/parte1_p1_p2.json e results/parte1_p1_p2.md.

Uso (a partir da raiz do repositório):
    .venv/bin/python -m src.parte1.run_p1_p2
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .algoritmos import ALGORITMOS  # noqa: E402
from .experimento import rodar  # noqa: E402
from .funcoes import PROBLEMAS  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
FIG = RAIZ / "figures"
RES = RAIZ / "results"

# ---------------------------------------------------------------------------
# Configuração geral
# ---------------------------------------------------------------------------
R = 100              # rodadas por algoritmo
MAX_IT = 1000        # número máximo de iterações
T = 100              # parada antecipada: t iterações sem melhoria (10% do orçamento)
SEED_BUSCA = 0       # semente da busca de hiperparâmetros
SEED_FINAL = 2026    # semente (diferente) do experimento final -> evita "sobreajuste" à semente
TAXA_MIN = 0.5       # critério robusto: >= 50% das rodadas devem atingir o ótimo

# Configuração por problema.
#  casas: casas decimais usadas para arredondar x e f antes de calcular a moda
#         (≈0,05%–0,15% da largura do domínio em cada caso);
#  tol:   tolerância em f para considerar que uma rodada "atingiu o ótimo".
CONFIG = {
    1: dict(casas=1, tol=1e-2,
            grade_eps=[round(v, 2) for v in np.arange(0.10, 1.0001, 0.05)],
            grade_sigma=[0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15,
                         0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
    2: dict(casas=2, tol=1e-2,
            grade_eps=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
                       1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
            grade_sigma=[0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15,
                         0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
}


def otimo_referencia(pid):
    """Ótimo global de referência (x*, f*). P1 é analítico; P2 é obtido por grade fina."""
    p = PROBLEMAS[pid]
    if pid == 1:
        return np.array([0.0, 0.0]), 0.0
    g = np.linspace(1.5, 1.9, 2001)
    X, Y = np.meshgrid(g, g)
    Z = p.f(np.array([X, Y]))
    i = np.unravel_index(np.argmax(Z), Z.shape)
    return np.array([X[i], Y[i]]), float(Z[i])


def atingiu(f, f_otimo, tol):
    return np.abs(np.asarray(f) - f_otimo) <= tol


def resumo(res, f_otimo, tol):
    fv = res["f_vals"]
    maxi = PROBLEMAS[res["problema"]].maximizar
    return {
        "moda_x": [float(v) for v in res["moda_x"]],
        "moda_f": float(res["moda_f"]),
        "freq_moda": int(res["freq_moda"]),
        "media_f": float(fv.mean()),
        "desvio_f": float(fv.std(ddof=1)),
        "melhor_f": float(fv.max() if maxi else fv.min()),
        "pior_f": float(fv.min() if maxi else fv.max()),
        "taxa_sucesso": float(atingiu(fv, f_otimo, tol).mean()),
        "iter_media": float(np.mean([r["iteracoes"] for r in res["resultados"]])),
    }


def busca_hp(pid, alg, nome_hp, grade, f_otimo, cfg):
    """Varre toda a grade (em ordem crescente) e registra, para cada valor:
    moda, frequência, taxa de sucesso. Aplica dois critérios:
      - critério da moda: a moda (arredondada) coincide com o ótimo (|f_moda - f*| <= tol);
      - critério robusto: critério da moda E taxa de sucesso >= TAXA_MIN."""
    linhas = []
    for v in sorted(grade):
        res = rodar(pid, alg, R=R, seed=SEED_BUSCA, casas=cfg["casas"],
                    max_it=MAX_IT, t=T, **{nome_hp: v})
        s = resumo(res, f_otimo, cfg["tol"])
        s["valor"] = v
        s["crit_moda"] = bool(abs(s["moda_f"] - f_otimo) <= cfg["tol"])
        s["crit_robusto"] = bool(s["crit_moda"] and s["taxa_sucesso"] >= TAXA_MIN)
        linhas.append(s)
    menor_moda = next((l["valor"] for l in linhas if l["crit_moda"]), None)
    menor_rob = next((l["valor"] for l in linhas if l["crit_robusto"]), None)
    return {"hp": nome_hp, "tabela": linhas, "menor_criterio_moda": menor_moda,
            "menor_criterio_robusto": menor_rob}


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
CORES = {"HC": "#1f77b4", "LRS": "#d62728", "GRS": "#2ca02c"}


def _grade(p, n=300, lim=None):
    lo, hi = (p.lower, p.upper) if lim is None else lim
    X, Y = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
    return X, Y, p.f(np.array([X, Y]))


def fig_superficie(pid):
    p = PROBLEMAS[pid]
    X, Y, Z = _grade(p, 200)
    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, antialiased=True, alpha=0.9)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_zlabel("$f(x)$")
    ax.set_title(f"Problema {pid} — {p.nome} ({'máx' if p.maximizar else 'mín'})")
    fig.tight_layout()
    fig.savefig(FIG / f"p{pid}_superficie.png", dpi=150)
    plt.close(fig)


def fig_solucoes(pid, finais, x_otimo):
    """Curvas de nível com as 100 soluções finais de cada algoritmo."""
    p = PROBLEMAS[pid]
    algs = list(finais.keys())
    linhas = 2 if pid == 1 else 1
    fig, axs = plt.subplots(linhas, len(algs), figsize=(4.6 * len(algs), 4.2 * linhas), squeeze=False)
    for j, chave in enumerate(algs):
        xs = np.array([r["x"] for r in finais[chave]["resultados"]])
        lims = [(p.lower, p.upper)]
        if pid == 1:  # segunda linha: zoom em torno do ótimo
            lims.append((np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
        for i, lim in enumerate(lims):
            ax = axs[i, j]
            X, Y, Z = _grade(p, 300, lim)
            Zp = np.log10(Z + 1e-6) if pid == 1 else Z
            cs = ax.contourf(X, Y, Zp, levels=30, cmap="viridis", alpha=0.85)
            ax.scatter(xs[:, 0], xs[:, 1], s=18, c=CORES[chave.split()[0]], edgecolor="white",
                       linewidth=0.5, label="soluções finais (100)")
            ax.scatter(*x_otimo, marker="*", s=220, c="gold", edgecolor="black", label="ótimo global")
            ax.set_xlim(lim[0][0], lim[1][0])
            ax.set_ylim(lim[0][1], lim[1][1])
            ax.set_xlabel("$x_1$")
            ax.set_ylabel("$x_2$")
            ax.set_title(chave + (" (zoom)" if i == 1 else ""))
            if i == 0 and j == 0:
                ax.legend(loc="upper right", fontsize=7)
            fig.colorbar(cs, ax=ax, label="$\\log_{10} f$" if pid == 1 else "$f$")
    fig.suptitle(f"Problema {pid} — soluções finais das 100 rodadas")
    fig.tight_layout()
    fig.savefig(FIG / f"p{pid}_solucoes.png", dpi=150)
    plt.close(fig)


def fig_convergencia(pid, hps_finais):
    """Exemplo de curva de convergência (melhor f por iteração) de uma rodada de cada algoritmo,
    e a média ± desvio das 100 rodadas (rodadas encerradas mantêm o último valor)."""
    p = PROBLEMAS[pid]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    for chave, (alg, hp) in hps_finais.items():
        rng = np.random.default_rng(SEED_FINAL)
        hist = [ALGORITMOS[alg](p, rng=rng, max_it=MAX_IT, t=T, **hp)["historico"] for _ in range(R)]
        cor = CORES[alg]
        estilo = "--" if "ε=0.1" in chave and pid == 2 and len(hps_finais) > 3 else "-"
        axs[0].plot(hist[0], estilo, color=cor, label=f"{chave} ({len(hist[0]) - 1} it.)")
        M = np.array([np.pad(h, (0, MAX_IT + 1 - len(h)), mode="edge") for h in hist])
        m, s = M.mean(0), M.std(0)
        axs[1].plot(m, estilo, color=cor, label=chave)
        axs[1].fill_between(np.arange(len(m)), m - s, m + s, color=cor, alpha=0.12)
    for ax, tit in zip(axs, ["Exemplo: 1ª rodada", f"Média ± desvio das {R} rodadas"]):
        ax.set_xlabel("iteração")
        ax.set_ylabel("melhor $f(x)$ encontrado")
        ax.set_title(tit)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        if pid == 1:
            ax.set_yscale("symlog", linthresh=1e-3)
    fig.suptitle(f"Problema {pid} — curvas de convergência (t = {T})")
    fig.tight_layout()
    fig.savefig(FIG / f"p{pid}_convergencia.png", dpi=150)
    plt.close(fig)


def fig_busca(pid, buscas):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (alg, b) in zip(axs, buscas.items()):
        v = [l["valor"] for l in b["tabela"]]
        ax.plot(v, [l["taxa_sucesso"] for l in b["tabela"]], "o-", color=CORES[alg], label="taxa de sucesso")
        ax.plot(v, [l["freq_moda"] / R for l in b["tabela"]], "s--", color="gray", label="freq. da moda / 100")
        ax.axhline(TAXA_MIN, color="k", lw=0.8, ls=":")
        for l in b["tabela"]:
            if l["crit_moda"]:
                ax.plot(l["valor"], l["taxa_sucesso"], "o", mfc="none", mec="gold", ms=12, mew=2)
        ax.set_xscale("log")
        ax.set_xlabel("ε" if alg == "HC" else "σ")
        ax.set_ylabel("proporção")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{alg} — busca de {'ε' if alg == 'HC' else 'σ'} (círculo dourado: moda no ótimo)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Problema {pid} — busca do hiperparâmetro (semente {SEED_BUSCA})")
    fig.tight_layout()
    fig.savefig(FIG / f"p{pid}_busca_hp.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------
def escolher_final(b):
    """Hiperparâmetro do experimento final: o menor que satisfaz o critério robusto.
    Se nenhum satisfaz, roda o valor inicial (menor da grade) E o de maior taxa de sucesso."""
    if b["menor_criterio_robusto"] is not None:
        return [b["menor_criterio_robusto"]]
    inicial = b["tabela"][0]["valor"]
    melhor = max(b["tabela"], key=lambda l: (l["taxa_sucesso"], -l["valor"]))["valor"]
    return [inicial] if melhor == inicial else [inicial, melhor]


def executar_problema(pid):
    cfg = CONFIG[pid]
    p = PROBLEMAS[pid]
    x_otimo, f_otimo = otimo_referencia(pid)
    print(f"\n=== Problema {pid}: {p.nome} | x* = {x_otimo}, f* = {f_otimo:.6f} ===")

    buscas = {
        "HC": busca_hp(pid, "HC", "eps", cfg["grade_eps"], f_otimo, cfg),
        "LRS": busca_hp(pid, "LRS", "sigma", cfg["grade_sigma"], f_otimo, cfg),
    }
    for alg, b in buscas.items():
        print(f"  {alg}: menor {b['hp']} (moda) = {b['menor_criterio_moda']}, "
              f"(robusto) = {b['menor_criterio_robusto']}")

    # experimento final
    hps_finais = {}
    for v in escolher_final(buscas["HC"]):
        hps_finais[f"HC (ε={v})"] = ("HC", {"eps": v})
    for v in escolher_final(buscas["LRS"]):
        hps_finais[f"LRS (σ={v})"] = ("LRS", {"sigma": v})
    hps_finais["GRS"] = ("GRS", {})

    finais, tabela_final = {}, []
    for chave, (alg, hp) in hps_finais.items():
        res = rodar(pid, alg, R=R, seed=SEED_FINAL, casas=cfg["casas"], max_it=MAX_IT, t=T, **hp)
        finais[chave] = res
        s = resumo(res, f_otimo, cfg["tol"])
        s.update(alg=alg, hp=hp, rotulo=chave,
                 x_final=[[float(a) for a in r["x"]] for r in res["resultados"]],
                 f_final=[float(r["f"]) for r in res["resultados"]])
        tabela_final.append(s)
        print(f"  final {chave}: moda x={s['moda_x']} f={s['moda_f']} ({s['freq_moda']}/100), "
              f"média={s['media_f']:.4g} dp={s['desvio_f']:.3g} sucesso={s['taxa_sucesso']:.2f}")

    # sensibilidade ao t (mesmos hiperparâmetros finais)
    sens = []
    for chave, (alg, hp) in hps_finais.items():
        for t in (50, 100, 200):
            res = rodar(pid, alg, R=R, seed=SEED_FINAL, casas=cfg["casas"], max_it=MAX_IT, t=t, **hp)
            s = resumo(res, f_otimo, cfg["tol"])
            sens.append(dict(rotulo=chave, t=t, media_f=s["media_f"], taxa_sucesso=s["taxa_sucesso"],
                             iter_media=s["iter_media"], moda_f=s["moda_f"], freq_moda=s["freq_moda"]))

    fig_superficie(pid)
    fig_solucoes(pid, finais, x_otimo)
    fig_convergencia(pid, hps_finais)
    fig_busca(pid, buscas)

    return {
        "problema": pid, "nome": p.nome, "maximizar": p.maximizar,
        "dominio": [p.lower.tolist(), p.upper.tolist()],
        "x_otimo": x_otimo.tolist(), "f_otimo": f_otimo,
        "casas_moda": cfg["casas"], "tol_sucesso": cfg["tol"],
        "busca": buscas, "final": tabela_final, "sensibilidade_t": sens,
    }


# ---------------------------------------------------------------------------
# Relatório em Markdown
# ---------------------------------------------------------------------------
def _fx(x, casas):
    return "(" + ", ".join(f"{v + 0.0:.{casas}f}" for v in x) + ")"


def _g(v):
    return f"{v:.4g}"


def gerar_md(dados):
    L = ["# Parte 1 — Problemas 1 e 2 (resultados)", "",
         "Gerado automaticamente por `src/parte1/run_p1_p2.py` "
         f"(R = {R} rodadas, máx. {MAX_IT} iterações, parada antecipada t = {T}, "
         f"semente da busca = {SEED_BUSCA}, semente do experimento final = {SEED_FINAL}).", "",
         "## Decisões metodológicas", "",
         f"- **Parada antecipada (t = {T}).** O algoritmo para se passar {T} iterações consecutivas "
         "sem melhoria (10% do orçamento de 1000 iterações). Com perturbações aleatórias, a "
         "probabilidade de gerar um candidato melhor perto de um ótimo local é pequena mas não nula; "
         "100 tentativas seguidas sem sucesso são evidência forte de estagnação, e ainda sobra "
         "orçamento para o refinamento. A tabela de sensibilidade mostra que t ∈ {50, 100, 200} quase "
         "não muda o HC e o LRS (no P1 eles são limitados pelas 1000 iterações, não por t; no P2 a "
         "estagnação é no ótimo local); t maior beneficia principalmente o GRS e o HC com ε grande, "
         "que se aproximam de uma busca aleatória com orçamento completo.",
         "- **Arredondamento para a moda.** Como x e f são contínuos, duas rodadas praticamente nunca "
         "produzem o mesmo valor exato. A moda é calculada sobre (x₁, x₂, f) arredondados com "
         "resolução proporcional ao domínio: **1 casa decimal no P1** (domínio de largura 200 → "
         "resolução de 0,05% da largura) e **2 casas decimais no P2** (largura 6–7 → ≈0,15%).",
         "- **\"Encontrar o ótimo\".** Uma rodada *atinge o ótimo* se |f(x) − f*| ≤ 0,01. "
         "Para cada hiperparâmetro usamos dois critérios: (i) **critério da moda** — a moda das 100 "
         "rodadas coincide com o ótimo (definição literal do enunciado); (ii) **critério robusto** — "
         f"critério da moda **e** pelo menos {int(TAXA_MIN * 100)}% das rodadas atingem o ótimo. "
         "O critério robusto evita escolher um valor cuja moda caiu no ótimo com frequência 2 ou 3 "
         "apenas por acaso. O hiperparâmetro do experimento final é o **menor que satisfaz o critério "
         "robusto**; a busca usa uma semente e o experimento final outra, para não ajustar o "
         "hiperparâmetro a uma sequência aleatória específica.",
         "- O HC parte sempre do limite inferior do domínio; o LRS e o GRS partem de x₀ ~ U(domínio). "
         "Candidatos fora do domínio são recortados para o limite.", ""]

    for d in dados:
        pid, c = d["problema"], d["casas_moda"]
        L += [f"## Problema {pid} — {d['nome']} ({'maximização' if d['maximizar'] else 'minimização'})", "",
              f"Domínio: x₁ ∈ [{d['dominio'][0][0]:g}, {d['dominio'][1][0]:g}], "
              f"x₂ ∈ [{d['dominio'][0][1]:g}, {d['dominio'][1][1]:g}]. "
              f"Ótimo de referência: x* = {_fx(d['x_otimo'], 4)}, f* = {d['f_otimo']:.4f}.", ""]
        for alg, b in d["busca"].items():
            simb = "ε" if alg == "HC" else "σ"
            L += [f"### Busca de {simb} — {alg} (semente {SEED_BUSCA})", "",
                  f"| {simb} | moda x | moda f | freq. moda | média f | taxa de sucesso | crit. moda | crit. robusto |",
                  "|---|---|---|---|---|---|---|---|"]
            for l in b["tabela"]:
                L.append(f"| {l['valor']:g} | {_fx(l['moda_x'], c)} | {l['moda_f']:.{c}f} | {l['freq_moda']} | "
                         f"{_g(l['media_f'])} | {l['taxa_sucesso']:.2f} | {'sim' if l['crit_moda'] else 'não'} | "
                         f"{'sim' if l['crit_robusto'] else 'não'} |")
            L += ["", f"Menor {simb} (critério da moda): **{b['menor_criterio_moda']}**; "
                      f"menor {simb} (critério robusto): **{b['menor_criterio_robusto']}**.", ""]

        L += [f"### Experimento final (100 rodadas, semente {SEED_FINAL})", "",
              "| Algoritmo | hiperparâmetro | moda x | moda f | freq. moda | média f | desvio f | melhor f | pior f | taxa de sucesso | iter. médias |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in d["final"]:
            hp = ", ".join(f"{'ε' if k == 'eps' else 'σ'} = {v:g}" for k, v in s["hp"].items()) or "—"
            L.append(f"| {s['alg']} | {hp} | {_fx(s['moda_x'], c)} | {s['moda_f']:.{c}f} | {s['freq_moda']}/100 | "
                     f"{_g(s['media_f'])} | {_g(s['desvio_f'])} | {_g(s['melhor_f'])} | {_g(s['pior_f'])} | "
                     f"{s['taxa_sucesso']:.2f} | {s['iter_media']:.0f} |")
        L += ["", "### Sensibilidade ao critério de parada t", "",
              "| Algoritmo | t | média f | taxa de sucesso | iter. médias |", "|---|---|---|---|---|"]
        for s in d["sensibilidade_t"]:
            L.append(f"| {s['rotulo']} | {s['t']} | {_g(s['media_f'])} | {s['taxa_sucesso']:.2f} | {s['iter_media']:.0f} |")
        L += ["", f"Figuras: `figures/p{pid}_superficie.png`, `figures/p{pid}_solucoes.png`, "
                  f"`figures/p{pid}_convergencia.png`, `figures/p{pid}_busca_hp.png`.", ""]
    L += ["## Análise", "", "<!-- ANALISE -->", ""]
    return "\n".join(L)


# Texto de análise (escrito a partir dos números gerados com as sementes acima).
ANALISE = """
**Problema 1 (esfera).** A função é convexa e unimodal, logo não há ótimo local que prenda os
métodos locais: a única dificuldade é a *distância* a percorrer. O HC parte de (−100, −100), a
≈141 unidades do ótimo, e a cada iteração anda no máximo ε em cada coordenada; com ε ≤ 0,55 as
1000 iterações simplesmente não bastam para chegar à origem (com ε = 0,1 a moda fica em
≈(−84, −84)). O menor ε cuja moda coincide com o ótimo é **0,6**, mas só 20% das rodadas chegam
lá; adotamos **ε = 0,65**, o menor que também leva a maioria das rodadas (≥ 50%) ao ótimo. No
experimento final o HC (ε = 0,65) tem moda (0,0; 0,0) com f = 0,0 em 28/100 rodadas e 65% de
sucesso; as rodadas restantes esgotaram o orçamento (≈999 iterações em média) ainda a caminho da
origem. O LRS, por partir de um ponto uniforme (em média mais próximo do ótimo), precisa de passos
menores: o critério da moda é satisfeito já com σ = 0,05, mas de forma frágil (moda com frequência
2); o menor σ robusto é **σ = 0,3**, com moda (0,0; 0,0) em 84/100 rodadas e 96% de sucesso. O GRS
não explora a vizinhança da melhor solução: com 1000 amostras uniformes em [−100, 100]² a chance de
cair a menos de 0,1 da origem é desprezível, por isso nenhuma rodada atinge o ótimo (melhor f ≈ 0,65,
média ≈ 85) e a "moda" tem frequência 1 — as soluções não se repetem, o que mostra que a moda não
é uma estatística informativa para o GRS neste problema. Conclusão: LRS > HC ≫ GRS em precisão e
confiabilidade.

**Problema 2 (duas gaussianas).** A função é bimodal: um máximo local em ≈(0, 0), com f ≈ 1,006,
e o máximo global em ≈(1,70; 1,70), com f* ≈ 2,003, separados por um vale. O HC parte de
(−2, −2), que está na bacia de atração do máximo local; com ε pequeno ele sobe até (0,0; 0,0) e
fica preso ali (ε = 0,1: moda (0,01; 0,01), f = 1,01, 36/100, **0% de sucesso**). Para sair da
bacia, o passo precisa ser comparável à distância entre os picos (≈2,4): só com ε ≥ 0,9 algumas
rodadas chegam ao máximo global, mas aí o HC passa a se comportar como uma busca aleatória grosseira,
com baixa precisão final, e a taxa de sucesso não passa de 23%. **Nenhum ε da grade (0,1 a 5,0)
satisfaz o critério robusto**; os ε que puseram a moda no ótimo na busca (1,5 e 3,0) o fizeram com
frequência 2, por acaso, e isso não se repetiu com a semente final (ε = 1,5: moda f = 1,99). Concluímos honestamente que o HC,
com o ponto inicial fixo no limite inferior, **não encontra de forma confiável o ótimo global do
P2**: o resultado é determinado pelo ponto de partida, que está na bacia do ótimo local. O LRS
começa em x₀ uniforme; as rodadas que começam na bacia do pico global convergem para ele e as que
começam na bacia do pico local ficam presas (σ pequeno não permite atravessar o vale). Por isso a
taxa de sucesso fica em ≈52–77% para 0,01 ≤ σ ≤ 0,6, limitada pela fração do domínio que pertence à
bacia do pico global; com σ < 0,01 os passos são curtos demais para chegar ao pico em 1000
iterações, e com σ ≥ 0,7 alguns saltos atravessam o vale (a média de f sobe) mas a precisão final
cai (a taxa de sucesso desce para ≈35–42%). O menor σ robusto é **σ = 0,01** (σ = 0,001 e 0,005
põem a moda no ótimo, mas com 3% e 36% de sucesso):
moda (1,70; 1,70), f = 2,00, em 52/100 rodadas (55% de sucesso, média f = 1,59, desvio 0,49 —
desvio alto por ser uma mistura das duas bacias). O GRS é o único que nunca fica preso no máximo
local (pior f = 1,15, acima do valor do pico local; média 1,83), mas sua precisão é limitada: só 5% das
rodadas ficam a 0,01 de f*, e a moda (1,84; 1,76) tem frequência 2. Conclusão: para o P2 o LRS
fornece a moda correta; o GRS dá a melhor média, mas sem precisão; o HC fica preso no ótimo local.

**Observação sobre a moda.** Em problemas contínuos a moda depende do arredondamento adotado. Por
isso reportamos, junto com ela, a frequência da moda, a taxa de sucesso e média/desvio/melhor/pior
de f: uma moda com frequência 1 ou 2 (GRS, HC com ε grande) indica soluções dispersas e não deve ser
lida como "o algoritmo encontrou aquele ponto".
"""


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    dados = [executar_problema(1), executar_problema(2)]
    with open(RES / "parte1_p1_p2.json", "w", encoding="utf-8") as fh:
        json.dump({"config": {"R": R, "max_it": MAX_IT, "t": T, "seed_busca": SEED_BUSCA,
                              "seed_final": SEED_FINAL, "taxa_min_robusto": TAXA_MIN},
                   "problemas": dados}, fh, ensure_ascii=False, indent=1)
    md = gerar_md(dados).replace("<!-- ANALISE -->", ANALISE.strip())
    (RES / "parte1_p1_p2.md").write_text(md, encoding="utf-8")
    print("\nArquivos gravados em results/ e figures/.")


if __name__ == "__main__":
    main()
