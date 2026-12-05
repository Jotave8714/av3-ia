"""Parte 1 - Problemas 3 (Ackley) e 4 (Rastrigin 2D): busca de hiperparâmetros e
experimentos finais com Hill Climbing (HC), LRS e GRS.

Uso (a partir da raiz do repositório):
    .venv/bin/python -m src.parte1.run_p3_p4

Saídas:
    results/parte1_p3_p4.json, results/parte1_p3_p4.md
    figures/p3_*.png, figures/p4_*.png

Decisões metodológicas (justificadas no .md gerado):
- max_it = 1000 e parada antecipada após T_PARADA = 300 iterações sem melhoria.
- Moda calculada sobre x arredondado em CASAS_MODA = 1 casa decimal (identifica a
  "bacia" de atração; os mínimos locais de Ackley/Rastrigin ficam numa grade de
  espaçamento 1, então 0,1 separa bacias distintas e absorve o erro residual
  estocástico da busca, da ordem de 1e-2).
- "Encontrou o ótimo" <=> moda de x (1 casa) == (0,0).
"""
import json
from collections import Counter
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

R = 100
MAX_IT = 1000
T_PARADA = 300
CASAS_MODA = 1
SEED_BASE = {3: 3000, 4: 4000}
SEED_ALG = {"HC": 1, "LRS": 2, "GRS": 3}
SEEDS_ROBUSTEZ = [11, 22, 33, 44, 55]

GRADE_EPS = [round(v, 2) for v in np.arange(0.10, 1.501, 0.05)] + [2.0, 3.0]
GRADE_SIGMA = [round(v, 2) for v in np.arange(0.05, 0.951, 0.05)] + [0.99]
T_SENSIBILIDADE = [100, 200, 300]

CORES = {"HC": "#d62728", "LRS": "#1f77b4", "GRS": "#2ca02c"}


def seed_de(pid, alg):
    return SEED_BASE[pid] + SEED_ALG[alg]


def moda_bacia(res, casas=CASAS_MODA):
    """Moda das soluções com x arredondado em `casas` casas decimais."""
    chaves = [tuple(float(v) + 0.0 for v in np.round(r["x"], casas)) for r in res["resultados"]]
    (moda, freq), = Counter(chaves).most_common(1)
    membros = [r["f"] for r, k in zip(res["resultados"], chaves) if k == moda]
    return moda, freq, float(np.mean(membros))


def no_otimo(moda_x):
    return all(abs(v) < 1e-9 for v in moda_x)


def executar(pid, alg, seed, **hp):
    res = rodar(pid, alg, R=R, seed=seed, max_it=MAX_IT, t=hp.pop("t", T_PARADA), **hp)
    moda_x, freq, f_media_moda = moda_bacia(res)
    fv = res["f_vals"]
    return res, {
        "moda_x": list(moda_x),
        "f_moda": float(PROBLEMAS[pid].f(np.array(moda_x))),
        "f_media_classe_modal": f_media_moda,
        "freq": int(freq),
        "f_media": float(fv.mean()),
        "f_std": float(fv.std(ddof=1)),
        "f_melhor": float(fv.min()),
        "f_pior": float(fv.max()),
        "iter_media": float(np.mean([r["iteracoes"] for r in res["resultados"]])),
        "moda_3casas_x": [float(v) for v in res["moda_x"]],
        "moda_3casas_f": float(res["moda_f"]),
        "moda_3casas_freq": int(res["freq_moda"]),
        "acertou": no_otimo(moda_x),
    }


def busca(pid, alg, nome_hp, grade):
    """Varre a grade inteira (para a tabela) e devolve o menor valor que acerta o ótimo."""
    linhas = []
    for v in grade:
        _, s = executar(pid, alg, seed_de(pid, alg), **{nome_hp: v})
        linhas.append({nome_hp: v, **{k: s[k] for k in ("moda_x", "freq", "f_media", "acertou")}})
    menor = next((l[nome_hp] for l in linhas if l["acertou"]), None)
    return menor, linhas


def robustez(pid, alg, **hp):
    """Quantas de 5 sementes extras também produzem moda em (0,0)."""
    return sum(executar(pid, alg, s, **hp)[1]["acertou"] for s in SEEDS_ROBUSTEZ)


# ----------------------------------------------------------------- figuras
def _grade_contorno(p, n=400):
    xs = np.linspace(p.lower[0], p.upper[0], n)
    ys = np.linspace(p.lower[1], p.upper[1], n)
    X, Y = np.meshgrid(xs, ys)
    return X, Y, p.f(np.array([X, Y]))


def fig_superficie(pid):
    p = PROBLEMAS[pid]
    X, Y, Z = _grade_contorno(p, 200)
    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, antialiased=True, alpha=0.9)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_zlabel("f(x)")
    ax.set_title(f"Problema {pid} - {p.nome}: superfície")
    fig.tight_layout()
    fig.savefig(FIG / f"p{pid}_superficie.png", dpi=130)
    plt.close(fig)


def fig_solucoes(pid, finais):
    p = PROBLEMAS[pid]
    X, Y, Z = _grade_contorno(p)
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, (alg, d) in zip(axs, finais.items()):
        cs = ax.contourf(X, Y, Z, levels=40, cmap="viridis")
        pts = np.array([r["x"] for r in d["res"]["resultados"]])
        ax.scatter(pts[:, 0], pts[:, 1], s=22, c=CORES[alg], edgecolors="white", linewidths=0.6,
                   label="soluções finais (100)")
        ax.scatter(*p.otimo_x, marker="*", s=260, c="gold", edgecolors="black", label="ótimo global (0,0)")
        if alg == "HC":
            ax.scatter(*p.lower, marker="s", s=80, c="white", edgecolors="black", label="início do HC")
        ax.set_title(f"{alg} ({d['hp_txt']})\nmoda={tuple(d['resumo']['moda_x'])}  freq={d['resumo']['freq']}")
        ax.set_xlabel("$x_1$")
        ax.legend(loc="upper right", fontsize=7, framealpha=0.85)
    axs[0].set_ylabel("$x_2$")
    fig.colorbar(cs, ax=axs, shrink=0.85, label="f(x)")
    fig.suptitle(f"Problema {pid} - {p.nome}: soluções finais das 100 rodadas", y=1.03)
    fig.savefig(FIG / f"p{pid}_solucoes.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_convergencia(pid, finais):
    p = PROBLEMAS[pid]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for alg, d in finais.items():
        rng = np.random.default_rng(seed_de(pid, alg) + 999)
        r = ALGORITMOS[alg](p, rng=rng, max_it=MAX_IT, t=T_PARADA, **d["hp"])
        ax.plot(r["historico"], color=CORES[alg], lw=1.8,
                label=f"{alg} ({d['hp_txt']}) - f final={r['f']:.4f}, {r['iteracoes']} it.")
    ax.set_yscale("symlog", linthresh=1e-2)
    ax.set_xlabel("iteração"); ax.set_ylabel("melhor f(x) até a iteração")
    ax.set_title(f"Problema {pid} - {p.nome}: curva de convergência (uma rodada de exemplo)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"p{pid}_convergencia.png", dpi=130)
    plt.close(fig)


def fig_busca(pid, busca_hc, busca_lrs):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (nome, linhas, alg) in zip(axs, [("eps", busca_hc, "HC"), ("sigma", busca_lrs, "LRS")]):
        v = [l[nome] for l in linhas]
        freq0 = [l["freq"] if l["acertou"] else 0 for l in linhas]
        ax.plot(v, freq0, "o-", color=CORES[alg], label="freq. da moda em (0,0)")
        ax.plot(v, [l["f_media"] for l in linhas], "s--", color="gray", label="f média (100 rodadas)")
        ax.set_xlabel(nome); ax.set_title(f"{alg}: varredura de {nome}")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(f"Problema {pid} - {PROBLEMAS[pid].nome}: busca de hiperparâmetro")
    fig.tight_layout()
    fig.savefig(FIG / f"p{pid}_busca_hp.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------- relatório
def _fx(v, c=3):
    return "(" + ", ".join(f"{x:.{c}f}" for x in v) + ")"


def _f(v, c=4):
    return f"{v:.{c}f}".replace("-0.0000", "0.0000")


def gerar_md(saida):
    L = ["# Parte 1 - Problemas 3 (Ackley) e 4 (Rastrigin 2D)", "",
         "Gerado por `src/parte1/run_p3_p4.py` (sementes fixas, reprodutível).", "",
         "## Configuração e justificativas", "",
         f"- Iterações máximas: **{MAX_IT}**; rodadas por algoritmo: **{R}**.",
         f"- Parada antecipada: **t = {T_PARADA}** iterações consecutivas sem melhoria. "
         "Nas duas funções a busca aleatória perto do ótimo raramente melhora (a região de melhoria "
         "é pequena em relação à vizinhança amostrada), então t = 100 interrompia as rodadas cedo demais "
         "e piorava a média de f (ver tabela de sensibilidade abaixo). t = 300 (30% do orçamento) dá "
         "chance de refinar a solução sem desperdiçar o orçamento quando o algoritmo já estagnou num mínimo local.",
         f"- **Moda**: calculada sobre x arredondado em **{CASAS_MODA} casa decimal**. Os mínimos locais de "
         "Ackley e Rastrigin ficam praticamente numa grade de inteiros (espaçamento 1), logo 0,1 distingue "
         "bacias de atração diferentes e, ao mesmo tempo, absorve o erro residual estocástico (~1e-2) que faz "
         "soluções 'iguais' diferirem na 3ª casa. Com 3 casas a moda vira praticamente aleatória "
         "(frequência 1, ver coluna 'moda 3 casas'). Reportamos f(moda x) e, para não esconder a "
         "dispersão, média, desvio-padrão, melhor e pior f das 100 rodadas.",
         "- **Critério de 'encontrou o ótimo'**: moda de x (1 casa) = (0,0), onde f* = 0 nas duas funções.",
         "- Hill Climbing parte do limite inferior do domínio, vizinhança y ~ U(x - eps, x + eps) "
         "(|x_best - y| <= eps). eps varrido de 0,10 a 1,50 (passo 0,05) e 2,0; 3,0.",
         "- LRS: x0 ~ U(domínio), y = x_best + N(0, sigma); sigma varrido de 0,05 a 0,95 (passo 0,05) e 0,99.",
         "- GRS: candidatos uniformes no domínio (sem hiperparâmetro).",
         "- Robustez: o hiperparâmetro escolhido foi re-executado com 5 sementes extras "
         f"{SEEDS_ROBUSTEZ}; reportamos em quantas a moda também caiu em (0,0).", ""]

    for pid in (3, 4):
        d = saida[str(pid)]
        p = PROBLEMAS[pid]
        L += [f"## Problema {pid} - {p.nome} (minimização, domínio [{p.lower[0]}, {p.upper[0]}]²)", ""]
        for alg, nome in (("HC", "eps"), ("LRS", "sigma")):
            b = d["busca"][alg]
            L += [f"### Busca de {nome} ({alg})", "",
                  f"| {nome} | moda x (1 casa) | freq. | f média | ótimo? |", "|---|---|---|---|---|"]
            for l in b["linhas"]:
                L.append(f"| {l[nome]:.2f} | {_fx(l['moda_x'], 1)} | {l['freq']} | {l['f_media']:.4f} | "
                         f"{'sim' if l['acertou'] else 'não'} |")
            L += ["", f"**Menor {nome} que encontra o ótimo: {b['menor']}** "
                      f"(robustez: {b['robustez']}/5 sementes extras com moda em (0,0)).", ""]
        L += ["### Sensibilidade ao t da parada antecipada (hiperparâmetros finais)", "",
              "| t | HC f média | HC freq. moda | LRS f média | LRS freq. moda | GRS f média |", "|---|---|---|---|---|---|"]
        for s in d["sensibilidade_t"]:
            L.append(f"| {s['t']} | {s['HC']['f_media']:.4f} | {s['HC']['freq']} | {s['LRS']['f_media']:.4f} | "
                     f"{s['LRS']['freq']} | {s['GRS']['f_media']:.4f} |")
        L += ["", "### Resultado final (100 rodadas, moda)", "",
              "| Algoritmo | Hiperparâmetro | moda x (1 casa) | f(moda x) | freq. da moda | f média classe modal "
              "| f média | f desvio | f melhor | f pior | moda 3 casas (freq.) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        linhas_finais = list(d["final"].items()) + [(f"{a} (recomendado)", v) for a, v in d["recomendado"].items()]
        for alg, s in linhas_finais:
            L.append(f"| {alg} | {s['hp_txt']} | {_fx(s['moda_x'], 1)} | {_f(s['f_moda'])} | {s['freq']}/100 | "
                     f"{s['f_media_classe_modal']:.4f} | {s['f_media']:.4f} | {s['f_std']:.4f} | "
                     f"{s['f_melhor']:.4f} | {s['f_pior']:.4f} | {_fx(s['moda_3casas_x'])} ({s['moda_3casas_freq']}) |")
        L += ["", "As linhas '(recomendado)' usam o eps/sigma da grade com menor f média entre os que acertam o "
                  "ótimo; as três primeiras linhas usam o **menor** eps/sigma, como pede o enunciado.", ""]
        L += [f"Figuras: `figures/p{pid}_superficie.png`, `figures/p{pid}_solucoes.png`, "
                  f"`figures/p{pid}_convergencia.png`, `figures/p{pid}_busca_hp.png`.", ""]
        L += ["### Análise", "", d["analise"], ""]
    return "\n".join(L)


def analise(pid, d):
    hc, lrs = d["busca"]["HC"], d["busca"]["LRS"]
    fh, fl, fg = d["final"]["HC"], d["final"]["LRS"], d["final"]["GRS"]
    nome = PROBLEMAS[pid].nome
    canto = _fx(PROBLEMAS[pid].lower, 2)
    canto_r = tuple(float(v) for v in np.round(PROBLEMAS[pid].lower, 0))
    no_canto = [l["eps"] for l in hc["linhas"] if tuple(l["moda_x"]) == canto_r]
    ult_canto = max(no_canto) if no_canto else None
    interm = [l for l in hc["linhas"] if not l["acertou"] and l["eps"] > (ult_canto or 0)]
    rh, rl = d["recomendado"]["HC"], d["recomendado"]["LRS"]
    medias = {"HC": fh["f_media"], "LRS": fl["f_media"], "GRS": fg["f_media"]}
    ordem = sorted(medias, key=medias.get)
    p1 = (f"A função {nome} é altamente multimodal: possui um mínimo local aproximadamente em cada ponto de "
          f"coordenadas inteiras do domínio, e apenas (0,0) é o mínimo global (f* = 0). O Hill Climbing, que "
          f"obrigatoriamente parte do canto inferior {canto}, fica preso no mínimo local mais próximo do ponto "
          f"inicial para vizinhanças pequenas: com eps <= {ult_canto} a moda das 100 rodadas permanece no mínimo "
          f"local junto ao canto {_fx(canto_r, 1)} (f ~ {hc['linhas'][0]['f_media']:.2f}), pois nenhum vizinho a "
          f"distância <= eps é melhor que a bacia atual. ")
    if interm:
        p1 += ("Com eps um pouco maior (" + ", ".join(f"{l['eps']:.2f}" for l in interm) + ") o HC já escapa do "
               "canto, mas para em mínimos locais intermediários (" +
               ", ".join(_fx(l["moda_x"], 1) for l in interm) + "). ")
    if hc["menor"] is not None:
        p1 += (f"Somente quando eps alcança **{hc['menor']}** - da ordem do espaçamento entre mínimos locais (1,0) - "
               f"a vizinhança passa a 'saltar' para bacias vizinhas melhores, e o HC consegue descer em direção a "
               f"(0,0). Ou seja, o HC encontra o ótimo neste problema, mas apenas porque eps é grande o suficiente "
               f"para atravessar as barreiras entre mínimos locais; com o eps mínimo, a moda (0,0) aparece em "
               f"{fh['freq']}/100 rodadas e f média = {fh['f_media']:.4f} (desvio {fh['f_std']:.4f}, pior "
               f"{fh['f_pior']:.4f}), mostrando que parte das rodadas ainda termina em mínimos locais. Esse eps está "
               f"no limiar de transição (robustez: moda em (0,0) em {hc['robustez']}/5 sementes extras); o eps de menor f média na grade "
               f"({rh['hp_txt']}) dá moda (0,0) em {rh['freq']}/100 rodadas e f média {rh['f_media']:.4f}.")
    else:
        p1 += "Nenhum eps da grade levou a moda do HC ao ótimo global."
    p2 = (f"O LRS, por iniciar em ponto aleatório e usar perturbação gaussiana (cauda ilimitada), escapa de "
          f"mínimos locais mais facilmente; o menor sigma que leva a moda a (0,0) é **{lrs['menor']}**. Para "
          f"sigma menores a perturbação raramente ultrapassa a bacia de atração inicial, e cada rodada termina num "
          f"mínimo local diferente (moda com frequência muito baixa, f média alta). No sigma escolhido, "
          f"{fl['freq']}/100 rodadas caem na bacia de (0,0) (moda por maioria relativa: as demais se espalham por "
          f"vários mínimos locais), f média = {fl['f_media']:.4f}; com {rl['hp_txt']} (menor f média) a frequência "
          f"sobe para {rl['freq']}/100 e a f média cai para {rl['f_media']:.4f}. O GRS, que não usa "
          f"informação local, chega a regiões próximas do ótimo (melhor f = {fg['f_melhor']:.4f}), mas não "
          f"refina a solução: suas soluções se espalham ao redor de (0,0) sem se concentrar em nenhum ponto, e "
          f"a moda tem frequência de apenas {fg['freq']}/100 em {_fx(fg['moda_x'], 1)}, que não é o ótimo. "
          f"Com os hiperparâmetros mínimos, a ordem por f média é {' < '.join(ordem)}; com os recomendados, HC e "
          f"LRS superam claramente o GRS ({rh['f_media']:.4f} e {rl['f_media']:.4f} vs {fg['f_media']:.4f}). Em resumo: em funções multimodais, a escala da "
          f"perturbação (eps/sigma) em relação à distância entre mínimos locais é o fator decisivo, e o "
          f"ponto inicial fixo no limite inferior penaliza o HC.")
    return p1 + "\n\n" + p2


def main():
    FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    saida = {"config": {"R": R, "max_it": MAX_IT, "t": T_PARADA, "casas_moda": CASAS_MODA,
                        "seed_base": SEED_BASE, "seeds_robustez": SEEDS_ROBUSTEZ}}
    for pid in (3, 4):
        print(f"== Problema {pid} ==")
        d = {"busca": {}, "final": {}, "sensibilidade_t": []}
        for alg, nome, grade in (("HC", "eps", GRADE_EPS), ("LRS", "sigma", GRADE_SIGMA)):
            menor, linhas = busca(pid, alg, nome, grade)
            rob = robustez(pid, alg, **{nome: menor}) if menor is not None else 0
            d["busca"][alg] = {"menor": menor, "linhas": linhas, "robustez": rob}
            print(f"  {alg}: menor {nome} = {menor} (robustez {rob}/5)")

        # Se o HC não achar o ótimo, usa o eps que dá menor f média (registrado no .md).
        eps_final = d["busca"]["HC"]["menor"] or min(d["busca"]["HC"]["linhas"], key=lambda l: l["f_media"])["eps"]
        hps = {"HC": {"eps": eps_final}, "LRS": {"sigma": d["busca"]["LRS"]["menor"]}, "GRS": {}}
        txt = {"HC": f"eps={eps_final}", "LRS": f"sigma={hps['LRS']['sigma']}", "GRS": "-"}
        figs = {}
        for alg in ("HC", "LRS", "GRS"):
            res, s = executar(pid, alg, seed_de(pid, alg), **hps[alg])
            s["hp"], s["hp_txt"] = hps[alg], txt[alg]
            d["final"][alg] = s
            figs[alg] = {"res": res, "resumo": s, "hp": hps[alg], "hp_txt": txt[alg]}
            print(f"  final {alg}: moda {s['moda_x']} freq {s['freq']} f_media {s['f_media']:.4f}")
        # Hiperparâmetro "recomendado": menor f média na grade (o menor eps/sigma fica no limiar e é frágil).
        d["recomendado"] = {}
        for alg, nome in (("HC", "eps"), ("LRS", "sigma")):
            ok = [l for l in d["busca"][alg]["linhas"] if l["acertou"]] or d["busca"][alg]["linhas"]
            v = min(ok, key=lambda l: l["f_media"])[nome]
            _, s = executar(pid, alg, seed_de(pid, alg), **{nome: v})
            s["hp"], s["hp_txt"] = {nome: v}, f"{nome}={v}"
            d["recomendado"][alg] = s
            print(f"  recomendado {alg}: {nome}={v} moda {s['moda_x']} freq {s['freq']} f_media {s['f_media']:.4f}")
        for t in T_SENSIBILIDADE:
            linha = {"t": t}
            for alg in ("HC", "LRS", "GRS"):
                _, s = executar(pid, alg, seed_de(pid, alg), t=t, **hps[alg])
                linha[alg] = {"f_media": s["f_media"], "freq": s["freq"]}
            d["sensibilidade_t"].append(linha)

        fig_superficie(pid); fig_solucoes(pid, figs); fig_convergencia(pid, figs)
        fig_busca(pid, d["busca"]["HC"]["linhas"], d["busca"]["LRS"]["linhas"])
        d["analise"] = analise(pid, d)
        saida[str(pid)] = d

    (RES / "parte1_p3_p4.json").write_text(json.dumps(saida, indent=2, ensure_ascii=False))
    (RES / "parte1_p3_p4.md").write_text(gerar_md(saida))
    print("OK: results/parte1_p3_p4.{json,md} e figures/p3_*, p4_*")


if __name__ == "__main__":
    main()
