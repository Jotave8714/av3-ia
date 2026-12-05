"""Parte 1 - Problemas 5 e 6: HC, LRS e GRS com 100 rodadas e moda das soluções.

Execução (a partir da raiz do repositório):
    .venv/bin/python -m src.parte1.run_p5_p6

Etapas:
1. Ótimo de referência (NÃO é um dos algoritmos avaliados): grade densa
   4001 x 4001 + refinamento local por grades sucessivamente menores (zoom).
   Também são listados os principais máximos locais, úteis para a análise.
2. Busca do menor eps (HC) e do menor sigma (LRS) cuja MODA cai na célula do
   ótimo de referência; GRS não tem hiperparâmetro.
3. Tabela final da moda + estatísticas de f nas 100 rodadas.
4. Sensibilidade do critério de parada antecipada t.
5. Figuras (superfície, soluções finais sobre curvas de nível, convergência,
   varredura de hiperparâmetros) e saídas em results/.

Todas as sementes são fixas -> resultados reprodutíveis.
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experimento import rodar  # noqa: E402
from .funcoes import PROBLEMAS  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
FIG = RAIZ / "figures"
RES = RAIZ / "results"

R = 100          # rodadas por algoritmo/hiperparâmetro
MAX_IT = 1000    # máximo de iterações
T = 500          # parada antecipada: iterações consecutivas sem melhoria (justificado no .md)
CASAS = 1        # arredondamento de x para a moda (0,1 = resolução de "bacia")
TOL_F = 1e-2     # tolerância para considerar uma rodada individual "precisa"
SEED = 0         # semente base (a mesma para cada configuração: números aleatórios comuns)

EPS_GRADE = ([round(0.1 * k, 1) for k in range(1, 11)]          # 0,1 .. 1,0
             + [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
             + [float(k) for k in range(6, 21)])                 # 6 .. 20 (largura do domínio)
SIGMA_GRADE = [0.01, 0.02, 0.05] + [round(0.05 * k, 2) for k in range(2, 20)] + [0.99]
T_SENS = [50, 100, 250, 500, 1000]
SEMENTES_ROBUSTEZ = [1, 2, 3, 4, 5]   # sementes extras para checar se o resultado da moda se sustenta
MIN_ROBUSTEZ = 3                      # maioria das 5 sementes extras

NOME_HP = {"HC": "eps", "LRS": "sigma", "GRS": None}
CORES = {"HC": "tab:red", "LRS": "tab:blue", "GRS": "tab:green"}


# ---------------------------------------------------------------------------
# 1. Ótimo de referência
# ---------------------------------------------------------------------------
def _grade(p, lo, hi, n):
    g1 = np.linspace(lo[0], hi[0], n)
    g2 = np.linspace(lo[1], hi[1], n)
    X1, X2 = np.meshgrid(g1, g2)
    return X1, X2, p.f(np.array([X1, X2]))


def _refinar(p, x, meia_largura, n=201, passos=12):
    """Refinamento local: grades n x n cada vez menores (fator 10) centradas no melhor ponto."""
    x = np.array(x, dtype=float)
    sinal = 1 if p.maximizar else -1
    for _ in range(passos):
        lo = np.maximum(x - meia_largura, p.lower)
        hi = np.minimum(x + meia_largura, p.upper)
        X1, X2, Z = _grade(p, lo, hi, n)
        i = np.unravel_index(np.argmax(sinal * Z), Z.shape)
        x = np.array([X1[i], X2[i]])
        meia_largura /= 10
    return x, float(p.f(x))


def otimo_referencia(p, n=4001, n_locais=6):
    X1, X2, Z = _grade(p, p.lower, p.upper, n)
    sinal = 1 if p.maximizar else -1
    i = np.unravel_index(np.argmax(sinal * Z), Z.shape)
    passo = (p.upper - p.lower) / (n - 1)
    x_ref, f_ref = _refinar(p, (X1[i], X2[i]), 2 * passo.max())

    # máximos locais (grade 801 x 801, ponto >= seus 8 vizinhos, borda incluída)
    X1, X2, Z = _grade(p, p.lower, p.upper, 801)
    Zp = np.pad(sinal * Z, 1, constant_values=-np.inf)
    centro = Zp[1:-1, 1:-1]
    eh_max = np.ones_like(centro, dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                eh_max &= centro >= Zp[1 + di:Zp.shape[0] - 1 + di, 1 + dj:Zp.shape[1] - 1 + dj]
    idx = np.argwhere(eh_max)
    locais = []
    passo = (p.upper - p.lower) / 800
    for a, b in idx:
        x, fx = _refinar(p, (X1[a, b], X2[a, b]), 2 * passo.max(), n=41, passos=6)
        if all(np.linalg.norm(x - np.array(l["x"])) > 1e-3 for l in locais):
            locais.append({"x": [float(x[0]), float(x[1])], "f": fx})
    locais.sort(key=lambda d: -sinal * d["f"])
    return {"x": [float(x_ref[0]), float(x_ref[1])], "f": f_ref,
            "grade": f"{n}x{n} + zoom 12x(201x201)", "maximos_locais": locais[:n_locais],
            "n_maximos_locais_grade": len(idx)}


# ---------------------------------------------------------------------------
# 2-3. Moda e estatísticas
# ---------------------------------------------------------------------------
def celula(x):
    """Arredonda x em CASAS decimais (+0.0 elimina o -0.0)."""
    return tuple(float(v) for v in np.round(np.asarray(x, dtype=float), CASAS) + 0.0)


def resumir(res, ref):
    """Moda (x arredondado em CASAS casas) + estatísticas de f nas R rodadas."""
    xs = [r["x"] for r in res["resultados"]]
    fs = res["f_vals"]
    cels = [celula(x) for x in xs]
    contagem = Counter(cels).most_common()
    moda, freq = contagem[0]
    empate = len(contagem) > 1 and contagem[1][1] == freq   # moda ambígua
    no_grupo = np.array([c == moda for c in cels])
    cel_otimo = celula(ref["x"])
    return {
        "moda_x": list(moda),
        "freq_moda": int(freq),
        "f_moda_mediana": float(np.median(fs[no_grupo])),   # f típico das rodadas da moda
        "f_moda_melhor": float(fs[no_grupo].max()),
        "empate": bool(empate),
        # critério principal: moda única e igual à célula do ótimo de referência
        "acha_otimo": bool(moda == cel_otimo and not empate),
        "pct_celula_otimo": int(sum(c == cel_otimo for c in cels)),
        "pct_precisas": int(np.sum(np.abs(fs - ref["f"]) <= TOL_F)),
        "f_media": float(fs.mean()),
        "f_desvio": float(fs.std(ddof=1)),
        "f_melhor": float(fs.max()),
        "f_pior": float(fs.min()),
        "iter_media": float(np.mean([r["iteracoes"] for r in res["resultados"]])),
    }


def executar(pid, alg, hp=None, t=T, seed=SEED):
    kw = {} if hp is None else {NOME_HP[alg]: hp}
    return rodar(pid, alg, R=R, seed=seed, max_it=MAX_IT, t=t, **kw)


def limiar_estavel(tabela):
    """Menor hp a partir do qual a moda é o ótimo para TODOS os valores maiores da grade."""
    lim = None
    for l in reversed(tabela):
        if not l["acha_otimo"]:
            break
        lim = l["hp"]
    return lim


def robustez_sementes(pid, alg, hp, ref, sementes=SEMENTES_ROBUSTEZ):
    """Quantas sementes (de outras 100 rodadas cada) mantêm a moda no ótimo."""
    return int(sum(resumir(executar(pid, alg, hp, seed=s), ref)["acha_otimo"] for s in sementes))


def escolher_hp(tabela, robustez):
    """Menor hp que encontra o ótimo DE FORMA REPRODUTÍVEL: moda = ótimo com a semente base
    e em pelo menos MIN_ROBUSTEZ das sementes extras (evita escolher um acaso estatístico).
    Se nenhum, devolve o 'melhor observado' (maior % de rodadas na célula do ótimo;
    desempate pela média de f). Retorna (hp, achou, {hp: robustez dos candidatos testados})."""
    testados = {}
    for l in tabela:
        if l["acha_otimo"]:
            testados[l["hp"]] = robustez(l["hp"])
            if testados[l["hp"]] >= MIN_ROBUSTEZ:
                return l["hp"], True, testados
    melhor = max(tabela, key=lambda l: (l["pct_celula_otimo"], l["f_media"]))
    if melhor["hp"] not in testados:
        testados[melhor["hp"]] = robustez(melhor["hp"])
    return melhor["hp"], False, testados


# ---------------------------------------------------------------------------
# 5. Figuras
# ---------------------------------------------------------------------------
def fig_superficie(p, ref, nome):
    X1, X2, Z = _grade(p, p.lower, p.upper, 301)
    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X1, X2, Z, cmap="viridis", linewidth=0, antialiased=True, alpha=0.9)
    ax.scatter([ref["x"][0]], [ref["x"][1]], [ref["f"]], color="red", s=60, marker="*",
               label=f"ótimo ref. f={ref['f']:.4f}", depthshade=False)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_zlabel("f(x)")
    ax.set_title(f"Problema {p.id}: superfície de f")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / f"{nome}_superficie.png", dpi=130)
    plt.close(fig)


def fig_solucoes(p, ref, finais, nome):
    X1, X2, Z = _grade(p, p.lower, p.upper, 401)
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, (alg, d) in zip(axs, finais.items()):
        cs = ax.contourf(X1, X2, Z, levels=40, cmap="viridis")
        xs = np.array([r["x"] for r in d["res"]["resultados"]])
        ax.scatter(xs[:, 0], xs[:, 1], s=22, facecolor="white", edgecolor="black", lw=0.6,
                   alpha=0.85, label="soluções finais (100)")
        ax.scatter(*d["resumo"]["moda_x"], s=160, marker="X", color=CORES[alg], edgecolor="white",
                   label=f"moda (freq={d['resumo']['freq_moda']})")
        ax.scatter(*ref["x"], s=220, marker="*", color="red", edgecolor="white", label="ótimo ref.")
        hp = "" if d["hp"] is None else f", {NOME_HP[alg]}={d['hp']}"
        ax.set_title(f"{alg}{hp}")
        ax.set_xlabel("$x_1$")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.85)
    axs[0].set_ylabel("$x_2$")
    fig.colorbar(cs, ax=axs, shrink=0.9, label="f(x)")
    fig.suptitle(f"Problema {p.id}: soluções finais das 100 rodadas (t={T})")
    fig.savefig(FIG / f"{nome}_solucoes.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_convergencia(p, ref, finais, nome):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3), sharey=True)
    for ax, (alg, d) in zip(axs, finais.items()):
        hists = [r["historico"] for r in d["res"]["resultados"]]
        for h in hists:
            ax.plot(h, color=CORES[alg], alpha=0.08, lw=0.8)
        ax.plot(hists[0], color="black", lw=1.6, label="rodada 1 (exemplo)")
        ax.axhline(ref["f"], color="red", ls="--", lw=1, label=f"ótimo ref. ({ref['f']:.3f})")
        hp = "" if d["hp"] is None else f", {NOME_HP[alg]}={d['hp']}"
        ax.set_title(f"{alg}{hp}")
        ax.set_xlabel("iteração")
        ax.set_xlim(0, MAX_IT)
        ax.legend(loc="lower right", fontsize=8)
    axs[0].set_ylabel("melhor f encontrado")
    fig.suptitle(f"Problema {p.id}: curvas de convergência (100 rodadas em cor clara)")
    fig.tight_layout()
    fig.savefig(FIG / f"{nome}_convergencia.png", dpi=130)
    plt.close(fig)


def fig_busca_hp(p, busca, nome):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, alg in zip(axs, ("HC", "LRS")):
        tab = busca[alg]["tabela"]
        hps = [l["hp"] for l in tab]
        ax.plot(hps, [l["pct_celula_otimo"] for l in tab], "o-", color=CORES[alg],
                label="% rodadas na célula do ótimo")
        ax.plot(hps, [l["pct_precisas"] for l in tab], "s--", color="gray",
                label=f"% rodadas com |f-f*|≤{TOL_F}")
        ax.plot(hps, [l["freq_moda"] if l["acha_otimo"] else np.nan for l in tab], "*",
                color="red", ms=12, label="moda = ótimo")
        ax.set_xlabel(NOME_HP[alg])
        ax.set_ylabel("% das 100 rodadas")
        ax.set_title(f"{alg}: varredura de {NOME_HP[alg]}")
        if alg == "HC":
            ax.set_xscale("log")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f"Problema {p.id}: busca do menor hiperparâmetro (t={T})")
    fig.tight_layout()
    fig.savefig(FIG / f"{nome}_busca_hp.png", dpi=130)
    plt.close(fig)


# Parágrafos de análise (escritos após inspecionar os resultados desta configuração).
ANALISE = {
    5: (
        "**Paisagem.** O ótimo global (x* ≈ (0,015; 1,000), f* ≈ 2,0004) é um pico gaussiano estreito: a "
        "parcela 2·exp(−x1² − (x2−1)²) cai abaixo de 0,01 a uma distância ≈ 2,3 do centro, de modo que no resto do "
        "domínio a função é dominada por x1·cos(x1)/20 + 0,01·x1·x2, que cria cristas verticais e máximos locais na "
        "borda, o mais forte em (−9,73; −10) com f ≈ 1,437. O pico global ocupa uma fração mínima do quadrado "
        "[−10, 10]² e não há gradiente apontando para ele a partir de longe.\n\n"
        "**Hill Climbing.** Partindo do limite inferior (−10, −10), o HC sobe imediatamente para o máximo local "
        "(−9,7; −10). Com eps ≤ 10 nenhum vizinho consegue atingir a região em que a gaussiana supera 1,437 "
        "(raio ≈ 0,57 em torno de (0, 1)), e 100% das rodadas ficam presas ali. Com eps ≥ 11 cerca de metade das "
        "rodadas salta para a gaussiana, mas com uma vizinhança tão grande o refinamento local é praticamente "
        "impossível (probabilidade de cair a < 0,01 do pico é ínfima), e as soluções ficam espalhadas no pico "
        "(f mediano ≈ 1,88). A moda continua sendo o máximo local (−9,7; −10). **Conclusão honesta: nenhum eps da "
        "grade (0,1 a 20) encontra o ótimo pela moda**; há um conflito estrutural entre eps grande (necessário para "
        "escapar do máximo local da borda) e eps pequeno (necessário para refinar).\n\n"
        "**LRS.** Com x0 uniforme e sigma < 1, a LRS só encontra o pico se começar perto dele (≈ 5–16% das rodadas, "
        "conforme sigma); as demais convergem para os máximos locais de borda (6,7; 10) e (−3,9; −10), que viram a "
        "moda para sigma ≥ 0,02. A moda só coincide com o ótimo em sigma = 0,01 (reprodutível em 4/5 sementes "
        "extras), mas por um motivo pouco nobre: com passos tão pequenos as rodadas que começam longe **não "
        "convergem** em 1000 iterações e ficam espalhadas ao longo das cristas (ver `p5_solucoes.png`), enquanto as "
        "≈ 9% que começam perto do pico convergem todas para a mesma célula. A média de f (0,57) é a pior de todas "
        "as configurações. Ou seja, formalmente o menor sigma é 0,01, mas o resultado mostra uma limitação do "
        "critério da moda (ele premia a dispersão dos fracassos) e não um bom desempenho do algoritmo.\n\n"
        "**GRS.** É o método com melhor desempenho médio (f médio 1,77; 86% das rodadas terminam com f > 1,5, "
        "ou seja, dentro do pico global), pois amostra o domínio inteiro e não depende do ponto inicial. Porém, com "
        "≈ 1000 amostras uniformes em uma área de 400, a resolução típica é de alguns décimos, e as soluções ficam "
        "espalhadas em várias células vizinhas de (0,0; 1,0); a moda (0,2; 1,1) tem frequência 4 e não coincide com "
        "a célula do ótimo. A GRS **localiza a região** do ótimo, mas não o **refina**. A tabela de sensibilidade "
        "mostra que t pequeno (50–100) prejudica sobretudo a GRS, que precisa de muitas amostras para acertar o pico."
    ),
    6: (
        "**Paisagem.** f(x) = x1·sen(4πx1) + x2·sen(4πx2) + 1 (pois −sen(θ+π) = sen θ) é separável e altamente "
        "multimodal: cada termo tem picos a cada 0,5 com altura crescente em |x|, gerando ≈ 100 máximos locais no "
        "domínio. O ótimo global é x* ≈ (2,6274; 2,6274), f* ≈ 6,2524; os vizinhos imediatos (2,63; 2,13) e "
        "(2,13; 2,63) valem 5,75. O ponto inicial do HC, (−1, −1), é ele próprio um máximo local (f = 1) por causa "
        "do recorte na borda.\n\n"
        "**Hill Climbing.** Com eps = 0,1 e 0,2 o HC não sai do canto (−1, −1) (100% das rodadas param ali em 500 "
        "iterações); com 0,3 ≤ eps ≤ 0,9 ele fica preso no máximo local seguinte (−0,6; −0,6), f ≈ 2,26. A partir de "
        "eps = 1,0 a moda passa a ser a célula do ótimo com a semente base, mas isso só se repete em 1/5 sementes "
        "extras; o **menor eps que encontra o ótimo de forma reprodutível é 1,5** (5/5 sementes, 30% das rodadas na "
        "célula do ótimo, f médio 5,45). Para eps ≥ 2,5 a vizinhança fica grande demais: as rodadas se dividem entre "
        "picos vizinhos (2,6; 2,1), (2,1; 2,6) e a borda x = 3, a moda passa a empatar ou sair do ótimo e a precisão "
        "cai. O mesmo conflito do P5 aparece: eps precisa ser grande para atravessar os vales (largura ≈ 0,5), mas "
        "pequeno para refinar — mesmo em eps = 1,5 só 3% das rodadas atingem |f − f*| ≤ 0,01.\n\n"
        "**LRS.** Com sigma ≤ 0,2 os passos gaussianos raramente atravessam um vale, e cada rodada converge para o "
        "pico mais próximo do x0 sorteado (moda dispersa, f médio ≈ 3,3–3,5; o \"acerto\" em sigma = 0,10 foi acaso: "
        "0/5 sementes extras). O **menor sigma reprodutível é 0,25** (5/5 sementes), e daí em diante a moda é "
        "sempre o ótimo (limiar estável 0,25), com até ≈ 50% das rodadas na célula do ótimo para sigma ≈ 0,45–0,6. "
        "Como sigma < 1 e o pico global tem largura ≈ 0,1, a LRS é a que melhor combina exploração e "
        "refinamento: a mediana de f nas rodadas da moda é 6,23 (sigma = 0,25), contra 6,07 do HC e 5,99 da GRS.\n\n"
        "**GRS.** A GRS encontra a célula do ótimo como moda (24 rodadas, reprodutível em 5/5 sementes) e tem a maior "
        "média (5,58) e o menor desvio (0,40), pois sempre amostra a região de x grande onde ficam os melhores picos. "
        "Por outro lado, é a menos precisa dentro da célula (mediana 5,99; só 1% das rodadas com |f − f*| ≤ 0,01): "
        "amostras uniformes raramente caem exatamente no topo de um pico de largura ≈ 0,1. Com t pequeno (50–100) a "
        "GRS para cedo e a moda migra para picos vizinhos, o que justifica t = 500."
    ),
}


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def processar(pid):
    p = PROBLEMAS[pid]
    nome = f"p{pid}"
    print(f"\n=== Problema {pid} ({p.nome}) ===")
    ref = otimo_referencia(p)
    print(f"ótimo de referência: x={ref['x']}, f={ref['f']:.6f}")

    busca = {}
    for alg, grade in (("HC", EPS_GRADE), ("LRS", SIGMA_GRADE)):
        tabela = []
        for hp in grade:
            s = resumir(executar(pid, alg, hp), ref)
            s["hp"] = hp
            tabela.append(s)
            print(f"  {alg} {NOME_HP[alg]}={hp:<5} moda={s['moda_x']} freq={s['freq_moda']:3d} "
                  f"célula_ótimo={s['pct_celula_otimo']:3d}% precisas={s['pct_precisas']:3d}% "
                  f"f_média={s['f_media']:.4f} {'<- ACHA' if s['acha_otimo'] else ''}")
        hp_esc, achou, testados = escolher_hp(tabela, lambda h: robustez_sementes(pid, alg, h, ref))
        lim = limiar_estavel(tabela)
        busca[alg] = {"tabela": tabela, "hp_escolhido": hp_esc, "achou": achou,
                      "hps_que_acham": [l["hp"] for l in tabela if l["acha_otimo"]],
                      "robustez_candidatos": {str(k): v for k, v in testados.items()},
                      "limiar_estavel": lim,
                      "robustez_hp_escolhido": testados[hp_esc],
                      "robustez_limiar": None if lim is None else robustez_sementes(pid, alg, lim, ref)}

    finais = {}
    for alg in ("HC", "LRS", "GRS"):
        hp = busca[alg]["hp_escolhido"] if alg in busca else None
        res = executar(pid, alg, hp)
        finais[alg] = {"hp": hp, "res": res, "resumo": resumir(res, ref),
                       "achou_na_busca": busca[alg]["achou"] if alg in busca else None,
                       "robustez": (busca[alg]["robustez_hp_escolhido"] if alg in busca
                                    else robustez_sementes(pid, alg, None, ref))}

    sens = {}
    for alg in ("HC", "LRS", "GRS"):
        sens[alg] = []
        for t in T_SENS:
            s = resumir(executar(pid, alg, finais[alg]["hp"], t=t), ref)
            sens[alg].append({"t": t, "moda_x": s["moda_x"], "freq_moda": s["freq_moda"],
                              "acha_otimo": s["acha_otimo"], "pct_celula_otimo": s["pct_celula_otimo"],
                              "f_media": s["f_media"], "iter_media": s["iter_media"]})

    fig_superficie(p, ref, nome)
    fig_solucoes(p, ref, finais, nome)
    fig_convergencia(p, ref, finais, nome)
    fig_busca_hp(p, busca, nome)

    return {
        "problema": pid, "nome": p.nome, "dominio": [p.lower.tolist(), p.upper.tolist()],
        "referencia": ref, "celula_otimo": list(celula(ref["x"])),
        "busca_hp": busca,
        "final": {alg: {"hp_nome": NOME_HP[alg], "hp": d["hp"], "achou_na_busca": d["achou_na_busca"],
                        "robustez_sementes": d["robustez"], **d["resumo"]} for alg, d in finais.items()},
        "sensibilidade_t": sens,
    }


# ---------------------------------------------------------------------------
# Relatório markdown
# ---------------------------------------------------------------------------
def _n(v, c=4):
    return f"{v:.{c}f}".replace(".", ",")


def _x(x, c=1):
    return "(" + "; ".join(_n(v, c) for v in x) + ")"


def markdown(saida):
    L = []
    L.append("# Parte 1 — Problemas 5 e 6 (HC, LRS, GRS)\n")
    L.append("Gerado por `src/parte1/run_p5_p6.py` (sementes fixas, reprodutível).\n")
    L.append("## Configuração experimental\n")
    L.append(f"- {R} rodadas por algoritmo/hiperparâmetro; máximo de {MAX_IT} iterações; semente base {SEED} "
             "(mesma semente para todos os valores de hiperparâmetro → números aleatórios comuns, "
             "comparação mais justa).")
    L.append(f"- **Parada antecipada t = {T}** iterações consecutivas sem melhoria. Justificativa: nestes dois "
             "problemas multimodais o progresso acontece por *saltos raros* (HC com eps grande, LRS saindo de uma "
             "bacia, GRS acertando uma região melhor). Para a GRS, a chance de a próxima amostra ser um novo recorde "
             "após n amostras é ≈ 1/(n+1); com t = 100 a busca é interrompida cedo demais (ver tabela de "
             "sensibilidade). t = 500 (metade do orçamento) ainda encerra as rodadas que estagnaram (ex.: HC com "
             "eps pequeno preso em máximo local para em ~500 iterações) sem matar buscas que ainda progridem.")
    L.append(f"- **Moda**: as soluções x são arredondadas em **{CASAS} casa decimal** (células de 0,1 × 0,1) e a moda "
             "é a célula mais frequente. Justificativa: valores contínuos praticamente nunca se repetem; com 3 casas a "
             "moda vira uma solução isolada (freq. 1) escolhida arbitrariamente. Os máximos locais dos problemas 5 e 6 "
             "estão separados por ≥ 0,5 em cada coordenada (o período de sen(4πx) é 0,5), logo a resolução 0,1 "
             "agrupa as rodadas que convergiram para o *mesmo pico* e separa picos diferentes. O f da moda é "
             "reportado como a mediana de f das rodadas daquela célula.")
    L.append("- **Critério \"encontra o ótimo\"**: a moda é única (sem empate) e coincide com a célula do ótimo de "
             f"referência. Para não eleger um acaso estatístico, o *menor* hiperparâmetro só é aceito se a moda também "
             f"cair no ótimo em ≥ {MIN_ROBUSTEZ} de {len(SEMENTES_ROBUSTEZ)} repetições extras do experimento "
             f"(sementes {SEMENTES_ROBUSTEZ}, 100 rodadas cada). Como critério "
             f"complementar de precisão, informa-se a % de rodadas com |f − f*| ≤ {_n(TOL_F, 2)}.")
    L.append("- Varredura de hiperparâmetros: eps ∈ {0,1; 0,2; …; 1,0; 1,5; …; 5,0; 6; …; 20} (começando em 0,1; "
             "20 = largura do domínio do P5) e sigma ∈ {0,01; 0,02; 0,05; 0,10; …; 0,95; 0,99} (0 < sigma < 1). "
             "Se nenhum valor encontra o ótimo, a tabela final usa o *melhor valor observado* (maior % de rodadas "
             "na célula do ótimo; desempate por f médio) e isso é sinalizado.\n")

    for s in saida:
        pid = s["problema"]
        ref = s["referencia"]
        L.append(f"## Problema {pid} — {s['nome']} (maximização, domínio "
                 f"[{_n(s['dominio'][0][0], 0)}, {_n(s['dominio'][1][0], 0)}]²)\n")
        L.append("### Ótimo de referência (não é um dos algoritmos avaliados)\n")
        L.append(f"Obtido por busca exaustiva em grade {ref['grade']}: **x\\* = {_x(ref['x'], 4)}, "
                 f"f(x\\*) = {_n(ref['f'], 4)}** (célula da moda: {_x(s['celula_otimo'])}). "
                 f"A grade 801×801 detecta {ref['n_maximos_locais_grade']} máximos locais; os principais:\n")
        L.append("| # | x | f(x) |\n|---|---|---|")
        for i, m in enumerate(ref["maximos_locais"], 1):
            L.append(f"| {i} | {_x(m['x'], 3)} | {_n(m['f'], 4)} |")
        L.append("")

        for alg in ("HC", "LRS"):
            b = s["busca_hp"][alg]
            hpn = "eps" if alg == "HC" else "sigma"
            L.append(f"### Busca do menor {hpn} — {alg}\n")
            L.append(f"| {hpn} | moda x | freq. | f (mediana na moda) | moda = ótimo? | % na célula do ótimo | "
                     f"% precisas (Δf ≤ {_n(TOL_F, 2)}) | f médio | iter. médias |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for l in b["tabela"]:
                L.append(f"| {_n(l['hp'], 2)} | {_x(l['moda_x'])} | {l['freq_moda']} | {_n(l['f_moda_mediana'])} | "
                         f"{'**sim**' if l['acha_otimo'] else ('empate' if l['empate'] else 'não')} | {l['pct_celula_otimo']} | {l['pct_precisas']} | "
                         f"{_n(l['f_media'])} | {_n(l['iter_media'], 0)} |")
            nS = len(SEMENTES_ROBUSTEZ)
            cand = "; ".join(f"{hpn}={_n(float(k), 2)} → {v}/{nS}" for k, v in b["robustez_candidatos"].items())
            if b["hps_que_acham"]:
                L.append(f"\nValores da grade cuja moda (semente base) é o ótimo: "
                         f"{', '.join(_n(v, 2) for v in b['hps_que_acham'])}. "
                         f"Teste de reprodutibilidade em {nS} sementes extras (moda = ótimo em quantas): {cand}.")
            if b["achou"]:
                L.append(f"\n**Menor {hpn} que encontra o ótimo (de forma reprodutível, ≥ {MIN_ROBUSTEZ}/{nS}): "
                         f"{_n(b['hp_escolhido'], 2)}.**")
                if b["limiar_estavel"] is not None:
                    L.append(f"Limiar estável (moda = ótimo para todo {hpn} ≥ limiar na grade): "
                             f"**{_n(b['limiar_estavel'], 2)}** (robustez em {nS} sementes extras: "
                             f"{b['robustez_limiar']}/{nS}).")
                L.append("")
            else:
                L.append(f"\n**Nenhum {hpn} da grade encontra o ótimo pela moda de forma reprodutível.** "
                         f"Melhor valor observado: "
                         f"{_n(b['hp_escolhido'], 2)} (usado na tabela final).\n")

        L.append(f"### Tabela final — moda das 100 rodadas (t = {T})\n")
        L.append("| Algoritmo | hiperparâmetro | moda x | moda f (mediana) | freq. moda | moda = ótimo? | "
                 f"robustez ({len(SEMENTES_ROBUSTEZ)} sementes) | f médio | desvio f | melhor f | pior f |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for alg, d in s["final"].items():
            if d["hp"] is None:
                hp = "—"
            else:
                hp = f"{d['hp_nome']} = {_n(d['hp'], 2)}" + ("" if d["achou_na_busca"] else " (melhor obs.)")
            L.append(f"| {alg} | {hp} | {_x(d['moda_x'])} | {_n(d['f_moda_mediana'])} | {d['freq_moda']} | "
                     f"{'sim' if d['acha_otimo'] else 'não'} | {d['robustez_sementes']}/{len(SEMENTES_ROBUSTEZ)} | "
                     f"{_n(d['f_media'])} | {_n(d['f_desvio'])} | "
                     f"{_n(d['f_melhor'])} | {_n(d['f_pior'])} |")
        L.append(f"| Referência | grade + zoom | {_x(ref['x'], 4)} | {_n(ref['f'])} | — | — | — | — | — | — | — |\n")

        L.append("### Sensibilidade ao critério de parada t (hiperparâmetro da tabela final)\n")
        L.append("| Algoritmo | t | moda x | freq. | moda = ótimo? | % na célula do ótimo | f médio | iter. médias |")
        L.append("|---|---|---|---|---|---|---|---|")
        for alg, linhas in s["sensibilidade_t"].items():
            for l in linhas:
                L.append(f"| {alg} | {l['t']} | {_x(l['moda_x'])} | {l['freq_moda']} | "
                         f"{'sim' if l['acha_otimo'] else 'não'} | {l['pct_celula_otimo']} | {_n(l['f_media'])} | "
                         f"{_n(l['iter_media'], 0)} |")
        L.append("")
        L.append(f"Figuras: `figures/p{pid}_superficie.png`, `figures/p{pid}_solucoes.png`, "
                 f"`figures/p{pid}_convergencia.png`, `figures/p{pid}_busca_hp.png`.\n")
        L.append("### Análise\n")
        L.append(ANALISE.get(pid, "(análise pendente)") + "\n")
    return "\n".join(L)


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    saida = [processar(5), processar(6)]
    config = {"sementes_robustez": SEMENTES_ROBUSTEZ, "R": R, "max_it": MAX_IT, "t": T, "casas_moda": CASAS, "tol_f": TOL_F, "seed": SEED,
              "eps_grade": EPS_GRADE, "sigma_grade": SIGMA_GRADE, "t_sensibilidade": T_SENS}
    with open(RES / "parte1_p5_p6.json", "w", encoding="utf-8") as fh:
        json.dump({"config": config, "problemas": saida}, fh, ensure_ascii=False, indent=2)
    md = markdown(saida)
    (RES / "parte1_p5_p6.md").write_text(md, encoding="utf-8")
    print("\nResultados em results/parte1_p5_p6.{md,json}; figuras em figures/p5_*.png, p6_*.png")


if __name__ == "__main__":
    main()
