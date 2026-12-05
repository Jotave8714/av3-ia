# Parte 2.2, item 7: moda de gerações e necessidade de elitismo (AG do caixeiro viajante 3D)

Código: `src/parte2/tsp_analise.py` (rodar com `.venv/bin/python -m src.parte2.tsp_analise`, ≈4,5 min em 8 núcleos
com `ProcessPoolExecutor`). Ele reutiliza `src/parte2/tsp_ga.py` sem nenhuma alteração.
Dados brutos: `results/tsp_analise.json`. Figuras: `figures/tsp_hist_geracoes.png`, `figures/tsp_elitismo.png`,
`figures/tsp_elitismo_convergencia.png`.

Parâmetros fixos em todas as rodadas (os mesmos do experimento de referência em `results/tsp_ga.md`): N = 200,
max_geracoes = 5000, torneio de tamanho 3, p_c = 0,9, p_m = 0,01 (swap), 160 pontos (40 por região).
Critério de "solução aceitável": **estagnação**, ou seja, 300 gerações seguidas sem melhora relativa maior que 0,1%.
Custo de referência (vizinho mais próximo + 2-opt) = **1614,4**.

## 1. Moda das gerações para obter uma solução aceitável (sem elitismo)

**R = 100 rodadas independentes** (sementes 1000 a 1099, Ne = 0). Rodamos as 100 previstas, sem redução.

**Qual geração usamos.** O critério de parada só "dispara" 300 gerações depois da última melhora significativa,
e o melhor custo não muda (mais que 0,1%) nessas 300 gerações. Então a solução aceitável já tinha sido **obtida**
na geração da última melhora, que é exatamente `geracoes − 300` para as rodadas paradas por estagnação. Usamos essa
**geração da última melhora** como medida principal e reportamos também a geração de parada (= última melhora + 300).
Uma única rodada (1/100) chegou ao teto de 5000 gerações sem estagnar. Nela usamos 5000.

| Medida (R = 100) | Média | DP | Mín. | Q1 | Mediana | Q3 | Máx. |
|---|---|---|---|---|---|---|---|
| Geração da última melhora | 2706 | 902 | 1005 | 2021 | 2664 | 3377 | 5000 |
| Geração de parada | 3003 | 894 | 1305 | 2321 | 2964 | 3677 | 5000 |
| Melhor custo final | 3713,4 | 281,9 | 3169,5 | 3549,0 | 3717,0 | 3857,8 | 4553,9 |
| Razão custo / referência 2-opt | 2,30 | 0,17 | 1,96 | 2,20 | 2,30 | 2,39 | 2,82 |

Parada: 99 por estagnação, 1 por max_geracoes.

**Por que classes (bins) de largura 250.** A geração é uma variável discreta com cerca de 4000 valores possíveis.
Em 100 rodadas quase todos os valores são distintos: a "moda exata" é 1990, com frequência 2, e não significa nada.
Por isso a moda foi calculada em classes de mesma largura. Largura 250 dá cerca de 16 classes ocupadas (≈6 rodadas
por classe, em média). É uma resolução de 1/20 do teto de 5000 gerações e ainda deixa uma contagem razoável por classe.
Como verificação, as regras automáticas sugerem classes um pouco mais largas (Freedman–Diaconis: 585; Sturges: ≈ 530).
Por isso testamos também as larguras 200 e 500.

| Largura da classe | Classe modal (geração da última melhora) | Frequência |
|---|---|---|
| 200 | [2000, 2200) | 10 |
| **250 (adotada)** | **[2500, 2750)**, centro 2625 | **11** |
| 500 | [2500, 3000) | 20 |

Contagens com largura 250, a partir da classe [1000, 1250): 6, 4, 4, 10, 10, 8, **11**, 9, 9, 9, 5, 9, 2, 2, 1, 0, 1.

**Análise (texto para o relatório).** Nas 100 execuções independentes sem elitismo, a **classe modal** da geração em
que a solução aceitável foi obtida é **[2500, 2750) gerações** (11% das rodadas, centro ≈ 2625). O valor coincide com a
mediana (2664) e fica próximo da média (2706). Contando as 300 gerações de confirmação do critério de estagnação, o AG
**para** tipicamente perto de 3000 gerações (mediana 2964). A moda, porém, é **pouco pronunciada**: o histograma
(`figures/tsp_hist_geracoes.png`) é quase plano entre ≈1750 e ≈3750 gerações, com 8 a 11 rodadas por classe, e com
classes de 200 a moda se desloca para [2000, 2200). Com classes de 500, a classe [2500, 3000) volta a ser a modal (20%).
O deslocamento de 300 gerações também muda o agrupamento: no histograma da geração de parada, a classe modal com
largura 250 é [4000, 4250), com 12 rodadas, mas as classes vizinhas têm 8 a 10. Por isso a moda deve ser lida como
"em torno de 2500–3000 gerações", e não como um número exato. A dispersão é grande (DP ≈ 900; mínimo 1005, máximo
5000). Como orçamento seguro, cerca de 4000 gerações cobrem 94% das rodadas, e o teto de 5000 só foi atingido 1
vez em 100. Há correlação negativa entre a geração da última melhora e o custo final (r = −0,55). As rodadas que
estagnam cedo são as que convergem prematuramente para rotas piores, ou seja, parar cedo é sintoma de perda de
diversidade e não de um ótimo encontrado mais rápido.

## 2. É necessário incluir elitismo (Ne indivíduos)?

### Como a implementação trata o melhor indivíduo

Em `ga_tsp`, com `n_elite = 0`, a população é **inteiramente substituída** pelos filhos a cada geração. O melhor
indivíduo da geração pode ser perdido por recombinação ou mutação. Mesmo assim, `melhor_custo`/`melhor_rota` (e,
portanto, `historico_melhor`) guardam o **melhor já encontrado** (best-so-far): ele só é atualizado quando um
indivíduo melhor aparece. Ou seja, o melhor nunca se perde **no resultado devolvido**, apenas **na população**.
Para medir essa perda, o script de análise envolve a função interna `_custos_pop` e registra o melhor custo
de **cada geração**, sem modificar o AG.

Resultado sem elitismo: em **≈ 31% das gerações** (média das 30 rodadas; 29,7% nas 100 rodadas), o melhor
indivíduo presente na população é pior que o melhor já encontrado. Em média, o melhor da geração piora em relação à
geração anterior 59 vezes por rodada. Com qualquer Ne ≥ 1, essa fração cai para **0%**, como esperado
(painel direito de `figures/tsp_elitismo_convergencia.png`).

### Estudo com Ne ∈ {0, 1, 2, 5, 10}

Mesmas **30 sementes** (1000 a 1029) para todos os valores de Ne, o que permite comparação **pareada**. Ne = 0 são as
30 primeiras rodadas da seção 1.

| Ne | Custo médio | DP | Melhor | Pior | Razão média / ref. | Geração de parada (média) | Paradas por max_ger. | Tempo médio (s)* | Gerações com perda do melhor |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 3716,7 | 259,6 | 3193,9 | 4505,0 | 2,30 | 2879 | 0 | 8,5 | 31,1% |
| 1 | **3642,3** | 260,1 | 3232,0 | 4233,3 | 2,26 | 3066 | 0 | 9,9 | 0% |
| 2 | 3702,9 | 295,4 | 3081,9 | 4367,0 | 2,29 | 3010 | 2 | 9,7 | 0% |
| 5 | 3757,7 | 271,0 | **3067,8** | 4311,8 | 2,33 | 2979 | 0 | 9,6 | 0% |
| 10 | 3715,5 | 342,2 | 3209,3 | 4705,1 | 2,30 | 3031 | 0 | 8,7 | 0% |

\* Tempo de parede com 8 processos simultâneos e a instrumentação ligada. Serve apenas para comparar os Ne entre si.
Uma rodada isolada leva ≈ 4 s.

Comparação pareada com Ne = 0 (diferença = custo(Ne) − custo(Ne = 0); negativa = elitismo melhor):

| Ne | Diferença média | DP da diferença | Rodadas em que Ne venceu | p (teste do sinal) | p (Wilcoxon pareado) | p (t pareado) |
|---|---|---|---|---|---|---|
| 1 | −74,4 (−1,5%) | 376,9 | 18/30 | 0,36 | 0,27 | 0,28 |
| 2 | −13,8 (+0,2%)† | 431,7 | 16/30 | 0,86 | 1,00 | 0,86 |
| 5 | +41,0 (+1,6%) | 378,9 | 14/30 | 0,86 | 0,51 | 0,55 |
| 10 | −1,2 (+0,4%)† | 421,4 | 17/30 | 0,58 | 0,71 | 0,99 |

† A diferença média absoluta e a média das diferenças relativas têm sinais opostos porque a diferença é pequena e
muito variável entre sementes. Wilcoxon: aproximação normal com correção de empates e de continuidade. Os testes
foram implementados sem scipy.

**Análise (texto para o relatório).** O elitismo cumpre seu papel mecânico. Sem ele, o melhor indivíduo some da
população em cerca de 30% das gerações. Com Ne ≥ 1 isso nunca acontece, e a curva do melhor da geração passa a ser
monótona. Esse efeito, porém, **não se traduz em rotas finais melhores**. Os custos médios com Ne = 0, 1, 2, 5 e 10
ficam todos entre 3642 e 3758 (razão de 2,26 a 2,33 para a referência 2-opt). As diferenças pareadas em relação a
Ne = 0 (de −74 a +41) são pequenas diante da variação entre sementes (DP das diferenças ≈ 380–430), e nenhum teste
pareado chega perto de significância (todos os p ≥ 0,27). O melhor resultado médio (Ne = 1, −1,5%) venceu em apenas
18 das 30 sementes. O número de gerações até a parada (≈ 2900–3070) e o tempo por rodada (8,5–9,9 s, medidos em paralelo e com
ruído) também não mudam de forma relevante. Ne = 10 aumentou a dispersão (DP 342 e a pior rota do estudo, 4705), o que é coerente com a maior pressão
seletiva acelerando a convergência prematura.

Há dois motivos para o elitismo fazer pouca diferença aqui. (i) A implementação **já guarda o melhor de todos os
tempos fora da população** (`melhor_custo`/`melhor_rota`). Esse "elitismo de arquivo" garante que a solução
devolvida nunca piora, e a perda do melhor na população não chega ao resultado. (ii) Depois de algumas centenas de
gerações a população converge (custo médio ≈ melhor custo) e o melhor indivíduo tem muitas cópias quase idênticas.
Por isso a perda é quase sempre recuperada logo em seguida. Ao final das rodadas sem elitismo, o melhor da população
está em média só 3,2 unidades (≈ 0,09%) acima do melhor já encontrado. A limitação real do AG neste problema é a perda
de diversidade, e o elitismo não resolve isso.

**Conclusão.** Com o melhor-até-agora sendo registrado à parte, como nesta implementação, **o elitismo não é
necessário**: não há ganho estatisticamente detectável no custo final com 30 sementes pareadas. Ele também não
custa nada (tempo igual) e torna a convergência da população monótona. Por isso **Ne pequeno (1 ou 2) é uma
salvaguarda razoável**, principalmente se o AG não guardasse o melhor fora da população. Nesse caso o elitismo
seria indispensável para não devolver uma solução pior que uma já vista. Ne grandes (≥ 5–10) não ajudam e tendem a
aumentar a convergência prematura. Ganhos reais exigiriam mais diversidade e busca local (mutação de inversão ou
p_m maior, 2-opt nos filhos), e não mais elitismo.

Observação de poder estatístico: com DP das diferenças ≈ 400 e n = 30, o teste pareado só detectaria (α = 5%,
poder ≈ 80%) diferenças médias da ordem de 200 unidades (≈ 5% do custo). Diferenças menores que essa, se existirem,
não teriam importância prática diante da distância de ≈ 2,3× para a referência 2-opt.
