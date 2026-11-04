# CRTF ÔÇö Auditoria da antecipacao de 20% sustentados por mais de 60 dias
**Data:** 23/10/2026. STI, Report Preview, pesquisa isolada. **SEM COMMIT, PUSH, DEPLOY OU ALTERACAO DE PESOS OPERACIONAIS.**
## Hipotese e tres definicoes que NAO devem ser confundidas
A hipotese operacional e uma variacao da ordem de **20% que persiste por MAIS de 60 dias**, com agravamento e recuperacao. O fato de a media historica interanual ser aproximadamente 21,75% na cidade ajuda a contextualizar a amplitude, mas nao demonstra persistencia.
**A. Comparacao interanual:** 30 dias moveis do bairro versus 30 dias moveis no mesmo dia do ano anterior, normalizados pela variacao de Fortaleza, durante 61 dias consecutivos. Em 121 bairros, contagem min. 0 em cada janela: 202 altas e 115 baixas aparentes; min. 1 CVLI em ambas as janelas: 4 altas e 1 baixa; min. 2: **0 altas/0 baixas**. Esses 317 sinais sem suporte minimo sao dominados pela variabilidade de areas pequenas. Para 35 grupos geograficos, min. 2: 1 alta e 1 baixa; 20 grupos: 2 e 1; 12 grupos: 4 e 3. Agrupar ajuda a obter eventos, mas nao prova previsibilidade. O grafo de proximidade de centroides nao equivale a poligonos oficiais contiguos.
**B. Patamar recente:** em cada data t, calcular participacao do bairro em Fortaleza nos 120 dias anteriores. Avaliar apenas como rotulo futuro a direcao da participacao em **61 janelas de 30 dias, terminando em t+30..t+90**, todas pelo menos +20% ou -20% em relacao ao patamar anterior. Exigir ainda >=2 CVLI em cada uma das janelas FUTURAS nao sobrepostas t+30..59 e t+60..89 (e um intervalo de antecedencia de 30 dias). Aplicado a 21 cortes t (7 por ano, abrilÔÇôoutubro 2023ÔÇô2025), encontrou **16 pares bairro-data** (9 altas, 7 baixas), mas somente **15 combinacoes bairro/ano/direcao** ao remover repeticoes. Todos os 16 estavam no pool de 60 bairros escolhido apenas pelo passado.
**C. Dois blocos futuros de 30 dias** com variacao >=20% e >=2 CVLI em ambos os blocos geram 51 altas e 20 baixas sobre os mesmos cortes. Mas ISSO NAO atende a exigencia literal de mais de 60 dias consecutivos de desvio e e uma definicao MAIS FLEXIVEL. Nao misturar contagens de A/B/C.
ATENCAO: as 61 janelas moveis de 30 dias **se sobrepoem**. A persistencia observada por 61 datas nao equivale a 61 periodos independentes. A informacao futura so determina os rotulos para avaliacao retrospectiva, nunca os escores do momento t.
## Replay dos checkpoints congelados ÔÇö 2023 a 2025
Reutiliza `crtf_rupture_lead30_20261023.py` e seus modelos ST-GAT scratch e Poisson; nenhum re-treino. Com 21 datas, cada metodo/direcao gera 210 slots Top10.
| Metodo | Altas Top10/9 | Baixas Top10/7 |
|---|---:|---:|
| Momentum de participacao 30d vs 90d | **4** | **2** |
| ST-GAT surpresa contra historico120 | 2 | 0 |
| ST-GAT puro | 1 | 0 |
| ST-GAT operacional | 0 | 0 |
| Poisson puro | 0 | 0 |
| Surpresa operacional | 3 | 0 |
Quedas foram ordenadas pelo **negativo** do escore originalmente voltado a risco, sem uma cabeca treinada para recuperacao. Logo, o teste de baixa e um controle exploratorio e nao medida justa de uma rede treinada para a tarefa.
**Conclusao:** o ST-GAT de contagem NAO demonstra capacidade superior de detectar a hipotese de campo. Mesmo o melhor metodo apresenta muito poucas confirmacoes por alarme: momentum=6 confirmacoes em 420 slots de alta+baixa ao longo dos 21 cortes (**1,43% das selecoes direcionais**). Essa baixa precisao significa que nenhum dos metodos pode ser aplicado como alerta operacional de ruptura.
## Cabeca experimental de aprendizado continuo, com teste cronologico
Como 15 combinacoes distintas nao sustentam treinamento supervisionado robusto de evento binario, treinou-se **somente uma cabeca Ridge experimental** para prever magnitude **continua e assinada**: log da participacao territorial futura nos dois blocos de 30 dias t+30..t+89 versus a participacao historica 120 dias. Entradas conhecidas ate t: contagens historicas, momentum, ano anterior, ranking ST-GAT e Poisson congelados. Truncamento do alvo em [-3,3] para reduzir extremos. 2023 treino inicial, 2024 escolha de regularizacao, 2023+2024 refit, 2025 teste posterior. **Isso nao e re-treino do ST-GAT**.
420 observacoes bairro-data em 2025, 7 sinais operacionais positivos (4 altas, 3 baixas). Os exemplos sao temporal e espacialmente correlacionados, portanto nao constituem 420 experimentos independentes.
| Regressor | MAE 2025 (escala log) | Spearman | Sinais operacionais Top10 /7 |
|---|---:|---:|---:|
| Nenhuma mudanca prevista | 0,8078 | n/a | n/a |
| Momentum bruto | 0,9081 | 0,226 | 2 |
| Momentum calibrado | 0,7691 | 0,226 | 2 |
| Historico apenas | **0,7077** | 0,406 | **5** |
| Historico + Poisson | 0,7064 | 0,409 | **5** |
| Historico + ST-GAT | 0,7052 | 0,411 | **5** |
| ST-GAT apenas | 0,7111 | 0,416 | **5** |
| Todos os recursos | **0,7009** | 0,418 | 4 |
O ganho numerico de MAE com todos os recursos sobre historico puro e **0,00686** (cerca de 0,97% relativo), mas a selecao de eventos PIOU (5/7 para 4/7). Bootstrap por 7 emissoes mensais deu intervalo exploratorio [0,00161;0,01190] para melhora media de MAE; esse intervalo **nao considera adequadamente** janelas mensais sobrepostas, selecao anterior de hipoteses no mesmo conjunto e a dependencia entre territorios; **nao equivale a significancia confirmatoria de superioridade neural**.
## Artefatos reprodutiveis (todos LOCAIS, sem commit)
Pasta: `research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/`
- `lead60_stgat_replay.py` e `lead60_replay/operational_lead60_{method_by_cutoff,score_summary,by_year}.csv`.
- `continuous_lead60_head.py`; `continuous_lead60_{2025_metrics,2025_top10,2025_ablation,2025_error_by_month}.csv`; `continuous_lead60_metadata.json`.
- Scripts anteriores `operational_hypothesis_20pct_60days.py`, `simple_yoy_standard.py`, `rolling_yoy_learning_targets.py`, com documentacao e CSVs.
## Proximo passo experimental
**Nao promover modelos e nao anunciar sucesso neural.** Os dados sustentam investigar a linguagem de regime e o valor de um treinamento continuo, mas a amostra de episodios operacionais realmente sustentados e escassa.
1. Criar comparacao de **episodios independentes** (nao somente bairro-data), separando inicio, fase inicial, persistencia e recuperacao, com valida├º├úo fora do periodo ja explorado.
2. Usar referencias continuas de amplitude/duracao condicionadas ao historico e ao movimento municipal; 20%/>60d permanece como **hipotese interpretavel de campo**, nao unica forma possivel de aprender o estado.
3. Testar aprendizado supervisionado dos estados com **regressao de magnitude e duracao**, sempre comparado com regressao so de historico, e exigir melhora clara tanto em MAE quanto em antecipacao por episodio e alarme falso.
4. Evitar falar em inferencia prospectiva ate termos **novos periodos nao utilizados** na escolha dos modelos e parametros.
**Estado do codigo:** nenhum commit, push, PR, deploy, mudanca de base operacional ou modificacao de pesos originais.
