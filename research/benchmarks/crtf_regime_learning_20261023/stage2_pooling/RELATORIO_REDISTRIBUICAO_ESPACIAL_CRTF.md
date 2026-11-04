# CRTF ÔÇö Hipotese de redistribuicao espacial do CVLI
**Execucao: 23/10/2026 ÔÇö STI01 / Report Preview. Pesquisa local, SEM commit, push, PR, deploy ou modificacao de pesos operacionais.**
## Proposta do usuario
A nova pergunta nao e "o total de CVLI vai aumentar?" nem somente "a tendencia local vai acelerar?". A pergunta e:
> **Para onde a distribuicao territorial da violencia letal esta se deslocando?**
Interpretacao correta: medir **mudanca na participacao de cada territorio entre todos os CVLIs observados na cidade**. Os registros sao localizados no espaco; **NAO identificam deslocamento de criminosos, redes ou causas**. Nao tratar previsao de um local como julgamento sobre moradores.
A hipotese anterior do usuario ÔÇö aproximadamente 20% por mais de 60 dias como possivel ruptura ÔÇö continua valida como criterio operacional de interpretacao, mas este experimento espacial NAO fixa nenhuma regra de 20%. Analisa a distribuicao e a possibilidade de prever o proximo destino territorial do risco.
## Dados e protocolo
Tensor corrigido `data/runtime/research/cvli_rebuilt_20261022/all_official/processed_fortaleza.pkl` com 121 bairros, SHA-256 ja conferido no carregador `run_pooling.load_data`: `aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24`.
- Cortes em 01/abr a 01/out de 2023, 2024 e 2025 (7 por ano).
- Emissao no dia `t`; somente dados anteriores a `t` nas entradas; alvos futuros `t+30...t+89`, **60 dias apos 30 dias de antecedencia**.
- Todas as previsoes sao distribuicoes de probabilidade espacial cuja soma e **1**. Por isso a metrica e condicional ao total observado: mede **onde** ocorreu CVLI, e NAO quantos CVLIs ocorreram.
- Metrica principal: log-loss medio por CVLI futuro (nats/ocorrencia, **menor e melhor**), calculado pela probabilidade atribuida ao bairro da ocorrencia. Metricas adicionais: log-loss em 35 agrupamentos, distancia de variacao total e erro do centro geografico em km.
- Parametros dos candidatos e suas familias escolhidos usando apenas os cortes 2023-2024; avaliacao posterior em 2025. Como 2025 ja foi explorado em pesquisas anteriores, **nao e validacao final intocada**.
- Analise adicional de 2026: somente fevereiro a junho, cujos periodos futuros completos terminam ate agosto de 2026; **nenhum parametro ajustado usando 2026**. Setembro/2026 excluido pela divergencia SSPDS x enriquecido. Os 5 cortes de 2026 se sobrepoem e somas mensais de ocorrencias nao equivalem a obitos distintos no conjunto.
- Particoes `geo35` usam agrupamento geografico estatico de centroides; nao garantem contiguidade de poligonos administrativos.
## Experimento 1 ÔÇö A distribuicao espacial se move alem do ruido estatistico?
Para cada um dos 21 cortes e 3 escalas (121, 35 e 20 grupos) geramos **2.000 pares de series artificiais sem mudanca espacial**, preservando os totais observados de CVLI dos dois intervalos de 60 dias e amostrando territorios de uma distribuicao de referencia calculada apenas de `t-365..t-121`.
Comparacao: 60 dias do historico `t-120..t-61` versus futuro `t+30..t+89`.
Em **2025**, a variacao total observada da participacao territorial ultrapassou o percentil 95 desse controle sem mudanca em:
- **4 de 7** cortes para 121 bairros;
- **3 de 7** cortes para 35 grupos;
- **4 de 7** cortes para 20 grupos.
Isto e **indicio de redistribuicao acima da flutuacao** no controle simulado, NAO significancia cientifica confirmatoria: as 7 datas se sobrepoem, a distribuicao sem mudanca foi estimada por janela curta e a investigacao ja explorou varias metricas e metodos. Nao inferir fluxo causal entre bairros nem deslocamento de autores.
## Experimento 2 ÔÇö Prever a futura distribuicao, sem usar o total municipal
Familias comparadas:
- `long365`: distribuicao de CVLI nos 365 dias anteriores, suavizada.
- `persist120`: distribuicao dos 120 dias anteriores.
- `recent30`: distribuicao recente de 30 dias.
- `momentum`: projecao da mudanca de participacao recente em relacao ao patamar de 120 dias.
- `spatial_diffuse`: difusao de probabilidade para bairros proximos no grafo de centroides.
- `spatial_drift`: redistribuicao direcional orientada pela deslocacao recente do centro ponderado historico.
- `reverse_drift`: CONTROLE DE FALSIFICACAO com a mesma metodologia, porem direcao invertida. Se empatar com a direcao verdadeira, nao se demonstrou ganho direcional.
Cada modelo e calibrado com o volume historico conhecido ate o instante da emissao. Nenhum utiliza quantidade futura na entrada.
**Retrospectiva 2025, log-loss medio por CVLI:**
| Modelo | 2025 |
|---|---:|
| Historico longo 365 dias | **4,312** |
| Difusao para vizinhos | 4,361 |
| Projecao direcional | 4,361 |
| Direcao invertida | 4,374 |
| Momentum | 4,393 |
| Historico de 120 dias | 4,444 |
A persistencia longa foi melhor que a projecao direcional em **7 de 7 cortes** de 2025. Portanto: existe redistribuicao espacial descritiva, mas **a extrapolacao da direcao recente nao a antecipa melhor nesse ano**.
**Checagem parcial 2026 sem retreinamento nem ajuste de parametros, log-loss medio por CVLI:**
| Modelo | 2026 (fevÔÇôjun) |
|---|---:|
| Projecao direcional | **4,333** |
| Difusao para vizinhos | 4,358 |
| Direcao invertida | 4,378 |
| Historico longo 365 dias | 4,379 |
| Momentum | 4,391 |
| Historico 120 dias | 4,452 |
A projecao direcional venceu o historico de 365 dias em **4 de 5 cortes**, contrastando com 2025. A diferenca e pequena e 2026 tem cobertura/volume problematicos. **Nao concluir que o modelo aprendeu a prever criminalidade**; a evidencia favorece INVESTIGAR a mudanca de regime da geografia do risco, e nao atribuir valor fixo para todos os periodos.
## Evidencia concreta para o proximo experimento
O resultado mais relevante nao e qual metrica teve menor MAE absoluto, e sim que **o melhor mecanismo de previsao espacial variou de um ano para o outro**.
Hipotese seguinte a testar: um **modelo de estado da distribuicao espacial**, treinado apenas em dados anteriores a emissao, que decide de forma probabilistica entre:
1. **estabilidade espacial**: dar maior peso ao mapa persistente de 365 dias;
2. **reorganizacao/difusao**: compartilhar probabilidade entre territorios proximos;
3. **deslocamento direcional**: seguir alguma evidencia de deslocamento historico e propor futuros territorios receptores.
Nao treinar ainda uma rede enorme, algoritmo genetico ou deslocamento de criminosos ficticios. Comecar com um **gate estatistico simples**, comparando ganhos de log-loss por CVLI em datas realmente posteriores; depois testar a rede grafica neural se houver ganho replicavel. Comparar sempre com `long365`, que foi baseline fortissimo em 2025. Falsificar a tese com direcao invertida e geometrias alternativas.
Importante: nao misturar fonte de dados completa/incompleta, nem chamar essa alocacao geografica de alerta operacional sobre pessoas ou locais individuais. Incluir incerteza e observar dependencia entre meses sobrepostos.
## Scripts e outputs (somente locais)
Tudo em `research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/`:
- `spatial_shift_null.py` e `spatial_shift_vs_stationary_null_{by_cutoff,summary}.csv`, `spatial_shift_null_protocol.json` ÔÇö controles artificiais de ausencia de deslocamento.
- `spatial_redistribution_forecast.py` e `spatial_redistribution_{all_candidates,2023_2024_validation_grid,2025_family_comparison,2025_monthly_gains,2025_month_blocks_ci}.csv`, `spatial_redistribution_protocol.json` ÔÇö previsores espaciais historicos, momentum, difusao, deslocamento e inversao.
- `spatial_redistribution_2026_stress.py`, `spatial_redistribution_2026_partial_{stress,summary}.csv` ÔÇö checagem posterior parcial de 2026, sem tuning.
- `test_spatial_redistribution.py`: **6 invariantes aprovadas**, incluindo previsoes de probabilidade total 1, invariancia a alteracoes em todas as ocorrencias futuras, inversao de direcao e congelamento dos parametros.
Reproduzir no STI:
```powershell
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/spatial_shift_null.py
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/spatial_redistribution_forecast.py
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/spatial_redistribution_2026_stress.py
.\\.venv\\Scripts\\python.exe -m unittest discover -s research/benchmarks/crtf_regime_learning_20261023/stage2_pooling -p test_spatial_redistribution.py -v
```
**Integridade/continuidade:** trabalho desta etapa nao foi commitado nem publicado; existem alteracoes locais e arquivos anteriormente em staging por outro ciclo. Nenhum `git add`, commit, push ou deploy autorizado nesta fase.
