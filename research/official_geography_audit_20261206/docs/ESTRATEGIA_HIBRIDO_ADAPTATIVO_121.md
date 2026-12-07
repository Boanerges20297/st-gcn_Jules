# HIBRIDO ADAPTATIVO - 121 BAIRROS | 06/12/2026

## Decisao de pesquisa
Aplicacao exclusivamente local. Promocao significa selecionar o motor experimental na interface local do Report Preview. Nao ha deploy, publicacao externa ou afirmacao de superioridade cientifica. A interface anterior permanece em /?legacy=1.

## Dados e modelos
- 121 bairros oficiais, inclusive zeros; 3436 registros CVLI mapeados ate 30/11/2026, sem filtro tatico. 3 registros de dezembro fora do snapshot.
- 1795 dias (01/01/2022 a 30/11/2026); 1704 janelas; X=(1704,8,121,14), Y=(1704,121,2). Grafo geografico 121x121. Sem snapshot retrospectivo de faccoes.
- ST-GAT compacto treinado do zero (6 epocas, melhor quarta); Poisson GLM independente para os dois dias. Treino de pesos-base ate setembro/2025; validacao de pesos-base out-dez/2025. Horizonte cumulativo de 24/48h. Janelas de entrada de 14 dias com contexto de medias de 7/14/30/90 dias.
- 101 proporcoes estaticas testadas em 2026. Selecao por captura media K10/K20 em jan-ago, verificacao set-nov. O melhor fixo exploratorio em set-nov foi 61/39 para 24h e 54/46 para 48h (Poisson/ST-GAT); nao sao parametros prospectivos validados. Em jan-ago o optimo foi ST-GAT puro para 24h e 88/12 para 48h.

## Estrategia adaptativa
Controlador de especialistas de informacao completa: cada proporcao w=0..1 em passos .01 tem escore S. A previsao de cada especialista e q=w*Poisson+(1-w)*ST-GAT, em contagem esperada. A proporcao efetiva e a media de w ponderada pelo softmax dos escores. Feedback para cada emissao so apos maturacao integral do horizonte: S <- decay*S + eta*reward. Recompensa = media das capturas K10/K20 da janela menos .10 da fracao de slots sem bairro positivo e .25 do Poisson NLL. Nenhum alvo futuro entra na emissao; previsao nao substitui observacao real. Nao e RL por policy gradient; trata-se de aprendizagem online por recompensa observada. Os pesos-base permanecem congelados nesta fase para isolar a adaptacao.

Foram avaliadas 60 configuracoes por horizonte (decay .90/.95/.98/.99/1, eta .25/1/3/8, prior 0/.5/1). Escolha em jan-ago/2026 por captura K10+K20, desempate NLL. 24h: decay .95, eta 8, prior 0; 48h: decay .90, eta 8, prior 0. A memoria do controlador tem meia-vida aproximada de 13.5 e 6.6 atualizacoes, respectivamente. Resultado em set-nov, peso Poisson medio 45.81% e 54.31%.

## Resultados set-nov/2026
| Modelo | K10 24h | K20 24h | K10 48h | K20 48h |
|---|---:|---:|---:|---:|
| Poisson |37.04%|64.81%|35.85%|63.21%|
| ST-GAT |46.30%|53.70%|46.23%|53.77%|
| Fixo 80/20 |40.74%|61.11%|42.45%|59.43%|
| Fixo 50/50 |44.44%|61.11%|44.34%|59.43%|
| Adaptativo |44.44%|57.41%|43.40%|56.60%|

24h: 90 emissoes/54 registros; 48h: 90 emissoes/106 contagens em janelas sobrepostas. Recorte 48h sem sobreposicao: 45 emissoes, 52 registros, K10=42.31%, K20=55.77%. O adaptativo nao supera 50/50 neste recorte recente. A evidencia apoia investigacao da variacao temporal, nao superioridade confirmada. O periodo ja havia sido inspecionado em experimentos anteriores; nao e holdout intocado. Nao ha teste de significancia, nem certificacao independente de completude dos dados. Penalizacao de slots e parcialmente redundante com captura; modelo ainda experimental.

## Artefatos e reproducao
- src/core/adaptive_hybrid_121.py: treino do controlador.
- src/core/adaptive_hybrid_runtime.py: inferencia, replay causal com dados observados, verificacao de hashes.
- src/core/adaptive_hybrid_web.py: interface/API apenas loopback.
- research/official_geography_audit_20261206/scripts/promote_adaptive_hybrid_research.py: copia versionada e smoke tests.
- research/official_geography_audit_20261206/scripts/activate_adaptive_research_view.py: teste Flask e integracao local, preservando app.py anterior em research/official_geography_audit_20261206/app_before_adaptive_local.py.
- models/active/experiments/adaptive_121_w14_h2/: manifesto, pesos, tensor, metricas e teste.
- research/official_geography_audit_20261206/hybrid_121_w14_h2/: previsoes de teste, varreduras e historico de pesos.

Teste de causalidade: alterar alvos futuros nao altera emissoes anteriores a maturacao; verificado para ambos horizontes. Teste de inferencia: 121 bairros unicos, pesos somando 1, contagens nao negativas. Corte padrao 30/11/2026, emissao 01/12; pesos Poisson 72.39% (24h) e 79.51% (48h). Nao confundir com previsao atual. A fonte e snapshot auditado com hash; atualizacao de fonte exige nova auditoria e certificacao explicita de data observada. Nao existe ingestao automatica nesta versao. As previsoes sao recalculadas por replay, sem persistir aprendizagem baseada em alvos nao confirmados.

