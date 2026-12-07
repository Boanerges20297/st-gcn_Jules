# Ablacao de persistencia e atividade recente - 06/12/2026
Experimento local, 121 bairros, mesmos cortes temporais, 6 epocas ST-GAT e Poisson L2 .01. Tres variantes: completa; recente (14 dias, sem medias 30/90 e medias 7/14 recalculadas dentro da janela); historica (medias 30/90 anteriores aos 14 dias recentes, sem canais CVLI recente e total diario municipal). Calendario preservado. Uma semente por variante; arquitetura compacta, sem afirmar causalidade. Set-nov 2026 reutilizado para exploracao; 48h sobrepostas.
Resultados K10/K20 24h e 48h:
Poisson completo 37.04/64.81 e 35.85/63.21; recente 29.63/33.33 e 28.30/32.08; historico 37.04/59.26 e 38.68/58.49.
ST-GAT completo 46.30/55.56 e 45.28/53.77; recente 38.89/50.00 e 36.79/46.23; historico 42.59/53.70 e 43.40/52.83.
48h: correlacao Spearman media com historico lag90 Poisson .8644 vs ST-GAT .6932; renovacao diaria K20 2.02% vs 5.56%. Retirada do contexto historico reduz K20 31.13pp no Poisson e 7.54pp no ST-GAT. Baseline simples lag90 37.74/50.94; recente14 28.30/32.08; diferenca recente14 - media historica reescalada 25.47/27.36. Empates no ranking resolvidos pela ordem fixa dos nos. O modelo recente e um proxy de atividade, nao uma medida direta de direcional ou velocidade. Maior renovacao nao garante maior acuracia. Nenhum candidato promovido.
Script research/benchmarks/persistence_momentum_ablation_121_20261206.py; resultado data/runtime/research/official_geography_audit_20261206/hybrid_121_w14_h2/persistence_momentum_ablation_2026.json.

