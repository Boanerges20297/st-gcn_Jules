# Valida??o experimental da malha oficial completa

## Integridade dos tensores

- Fonte: base oficial `data/raw/dados_status_ocorrencias_gerais_ENRIQUECIDO.csv`; SHA-256 `c006f9298d37da40e104798b89047fbe3605a53ecaba71b6209c6ad20981387d`.
- Fortaleza: 121 bairros oficiais, sem bairros ausentes ou duplicados; tensor `(121, 1797, 37)`, datas de 2022-01-01 a 2026-12-02 e valores finitos.
- CVLI: 3.439 registros oficiais de Fortaleza; 3.420 entram no tensor ap?s o filtro t?tico existente (19 exclu?dos). Nenhum dos registros eleg?veis ficou sem bairro oficial.
- O comparativo Top 40 foi reconstru?do da mesma fonte e com o mesmo filtro. Para os 40 bairros comuns, os 37 canais ficaram id?nticos entre os dois tensores. Isso exigiu tornar o canal 28 um contexto di?rio da cidade inteira, independente do tamanho da malha.
- RMF e interior tamb?m foram gerados com os mesmos par?metros; formas `(19, 1797, 37)` e `(20, 1797, 37)`, sem valores n?o finitos.

## Treino e teste

Foi treinado um candidato ST-GAT v5 para alvo de 14 dias, com os 121 bairros. O corte temporal foi alinhado ao checkpoint vigente: treino at? 2026-06-30 e valida??o at? 2026-08-29. Para caber no CPU dispon?vel, o candidato usou amostragem semanal (216 janelas de treino, 7 de valida??o), at? seis ?pocas com sele??o pelo score composto. A melhor ?poca marcou P@10 de 30,0%, P@20 de 53,3% e score composto de 39,3%.

O teste futuro ficou separado da sele??o: previs?es de 14 dias entre 2026-09-01 e 2026-12-02. Top 20 medido pela captura m?dia de eventos CVLI sobre os 121 bairros completos. O comparativo usa o checkpoint ativo Top 40, o candidato treinado em 121 bairros e EWMA como refer?ncia simples.

| Cortes | H?brido Top 40 ativo | H?brido candidato 121 | EWMA 121 |
| --- | ---: | ---: | ---: |
| 12 cortes semanais, sobrepostos | 40,1% | 61,2% | 63,6% |
| 6 cortes quinzenais, n?o sobrepostos | 44,6% | 64,7% | 67,5% |

O candidato de 121 bairros melhora a captura do h?brido ativo em 21,1 pontos percentuais nos cortes semanais e 20,2 pontos nos cortes n?o sobrepostos. Ainda fica 2,4 e 2,8 pontos abaixo da EWMA de 121 bairros, respectivamente.

## Decis?o

Os tensores completos passaram a valida??o estrutural e a expans?o de cobertura melhora o h?brido Top 40 no holdout observado. **O checkpoint n?o foi promovido**: ainda n?o supera a refer?ncia EWMA, a valida??o tem somente seis per?odos n?o sobrepostos e o treino usou cad?ncia semanal por limite de CPU. O candidato permanece em `models/active/experiments/all_official/fortaleza_model_candidate_h14.pth`; os tensores continuam em `data/processed/experiments/`. Os artefatos operacionais n?o foram substitu?dos.

Arquivos detalhados: `report.json`, `walk_forward_14d_candidate_h14_summary.csv`, `walk_forward_14d_candidate_h14_nonoverlap_summary.csv` e `training_full121_h14.log`, neste diret?rio de pesquisa.
