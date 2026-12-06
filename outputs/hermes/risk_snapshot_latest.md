# Artefato Hermes de Risco

- Gerado em: 2026-11-15T17:49:10
- Base de dados ate: 2026-11-04
- Base de dados formatada: 04/11/2026
- Origem: src/core/orchestrator.py:get_combined_risk
- Fonte oficial para o Hermes: outputs/hermes/
- Snapshot historico JSON: outputs/hermes/history/risk_snapshot_20261115_174910.json
- Snapshot historico Markdown: outputs/hermes/history/risk_snapshot_20261115_174910.md
- CSV enriquecido (ultimos 14 dias): outputs/hermes/dados_status_enriquecido_14d_latest.csv
- Snapshot historico do CSV enriquecido: outputs/hermes/history/dados_status_enriquecido_14d_20261115_174910.csv

## Leitura operacional

- Este artefato deve ser a fonte primaria do Hermes para rankings e leitura de risco.
- As metricas de confianca e expressividade sao heuristicas operacionais calculadas a partir do score, separacao no ranking e coerencia dos sinais.
- O CSV enriquecido complementar cobre 276 registros ate 2026-11-04 para analise independente de convergencia.

## Ranking das cidades - Top 30 (Geral)

| Rank | Localidade | Risco | Nivel | Confianca | Expressividade | Drivers | Base ate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | SOBRAL | 98.5 | crítico | 99.0% (alta) | 94.9% (muito alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 2 | CAUCAIA | 91.7 | crítico | 99.0% (alta) | 92.1% (muito alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 3 | MARACANAU | 77.4 | crítico | 95.4% (alta) | 87.8% (muito alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 4 | JUAZEIRO DO NORTE | 61.2 | alto | 82.3% (moderada) | 83.2% (alta) | Tensão territorial; Atividade recente e vizinhança; Sinal Poisson do ranking operacional | 2026-11-04 |
| 5 | TIANGUA | 45.8 | moderado | 88.3% (alta) | 78.8% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 6 | ITAPIPOCA | 43.2 | moderado | 87.8% (alta) | 76.6% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 7 | BOA VIAGEM | 42.0 | moderado | 82.4% (moderada) | 74.9% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 8 | CRATO | 30.2 | baixo | 79.4% (moderada) | 71.1% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 9 | SAO GONCALO DO AMARANTE | 28.8 | baixo | 81.3% (moderada) | 69.2% (moderada) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 10 | RUSSAS | 28.6 | baixo | 79.0% (moderada) | 67.6% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 11 | ITAPAJE | 27.9 | baixo | 83.8% (moderada) | 65.9% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Atividade recente e vizinhança | 2026-11-04 |
| 12 | QUIXADA | 27.5 | baixo | 78.8% (moderada) | 64.3% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 13 | ARACATI | 25.9 | baixo | 73.4% (moderada) | 62.4% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 14 | AQUIRAZ | 20.2 | baixo | 66.1% (baixa) | 59.7% (moderada) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 15 | BEBERIBE | 19.6 | baixo | 71.1% (moderada) | 58.1% (moderada) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 16 | PACAJUS | 13.1 | baixo | 65.5% (baixa) | 55.2% (moderada) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 17 | SAO BENEDITO | 7.3 | baixo | 53.2% (muito baixa) | 52.6% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 18 | EUSEBIO | 5.2 | baixo | 48.6% (muito baixa) | 50.6% (moderada) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-11-04 |
| 19 | MORADA NOVA | 4.5 | baixo | 37.5% (muito baixa) | 48.9% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 20 | AMONTADA | 3.6 | baixo | 37.4% (muito baixa) | 47.2% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 21 | LIMOEIRO DO NORTE | 3.5 | baixo | 37.4% (muito baixa) | 45.6% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 22 | IGUATU | 3.5 | baixo | 37.4% (muito baixa) | 44.0% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 23 | ITAREMA | 2.9 | baixo | 37.3% (muito baixa) | 42.3% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 24 | FORQUILHA | 2.9 | baixo | 37.3% (muito baixa) | 40.7% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 25 | CASCAVEL | 2.6 | baixo | 35.7% (muito baixa) | 39.0% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 26 | PACATUBA | 2.5 | baixo | 48.0% (muito baixa) | 37.5% (baixa) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-11-04 |
| 27 | PENTECOSTE | 2.4 | baixo | 37.2% (muito baixa) | 35.9% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 28 | PARACURU | 2.1 | baixo | 35.5% (muito baixa) | 34.2% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 29 | PINDORETAMA | 2.1 | baixo | 33.0% (muito baixa) | 32.7% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 30 | CARIRE | 1.9 | baixo | 37.0% (muito baixa) | 31.1% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |

## Ranking das cidades - Top 20 (RMF)

| Rank | Localidade | Risco | Nivel | Confianca | Expressividade | Drivers | Base ate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CAUCAIA | 91.7 | crítico | 99.0% (alta) | 94.6% (muito alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 2 | MARACANAU | 77.4 | crítico | 95.4% (alta) | 88.5% (muito alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 3 | SAO GONCALO DO AMARANTE | 28.8 | baixo | 81.3% (moderada) | 76.1% (alta) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 4 | AQUIRAZ | 20.2 | baixo | 66.1% (baixa) | 71.1% (alta) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 5 | BEBERIBE | 19.6 | baixo | 71.1% (moderada) | 67.7% (moderada) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 6 | PACAJUS | 13.1 | baixo | 65.5% (baixa) | 63.1% (moderada) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 7 | EUSEBIO | 5.2 | baixo | 48.6% (muito baixa) | 58.3% (moderada) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-11-04 |
| 8 | CASCAVEL | 2.6 | baixo | 35.7% (muito baixa) | 54.5% (moderada) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 9 | PACATUBA | 2.5 | baixo | 48.0% (muito baixa) | 51.2% (moderada) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-11-04 |
| 10 | PARACURU | 2.1 | baixo | 35.5% (muito baixa) | 47.7% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 11 | PINDORETAMA | 2.1 | baixo | 33.0% (muito baixa) | 44.4% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 12 | SAO LUIS DO CURU | 1.3 | baixo | 34.6% (muito baixa) | 40.9% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 13 | PARAIPABA | 1.2 | baixo | 35.3% (muito baixa) | 37.5% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 14 | TRAIRI | 0.8 | baixo | 35.2% (muito baixa) | 34.2% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 15 | GUAIUBA | 0.5 | baixo | 35.1% (muito baixa) | 30.7% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 16 | CHOROZINHO | 0.5 | baixo | 35.1% (muito baixa) | 27.4% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 17 | ITAITINGA | 0.2 | baixo | 47.5% (muito baixa) | 24.0% (baixa) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-11-04 |
| 18 | MARANGUAPE | 0.1 | baixo | 35.0% (muito baixa) | 20.7% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 19 | HORIZONTE | 0.0 | baixo | 47.5% (muito baixa) | 17.3% (baixa) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-11-04 |

## Ranking das cidades - Top 30 (Interior)

| Rank | Localidade | Risco | Nivel | Confianca | Expressividade | Drivers | Base ate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | SOBRAL | 98.5 | crítico | 99.0% (alta) | 94.5% (muito alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 2 | JUAZEIRO DO NORTE | 61.2 | alto | 82.3% (moderada) | 84.1% (alta) | Tensão territorial; Atividade recente e vizinhança; Sinal Poisson do ranking operacional | 2026-11-04 |
| 3 | TIANGUA | 45.8 | moderado | 88.3% (alta) | 78.0% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 4 | ITAPIPOCA | 43.2 | moderado | 87.8% (alta) | 74.4% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 5 | BOA VIAGEM | 42.0 | moderado | 82.4% (moderada) | 71.0% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 6 | CRATO | 30.2 | baixo | 79.4% (moderada) | 65.6% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 7 | RUSSAS | 28.6 | baixo | 79.0% (moderada) | 62.1% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 8 | ITAPAJE | 27.9 | baixo | 83.8% (moderada) | 58.8% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Atividade recente e vizinhança | 2026-11-04 |
| 9 | QUIXADA | 27.5 | baixo | 78.8% (moderada) | 55.6% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 10 | ARACATI | 25.9 | baixo | 73.4% (moderada) | 52.1% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 11 | SAO BENEDITO | 7.3 | baixo | 53.2% (muito baixa) | 45.4% (baixa) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 12 | MORADA NOVA | 4.5 | baixo | 37.5% (muito baixa) | 41.7% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 13 | AMONTADA | 3.6 | baixo | 37.4% (muito baixa) | 38.3% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 14 | LIMOEIRO DO NORTE | 3.5 | baixo | 37.4% (muito baixa) | 35.2% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 15 | IGUATU | 3.5 | baixo | 37.4% (muito baixa) | 32.0% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 16 | ITAREMA | 2.9 | baixo | 37.3% (muito baixa) | 28.8% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 17 | FORQUILHA | 2.9 | baixo | 37.3% (muito baixa) | 25.6% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 18 | PENTECOSTE | 2.4 | baixo | 37.2% (muito baixa) | 22.3% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 19 | CARIRE | 1.9 | baixo | 37.0% (muito baixa) | 19.1% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 20 | CANINDE | 0.2 | baixo | 35.1% (muito baixa) | 15.6% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |

## Ranking dos bairros - Top 30 (Fortaleza)

| Rank | Localidade | Risco | Nivel | Confianca | Expressividade | Drivers | Base ate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | JANGURUSSU | 55.6 | alto | 60.3% (baixa) | 100.0% (muito alta) | Sinal Poisson do ranking operacional; Tensão territorial; CVLI recente na janela de 30 dias | 2026-11-04 |
| 2 | MONDUBIM | 35.9 | moderado | 75.4% (moderada) | 91.1% (muito alta) | Tensão territorial; Atividade recente e vizinhança; Sinal Poisson do ranking operacional | 2026-11-04 |
| 3 | PASSARE | 28.8 | baixo | 74.1% (moderada) | 86.4% (muito alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-11-04 |
| 4 | BARRA DO CEARA | 19.9 | baixo | 40.4% (muito baixa) | 81.0% (alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 5 | MESSEJANA | 19.0 | baixo | 40.1% (muito baixa) | 79.0% (alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 6 | PRAIA DO FUTURO II | 16.2 | baixo | 65.8% (baixa) | 76.2% (alta) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 7 | GRANJA LISBOA | 11.1 | baixo | 37.4% (muito baixa) | 72.4% (alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-11-04 |
| 8 | PREFEITO JOSE WALTER | 9.7 | baixo | 49.7% (muito baixa) | 70.3% (alta) | Sinal Poisson do ranking operacional; CVLI recente na janela de 30 dias; Tensão territorial | 2026-11-04 |
| 9 | PLANALTO AYRTON SENNA | 7.8 | baixo | 37.5% (muito baixa) | 67.9% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 10 | CAJAZEIRAS | 7.2 | baixo | 53.2% (muito baixa) | 66.1% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-11-04 |
| 11 | SIQUEIRA | 6.3 | baixo | 37.6% (muito baixa) | 64.2% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 12 | LAGOA REDONDA | 5.9 | baixo | 37.5% (muito baixa) | 62.5% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 13 | BARROSO | 5.6 | baixo | 37.5% (muito baixa) | 60.8% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 14 | QUINTINO CUNHA | 5.1 | baixo | 37.5% (muito baixa) | 59.0% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 15 | CRISTO REDENTOR | 4.4 | baixo | 37.5% (muito baixa) | 57.2% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 16 | GRANJA PORTUGAL | 4.1 | baixo | 37.3% (muito baixa) | 55.5% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 17 | VICENTE PINZON | 4.1 | baixo | 37.4% (muito baixa) | 54.0% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 18 | PICI | 4.0 | baixo | 37.1% (muito baixa) | 52.4% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 19 | CONJUNTO PALMEIRAS | 3.6 | baixo | 36.3% (muito baixa) | 50.6% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 20 | BOM JARDIM | 3.5 | baixo | 36.5% (muito baixa) | 49.1% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 21 | CARLITO PAMPLONA | 3.1 | baixo | 35.9% (muito baixa) | 47.4% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 22 | BONSUCESSO | 3.0 | baixo | 35.6% (muito baixa) | 45.8% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 23 | JARDIM DAS OLIVEIRAS | 2.9 | baixo | 35.6% (muito baixa) | 44.2% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 24 | ANTONIO BEZERRA | 2.9 | baixo | 34.7% (muito baixa) | 42.6% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 25 | CANINDEZINHO | 2.6 | baixo | 35.0% (muito baixa) | 41.0% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 26 | MANOEL SATIRO | 2.5 | baixo | 35.0% (muito baixa) | 39.4% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 27 | VILA VELHA | 2.5 | baixo | 34.8% (muito baixa) | 37.8% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 28 | EDSON QUEIROZ | 2.3 | baixo | 34.5% (muito baixa) | 36.3% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 29 | PAUPINA | 2.1 | baixo | 34.1% (muito baixa) | 34.6% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
| 30 | CENTRO | 2.1 | baixo | 34.1% (muito baixa) | 33.0% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-11-04 |
