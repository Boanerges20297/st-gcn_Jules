# Artefato Hermes de Risco

- Gerado em: 2026-12-07T10:55:17
- Base de dados ate: 2026-12-02
- Base de dados formatada: 02/12/2026
- Origem: src/core/orchestrator.py:get_combined_risk
- Fonte oficial para o Hermes: outputs/hermes/
- Snapshot historico JSON: outputs/hermes/history/risk_snapshot_20261207_105517.json
- Snapshot historico Markdown: outputs/hermes/history/risk_snapshot_20261207_105517.md
- CSV enriquecido (ultimos 14 dias): outputs/hermes/dados_status_enriquecido_14d_latest.csv
- Snapshot historico do CSV enriquecido: outputs/hermes/history/dados_status_enriquecido_14d_20261207_105517.csv

## Leitura operacional

- Este artefato deve ser a fonte primaria do Hermes para rankings e leitura de risco.
- As metricas de confianca e expressividade sao heuristicas operacionais calculadas a partir do score, separacao no ranking e coerencia dos sinais.
- O CSV enriquecido complementar cobre 244 registros ate 2026-12-02 para analise independente de convergencia.

## Ranking das cidades - Top 30 (Geral)

| Rank | Localidade | Risco | Nivel | Confianca | Expressividade | Drivers | Base ate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | SOBRAL | 94.7 | crítico | 99.0% (alta) | 94.1% (muito alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 2 | CAUCAIA | 93.2 | crítico | 95.0% (alta) | 92.3% (muito alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 3 | JUAZEIRO DO NORTE | 68.8 | crítico | 93.8% (alta) | 86.1% (muito alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 4 | MARACANAU | 65.8 | crítico | 83.8% (moderada) | 84.0% (alta) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 5 | CRATO | 48.6 | crítico | 88.8% (alta) | 79.2% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 6 | TIANGUA | 44.6 | alto | 78.0% (moderada) | 76.8% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 7 | RUSSAS | 43.0 | alto | 87.6% (alta) | 75.0% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 8 | ITAPAJE | 40.2 | alto | 77.0% (moderada) | 72.9% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 9 | SAO BENEDITO | 39.8 | alto | 86.9% (alta) | 71.2% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 10 | PACATUBA | 30.4 | alto | 86.4% (alta) | 67.8% (moderada) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 11 | MORADA NOVA | 28.7 | alto | 74.0% (moderada) | 66.0% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 12 | AMONTADA | 25.9 | moderado | 73.5% (moderada) | 63.9% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 13 | IGUATU | 25.9 | moderado | 73.4% (moderada) | 62.3% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 14 | AQUIRAZ | 18.0 | moderado | 66.0% (baixa) | 59.2% (moderada) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 15 | BOA VIAGEM | 13.9 | moderado | 76.4% (moderada) | 56.9% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 16 | ARACATI | 12.8 | moderado | 81.2% (moderada) | 55.1% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 17 | ITAPIPOCA | 10.7 | moderado | 53.6% (muito baixa) | 53.1% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 18 | PENTECOSTE | 6.2 | baixo | 53.1% (muito baixa) | 50.7% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 19 | QUIXADA | 4.6 | baixo | 37.5% (muito baixa) | 48.8% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 20 | BEBERIBE | 4.0 | baixo | 48.4% (muito baixa) | 47.1% (baixa) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-12-02 |
| 21 | LIMOEIRO DO NORTE | 3.6 | baixo | 37.4% (muito baixa) | 45.5% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 22 | EUSEBIO | 3.1 | baixo | 35.8% (muito baixa) | 43.8% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 23 | CASCAVEL | 3.0 | baixo | 35.8% (muito baixa) | 42.2% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 24 | ITAREMA | 3.0 | baixo | 37.3% (muito baixa) | 40.6% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 25 | FORQUILHA | 2.9 | baixo | 37.3% (muito baixa) | 39.0% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 26 | TRAIRI | 2.6 | baixo | 48.0% (muito baixa) | 37.4% (baixa) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-12-02 |
| 27 | PARACURU | 2.5 | baixo | 35.6% (muito baixa) | 35.8% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 28 | PINDORETAMA | 2.5 | baixo | 33.1% (muito baixa) | 34.2% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 29 | CARIRE | 1.9 | baixo | 37.0% (muito baixa) | 32.5% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 30 | SAO LUIS DO CURU | 1.7 | baixo | 34.7% (muito baixa) | 30.9% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |

## Ranking das cidades - Top 20 (RMF)

| Rank | Localidade | Risco | Nivel | Confianca | Expressividade | Drivers | Base ate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CAUCAIA | 93.2 | crítico | 95.0% (alta) | 95.8% (muito alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 2 | MARACANAU | 65.8 | crítico | 83.8% (moderada) | 87.1% (muito alta) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 3 | PACATUBA | 30.4 | alto | 86.4% (alta) | 76.9% (alta) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 4 | AQUIRAZ | 18.0 | moderado | 66.0% (baixa) | 71.1% (alta) | Atividade recente e vizinhança; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 5 | BEBERIBE | 4.0 | baixo | 48.4% (muito baixa) | 65.1% (moderada) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-12-02 |
| 6 | EUSEBIO | 3.1 | baixo | 35.8% (muito baixa) | 61.5% (moderada) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 7 | CASCAVEL | 3.0 | baixo | 35.8% (muito baixa) | 58.2% (moderada) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 8 | TRAIRI | 2.6 | baixo | 48.0% (muito baixa) | 54.8% (moderada) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-12-02 |
| 9 | PARACURU | 2.5 | baixo | 35.6% (muito baixa) | 51.4% (moderada) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 10 | PINDORETAMA | 2.5 | baixo | 33.1% (muito baixa) | 48.1% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 11 | SAO LUIS DO CURU | 1.7 | baixo | 34.7% (muito baixa) | 44.6% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 12 | SAO GONCALO DO AMARANTE | 1.7 | baixo | 35.4% (muito baixa) | 41.3% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 13 | PARAIPABA | 1.6 | baixo | 35.4% (muito baixa) | 37.9% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 14 | GUAIUBA | 1.1 | baixo | 47.8% (muito baixa) | 34.5% (baixa) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-12-02 |
| 15 | CHOROZINHO | 0.9 | baixo | 35.2% (muito baixa) | 31.1% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 16 | PACAJUS | 0.7 | baixo | 65.1% (baixa) | 27.7% (baixa) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-12-02 |
| 17 | MARANGUAPE | 0.5 | baixo | 35.1% (muito baixa) | 24.4% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 18 | ITAITINGA | 0.2 | baixo | 35.0% (muito baixa) | 21.0% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 19 | HORIZONTE | 0.0 | baixo | 35.0% (muito baixa) | 17.6% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |

## Ranking das cidades - Top 30 (Interior)

| Rank | Localidade | Risco | Nivel | Confianca | Expressividade | Drivers | Base ate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | SOBRAL | 94.7 | crítico | 99.0% (alta) | 93.3% (muito alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 2 | JUAZEIRO DO NORTE | 68.8 | crítico | 93.8% (alta) | 85.1% (muito alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 3 | CRATO | 48.6 | crítico | 88.8% (alta) | 78.1% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 4 | TIANGUA | 44.6 | alto | 78.0% (moderada) | 74.1% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 5 | RUSSAS | 43.0 | alto | 87.6% (alta) | 70.6% (alta) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 6 | ITAPAJE | 40.2 | alto | 77.0% (moderada) | 67.0% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 7 | SAO BENEDITO | 39.8 | alto | 86.9% (alta) | 63.7% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 8 | MORADA NOVA | 28.7 | alto | 74.0% (moderada) | 58.4% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 9 | AMONTADA | 25.9 | moderado | 73.5% (moderada) | 54.7% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 10 | IGUATU | 25.9 | moderado | 73.4% (moderada) | 51.5% (moderada) | Tensão territorial; Atividade recente e vizinhança; CVLI recente na janela de 30 dias | 2026-12-02 |
| 11 | BOA VIAGEM | 13.9 | moderado | 76.4% (moderada) | 46.1% (baixa) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 12 | ARACATI | 12.8 | moderado | 81.2% (moderada) | 42.7% (baixa) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 13 | ITAPIPOCA | 10.7 | moderado | 53.6% (muito baixa) | 39.1% (baixa) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 14 | PENTECOSTE | 6.2 | baixo | 53.1% (muito baixa) | 35.1% (baixa) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 15 | QUIXADA | 4.6 | baixo | 37.5% (muito baixa) | 31.6% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 16 | LIMOEIRO DO NORTE | 3.6 | baixo | 37.4% (muito baixa) | 28.3% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 17 | ITAREMA | 3.0 | baixo | 37.3% (muito baixa) | 25.0% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 18 | FORQUILHA | 2.9 | baixo | 37.3% (muito baixa) | 21.8% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 19 | CARIRE | 1.9 | baixo | 37.0% (muito baixa) | 18.5% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 20 | CANINDE | 0.7 | baixo | 47.7% (muito baixa) | 15.1% (baixa) | CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional; Tensão territorial | 2026-12-02 |

## Ranking dos bairros - Top 30 (Fortaleza)

| Rank | Localidade | Risco | Nivel | Confianca | Expressividade | Drivers | Base ate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | JANGURUSSU | 78.4 | crítico | 77.9% (moderada) | 100.0% (muito alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 2 | BARRA DO CEARA | 55.5 | crítico | 78.4% (moderada) | 94.0% (muito alta) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 3 | MESSEJANA | 30.6 | alto | 77.7% (moderada) | 84.4% (alta) | Tensão territorial; Sinal Poisson do ranking operacional; CVLI recente na janela de 30 dias | 2026-12-02 |
| 4 | PLANALTO AYRTON SENNA | 11.8 | moderado | 53.7% (muito baixa) | 76.7% (alta) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 5 | GRANJA LISBOA | 10.7 | moderado | 37.3% (muito baixa) | 74.8% (alta) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 6 | PASSARE | 9.9 | baixo | 53.5% (muito baixa) | 73.0% (alta) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 7 | MONDUBIM | 9.1 | baixo | 37.4% (muito baixa) | 71.2% (alta) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 8 | PREFEITO JOSE WALTER | 7.7 | baixo | 37.0% (muito baixa) | 69.2% (moderada) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
| 9 | BONSUCESSO | 7.4 | baixo | 53.2% (muito baixa) | 67.6% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 10 | ANTONIO BEZERRA | 7.0 | baixo | 53.2% (muito baixa) | 65.9% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 11 | VILA VELHA | 7.0 | baixo | 53.2% (muito baixa) | 64.4% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 12 | PAUPINA | 6.3 | baixo | 53.1% (muito baixa) | 62.6% (moderada) | Tensão territorial; CVLI recente na janela de 30 dias; Sinal Poisson do ranking operacional | 2026-12-02 |
| 13 | SIQUEIRA | 6.2 | baixo | 37.6% (muito baixa) | 61.0% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 14 | BARROSO | 5.5 | baixo | 37.5% (muito baixa) | 59.2% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 15 | QUINTINO CUNHA | 5.0 | baixo | 37.5% (muito baixa) | 57.5% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 16 | LAGOA REDONDA | 4.8 | baixo | 37.5% (muito baixa) | 55.9% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 17 | CRISTO REDENTOR | 4.3 | baixo | 37.5% (muito baixa) | 54.3% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 18 | GRANJA PORTUGAL | 4.0 | baixo | 37.3% (muito baixa) | 52.6% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 19 | VICENTE PINZON | 4.0 | baixo | 37.4% (muito baixa) | 51.0% (moderada) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 20 | PICI | 3.9 | baixo | 37.1% (muito baixa) | 49.5% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 21 | BOM JARDIM | 3.5 | baixo | 36.5% (muito baixa) | 47.8% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 22 | CONJUNTO PALMEIRAS | 3.3 | baixo | 36.3% (muito baixa) | 46.2% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 23 | CARLITO PAMPLONA | 3.1 | baixo | 35.9% (muito baixa) | 44.6% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 24 | JARDIM DAS OLIVEIRAS | 2.9 | baixo | 35.6% (muito baixa) | 43.0% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 25 | CANINDEZINHO | 2.5 | baixo | 35.0% (muito baixa) | 41.4% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 26 | MANOEL SATIRO | 2.5 | baixo | 35.0% (muito baixa) | 39.8% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 27 | CAJAZEIRAS | 2.3 | baixo | 34.3% (muito baixa) | 38.2% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 28 | EDSON QUEIROZ | 2.2 | baixo | 34.4% (muito baixa) | 36.6% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 29 | CENTRO | 2.0 | baixo | 34.1% (muito baixa) | 35.0% (baixa) | Tensão territorial; Sinal Poisson do ranking operacional; Atividade recente e vizinhança | 2026-12-02 |
| 30 | PRAIA DO FUTURO II | 1.6 | baixo | 34.0% (muito baixa) | 33.3% (baixa) | Sinal Poisson do ranking operacional; Tensão territorial; Atividade recente e vizinhança | 2026-12-02 |
