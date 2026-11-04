# CRTF ÔÇö Destinos da redistribui├º├úo territorial do CVLI
**Data:** 25/10/2026. **Execu├º├úo real no STI**, dentro do Report Preview original. **SEM commit, push, PR, deploy, novos pesos ou mudan├ºas em modelos/bancos operacionais.**
## Hip├│tese operacional e teste que faltava
Pergunta do usu├írio: **"Talvez tenha mais a ver com para onde o crime est├í indo, nem total de CVLI nem tend├¬ncia."**
Tradu├º├úo observ├ível: identificar **quais territ├│rios passar├úo a receber maior participa├º├úo no conjunto dos CVLIs futuros de Fortaleza**. N├úo h├í dados de deslocamento de autores de crimes; o termo "destino" ├® geogr├ífico/estat├¡stico, **N├âO um fluxo causal de ofensores**.
J├í haviam sido realizados em 24/10 testes de previs├úo espacial, gate adaptativo, pesos atualizados a partir do desempenho anterior, vizinhos embaralhados nas features, orienta├º├Áes invertidas e janelas futuras independentes. O gate n├úo demonstrou ganho claro. **Nesta rodada n├úo repetimos os gates: testamos diretamente a capacidade de localizar ganhos territoriais futuros.**
**Hip├│tese de campo adicional:** ~20% sustentados por mais de 60 dias podem indicar mudan├ºa dr├ística. Esse crit├®rio ├® avaliado ├á parte como persist├¬ncia e **n├úo foi usado para selecionar os par├ómetros do modelo espacial**.
## Protocolo, sem vazamento
Dados: tensor corrigido `data/runtime/research/cvli_rebuilt_20261022/all_official/processed_fortaleza.pkl`, SHA-256 `aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24`, 121 bairros.
Em cada emiss├úo em `t`:
- Prever, **somente com informa├º├Áes anteriores a `t`**, a participa├º├úo de cada bairro nos CVLIs do per├¡odo `t+30 ... t+89`.
- Fixar o mapa hist├│rico `t-365 ... t-1` como refer├¬ncia de participa├º├úo.
- Ap├│s os eventos acontecerem, calcular para cada grupo o **ganho observado de participa├º├úo municipal**: fra├º├úo de CVLIs futuros no grupo menos a participa├º├úo hist├│rica esperada. Somente ganhos positivos entram na massa redistribu├¡da.
- Cada m├®todo escolhe os **cinco maiores ganhos previstos entre 35 grupos** (ou tr├¬s entre 12, como sensibilidade). M├®trica: qual fra├º├úo de **toda a massa positiva de redistribui├º├úo** futura est├í nesses destinos selecionados. Isso N├âO mede quantos crimes ser├úo cometidos, nem probabilidade de trajet├│ria de pessoas.
- Para n├úo favorecer uma defini├º├úo, o benchmark de *hotspots hist├│ricos* simplesmente escolhe os territ├│rios de maior participa├º├úo hist├│rica, **n├úo finge prever crescimento**.
- Datas das emiss├Áes com **futuros de 60 dias sem sobreposi├º├úo**: 2025: 01/04, 01/06, 01/08, 01/10; 2026: 01/02, 02/04, 02/06. Nenhum per├¡odo de setembro/2026 foi usado.
- M├®todos e coeficientes n├úo foram reajustados com base nos novos resultados: hist├│rico de 365 dias, recente 30 dias, momentum, difus├úo por vizinhan├ºa, deslocamento direcional, dire├º├úo invertida.
- Controles: sorteio aleat├│rio de grupos (3.000 por corte); dire├º├úo invertida; **256 vers├Áes com as rela├º├Áes de vizinhan├ºa embaralhadas** (mantendo a mesma matriz de conex├Áes e pesos sob outra identifica├º├úo dos bairros).
**Cuidado de interpreta├º├úo:** os anos 2025 e 2026 j├í foram amplamente inspecionados anteriormente no projeto; logo o novo estudo ├® explorat├│rio e os percentis das simula├º├Áes **n├úo comprovam signific├óncia confirmat├│ria**. Grupos s├úo constru├¡dos com coordenadas de centroides, n├úo limites exatos de pol├¡gonos administrativos. A cobertura 2026 segue necessitando auditoria SSPDS.
## Resultado 1 ÔÇö Para onde foi a redistribui├º├úo?
**Percentual de ganho territorial futuro capturado entre cinco grupos (escala 35):**
| M├®todo | 2025: 4 per├¡odos | 2026: 3 per├¡odos |
|---|---:|---:|
| Hotspots hist├│ricos est├íticos | 12,8% | 22,3% |
| Crescimento da participa├º├úo local recente | 20,0% | 31,5% |
| Momentum territorial | 25,1% | 31,5% |
| **Difus├úo por vizinhan├ºa real** | **27,5%** | **51,6%** |
| Deslocamento espacial direcional | 25,6% | 51,6% |
| Dire├º├úo espacial invertida (controle) | 20,2% | **51,7%** |
| Sele├º├úo aleat├│ria de cinco entre 35 | 14,3% esperados | 14,3% esperados |
**A dire├º├úo continua N├âO identificada.** Em 2026 os modelos com dire├º├úo correta e INVERTIDA capturaram praticamente a mesma massa (+/- 0,1 ponto percentual), e a difus├úo n├úo-direcional empatou com ambos. N├âO afirmar que sabemos "para onde os criminosos se deslocam".
**Escala de 12 grupos (tr├¬s escolhas):** em 2025 difus├úo 27,6%, dire├º├úo 28,5%, dire├º├úo invertida 51,8% (controle melhor!). Em 2026 difus├úo 80,7%, dire├º├úo 81,9%, dire├º├úo invertida 81,9%; por├®m a agrega├º├úo reduz a capacidade de distinguir destinos e o efeito direcional desaparece. **N├úo generalizar o ganho espacial para qualquer resolu├º├úo**: problema de escala / MAUP.
## Resultado 2 ÔÇö A vizinhan├ºa REAL importa ou qualquer suaviza├º├úo serviria?
**Controle negativo:** manter a mesma redistribui├º├úo de 15% da probabilidade e mesma matriz de transi├º├úo, mas **embaralhar as identidades dos 121 bairros na matriz de vizinhos**. Repetido em 256 permuta├º├Áes *globais*, com as mesmas permuta├º├Áes aplicadas a todos os cortes. N├úo ├® um novo treinamento.
| Ano / escala | Captura com vizinhan├ºa real | Captura m├®dia com vizinhos permutados | P95 dos controles | Posi├º├úo emp├¡rica |
|---|---:|---:|---:|---:|
| 2025 ┬À 35 grupos | **27,5%** | 18,0% | 22,1% | cauda 0,0117 |
| 2026 ┬À 35 grupos | **51,6%** | 31,6% | 37,6% | cauda 0,0039 |
| 2025 ┬À 12 grupos | 27,6% | **43,2%** | 48,4% | cauda 0,8949 |
| 2026 ┬À 12 grupos | 80,7% | 79,0% | 89,0% | cauda 0,6965 |
**Leitura:** em **35 grupos**, a adjac├¬ncia geogr├ífica real superou a ampla maioria dos controles de vizinhan├ºa arbitr├íria nos dois anos avaliados. Em **12 grupos**, esse ganho N├âO se repetiu. As caudas relatam posi├º├úo dentro das 256 simula├º├Áes, **n├úo s├úo p-valores confirmat├│rios da tese**: modelos, resolu├º├Áes e anos j├í foram explorados, amostra temporal ├® pequena e dados 2026 podem conter diverg├¬ncias.
## Resultado 3 ÔÇö Reorganiza├º├úo espacial N├âO ├® automaticamente regime consolidado
No mesmo conjunto de cortes, reavaliamos a hip├│tese operacional de ~20% de crescimento sustentado no grupo, com **pelo menos dois CVLIs em cada um dos dois blocos futuros de 30 dias** e refer├¬ncia hist├│rica de 365 dias:
| Ano ┬À 35 grupos | Candidatos em dois blocos de 30 dias | Candidatos que persistem em 61 observa├º├Áes di├írias m├│veis* | Destinos Top5 de difus├úo que coincidiram com os mais estritos |
|---|---:|---:|---:|
| 2025 | 20 | **4** | **1/4** |
| 2026 | 8 | **1** | **1/1** |
*As 61 observa├º├Áes usam **janelas m├│veis de 30 dias fortemente sobrepostas** e podem alcan├ºar parte do intervalo inicial de espera, portanto **n├úo s├úo 61 eventos independentes nem prova causal/operacional de regime por mais de 60 dias**. Os dois blocos n├úo sobrepostos comprovam apenas 60 dias agregados, N├âO o requisito literal >60 dias.
**Conclus├úo negativa necess├íria:** a vantagem de localizar **para onde a participa├º├úo est├í aumentando** N├âO ├® ainda uma vantagem demonstrada para prever **mudan├ºas de regime duradouras**. A amostra persistente ├® pequena demais. N├úo treinar ST-GAT em r├│tulos bin├írios escassos como se fossem verdade universal.
## Decis├úo e pr├│ximo caminho
- **Pista defens├ível nesta fase:** a informa├º├úo de **vizinhan├ºa espacial real**, na escala experimental de ~35 territ├│rios, acrescentou capacidade descritiva de localizar os maiores ganhos futuros de participa├º├úo, comparada a uma redistribui├º├úo entre vizinhos embaralhados.
- **Ainda n├úo comprovado:** destino em dire├º├úo exata, tamanho espacial ├│timo 35, antecipa├º├úo de persist├¬ncia >60 dias, vantagem operacional, generaliza├º├úo prospectiva.
- **Experimento seguinte, sem repetir gates fracassados:** introduzir como **alvo cont├¡nuo** do ST-GAT a **mudan├ºa da distribui├º├úo do CVLI futuro** (n├úo contagem bruta), regularizada por adjac├¬ncia do grafo real e controle com grafo embaralhado. Requer valida├º├úo por per├¡odos novos n├úo explorados; comparar obrigatoriamente com o modelo muito simples de difus├úo+hist├│rico e n├úo afirmar desempenho sem ganho efetivo.
- **Alternativa ainda mais simples:** congelar o teste de 35 grupos/5 destinos e repetir apenas quando novas janelas oficiais auditadas e completas estiverem dispon├¡veis. 2025/26 j├í foram usados muitas vezes; ajustar mais hiperpar├ómetros com esses mesmos anos s├│ aumenta o risco de sobreajuste.
## Arquivos reprodut├¡veis ÔÇö STI local, SEM commit/push
Pasta: `research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/`.
- `spatial_destination_capture_20261025.py`
- `spatial_destination_persistence_20261025.py`
- `spatial_neighbor_shuffle_destination_20261025.py`
- `test_spatial_destinations_20261025.py` ÔÇö **5 testes de integridade aprovados**, inclusive invari├óncia total da predi├º├úo a futuras altera├º├Áes.
- Subpasta `spatial_destinations_20261025/` com CSVs agregados: `destination_capture_by_issue.csv`, `destination_capture_year_summary.csv`, `destination_gain_vs_local_by_issue.csv`, `destination_persistence_by_issue.csv`, `destination_persistence_year_summary.csv`, `real_vs_shuffled_neighbors_by_issue.csv`, `real_vs_shuffled_neighbors_year_summary.csv`, JSONs de protocolo.
Reprodu├º├úo a partir da raiz do Report Preview:
```powershell
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/spatial_destination_capture_20261025.py
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/spatial_destination_persistence_20261025.py
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/spatial_neighbor_shuffle_destination_20261025.py
.\\.venv\\Scripts\\python.exe -m unittest discover -s research/benchmarks/crtf_regime_learning_20261023/stage2_pooling -p test_spatial_destinations_20261025.py -v
```
**Governan├ºa:** n├úo usar `git add`, commit, push, PR, deploy ou tocar em peso ativo/base/servi├ºo. Checkpoint raiz deve registrar este resultado sem apagar a hip├│tese operacional 20%/>60 dias.
