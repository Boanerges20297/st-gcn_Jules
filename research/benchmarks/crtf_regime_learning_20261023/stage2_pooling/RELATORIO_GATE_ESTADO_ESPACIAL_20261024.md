# CRTF ÔÇö Experimento do estado espacial (24/10/2026)
**Estado:** executado no STI, pesquisa experimental isolada. **NENHUM commit, push, deploy ou peso do ST-GAT alterado.**
## O que foi testado
Pergunta do usu├írio: **"talvez tenha mais a ver com para onde o crime est├í indo"**. Nossa tradu├º├úo observ├ível ├®: *qual participa├º├úo dos pr├│ximos CVLIs da cidade ir├í ocorrer em cada territ├│rio?* Isso N├âO identifica trajet├│rias de autores ou fluxos causais de crimes.
Mantivemos a hip├│tese de campo **mudan├ºa de cerca de 20%, sustentada por mais de 60 dias**, como interpreta├º├úo operacional de mudan├ºa de regime. Mas **nenhum modelo de distribui├º├úo espacial recebeu o limiar de 20% como entrada ou regra de classifica├º├úo**.
Dados: tensor de CVLI corrigido com 121 bairros de Fortaleza (hash SHA256 `aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24`). Entrada at├® t-1, predi├º├úo da distribui├º├úo por bairro de `t+30` at├® `t+89`, mantendo a soma das probabilidades em 1. Log-loss m├®dio por futuro CVLI em nats/ocorr├¬ncia ├® a m├®trica principal (**menor ├® melhor**). Total municipal futuro ├® usado **somente para pontuar o erro**, n├úo como caracter├¡stica do previsor.
Foram conduzidos tr├¬s testes:
1. **Gate espacial:** aprender um peso entre mapa hist├│rico longo de 365 dias e proje├º├úo de deslocamento espacial. Sua entrada din├ómica ├® a dist├óncia de varia├º├úo total do mapa dos 30 dias recentes versus 90 dias anteriores, calculada somente com passado. Uma vers├úo usa peso fixo, outra peso vari├ível crescente com a instabilidade. Treino apenas 2023ÔÇô24, com retrospectiva 2024 treinada em 2023. Compara├º├úo com proje├º├úo de dire├º├úo **invertida**.
2. **Vizinhos:** aprender dois coeficientes globais para mudan├ºa local recente e mudan├ºa m├®dia de bairros vizinhos. Comparar hist├│rico puro, local sozinho, vizinhos sozinhos, local+vizinhos, e vizinhos com sinais **embaralhados** como controle negativo. Treino 2023ÔÇô24, avalia├º├úo 2025 e 2026; sem pesos por bairro.
3. **Janela futura sem sobreposi├º├úo:** repetir os candidatos congelados em quatro cortes de 2025 e tr├¬s de 2026, garantindo **zero ocorr├¬ncias futuras duplicadas entre cortes** do mesmo ano. Para 2026 datas: 01/02, 02/04 e 02/06 (dois cortes no dia 2 exclusivamente para retirar um dia de sobreposi├º├úo; nenhuma sele├º├úo com base no resultado).
## Resultado do gate
| Previsor | 2025 (7 cortes) | 2026 parcial (5 cortes) |
|---|---:|---:|
| Hist├│rico 365 dias | 4,3123 | 4,3785 |
| Mistura direcional de peso fixo (~30%) | **4,3115** | 4,3484 |
| Gate adaptativo com instabilidade hist├│rica | 4,3118 | **4,3451** |
| Dire├º├úo pura (sem mistura) | 4,3609 | **4,3328** |
No treinamento 2023ÔÇô24 a inclina├º├úo aprendida pelo gate direcional foi s├│ **0,0921**, ou seja, o peso quase n├úo variou de uma emiss├úo para outra. **O gate n├úo demonstrou capacidade clara de escolher quando a geografia est├í mudando.** Em 2026, a mistura adaptativa foi melhor que fixa por cerca de 0,0033 nats/CVLI; em 2025 ficou ligeiramente pior por 0,0003.
## Resultado da hip├│tese de vizinhan├ºa
| Previsor | 2025 (7 cortes) | 2026 parcial (5 cortes) |
|---|---:|---:|
| Hist├│rico 365 dias | 4,3123 | 4,3785 |
| Regress├úo apenas local | **4,3095** | 4,3776 |
| Local + vizinhos verdadeiros | 4,3098 | 4,3784 |
| Local + vizinhos embaralhados | 4,3116 | 4,3763 |
| Apenas vizinhos | 4,3129 | 4,3801 |
| Proje├º├úo direcional fixa | 4,3609 | **4,3328** |
**N├úo houve vantagem consistente em observar somente a acelera├º├úo dos vizinhos.** Isso ├® um resultado negativo ├║til: a redistribui├º├úo espacial pode envolver estrutura mais ampla do que a m├®dia da vizinhan├ºa imediata. O controle embaralhado impede atribuir ganho ├á conex├úo espacial sem evid├¬ncia.
## Teste com futuros totalmente separados (mais rigoroso contra dupla contagem)
| Previsor | 2025: 4 per├¡odos futuros de 60d | 2026: 3 per├¡odos futuros de 60d |
|---|---:|---:|
| Hist├│rico 365 dias | 4,3136 | 4,3506 |
| Dire├º├úo espacial prevista | 4,3583 | **4,2845** |
| Gate direcional adaptativo | **4,3120** | 4,3084 |
| Regress├úo s├│ local | 4,3110 | 4,3529 |
| Regress├úo local + vizinhos | 4,3114 | 4,3536 |
Dire├º├úo espacial perdeu para hist├│rico em **4/4** per├¡odos de 2025 e venceu em **3/3** de 2026. A dire├º├úo invertida foi pior que a dire├º├úo normal em 2026. Isso sustenta **investigar** a hip├│tese de transi├º├úo do comportamento espacial, mas N├âO provar uma previs├úo de regime. A amostra de **4 e 3 per├¡odos** ├® insuficiente para alegar signific├óncia.
**Aten├º├úo metodol├│gica:** 2025 e 2026 foram analisados anteriormente em outros experimentos do CRTF; mesmo congelando agora os par├ómetros de 2023ÔÇô24, n├úo temos holdout genuinamente intocado. A base de 2026 tamb├®m exige auditoria de cobertura; setembro foi exclu├¡do. A amostragem geogr├ífica usa centr├│ides, n├úo deslocamento de autores nem contiguidade formal dos bairros. Mudan├ºas na distribui├º├úo do CVLI n├úo implicam rela├º├Áes de causa.
## O que aprendemos e decis├úo
**Os fatos favorecem explorar uma mudan├ºa de estado da distribui├º├úo, mas ainda n├úo permitem treinar um detector confi├ível desse estado.** A regra simples de "quanto maior a instabilidade recente, maior o peso do deslocamento" produziu pouca diferencia├º├úo e n├úo generalizou claramente em 2025. O modelo de vizinhan├ºa simples tamb├®m n├úo solucionou o problema.
**Pr├│ximo experimento sugerido:** testar se a dire├º├úo espacial recente ├® *coerente e persistente* antes do instante de emiss├úo, e n├úo apenas se a participa├º├úo dos bairros variou. Por exemplo, comparar se as mudan├ºas do centro de ocorr├¬ncias em dois per├¡odos hist├│ricos consecutivos apontam aproximadamente para a mesma regi├úo, com incerteza apropriada ├á baixa contagem. Confrontar com o hist├│rico 365 dias, mistura fixa e dire├º├úo invertida. N├âO ajustar par├ómetros com 2025/26; idealmente reservar dados novos para confirma├º├úo. Se esse sinal n├úo vencer, manter hist├│rico longo como baseline e N├âO for├ºar o ST-GAT a reproduzir uma regra sem evid├¬ncia.
## Arquivos locais de reprodu├º├úo
Local: `research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/`.
- `adaptive_spatial_gate.py` ÔåÆ `adaptive_spatial_gate/gate_summary.csv`, `monthly_gate_comparison.csv`, `gate_protocol_and_fits.json`.
- `neighbor_share_learning.py` ÔåÆ `spatial_neighbor_learning/neighbor_family_summary.csv`, `neighbor_monthly_scores.csv`, `neighbor_protocol_and_fits.json`.
- `spatial_disjoint_sensitivity.py` ÔåÆ `spatial_disjoint_sensitivity/disjoint_2025_2026_summary.csv`, `disjoint_2025_2026_monthly.csv`, `disjoint_protocol.json`.
- `test_adaptive_spatial_state.py`: **8 testes passaram**, incluindo invari├óncia total das previs├Áes a altera├º├Áes artificiais nos dados futuros, parametriza├º├úo estritamente 2023ÔÇô24, normaliza├º├úo das probabilidades, verifica├º├úo de janela futura sem sobreposi├º├úo, controles negativos.
**Reprodu├º├úo no STI:**
```powershell
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/adaptive_spatial_gate.py
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/neighbor_share_learning.py
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/spatial_disjoint_sensitivity.py
.\\.venv\\Scripts\\python.exe -m unittest discover -s research/benchmarks/crtf_regime_learning_20261023/stage2_pooling -p test_adaptive_spatial_state.py -v
```
**Git:** n├úo adicionar, commitar ou enviar nada nesta fase. Checkpoint de continuidade na raiz: `CHECKPOINT_CRTF_REGIMES_20261023.md`.

## Controle adicional: orientacao historica versus direcoes aleatorias
**Falsificacao realizada:** Em vez de comparar so a direcao estimada vs a invertida, geramos **128 direcoes aleatorias por emissao** mantendo o mesmo momentum territorial, a mesma geometria, o mesmo peso de 15% de redistribuicao e a mesma soma de probabilidades. A unica alteracao foi a orientacao usada para difundir probabilidade nos vizinhos.
**Emissoes mensais sobrepostas:**
- 2025 (7): direcao historica log-loss **4,3609** versus **4,3680** da media das direcoes aleatorias; cauda empirica do teste de orientacoes **0,0620**.
- 2026 (5, ate agosto): direcao historica **4,3328** versus **4,3610** da media aleatoria; cauda empirica **0,0078**.
**Teste com janelas futuras totalmente separadas, sem duplicar ocorrencias no mesmo ano:**
- 2025 (4): direcao historica **4,3583**, media aleatoria **4,3685**, historico365 **4,3136**, cauda **0,1085**.
- 2026 (3): direcao historica **4,2845**, media aleatoria **4,3199**, historico365 **4,3506**, cauda **0,0310**. Direcao historica melhor que media aleatoria nos **3/3** periodos.
- Em 2026 as tres emissoes tiveram datas 01/02, 02/04, 02/06 apenas para evitar 1 dia de sobreposicao. Per??odos futuros de 60 dias terminam ate 30/08/2026.
**CUIDADO:** as caudas acima sao *posicoes relativas a uma distribuicao sintetica de orientacoes*, NAO significancia confirmatoria da hipotese: nao corrigem a busca anterior de multiplas metodos, poucas emissoes ou anos ja explorados. Nao afirmar deslocamento fisico de criminosos.
**Falsificacao de uma segunda explicacao:** a coerencia entre dois vetores mensais consecutivos de deslocamento do centro geografico, calculados so com passado, teve correlacao exploratoria **-0,117** com o ganho de NLL direcional nos 12 cortes 2025-2026, sem relacao positiva convincente. **Nao promover** coerencia do centro como gate apenas por parecer intuitiva.
**Arquivos adicionais locais:** `random_direction_falsification.py` e `spatial_direction_falsification/`; `random_direction_falsification_disjoint.py` e `spatial_direction_falsification_disjoint/`, cada um com CSV de emissao, sumario anual e JSON de protocolo. `test_adaptive_spatial_state.py` agora possui **10 testes aprovados**.
**Decisao:** ainda nao existe gate espacial comprovado. O sinal direcional em 2026 sobreviveu a controles negativos, mas exige novos dados nao explorados para validacao. Se surgir periodo novo, comparar sem alterar a regra: historico 365, misturas, direcao real, direcao invertida e aleatoria. So depois justificar re-treino do ST-GAT com objetivo de distribuicao territorial futura.
