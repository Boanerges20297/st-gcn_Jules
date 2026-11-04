# CRTF ÔÇö Hip├│tese operacional de campo: 20% sustentados por mais de 60 dias
**23/10/2026 | Estudo explorat├│rio local, sem commit ou push.**
## A hip├│tese deve ser preservada inteira
O usu├írio formulou, a partir de sua experi├¬ncia operacional de rua: **uma mudan├ºa de aproximadamente 20% que persista por MAIS de 60 dias pode representar uma mudan├ºa dr├ística de regime.** A porcentagem **isolada** n├úo era sua ideia; o assistente havia perdido a dimens├úo da persist├¬ncia.
Refer├¬ncia na cidade calculada anteriormente: **21,746%** de desvio m├®dio absoluto mensal ano contra ano de 2023ÔÇô2025 (todos janeiroÔÇôagosto), bem pr├│ximo da ordem de grandeza percebida. Entretanto, uma m├®dia absoluta anual **n├úo comprova** o crit├®rio temporal de 60 dias. A valida├º├úo exige verificar dire├º├úo, continuidade e falsos alarmes.
## Primeira checagem retrospectiva no CVLI de Fortaleza
Fonte: tensor corrigido de 121 bairros, SHA256 `aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24`, excluindo setembro de 2026 devido ├á diverg├¬ncia SSPDS.
**M├®todo A: meses completos** comparados com o mesmo m├¬s do ano anterior, >=20% na mesma dire├º├úo por **pelo menos tr├¬s meses consecutivos**:
| Per├¡odo | Meses | Dire├º├úo | Varia├º├úo m├®dia |
|---|---:|---|---:|
| JaneiroÔÇôjunho de 2023 | 6 | Redu├º├úo | -26,85% |
| Dezembro/2025ÔÇôagosto/2026 | 9 | Redu├º├úo | -58,68% |
**M├®todo B: varia├º├úo interanual di├íria de somas m├│veis dos ├║ltimos 30 dias**, >=20% na mesma dire├º├úo em **61 dias calend├írios consecutivos**:
| Per├¡odo | Dura├º├úo | Dire├º├úo | Varia├º├úo m├®dia |
|---|---:|---|---:|
| 05/03/2024ÔÇô22/05/2024 | 79 dias | Aumento | +58,32% |
| 16/12/2025ÔÇô31/08/2026 | 259 dias | Redu├º├úo | -57,38% |
**Diferen├ºa importante:** um per├¡odo pode superar o crit├®rio mensal e n├úo o crit├®rio di├írio m├│vel, e vice-versa. Isso decorre tanto do agregado mensal quanto da suaviza├º├úo/sobreposi├º├úo di├íria. Assim, a primeira tarefa metodol├│gica ├® confrontar o significado operacional de "persist├¬ncia" com os dois m├®todos, em vez de declarar automaticamente um deles vencedor.
Um aumento de 20% que fica apenas por dois dias N├âO satisfaz a hip├│tese. Um aumento/queda que dura mais de 60 dias ├® um **sinal candidato**. N├úo podemos afirmar ainda que cada sinal encontrado seja uma ruptura causalmente confirmada ou que a regra tenha boa precis├úo para prever rupturas futuras.
## Continua├º├úo direta, sem sofistica├º├úo desnecess├íria
1. Usar como **refer├¬ncia interpret├ível de trabalho** o crit├®rio **magnitude pr├│xima de 20% + dura├º├úo acima de 60 dias**, para alta e redu├º├úo; examinar como muda a avalia├º├úo com diferentes escalas e janelas. Registrar primeiro os epis├│dios reais.
2. A rede recebe a **forma temporal dos dados at├® a data de previs├úo** e aprende a antecipar a continuidade do desvio; futuros 60+ dias servem apenas como r├│tulo supervisionado de treino e s├úo proibidos como informa├º├úo de entrada.
3. Confrontar a regra interpret├ível com CVLI hist├│rico e Poisson/ST-GAT, medindo **anteced├¬ncia, acertos por epis├│dio, alarmes falsos, dura├º├Áes e recupera├º├Áes**.
4. Ap├│s validar a regra na s├®rie municipal, avaliar **territ├│rios**, diferenciando mudan├ºa no CVLI absoluto de mudan├ºa na participa├º├úo do territ├│rio em Fortaleza. N├úo interpretar percentuais enormes com 1 ou 2 CVLIs como confian├ºa elevada.
5. Preservar todos os arquivos locais, sem git add, commit, push, deploy ou altera├º├Áes da base operacional durante esta fase.
**Reprodu├º├úo no STI, ├║nico Report Preview:**
```powershell
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/simple_yoy_standard.py
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/operational_hypothesis_20pct_60days.py
```
Sa├¡das: `city_operational_hypothesis_monthly_runs.csv`, `city_operational_hypothesis_61day_runs.csv` e `city_operational_hypothesis_20_60_protocol.json`. Tamb├®m atualizado na se├º├úo 10 do checkpoint raiz: `CHECKPOINT_CRTF_REGIMES_20261023.md`.
