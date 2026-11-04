# CRTF ÔÇö refer├¬ncia emp├¡rica de desvio anual (2022ÔÇô2025)
Data: 23/10/2026. **Pesquisa local no Report Preview original, sem commit/push/deploy.**
## Decis├úo metodol├│gica do usu├írio
O percentual de 20% foi apenas um exemplo. **N├úo fixar magnitude, limite, raio, dura├º├úo ou geometrias para definir "ruptura" antes de aprender os padr├Áes observados.** Primeiro obter um valor de refer├¬ncia da s├®rie hist├│rica, fornecendo ao modelo a dire├º├úo, a magnitude, as contagens e o contexto da cidade. O pr├│prio modelo dever├í aprender quais assinaturas precedem uma mudan├ºa de regime, validando posteriormente se supera os controles simples e se reduz falsos alertas.
## Refer├¬ncia diretamente observada
CVLI corrigido dos **121 bairros**, anos completos de 2022 a 2025:
| Ano | CVLI Fortaleza |
|---|---:|
| 2022 | 840 |
| 2023 | 733 |
| 2024 | 840 |
| 2025 | 743 |
| Compara├º├úo anual | M├®dia do desvio absoluto percentual suavizado por bairro | M├®dia de diferen├ºa absoluta em CVLI |
|---|---:|---:|
| 2022ÔÇô2023 | 43,81% | 3,17 |
| 2023ÔÇô2024 | 45,59% | 3,20 |
| 2024ÔÇô2025 | 50,73% | 3,50 |
| **Padr├úo emp├¡rico conjunto: 363 pares bairro/ano** | **46,71%** | **3,29** |
A mediana absoluta ├® **40,0%**; a m├®dia de desvio de participa├º├úo municipal ajustada ├® **55,93%**. **S├úo duas m├®tricas distintas**, n├úo intercambi├íveis: a primeira mede a altera├º├úo nas contagens anuais dos bairros; a segunda mede o quanto a participa├º├úo relativa do bairro no total da cidade se deslocou.
A m├®trica principal usa **desvio anual sim├®trico com suaviza├º├úo**:
`D = 200 ├ù (CVLI_atual ÔêÆ CVLI_anterior) / (CVLI_atual + CVLI_anterior + 2)`.
- O valor ├® **assinado** (positivo na alta, negativo na queda); o padr├úo de 46,71% ├® a **m├®dia de |D|**, n├úo um limiar de regime.
- O +2 evita divis├Áes por zero e atenua varia├º├Áes explosivas em baixas contagens. Por isso, por exemplo, uma subida convencional de 100 para 120 (+20%) gera desvio sim├®trico suavizado de **aproximadamente +18,0%**. Sempre identificar qual medida est├í sendo exibida.
- O modelo poder├í receber `D / refer├¬ncia_historica` como atributo de escala, **sem classificar automaticamente |D| acima de 1 como ruptura**. Tamb├®m receber├í contagens absolutas, movimento municipal e a mudan├ºa relativa de participa├º├úo da cidade.
- A refer├¬ncia deve ser ajustada apenas com **anos j├í completos antes do instante de previs├úo**. Em uma reconstitui├º├úo hist├│rica: 2023 ainda n├úo tem desvio anterior para calibrar; em 2024 a refer├¬ncia dispon├¡vel ├® **43,81%**; em 2025 ├® **44,70%**; em 2026, ap├│s encerrado 2025, seria **46,71%**, comparando somente per├¡odos calend├írio equivalentes.
- A maior parte da variabilidade anual de bairros com baixa contagem pode ser ru├¡do de contagem; **46,71% n├úo ├® probabilidade, nem um teste estat├¡stico, nem demonstra├º├úo de ruptura real**.
- **N├úo misturar 2026 incompleto** na estimativa do padr├úo. H├í ainda diverg├¬ncia de completude para setembro/2026.
## Artefatos criados no STI, sem commit
`research/benchmarks/crtf_regime_learning_20261023/annual_reference/`
1. `annual_deviation_reference.py`: c├ílculo, valida├º├Áes internas, SHA256 da fonte e exporta├º├Áes.
2. `annual_cvli_deviation_metrics.csv`: as tr├¬s compara├º├Áes anuais e padr├úo expandido at├® cada ano.
3. `annual_cvli_deviation_features_2023_2025.csv`: **363 linhas (121 bairros ├ù 3 pares)** com diferen├ºas assinadas, contagens, contexto municipal e unidade normalizada sem olhar para o futuro.
4. `annual_cvli_reference.json`: f├│rmula, hist├│rico, m├®trica emp├¡rica e limites cient├¡ficos.
Comando: `.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/annual_reference/annual_deviation_reference.py`.
## Pr├│ximo passo, SEM fixar cortes
Fazer o ST-GAT experimental aprender a rela├º├úo entre **D + contagem + hist├│rico + mudan├ºa relativa ao munic├¡pio + contexto espa├ºo-temporal**, em vez de lhe dar um limite r├¡gido (20%, 35%, 50%). Treinar/avaliar em janela m├│vel, assegurando que o padr├úo de normaliza├º├úo ├® calculado s├│ com dados passados. Medir se as representa├º├Áes aprendidas conseguem antecipar agrava├º├úo, recupera├º├úo e estabilidade, e compar├í-las com os indicadores mais simples.
**Importante:** somente tr├¬s diferen├ºas anuais est├úo dispon├¡veis desde 2022. Evitar alegar generaliza├º├úo causal, ├│tima magnitude universal ou superioridade estat├¡stica a partir delas. Para aumentar a amostra sem usar futuro, explorar diferen├ºas de janelas hom├│logas/temporais menores, mas preservar este **padr├úo anual como refer├¬ncia inicial**, n├úo conclus├úo definitiva.
