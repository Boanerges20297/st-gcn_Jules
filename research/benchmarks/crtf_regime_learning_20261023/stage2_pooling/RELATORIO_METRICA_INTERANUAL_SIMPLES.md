# CRTF ÔÇö M├®trica simples de desvio interanual: refer├¬ncia aprendida dos dados
Data: 23/10/2026. **Sem commit, push ou interven├º├úo operacional.**
## Hip├│tese aprovada pelo usu├írio
Abandonar a procura arbitr├íria por uma regra r├¡gida de +20%, -20%, +35%, etc. Esse valor foi s├│ um exemplo. Estabelecer a **varia├º├úo t├¡pica observada entre um ano e o seguinte desde 2022** e ensinar ao modelo a identificar *quais padr├Áes se afastam dessa hist├│ria, em que dire├º├úo, com que forma temporal e quando h├í mudan├ºa de regime*. O par├ómetro serve para normalizar o aprendizado, **n├úo para automaticamente decidir "houve ruptura"**.
## Padr├úo encontrado diretamente no tensor corrigido
Fonte imut├ível: `data/runtime/research/cvli_rebuilt_20261022/all_official/processed_fortaleza.pkl`, SHA256 `aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24`. 121 bairros, CVLI di├írio desde 2022. Setembro de 2026 exclu├¡do (diverg├¬ncia SSPDS vs enriquecido); para compara├º├úo justa de 2026, sempre **jan-ago para todos os pares**.
| Compara├º├úo de meses iguais | M├®dia do desvio absoluto mensal interanual | M├®dia da mudan├ºa mensal com sinal |
|---|---:|---:|
| Jan-ago 2022ÔåÆ2023 | 22,65% | -20,99% |
| Jan-ago 2023ÔåÆ2024 | 30,54% | +30,54% |
| Jan-ago 2024ÔåÆ2025 | 12,05% | -8,88% |
| Jan-ago 2025ÔåÆ2026 | 61,52% | -61,52% |
**R├®gua municipal, sem incorporar 2026:** m├®dia de todos os 24 desvios mensais absolutos, nos tr├¬s primeiros pares = **21,746%**. O desvio jan-ago/2026 ├® **2,829x** o valor comum de 2023ÔÇô2025. A soma de CVLI de jan-ago foi de **522 em 2025 para 199 em 2026** (-61,88%). Essas diferen├ºas s├úo **descritivas**; n├úo provam causalidade nem confirmam estatisticamente uma mudan├ºa de regime.
Para cada bairro, a vari├ível compar├ível ├® **sua participa├º├úo relativa no CVLI municipal** (├® preciso separar de uma queda geral de Fortaleza). A raz├úo de participa├º├Áes com suaviza├º├úo +0,5 por bairro ├® convertida em desvio cont├¡nuo assinado `log(participacao_atual / participacao_anterior)`. O **padr├úo municipal** de 21,746% N├âO deve ser imposto ├ás ├íreas locais, pois os seus volumes s├úo muito menores e muitas t├¬m zero ├│bitos.
**Desvio local interanual m├®dio hist├│rico, com o mesmo per├¡odo jan-ago:**
- 2022ÔåÆ2023: magnitude absoluta logar├¡tmica ponderada **0,634**.
- 2023ÔåÆ2024: **0,668**.
- 2024ÔåÆ2025: **0,723**.
- Refer├¬ncia local existente antes de 2026: m├®dia **0,675**.
- 2025ÔåÆ2026: **0,812**, cerca de **1,20x** a refer├¬ncia territorial anterior.
Esses n├║meros de bairro n├úo s├úo diretamente compar├íveis em percentuais ├á r├®gua de Fortaleza, porque s├úo magnitudes de raz├Áes logar├¡tmicas e incluem a grande volatilidade das ├íreas de baixa contagem.
## O que o modelo deve aprender
Usar uma **m├®trica cont├¡nua e assinada**, n├úo r├│tulos bin├írios por percentuais r├¡gidos:
- `desvio_interanual = 100 ├ù (CVLI_mes_atual / CVLI_mes_mesmo_periodo_ano_anterior - 1)`.
- `indice_normalizado_municipal = desvio_interanual / media_desvios_absolutos_observados_ate_ano_anterior`.
- `indice_normalizado_territorial = log(participacao_relativa_bairro_ano_atual / participacao_anterior) / media_historica_absoluta_dos_logs_locais`.
**Importante para treinamento:** as refer├¬ncias devem usar **apenas anos cujas observa├º├Áes j├í estavam conclu├¡das no instante da emiss├úo**. Os r├│tulos dos meses e anos seguintes s├│ podem ser constru├¡dos retrospectivamente para supervisionar treino; nunca ser colocados nas entradas ou calculados antes de sua conclus├úo. A rede passa a aprender rela├º├Áes entre a **forma da s├®rie at├® a emiss├úo** e o desvio futuro normalizado.
J├í foram gerados, sem treinar rede e sem mudar produ├º├úo:
- `city_yoy_learning_targets_2024_2026.csv`: **24 exemplos mensais** da cidade com referencial hist├│rico calculado dinamicamente, sem 2026 vazando para sua pr├│pria refer├¬ncia;
- `neighborhood_yoy_learning_targets_2024_2026.csv`: **363 alvos bairro-ano**, de 121 bairros ├ù 2024, 2025, 2026, usando jan-ago em todos os pares e pontua├º├Áes cont├¡nuas;
- `empirical_standard.json`: padr├Áes hist├│ricos;
- `territorial_jan_aug_yoy_reference.csv`: refer├¬ncias anuais locais;
- `city_yoy_monthly_deviations.csv`, `city_yoy_jan_aug_all_years.csv`, `city_yoy_year_pairs.csv`, `territorial_annual_yoy_aggregate.csv`: rastreabilidade;
- `simple_yoy_standard.py` e `rolling_yoy_learning_targets.py`: reprodu├º├úo; **4 testes de invariantes aprovados** (`test_simple_yoy_standard.py`).
## Pr├│ximo passo sem inventar f├│rmulas desnecess├írias
1. Incorporar no **pipeline experimental** a refer├¬ncia descritiva interanual recalculada por fold, n├úo uma porcentagem universal.
2. Aproveitar o ST-GAT j├í retreinado e **ensinar uma sa├¡da adicional para estimar desvio futuro normalizado e dire├º├úo**, mantendo a previs├úo de volume separada. Iniciar com alvo cont├¡nuo e perda robusta; n├úo promover a modelo ativo.
3. Avaliar se a previs├úo do desvio **tem ganho contra repetir o padr├úo do mesmo m├¬s do ano anterior e contra a varia├º├úo recente**. Holdout temporal sem contamina├º├úo; reportar varia├º├úo absoluta do erro, calibra├º├úo e falsos alertas antes de falar em mudan├ºa de regime.
4. Somente depois explorar como o **ponto de mudan├ºa e a persist├¬ncia** emergem das sa├¡das temporais, permitindo ├á rede aprender o padr├úo sem limiar fixado previamente.
**N├úo usar a m├®dia geral 2022ÔÇô2026 para normalizar o teste de 2026:** isso contaminaria a refer├¬ncia com a pr├│pria grande queda que est├í sendo investigada.
## Executar no STI dentro do ├║nico Report Preview
```powershell
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/simple_yoy_standard.py
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/stage2_pooling/rolling_yoy_learning_targets.py
.\\.venv\\Scripts\\python.exe -m unittest discover -s research/benchmarks/crtf_regime_learning_20261023/stage2_pooling -p test_simple_yoy_standard.py -v
```
**Estado de Git:** sem commit/push nesta fase por solicita├º├úo expressa; n├úo mexer no staging anterior nem nos arquivos operacionais modificados.
