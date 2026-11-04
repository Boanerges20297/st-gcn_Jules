# CRTF ÔÇö Etapa 1: significado estatistico da mudanca de regime
Data: 23/10/2026. Projeto: Report Preview (STI); **apenas investigacao**, sem deploy.
## Objetivo e resultado
Antes de treinar o ST-GAT para *prever* regimes, construir um detector interpretavel que reconhece em uma curva de CVLI **patamar, direcao, magnitude, persistencia, pico, retorno e incerteza**.
**Executado**: detector temporal, gerador sintetico, benchmark com 50 sementes por cenario, verificacao dos 121 bairros reais em 4 cortes historicos, 13 invariantes automatizadas. Os controles artificiais se comportaram de modo razoavel; **os dados reais de bairros sao demasiadamente esparsos para confirmar um salto local de 20% com seguranca nesse intervalo**. Nenhum teste FDR 5% revelou regime individual nesses 4 cortes. **A Etapa 1 NAO treinou uma rede para reconhecer regimes nem para preve-los.**
## Como o detector interpreta a 'forma visual'
Entrada sao os **valores diarios originais**, nao imagens de graficos. A curva e resumida numericamente: niveis em blocos de 30 dias, inclinacao da serie mensal, quebra de patamar, direcao, persistencia, retorno ou pulso temporario.
O detector usa os 150 dias **anteriores/inclusivos a data de corte**, procura possiveis pontos de mudanca separados por 7 dias, sempre com pelo menos 30 dias em cada lado. Em cada corte compara CVLI do bairro com CVLI total da cidade, via tabela 2x2 e teste exato de Fisher; corrige a busca por varios pontos da propria serie com Bonferroni. Para chamar um regime **consolidado**, exige:
- mudanca de participacao municipal equivalente a **+20% ou -20%** ou maior (os valores sao **heuristica de efeito** deste experimento, nao definicao universal de ruptura);
- `p corrigido < 0,05` na serie;
- duas janelas finais consecutivas de 30 dias na mesma direcao e acima/abaixo do efeito;
- **pelo menos 10 CVLIs antes e 10 depois no segmento escolhido**. Se houver menos, retorna `evidencia_esparsa` e mantem o percentual descritivo.
- se uma fase intermediaria se eleva/abaixa e a curva final retorna ao nivel inicial, classifica `retorno_ao_patamar_anterior` (quando a evidencia existe), **nao** automaticamente novo regime oposto.
**Interpretacao da porcentagem**: percentual = 100 x (participacao do bairro DEPOIS / participacao ANTES - 1), com suavizacao 0,5 sobre os obitos e 1,0 no denominador de cada grupo. +20% representa aumento **relativo a evolucao municipal**; -20% queda relativa. O detector informa **separadamente** mudanca da contagem absoluta do bairro e mudanca da cidade. Exemplo: cidade e bairro dobram juntos; o absoluto do bairro sobe +100%, mas sua participacao na cidade continua estavel (aprox. 0%).
A incerteza de magnitude e calculada por amostragem Beta-Jeffreys para as participacoes; `evidence_direction` **nao e** probabilidade calibrada de futura transicao. Os testes pressup├Áem registros consistentes, e ainda nao tratam autocorrelacao, subnotificacao ou selecao retrospectiva de detectores.
## Testes sinteticos ÔÇö 50 repeticoes por cenario (500 curvas)
| Curva geradora | Novo regime confirmado corretamente ou indevidamente | Observacao |
|---|---:|---|
| Estavel | 1/50 confirmado indevidamente (2%) | Controle negativo |
| Alta sustentada de 20% | 13/50 (26%) | Muita incerteza mesmo em volume elevado |
| Alta sustentada de 50% | 46/50 (92%) | Mudanca grande detectavel |
| Queda sustentada de 20% | 17/50 (34%) | Sensibilidade limitada para efeito pequeno |
| Queda sustentada de 50% | 49/50 (98%) | Mudanca grande detectavel |
| Pico isolado de um dia | 2/50 confirmados incorretamente (4%) | O restante nao virou regime confirmado |
| Aumento apenas municipal com participacao local igual | 1/50 confirmado indevidamente (2%) | Contexto municipal reduz falsa interpretacao |
| Rampa gradual de alta | 45/50 (90%) | Tendencia grande e sustentada |
| Patamar temporario alto seguido de volta ao original | 42/50 classificados como retorno; 2/50 erroneamente confirmados (4%) | Corrigido o erro semantico de chamar retorno de nova baixa |
| Territorio muito raro duplica sua taxa local | 0/50 confirmados; 7/50 rotulados evidencia esparsa | +100% nao implica confianca alta |
**Atencao**: os controles positivos *de alto volume* usam media sintetica de **100 eventos municipais por dia e 4% de participacao local**, irrealista para os bairros de Fortaleza. Foram concebidos para testar funcionamento matematico e diferenciar picos, nao para estimar desempenho local. Precisamos testar curvas de baixa contagem e escala intermediaria antes de ensinar um modelo neural.
## Dados observados ÔÇö Fortaleza 121 bairros
Fonte experimental imutavel:
`data/runtime/research/cvli_rebuilt_20261022/all_official/processed_fortaleza.pkl`
SHA-256 `aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24`.
| Corte retrospectivo | Bairros com >=5 eventos nos segmentos | Confirmacoes isoladas (sem piso de eventos) | Regimes apos filtro de contagem e BH/FDR 5% |
|---|---:|---:|---:|
| 31/12/2023 | 25/121 | 0 | **0** |
| 31/12/2024 | 22/121 | 1 alta com evidencia esparsa | **0** |
| 31/12/2025 | 20/121 | 1 queda com evidencia esparsa | **0** |
| 31/08/2026 | 3/121 | 0 | **0** |
O numero '>=5' acima diz respeito ao total dos dois segmentos escolhidos na busca, nao a cada janela mensal. **Nao interpretar zero confirmacoes como ausencia de rupturas**: a capacidade do teste no nivel de bairro e muito baixa. A maioria dos bairros tem pouquissimos registros em 150 dias e nao permite estimar uma variacao de 20% com precisao. O bairro nao e necessariamente a unidade territorial estatisticamente adequada.
Os resultados aqui sao *descritivos* e calculados apenas com observacoes ate os cortes informados; **nao** foram antecipacoes dos meses seguintes. Setembro/2026 foi excluido por divergencia de cobertura SSPDS/enriquecido. Nenhum ranking individual de bairros, nome de vitima ou dado pessoal foi exportado.
## Artefatos reproduziveis
Pasta unica: `research/benchmarks/crtf_regime_learning_20261023/`.
- `regime_detector.py`: detector, interpretacao de porcentagem, incerteza, verificacao de persistencia, pico e retorno.
- `synthetic_curves.py`: curvas geradoras com comportamento conhecido.
- `test_regime_detector.py`: **13 testes** de invariantes e integridade.
- `run_experiment.py`: benchmark 500 curvas + snapshots reais.
- `synthetic_case_results.csv`, `synthetic_scenario_summary.csv`, `real_cutoff_citywide_aggregate.csv`, `protocol_and_summary.json`: resultados e protocolo.
Na raiz do Report Preview/STI:
```powershell
.\\.venv\\Scripts\\python.exe -m unittest discover -s research/benchmarks/crtf_regime_learning_20261023 -p test_regime_detector.py -v
.\\.venv\\Scripts\\python.exe -u research/benchmarks/crtf_regime_learning_20261023/run_experiment.py
```
## Decisao cientifica e proxima etapa
**Nao ensinar ainda o ST-GAT a reproduzir etiquetas fragilizadas pela escassez de eventos.** O passo seguinte e estudar como obter estimativas confiaveis de regime quando cada bairro tem poucos CVLIs. Fazer dois baselines independentes:
1. **Pooling territorial/temporal** determinado exclusivamente pelo passado: testar unidades geograficas agregadas (microterritorios adjacentes, voronois ou agrupamento fixo inicialmente), varios horizontes; medir como mudam magnitude, precisao, poder estatistico e efeito de escala (MAUP). **Nao usar um algoritmo genetico com informacao futura** nem ajustar a geometria sobre o holdout.
2. **Suavizacao hierarquica e incerteza de contagens** (Poisson/Gamma ou NegBinomial), compartilhando informacao de territorios proximos sem mascarar aumentos locais; comparar com regra simples de variacao percentual e CUSUM/BOCPD/HMM quando houver dados suficientes.
Em ambos os casos, testar **alta e queda**, transitorio e permanente, mudanca comum de Fortaleza, regressao a media e ausencia de dados. Calcular sensibilidade e **falsos alertas por territorio/mes**. Depois construir rotulos auditaveis para um treinamento supervisionado com cabeca de estado/percentual/tempo, mantendo treino/validacao/teste estritamente cronologicos e preditores point-in-time. 2023ÔÇô2025 ja foram explorados e nao sao holdout completamente intocado.
**Conclusao desta etapa:** conseguimos codificar uma primeira lingua de regimes e eliminar interpretacoes obviamente enganosas, mas a capacidade de reconhecer +20% em bairros reais ainda nao foi demonstrada. Isso e justamente o que orientar o proximo experimento.
