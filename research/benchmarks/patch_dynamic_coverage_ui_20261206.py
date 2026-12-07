from pathlib import Path
p=Path('templates/stgat_85d7_research.html')
s=p.read_text(encoding='utf-8-sig')
a='{{data.observed_through}}</div></div></section>'
b='{{data.observed_through}}</div></div></section>\n{% if data.observation_source %}<p class="muted">Base geral at&eacute; {{data.observation_source.latest_date}} | &Uacute;ltimo CVLI registrado: {{data.observation_source.latest_cvli_date}}. Cobertura derivada da base consolidada; completude di&aacute;ria n&atilde;o verificada de forma independente.</p>{% endif %}'
assert s.count(a)==1
s=s.replace(a,b)
s=s.replace('{% for y in range(2022,2027) %}','{% for y in range(2022,(data.observed_through[:4]|int)+1) %}').replace('{% if y==2026 %}','{% if y==(data.observed_through[:4]|int) %}')
p.write_text(s,encoding='utf-8')
print('COVERAGE_UI_OK')

