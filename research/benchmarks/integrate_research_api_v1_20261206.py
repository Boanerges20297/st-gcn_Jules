import sys,json,shutil
from pathlib import Path
root=Path.cwd();bench=root/'research/benchmarks/stgat_temporal_refinement_20261206';backup=bench/'pre_api_v1';backup.mkdir(exist_ok=True)
p=root/'app.py';old=p.read_text(encoding='utf-8-sig')
needle='app.register_blueprint(_stgat_blueprint)'
assert old.count(needle)==1
new=old.replace(needle,needle+'\nfrom src.core.research_api_v1 import blueprint as _research_v1, PUBLIC_ENDPOINTS as _research_public_endpoints\napp.register_blueprint(_research_v1)')
a="    allowed={'index','project_memory','static','stgat_85d7.page','stgat_85d7.api','stgat_85d7.replay_api'}"
assert new.count(a)==1
new=new.replace(a,'    allowed=_research_public_endpoints')
a="return jsonify(error='Contrato anterior arquivado. Interface ainda nao migrada.',research_dashboard='/research/stgat-85d7'),410"
assert new.count(a)==1
new=new.replace(a,"return jsonify(schema_version='1.0',error='Contrato anterior arquivado; nao representa o modelo atual.',code='legacy_contract_retired',catalog='/api/research/v1/catalog',research_dashboard='/research/stgat-85d7'),410")
compile(new,str(p),'exec')
if not (backup/'app.py').exists():shutil.copy2(p,backup/'app.py')
p.write_text(new,encoding='utf-8')
p=root/'templates/stgat_85d7_research.html'
old=p.read_text(encoding='utf-8-sig')
if not (backup/p.name).exists():shutil.copy2(p,backup/p.name)
new=old.replace('<a href="/api/research/stgat-85d7">Dados do benchmark</a>','<a href="/api/research/v1/metrics">Dados do benchmark</a><a href="/api/research/v1/catalog">Cat├ílogo de APIs</a><a href="/api/research/v1/health">Sa├║de do modelo</a><a href="/api/research/v1/snapshot">Snapshot JSON</a>')
new=new.replace("fetch('/api/research/stgat-85d7/replay?as_of='","fetch('/api/research/v1/replay?as_of='")
new=new.replace("const result=await response.json();if(!response.ok)throw new Error(result.error||'Falha de reprodu├º├úo');","const payload=await response.json();if(!response.ok)throw new Error(payload.error?.message||'Falha de reprodu├º├úo');const result=payload.data;")
assert new!=old and 'const result=payload.data' in new
p.write_text(new,encoding='utf-8')
print('API_V1_REGISTERED')

