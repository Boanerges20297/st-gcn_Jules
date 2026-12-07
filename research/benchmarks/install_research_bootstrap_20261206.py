import json,shutil
from pathlib import Path
root=Path.cwd()
bench=root/'research/benchmarks/stgat_temporal_refinement_20261206'
backup=bench/'pre_clean_bootstrap';backup.mkdir(exist_ok=True)
p=root/'app.py'
if not (backup/'app.py').exists():shutil.copy2(p,backup/'app.py')
routes=json.loads((bench/'api_contract_validation.json').read_text())['catalog']['routes']
retired=[r for r in routes if r['status']=='retired']
assert len(retired)==46
(root/'config/research_retired_routes.json').write_text(json.dumps(retired,indent=2),encoding='utf-8')
new=(bench/'app_research.py').read_text(encoding='utf-8-sig')
compile(new,str(p),'exec')
p.write_text(new,encoding='utf-8')
print('CLEAN_BOOTSTRAP_OK',len(retired))

