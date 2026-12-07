import json,sys,re
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from app import app
root=Path.cwd()
routes=[]
for rule in sorted(app.url_map.iter_rules(),key=lambda r:r.rule):
    routes.append(dict(path=rule.rule,endpoint=rule.endpoint,methods=sorted(rule.methods-{'HEAD','OPTIONS'})))
paths={}
for f in (root/'templates').glob('*.html'):
    text=f.read_text(encoding='utf-8-sig',errors='replace')
    paths[f.name]=sorted(set(re.findall(r'/api/[\w/.-]+',text)))
p=root/'research/benchmarks/stgat_temporal_refinement_20261206/api_inventory.json'
p.write_text(json.dumps(dict(routes=routes,template_references=paths),indent=2),encoding='utf-8')
print('INVENTORY',len(routes),'ROUTES',len(paths),'TEMPLATES',flush=True)
for r in routes:print(r['path'],','.join(r['methods']),r['endpoint'])
for f,refs in paths.items():print('TEMPLATE',f,len(refs))

