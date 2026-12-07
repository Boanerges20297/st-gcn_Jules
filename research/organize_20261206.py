from pathlib import Path
import json, hashlib, shutil, ast, sys
root=Path.cwd()
old=root/'data/runtime/research'
new=root/'research'
audit='official_geography_audit_20261206'
data='all_official_training'
docs=['research/official_geography_audit_20261206/docs/ESTRATEGIA_HIBRIDO_ADAPTATIVO_121.md','research/official_geography_audit_20261206/docs/EXPERIMENTO_NB_RL_DISPERSAO_20261206.md','research/official_geography_audit_20261206/docs/EXPERIMENTO_PERSISTENCIA_MOMENTUM_20261206.md']
scripts=['activate_adaptive_research_view.py','promote_adaptive_hybrid_research.py']
moves=[(old/audit,new/audit),(old/data,new/data)]+[(root/n,new/audit/'docs'/n) for n in docs]+[(root/'scripts'/n,new/audit/'scripts'/n) for n in scripts]
assert all(a.exists() and not b.exists() for a,b in moves), 'Preflight collision or missing source'
backup=new/'_migration_backups'/'20261206_layout'
assert not backup.exists()
backup.mkdir(parents=True)
source=old/data/'occurrences_full_coverage.csv'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source_hash=digest(source)
roots=[root/x for x in ('src','scripts','research','config','models/active/experiments','data/runtime/research')]
paths=list(root.glob('*.md'))+[root/'app.py']+[p for r in roots for p in r.rglob('*') if p.is_file() and p.suffix in ('.py','.md','.json','.yaml','.yml','.toml') and p.stat().st_size<3000000 and backup not in p.parents]
repl=[]
for name in (audit,data):
    repl.extend([(f'data/runtime/research/{name}',f'research/{name}'),(f'data\\runtime\\research\\{name}',f'research\\{name}'),(f'data\\\\runtime\\\\research\\\\{name}',f'research\\\\{name}'),(f"'data', 'runtime', 'research', '{name}'",f"'research', '{name}'")])
for n in scripts: repl.append(('scripts/'+n,'research/'+audit+'/scripts/'+n))
for n in docs: repl.append((n,'research/'+audit+'/docs/'+n))
edits=[]
for p in paths:
    if p.name=='app_before_adaptive_local.py' or 'backups' in p.parts or p.name=='report.json': continue
    raw=p.read_bytes()
    try: text=raw.decode('utf-8-sig')
    except UnicodeDecodeError: continue
    updated=text
    for a,b in repl: updated=updated.replace(a,b)
    if updated!=text:
        if p.suffix=='.py':ast.parse(updated)
        if p.suffix=='.json':json.loads(updated)
        edits.append((p,raw,(b'\xef\xbb\xbf' if raw.startswith(b'\xef\xbb\xbf') else b'')+updated.encode('utf-8')))
for p,raw,updated in edits:
    q=backup/p.relative_to(root);q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(raw)
completed=[]
try:
    for p,raw,updated in edits:p.write_bytes(updated)
    for a,b in moves:
        b.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(a),str(b));completed.append((a,b))
    assert digest(new/data/'occurrences_full_coverage.csv')==source_hash
    sys.path.insert(0,str(root))
    from src.core.adaptive_hybrid_runtime import predict
    r=predict()
    assert len(r['rankings']['1'])==len(r['rankings']['2'])==121
    print('MIGRATION_RUNTIME_OK',r['horizons'],flush=True)
except Exception:
    for a,b in reversed(completed):shutil.move(str(b),str(a))
    for p,raw,_ in edits:p.write_bytes(raw)
    raise
record={'moves':[[str(a.relative_to(root)),str(b.relative_to(root))] for a,b in moves],'updated_references':[str(p.relative_to(root)) for p,_,_ in edits],'source_sha256':source_hash,'validation':'121 nodes each horizon'}
(new/audit/'layout_migration.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps(record),flush=True)

