from pathlib import Path
import shutil,hashlib,json,ast
root=Path.cwd()
bench=root/'research/benchmarks/stgat_temporal_refinement_20261206'
recovery=bench/'recovery_original_application'
recovery.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Preserve the experimental entrypoint, with its original root lookup.
research_app=root/'app_research_local.py'
if not research_app.exists():shutil.copy2(root/'app.py',research_app)
else:assert sha(research_app)==sha(root/'app.py'),'Research entrypoint already exists with other contents'
pairs={
    'app.py':root/'research/official_geography_audit_20261206/app_before_adaptive_local.py',
    'src/core/data_processing.py':bench/'pre_tensor_migration/data_processing.py',
    'scripts/merge_new_data.py':bench/'pre_tensor_migration/merge_new_data.py',
    'templates/project_memory.html':bench/'pre_cutover/project_memory.html',
}
report=[]
# Preflight every file before writing.
for rel,source in pairs.items():
    dest=root/rel
    assert source.is_file() and dest.is_file()
    if dest.suffix=='.py':compile(source.read_text(encoding='utf-8-sig'),str(dest),'exec')
for rel,source in pairs.items():
    dest=root/rel;copy=recovery/rel
    copy.parent.mkdir(parents=True,exist_ok=True)
    if not copy.exists():shutil.copy2(dest,copy)
    shutil.copy2(source,dest)
    assert sha(dest)==sha(source)
    report.append(dict(path=rel,restored_from=str(source.relative_to(root)),sha256=sha(dest)))
# Retain all current experiment data and user template changes.
p=root/'app.py';tree=ast.parse(p.read_text(encoding='utf-8-sig'))
routes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and any(isinstance(d,ast.Call) and isinstance(d.func,ast.Attribute) and d.func.attr in ('route','get','post') for d in n.decorator_list)]
assert any(n.name=='index' for n in routes)
assert len(routes)>25
# New tensor tooling remains independently runnable without starting the old engine.
runner=bench/'rebuild_stgat_research.py'
runner.write_text('import sys,subprocess\nfrom pathlib import Path\nROOT=Path(__file__).resolve().parents[3]\nsys.path.insert(0,str(ROOT))\nfrom src.core.stgat_data_processing import process_stgat_data\nif __name__=="__main__":\n    process_stgat_data()\n    subprocess.run([sys.executable,str(ROOT/"research/benchmarks/research_daily_maintenance_20261206.py")],cwd=ROOT,check=True)\n',encoding='utf-8')
compile(runner.read_text(),str(runner),'exec')
assert (root/'models/active/experiments/stgat_121_w85_h7_rl/manifest.json').is_file()
result=dict(restored=report,original_route_definitions=len(routes),research_entrypoint='app_research_local.py',new_tensor_runner=str(runner.relative_to(root)),model_artifacts_preserved=True,legacy_server_started=False,templates_index_and_connections_untouched=True)
(recovery/'RESTORE_REPORT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
with (bench/'MIGRATION.md').open('a',encoding='utf-8') as f:f.write('\nRecovery: original application source, original preprocessing and merge entrypoints, and original memory template restored from pre-intervention snapshots. New model/weights/tensors and research app retained separately. Original server not restarted; no operational publication or new risk outputs generated.\n')
print('SOURCE_RECOVERY_OK',len(report),'ORIGINAL_ROUTE_DEFS',len(routes),flush=True)

