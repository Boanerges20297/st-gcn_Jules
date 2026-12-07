import ast, hashlib, json, subprocess, sys
from pathlib import Path
root=Path.cwd()
bench=root/'research/benchmarks/stgat_temporal_refinement_20261206'
report_dir=bench/'recovery_original_application'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
prior=json.loads((report_dir/'RESTORE_REPORT.json').read_text(encoding='utf-8'))
files=[]
for r in prior['restored']:
    p=root/r['path'];backup=root/r['restored_from']
    assert sha(p)==sha(backup)==r['sha256'],r['path']
    if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8-sig'))
    files.append(dict(path=r['path'],matches_pre_intervention=True,sha256=sha(p)))
# The merge is also the tracked pre-experiment version.
assert not subprocess.check_output(['git','diff','--','scripts/merge_new_data.py'],cwd=root)
merge=(root/'scripts/merge_new_data.py').read_text(encoding='utf-8-sig')
processor=(root/'src/core/data_processing.py').read_text(encoding='utf-8-sig')
app=(root/'app.py').read_text(encoding='utf-8-sig')
assert 'sync_data_merge_artifacts()' in merge
assert 'incremental_update_streets_cache(df_new)' in merge
assert 'perform_validation_log(df_combined, window_days=14)' in merge
assert 'process_ism_data(' in processor
assert "render_template('index.html'" in app
assert 'research_contract_guard' not in app
assert 'adaptive_hybrid_web' not in app
paths=['templates/index.html','templates/connections.html','src/hostinger_sync.py','src/core/orchestrator.py','data/raw/dados_status_ocorrencias_gerais_ENRIQUECIDO.csv','data/processed/processed_fortaleza.pkl','data/processed/processed_rmf.pkl','data/processed/processed_interior.pkl']
for x in paths:assert (root/x).is_file(),x
# Existing working-tree template and engine differences are not reset.
tests=['tests/test_data_processing_integrity.py','tests/test_occurrence_integrity.py','tests/test_fortaleza_bairros.py','tests/test_hostinger_sync.py']
p=subprocess.run([sys.executable,'-m','pytest','-q',*tests],cwd=root,capture_output=True,text=True)
print(p.stdout,flush=True)
if p.returncode:print(p.stderr,flush=True);raise SystemExit(p.returncode)
result=dict(status='source_and_integrity_verified',restored_files=files,dependencies_present=paths,tests=p.stdout.strip(),git_merge_matches_head=True,existing_uncommitted_changes_preserved=True,operational_startup_not_executed=True,external_sync_not_executed=True)
(report_dir/'PIPELINE_VERIFICATION.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('ORIGINAL_PIPELINE_SOURCE_OK',flush=True)

