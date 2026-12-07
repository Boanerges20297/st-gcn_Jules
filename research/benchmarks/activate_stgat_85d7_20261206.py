"""Activate only the technically verified local research candidate."""
import json,shutil,sys
from pathlib import Path
root=Path.cwd();sys.path.insert(0,str(root))
from src.core.stgat_85d7_runtime import ACTIVE,manifest,sha
bench=root/'research/benchmarks/stgat_temporal_refinement_20261206'
stage=bench/'candidate_85d7'
cfg=manifest(stage)
v=json.loads((stage/'validation.json').read_text())
assert v['status']=='technical_replay_parity' and len(v['ensemble'])==7
cfg['status']='active_local_research'
cfg['validation_sha256']=sha(stage/'validation.json')
assert not (root/'models/active/experiments/adaptive_121_w14_h2').exists()
tmp=ACTIVE.with_name(ACTIVE.name+'_staging')
if not ACTIVE.exists():
    assert not tmp.exists()
    shutil.copytree(stage,tmp)
    (tmp/'manifest.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    manifest(tmp)
    tmp.rename(ACTIVE)
else:
    assert manifest(ACTIVE)==cfg
assert sha(ACTIVE/'validation.json')==cfg['validation_sha256']
backup=bench/'pre_cutover';backup.mkdir(exist_ok=True)
app=root/'app.py'
old=app.read_text(encoding='utf-8-sig')
new=old
start=new.index('from src.core.adaptive_hybrid_web import blueprint as _adaptive_blueprint')
end=new.index("@app.get('/memoria')",start)
replacement="""from src.core.stgat_85d7_web import blueprint as _stgat_blueprint, page as _stgat_page, local_request as _stgat_local_request
app.register_blueprint(_stgat_blueprint)

@app.before_request
def research_contract_guard():
    if not _stgat_local_request():
        return jsonify(error='Pesquisa somente local'), 403
    allowed={'index','project_memory','static','stgat_85d7.page','stgat_85d7.api','stgat_85d7.replay_api'}
    if request.endpoint is not None and request.endpoint not in allowed:
        return jsonify(error='Contrato anterior arquivado. Interface ainda nao migrada.',research_dashboard='/research/stgat-85d7'),410

@app.route('/')
def index():
    return _stgat_page()


"""
new=new[:start]+replacement+new[end:]
a=new.index('    memory = _update_project_memory()',new.index("def project_memory():"))
b=new.index("    return render_template('project_memory.html', query=query, records=results)\n",a)
new=new[:a]+new[b:]
assert new.count('    load_data_and_models()\n')==1
new=new.replace('    load_data_and_models()\n','    # Research mode: do not start legacy models, warmup or export jobs.\n')
assert "app.run(host='0.0.0.0'" in new
new=new.replace("app.run(host='0.0.0.0'","app.run(host='127.0.0.1'")
compile(new,str(app),'exec')
if not (backup/'app.py').exists():shutil.copy2(app,backup/'app.py')
app.write_text(new,encoding='utf-8')
m=root/'config/project_memory.json'
if not (backup/'project_memory.json').exists():shutil.copy2(m,backup/'project_memory.json')
records=json.loads(m.read_text(encoding='utf-8-sig'))
records=[r for r in records if r.get('id')!='stgat-85d7-2026-12-06']
records.append(dict(id='stgat-85d7-2026-12-06',title='ST-GAT + RL: 85 dias, sete horizontes',date='2026-12-06',status='Ativo para pesquisa local; validacao tecnica',tags=['ST-GAT','RL','CVLI','85 dias','7 dias'],decision='Substituir o hibrido anterior por tres redes ST-GAT de capacidade controlada, com feedback RL causal por horizonte exato e painel de pesquisa agregado.',evidence='420 avaliacoes; replay reproduziu as tres sementes. Ensemble historico: 51,06% ST-GAT; 52,13% ST-GAT + RL, media K10/K20.',limits='Selecao retrospectiva da janela de 85 dias; ajuste favoreceu 45 dias. Apenas 47 registros no periodo de avaliacao reutilizado. Sem validacao independente, sem alimentacao ao vivo, sem calibracao de criticidade.'))
m.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
t=root/'templates/project_memory.html'
if not (backup/'project_memory.html').exists():shutil.copy2(t,backup/'project_memory.html')
text=t.read_text(encoding='utf-8-sig')
assert '{% if record.id %}' in text
t.write_text(text.replace('{% if record.id %}',"{% if record.id == 'criticality-2026-12-06' and record.windows is defined %}"),encoding='utf-8')
p=root/'templates/stgat_85d7_research.html'
text=p.read_text(encoding='utf-8-sig')
p.write_text(text.replace('<a href="/">Painel principal</a>','<a href="/">Painel principal</a><a href="/memoria">Mem├│ria do projeto</a>'),encoding='utf-8')
with (bench/'MIGRATION.md').open('a',encoding='utf-8') as f:
    f.write('\nTechnical replay parity verified for all three original seeds; new ensemble 51.06% base / 52.13% RL. Candidate activated as local research. Old routes return explicit 410, rather than silently relabeling legacy data; main starts without old orchestrator. Backup: pre_cutover. New dashboard reports aggregate historical validation; old territorial maps, explanations, exports and criticality views remain retired pending a new compatible contract. Daily data ingestion and independent prospective validation remain pending.\n')
print('ACTIVATED_LOCAL',ACTIVE.relative_to(root))

