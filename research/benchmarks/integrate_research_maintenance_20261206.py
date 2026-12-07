from pathlib import Path
import shutil
root=Path.cwd();out=root/'research/benchmarks/stgat_temporal_refinement_20261206'
backup=out/'pre_maintenance';backup.mkdir(exist_ok=True)
p=root/'src/core/research_api_v1.py'
if not (backup/p.name).exists():shutil.copy2(p,backup/p.name)
s=p.read_text(encoding='utf-8-sig')
s=s.replace("'research_contract.explanation'}","'research_contract.explanation','research_contract.source_audit','research_contract.feedback'}")
s+="""
@blueprint.get('/source-audit')
def source_audit():
    try:
        cfg=status()
        path=ROOT/'research/benchmarks/stgat_temporal_refinement_20261206/source_audit.json'
        d=json.loads(path.read_text(encoding='utf-8'))
        d['source_changed_since_audit']=sha(ROOT/d['source'])!=d['source_sha256']
        if d['certified_through']!=cfg['observed_through']:
            d['status']='audit_outdated'
        return jsonify(envelope(d))
    except Exception as e:return error(503,str(e))

@blueprint.get('/feedback')
def feedback():
    try:
        cfg=status()
        path=ROOT/'research/benchmarks/stgat_temporal_refinement_20261206/feedback_history.json'
        d=json.loads(path.read_text(encoding='utf-8'))
        if d['manifest_sha256']!=sha(ACTIVE/'manifest.json'):
            return error(503,'Feedback report outdated; run historical maintenance.')
        return jsonify(envelope(d))
    except Exception as e:return error(503,str(e))
"""
compile(s,str(p),'exec');p.write_text(s,encoding='utf-8')
p=root/'templates/stgat_85d7_research.html'
if not (backup/p.name).exists():shutil.copy2(p,backup/p.name)
s=p.read_text(encoding='utf-8-sig')
section="""<section><h2>Atualiza&ccedil;&atilde;o dos dados e feedback</h2><p id="audit-status" role="status">Carregando auditoria...</p><p id="feedback-status" role="status">Carregando feedback...</p><div class="scroll"><table id="feedback-table" hidden><thead><tr><th>Horizonte</th><th>Emiss&otilde;es maduras</th><th>Pendentes</th><th>Captura ST-GAT</th><th>Captura RL</th></tr></thead><tbody></tbody></table></div><p class="muted">Reprodu&ccedil;&atilde;o hist&oacute;rica; as emiss&otilde;es n&atilde;o representam previs&otilde;es prospectivamente registradas.</p><nav><a href="/api/research/v1/source-audit">Auditoria JSON</a><a href="/api/research/v1/feedback">Feedback JSON</a></nav></section>
"""
assert s.count('<section><h2>Arquitetura')==1
s=s.replace('<section><h2>Arquitetura',section+'<section><h2>Arquitetura')
js="""
async function maintenance(){
 try{const d=await get('source-audit');$('audit-status').textContent='Fonte local: '+d.source_records+' registros | '+d.new_records+' posteriores ao corte | '+(d.source_changed_since_audit?'Fonte alterada apos auditoria':d.certified_counts_match?'Historico conciliado':'Divergencia historica')+' | Estado: '+d.status;}catch(e){$('audit-status').textContent='Falha: '+e.message}
 try{const d=await get('feedback'),t=$('feedback-table'),b=t.tBodies[0];b.replaceChildren();for(const h of d.rows){const row=b.insertRow();for(const v of ['D+'+h.lead,h.mature_issuances,h.unmatured_issuances,(h.base.objective*100).toFixed(2)+'%',(h.rl.objective*100).toFixed(2)+'%'])row.insertCell().textContent=v}t.hidden=false;$('feedback-status').textContent='Feedback historico processado ate '+d.observed_through;}catch(e){$('feedback-status').textContent='Falha: '+e.message}
}
maintenance();
"""
assert '</script>' in s
s=s.replace('</script>',js+'</script>')
p.write_text(s,encoding='utf-8')
print('MAINTENANCE_API_REGISTERED')

