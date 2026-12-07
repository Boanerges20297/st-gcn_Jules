from pathlib import Path
p=Path('src/core/research_api_v1.py')
s=p.read_text(encoding='utf-8-sig')
s=s.replace("from src.core.stgat_85d7_runtime import ROOT","from src.core.stgat_85d7_runtime import ROOT\nfrom src.core.research_views import history_data,coverage_data,explanation_data")
s=s.replace("'research_contract.snapshot'}","'research_contract.snapshot','research_contract.history','research_contract.coverage','research_contract.explanation'}")
s+="""
@blueprint.get('/history')
def history():
    try:return jsonify(envelope(history_data(request.args.get('year'))))
    except ValueError as e:return error(422,str(e))
    except Exception as e:return error(503,str(e))
@blueprint.get('/coverage')
def coverage():
    try:return jsonify(envelope(coverage_data()))
    except Exception as e:return error(503,str(e))
@blueprint.get('/explanation')
def explanation():
    try:return jsonify(envelope(explanation_data()))
    except Exception as e:return error(503,str(e))
"""
compile(s,str(p),'exec')
p.write_text(s,encoding='utf-8')
print('RESEARCH_VIEWS_REGISTERED')

