"""Research-only application. No legacy model or background job imports."""
import json,os,unicodedata
from pathlib import Path
from flask import Flask,jsonify,render_template,request
from src.core.stgat_85d7_web import blueprint as stgat_blueprint,page as stgat_page,local_request
from src.core.research_api_v1 import blueprint as research_blueprint,PUBLIC_ENDPOINTS

ROOT=Path(__file__).resolve().parent
app=Flask(__name__)
app.register_blueprint(stgat_blueprint)
app.register_blueprint(research_blueprint)

@app.before_request
def local_only():
    if not local_request():
        return jsonify(error='Pesquisa somente local'),403

@app.get('/')
def index():
    return stgat_page()

def normalize(text):
    return unicodedata.normalize('NFKD',str(text)).encode('ascii','ignore').decode().lower()

@app.get('/memoria')
def project_memory():
    query=request.args.get('q','')[:160]
    try:
        records=json.loads((ROOT/'config/project_memory.json').read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):
        return render_template('project_memory.html',query=query,records=[],unavailable=True),503
    terms=normalize(query).split()
    records=[r for r in records if all(t in normalize(json.dumps(r,ensure_ascii=False)) for t in terms)]
    return render_template('project_memory.html',query=query,records=sorted(records,key=lambda r:r['date'],reverse=True))

def retired(**kwargs):
    return jsonify(schema_version='1.0',error='Contrato anterior arquivado; nao representa o modelo atual.',code='legacy_contract_retired',catalog='/api/research/v1/catalog',research_dashboard='/research/stgat-85d7'),410

# Keep legacy path/method compatibility as explicit tombstones, not executable legacy code.
legacy=json.loads((ROOT/'config/research_retired_routes.json').read_text(encoding='utf-8'))
for i,row in enumerate(legacy):
    app.add_url_rule(row['path'],endpoint='retired_'+str(i),view_func=retired,methods=row['methods'])

if __name__=='__main__':
    app.run(host='127.0.0.1',port=int(os.getenv('APP_PORT',os.getenv('PORT','5050'))),debug=False,use_reloader=False)

