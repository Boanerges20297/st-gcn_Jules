import csv, os, re, collections, hashlib, json, zipfile
from pathlib import Path
root=Path.home()/'Desktop'/'Projetos'/'Report Preview'
src=root/'data'/'raw'/'dados_status_ocorrencias_gerais_ENRIQUECIDO.csv'
out=root/'outputs'/'dataset_fortaleza_pseudonimizado.csv'
fields=['data','hora_periodo','bairro','cidade','idade_faixa','sexo','arma','dia_semana','eh_feriado','clima','precipitacao_mm','qtd_mortes']
def norm(v):
 return (v or '').strip().upper()
def period(h):
 try:
  n=int(h.strip().split(':')[0]); return ('madrugada','manha','tarde','noite')[n//6] if 0<=n<=23 else ''
 except: return ''
def faixa(v):
 try:
  n=int(float(v)); return str((n//10)*10)+'-'+str((n//10)*10+9) if 0<=n<=109 else ''
 except: return ''
with open(src,encoding='utf-8-sig',newline='') as f:
 rows=[r for r in csv.DictReader(f) if norm(r.get('cidade'))=='FORTALEZA']
bairros=sorted(set(norm(r.get('bairro')) for r in rows if norm(r.get('bairro'))))
mapping={b:'Bairro_'+str(i+1) for i,b in enumerate(bairros)}
with open(out,'w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
 for r in rows:
  w.writerow({'data':r.get('data',''),'hora_periodo':period(r.get('hora','')),'bairro':mapping.get(norm(r.get('bairro')),'Bairro_Nao_Informado'),'cidade':'Fortaleza','idade_faixa':faixa(r.get('idade','')),'sexo':r.get('sexo',''),'arma':r.get('arma',''),'dia_semana':r.get('dia_semana',''),'eh_feriado':r.get('eh_feriado',''),'clima':r.get('clima',''),'precipitacao_mm':r.get('precipitacao_mm',''),'qtd_mortes':r.get('qtd_mortes','')})
zip_path=out.with_suffix('.zip')
with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:z.write(out,out.name)
print(json.dumps({'rows':len(rows),'bairros':len(mapping),'csv_bytes':out.stat().st_size,'zip_bytes':zip_path.stat().st_size,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'file':str(out)},ensure_ascii=False))
