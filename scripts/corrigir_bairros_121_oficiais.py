import csv,os,re,unicodedata,collections,pathlib,hashlib,json
from shapely import wkt
from shapely.geometry import Point
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
root=pathlib.Path.home()/'Desktop'/'Projetos'/'Report Preview'
original=root/'data'/'raw'/'dados_status_ocorrencias_gerais_ENRIQUECIDO.csv'
previous=root/'outputs'/'dataset_Cidade_A_sem_coordenadas_sem_AIS_sem_vitima_faccao_version.csv'
out=root/'outputs'/'dataset_Cidade_A_bairros_corrigidos_sem_instituicoes.xlsx'
reference=pathlib.Path(os.environ['TEMP'])/'bairros_oficiais.csv'
def norm(s):
 return re.sub(r'[^A-Z0-9]+',' ',''.join(c for c in unicodedata.normalize('NFKD',(s or '').upper()) if not unicodedata.combining(c))).strip()
with reference.open(encoding='utf-8-sig',newline='') as f:
 official=list(csv.DictReader(f))
assert len(official)==121
names=sorted({norm(r['Nome']) for r in official})
assert len(names)==121
byname={norm(r['Nome']):r for r in official}
alias={
 'CIRSTO REDENTOR':'CRISTO REDENTOR',
 'JANGURURSSU':'JANGURUSSU',
 'PRAIA DO FURUTO II':'PRAIA DO FUTURO II',
 'VILA PERY':'VILA PERI',
 'VILA ELLERY':'ELLERY',
 'SAO JOAO DO TAUAPE':'TAUAPE',
 'CASTELAO':'BOA VISTA CASTELAO',
 'BOA VISTA':'BOA VISTA CASTELAO',
}
# Some informal names and localities are not uniquely mapped; use official polygons
# only if the original record carries valid coordinates within a municipal polygon.
polygons=[]
for r in official:
 try: polygons.append((norm(r['Nome']),wkt.loads(r['The_geom'])))
 except Exception as exc:raise RuntimeError('Invalid municipal polygon') from exc
counts=collections.Counter();unmatched=collections.Counter();codes={name:f'Bairro_{i+1}' for i,name in enumerate(names)}
wb=Workbook(write_only=True);ws=wb.create_sheet('Ocorrencias')
fields=['arma','bairro','cidade','data','hora','tipo_evento','dia_semana','eh_feriado','clima','precipitacao_mm','qtd_mortes']
cells=[]
for col in fields:
 cell=__import__('openpyxl').cell.WriteOnlyCell(ws,value=col)
 cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='163A5F')
 cells.append(cell)
ws.append(cells)
ws.freeze_panes='A2'
ws.auto_filter.ref='A1:K101715'
for i,col in enumerate(fields,1):ws.column_dimensions[get_column_letter(i)].width=min(32,max(16,len(col)+3))
n=0
with original.open(encoding='utf-8-sig',newline='') as f:
 for r in csv.DictReader(f):
  if norm(r.get('cidade'))!='FORTALEZA':continue
  key=norm(r.get('bairro')); key=alias.get(key,key)
  if key in byname:
   label=codes[key];counts['official_or_alias']+=1
  else:
   label='Bairro_Nao_Identificado'
   try:
    lat=float(r.get('latitude') or 'nan');lon=float(r.get('longitude') or 'nan')
    if -4.5<lat<-3.2 and -39.2<lon<-37.8:
     point=Point(lon,lat)
     matched=[name for name,poly in polygons if poly.covers(point)]
     if len(matched)==1:
      label=codes[matched[0]];counts['geospatial']+=1
   except (ValueError,TypeError):pass
   if label=='Bairro_Nao_Identificado':
    unmatched[norm(r.get('bairro'))]+=1;counts['unresolved']+=1
  vals=[r.get(k,'') for k in fields]
  vals[1]=label;vals[2]='Cidade_A'
  ws.append(vals);n+=1
wb.save(out)
check=load_workbook(out,read_only=True)
sheet=check.active
head=next(sheet.values)
assert list(head)==fields
assert sum(1 for _ in sheet.values)==n+1
assert n==101714
print(json.dumps({'rows':n,'official_neighborhoods':len(names),'distinct_labels_used':len(set(codes.values())),'counts':dict(counts),'unresolved_source_values':unmatched.most_common(35),'xlsx_bytes':out.stat().st_size,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'output':str(out)},ensure_ascii=False))
