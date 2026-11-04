import csv, pathlib, collections, hashlib, zipfile
root=pathlib.Path.home()/'Desktop'/'Projetos'/'Report Preview'
src=root/'data'/'raw'/'dados_status_ocorrencias_gerais_ENRIQUECIDO.csv'
dst=root/'outputs'/'dataset_fortaleza_completo_sem_origem.csv'
# Remove identifiers/source attributes, free text and exact geolocation to avoid exposing institutions or individuals.
drop={'tipo','agencia','database','name','comment','id','id_evento','editar','excluir','version','consolidado','latitude','longitude','area_faccao','ais','ais_original','regiao_risp'}
with src.open(encoding='utf-8-sig',newline='') as f:
 reader=csv.DictReader(f)
 fields=[k for k in reader.fieldnames if k not in drop]
 rows=[r for r in reader if (r.get('cidade') or '').strip().casefold()=='fortaleza']
names=sorted({(r.get('bairro') or '').strip() for r in rows if (r.get('bairro') or '').strip()})
mapa={n:f'Bairro_{i+1}' for i,n in enumerate(names)}
with dst.open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for r in rows:
  r['bairro']=mapa.get((r.get('bairro') or '').strip(),'Bairro_Nao_Informado')
  w.writerow({k:r.get(k,'') for k in fields})
zip_path=dst.with_suffix('.zip')
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:z.write(dst,dst.name)
with dst.open(encoding='utf-8-sig',newline='') as f:
 rd=csv.DictReader(f)
 print('COLUNAS',','.join(rd.fieldnames))
 print('AMOSTRA_NATURE',collections.Counter(r.get('nature','') for _,r in zip(range(10000),rd)).most_common(8))
print('REGISTROS',len(rows),'BAIRROS',len(names),'CSV_BYTES',dst.stat().st_size,'ZIP_BYTES',zip_path.stat().st_size,'SHA256',hashlib.sha256(dst.read_bytes()).hexdigest())
