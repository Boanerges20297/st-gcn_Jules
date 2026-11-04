import csv,pathlib,zipfile,hashlib
root=pathlib.Path.home()/'Desktop'/'Projetos'/'Report Preview'
src=root/'data'/'raw'/'dados_status_ocorrencias_gerais_ENRIQUECIDO.csv'
dst=root/'outputs'/'dataset_fortaleza_apenas_bairros_tipo.csv'
with src.open(encoding='utf-8-sig',newline='') as f:
 reader=csv.DictReader(f)
 fields=[x for x in reader.fieldnames if x!='tipo']
 rows=[r for r in reader if (r.get('cidade') or '').strip().casefold()=='fortaleza']
bairros=sorted({(r.get('bairro') or '').strip() for r in rows if (r.get('bairro') or '').strip()})
mapa={b:f'Bairro_{i+1}' for i,b in enumerate(bairros)}
with dst.open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for r in rows:
  r['bairro']=mapa.get((r.get('bairro') or '').strip(),'Bairro_Nao_Informado')
  w.writerow({k:r[k] for k in fields})
z=dst.with_suffix('.zip')
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as f:f.write(dst,dst.name)
with dst.open(encoding='utf-8-sig',newline='') as f:
 rr=csv.DictReader(f)
 assert rr.fieldnames==fields
 assert sum(1 for _ in rr)==len(rows)
print('REGISTROS',len(rows),'BAIRROS',len(bairros),'COLUNAS',len(fields),'CSV_BYTES',dst.stat().st_size,'ZIP_BYTES',z.stat().st_size,'SHA256',hashlib.sha256(dst.read_bytes()).hexdigest())
