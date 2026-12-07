import json,pandas as pd
from pathlib import Path
p=Path('data/raw/dados_status.json')
obj=json.loads(p.read_text(encoding='utf-8-sig'))
for table in obj if isinstance(obj,list) else [obj]:
    if not isinstance(table,dict) or not isinstance(table.get('data'),list):continue
    d=pd.DataFrame(table['data'])
    if 'data' not in d:continue
    dates=pd.to_datetime(d['data'],errors='coerce').dt.normalize()
    print('MYSQL_BATCH',len(d),'latest_any',dates.max(),'columns',list(d.columns))
    if {'cidade','tipo'}.issubset(d.columns):
        mask=d.cidade.astype(str).str.strip().str.upper().eq('FORTALEZA')&d.tipo.astype(str).str.strip().str.lower().eq('cvli')
        print('MYSQL_BATCH_FORTALEZA_CVLI',int(mask.sum()),'latest',dates[mask].max(),'december',dates[mask & (dates>='2026-12-01')].value_counts().sort_index().to_dict())
d=pd.read_csv('data/raw/dados_status_ocorrencias_gerais_ENRIQUECIDO.csv',usecols=['data','tipo','cidade'],low_memory=False)
dates=pd.to_datetime(d.data,errors='coerce').dt.normalize()
for label,mask in [('all',dates.notna()),('cvli',d.tipo.str.lower().eq('cvli')),('fortaleza',d.cidade.str.upper().eq('FORTALEZA'))]:
    print('ENRICHED',label,'latest',dates[mask].max(),'december',dates[mask & (dates>='2026-12-01')].value_counts().sort_index().to_dict())

