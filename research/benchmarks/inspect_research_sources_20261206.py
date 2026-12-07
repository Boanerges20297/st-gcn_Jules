from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import pandas as pd
from src.core.fortaleza_bairros import canonicalize_fortaleza_bairro,official_fortaleza_name_set
from src.core.occurrence_integrity import split_mysql_ids,InvalidOccurrenceId
cols=['id','data','tipo','cidade','bairro','database','qtd_mortes']
names=official_fortaleza_name_set()
for f in ['research/all_official_training/occurrences_full_coverage.csv','data/raw/dados_status_ocorrencias_gerais_ENRIQUECIDO.csv']:
    d=pd.read_csv(f,usecols=cols,dtype={'id':str},low_memory=False)
    d=d[(d.tipo.str.lower()=='cvli')&(d.cidade.str.upper()=='FORTALEZA')].copy()
    d['day']=pd.to_datetime(d.data,errors='coerce').dt.normalize()
    d['node']=d.bairro.map(lambda x:canonicalize_fortaleza_bairro(x,names))
    print('SOURCE',f,'N',len(d),'min',d.day.min(),'max',d.day.max(),'invalid_days',d.day.isna().sum(),'unmapped',d.node.isna().sum(),flush=True)
    print('DECEMBER',d[d.day>='2026-12-01'].groupby('day').size().to_dict())
    print('PRIOR',len(d[d.day<='2026-11-30']),'DUP_IDS',int(d.id.duplicated().sum()),'DATABASE_COUNTS',d.database.value_counts(dropna=False).to_dict())
    print('MULTI_DEATH_ROWS',int((pd.to_numeric(d.qtd_mortes,errors='coerce')>1).sum()),flush=True)

