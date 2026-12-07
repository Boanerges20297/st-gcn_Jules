import sys,json
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()))
from scripts import merge_new_data as m
from src.core.occurrence_integrity import collect_mysql_ids
import pandas as pd
source=Path(m.OFFICIAL_CSV)
before=m.sha(source)
old=pd.read_csv(source,usecols=['id'],dtype={'id':str})
ids=collect_mysql_ids(old.id)
batch=m.robust_load_any('data/raw/dados_status.json')
n=sum(m.normalize_mysql_id(x) not in ids for x in batch.id)
print('BATCH_IDENTITIES',len(batch),'NOT_COMMITTED',n,flush=True)
# No MySQL calls or mutations: exercise the no-op route with the existing committed subset.
assert n<len(batch)
with patch.object(m,'robust_load_any',return_value=batch.loc[batch.id.map(m.normalize_mysql_id).isin(ids)].copy()),patch.object(m,'rebuild_research') as rebuild:
    m.merge('already-committed-test')
    rebuild.assert_called_once_with()
assert m.sha(source)==before
with patch.object(m.subprocess,'run') as run:
    m.rebuild_research()
    run.assert_called_once_with([sys.executable,'src\\core\\data_processing.py'],check=True)
print('MERGE_NOOP_TEST_OK',flush=True)

