import hashlib,json,shutil
from pathlib import Path
root=Path.cwd()
old=root/'models/active/experiments/adaptive_121_w14_h2'
archive=root/'models/archive/experiments/adaptive_121_w14_h2_20261206'
rec=json.loads((archive/'ARCHIVE.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,digest in rec['files'].items():assert sha(archive/name)==digest,name
if old.exists():
    assert {p.name for p in old.iterdir()}=={n for n in rec['files'] if '/' not in n}
    for p in old.iterdir():assert p.is_file() and sha(p)==rec['files'][p.name]
    shutil.rmtree(old)
rec['active_copy_retained_until_validated_cutover']=False
rec['status']='retired_archived'
(archive/'ARCHIVE.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
(root/'research/benchmarks/stgat_temporal_refinement_20261206/MIGRATION.md').write_text('# Migration 2026-12-06\n\nRetired old 14-day hybrid from active storage after full archive checksum verification. Replacement: ST-GAT, 121 nodes, 85-day history, seven exact daily leads, causal RL. Local research only. Existing 2026 results are exploratory; not independent validation. Old risk thresholds and cumulative horizons are not transferable.\n',encoding='utf-8')
assert not old.exists()
print('OLD_RETIRED_VERIFIED')

