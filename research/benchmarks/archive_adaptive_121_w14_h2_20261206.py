"""Archive prior experimental model without disrupting the current dashboard."""
import hashlib,json,shutil
from pathlib import Path
root=Path.cwd()
src=root/'models/active/experiments/adaptive_121_w14_h2'
dst=root/'models/archive/experiments/adaptive_121_w14_h2_20261206'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((src/'manifest.json').read_text(encoding='utf-8-sig'))
for name,digest in manifest['artifacts'].items():
    assert sha(src/name)==digest, 'Source artifact mismatch: '+name
assert sha(root/manifest['source'])==manifest['source_sha256'], 'Source dataset mismatch'
dst.mkdir(parents=True,exist_ok=True)
files={}
for p in src.iterdir():
    if p.is_file():
        q=dst/p.name
        if q.exists():
            assert sha(q)==sha(p),'Archive conflict: '+p.name
        else:
            shutil.copy2(p,q)
        assert sha(q)==sha(p)
        files[p.name]=sha(q)
code=['src/core/adaptive_hybrid_121.py','src/core/adaptive_hybrid_runtime.py','src/core/adaptive_hybrid_web.py','templates/adaptive_hybrid_research.html']
for name in code:
    p=root/name
    q=dst/'code'/name
    q.parent.mkdir(parents=True,exist_ok=True)
    if q.exists():
        assert sha(q)==sha(p),'Archive code conflict: '+name
    else:
        shutil.copy2(p,q)
    assert sha(q)==sha(p)
    files['code/'+name]=sha(q)
record=dict(model='adaptive_121_w14_h2',archived_on='2026-12-06',status='archived_snapshot',active_copy_retained_until_validated_cutover=True,source_dataset=manifest['source'],source_sha256=manifest['source_sha256'],files=files)
(dst/'ARCHIVE.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
(dst/'README.md').write_text('# Archived experimental model\n\nPoisson + ST-GAT, 121 neighborhoods, 14-day input, 1/2-day cumulative horizons. Original manifest and artifact hashes preserved. Source dataset remains in its original project location and hash was verified. Code snapshots are for reproducibility, not a new runtime. The active copy is retained until the replacement has passed its tests. No deployment or deletion.\n',encoding='utf-8')
for name,digest in files.items():
    assert sha(dst/name)==digest
print('ARCHIVE_VERIFIED',dst.relative_to(root),len(files),sum((dst/n).stat().st_size for n in files))

