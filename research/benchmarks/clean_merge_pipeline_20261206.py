from pathlib import Path
import shutil
p=Path('scripts/merge_new_data.py')
out=Path('research/benchmarks/stgat_temporal_refinement_20261206')
backup=out/'pre_merge_cleanup';backup.mkdir(exist_ok=True)
if not (backup/p.name).exists():shutil.copy2(p,backup/p.name)
s=p.read_text(encoding='utf-8-sig')
a=s.index('try:\n    from src.hostinger_sync import HostingerSyncManager')
b=s.index('# Importa',a)
s=s[:a]+s[b:]
a=s.index('def merge(new_data_path):')
s=s[:a]+'''def rebuild_research():
    """Local research refresh, including tensors and mature feedback."""
    dp_path = os.path.join('src', 'core', 'data_processing.py')
    print("Executando data_processing.py (ST-GAT + RL)...", flush=True)
    subprocess.run([sys.executable, dp_path], check=True)


'''+s[a:]
a='        print("[OK] Nenhum ID MySQL novo: CSV preservado sem regravacao.")\n        return'
assert s.count(a)==1
s=s.replace(a,'        print("[OK] Nenhum ID MySQL novo: CSV preservado sem regravacao.")\n        rebuild_research()\n        return')
a=s.index('    # Cache de ruas usa somente novos registros')
b=s.index('if __name__ == "__main__":',a)
s=s[:a]+'''    # The local research pipeline replaces street-cache warmup, legacy
    # 14-day validation and external artifact publication.
    rebuild_research()

'''+s[b:]
compile(s,str(p),'exec')
p.write_text(s,encoding='utf-8')
print('MERGE_LOCAL_PIPELINE_OK')

