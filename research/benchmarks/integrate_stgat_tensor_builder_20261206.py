from pathlib import Path
import shutil
root=Path.cwd()
backup=root/'research/benchmarks/stgat_temporal_refinement_20261206/pre_tensor_migration'
backup.mkdir(exist_ok=True)
p=root/'src/core/stgat_85d7_runtime.py'
if not (backup/p.name).exists():shutil.copy2(p,backup/p.name)
s=p.read_text(encoding='utf-8-sig')
a=s.index('def make_tensor(');b=s.index('def manifest(',a)
s=s[:a]+s[b:]
s=s.replace('WINDOW=85\nHORIZON=7','from src.core.stgat_tensor_builder import WINDOW,HORIZON,make_tensor,targets')
s=s.replace('    padded=np.pad(counts,((0,HORIZON),(0,0)))\n    Y=np.stack([padded[t:t+HORIZON].T for t in cuts])','    Y,mature=targets(counts,cuts,allow_pending=True)')
compile(s,str(p),'exec');p.write_text(s,encoding='utf-8')
p=root/'src/core/data_processing.py'
if not (backup/p.name).exists():shutil.copy2(p,backup/p.name)
s=p.read_text(encoding='utf-8-sig')
a=s.index('if __name__ == "__main__":')
s=s[:a]+'''# Canonical research entrypoint. ISM remains available for historical reproduction.
from src.core.stgat_data_processing import process_stgat_data

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Build the validated 121-node ST-GAT research tensor.")
    parser.add_argument("--sync-mysql",action="store_true")
    parser.add_argument("--legacy-ism",action="store_true")
    parser.add_argument("--fortaleza-node-mode",choices=["top40","top60","top40_plus20_recent","all_official"],default=None)
    parser.add_argument("--processed-dir",default=None)
    parser.add_argument("--occurrences-file",default=None)
    parser.add_argument("--observed-through",default=None)
    parser.add_argument("--update-geo-cache",action="store_true")
    args=parser.parse_args()
    if args.legacy_ism or args.fortaleza_node_mode is not None:
        process_ism_data(sync_mysql=args.sync_mysql,update_geo_cache=args.update_geo_cache,
            fortaleza_node_mode=args.fortaleza_node_mode or "top40",processed_dir=args.processed_dir,
            occurrences_file=args.occurrences_file)
    else:
        if args.update_geo_cache:
            parser.error("Geocoding is not part of the validated ST-GAT contract.")
        if args.sync_mysql:
            import subprocess
            if check_and_download_mysql_data():
                subprocess.run([sys.executable,"scripts/merge_new_data.py","data/raw/dados_status.json"],check=True)
                # The merge command itself invokes this default builder.
                sys.exit(0)
        process_stgat_data(args.occurrences_file,args.processed_dir,args.observed_through)
'''
compile(s,str(p),'exec');p.write_text(s,encoding='utf-8')
p=root/'scripts/merge_new_data.py'
if not (backup/p.name).exists():shutil.copy2(p,backup/p.name)
s=p.read_text(encoding='utf-8-sig')
needle='subprocess.run([sys.executable, dp_path], check=False)'
assert s.count(needle)==1
s=s.replace(needle,'subprocess.run([sys.executable, dp_path], check=True)')
compile(s,str(p),'exec');p.write_text(s,encoding='utf-8')
print('CANONICAL_PIPELINE_REGISTERED')

