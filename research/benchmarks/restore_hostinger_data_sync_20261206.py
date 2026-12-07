from pathlib import Path
p=Path('scripts/merge_new_data.py')
s=p.read_text(encoding='utf-8-sig')
needle='def rebuild_research():'
assert s.count(needle)==1
s=s.replace(needle,'''def sync_merged_data():
    """Restore the existing Hostinger data-merge synchronization contract."""
    from src.hostinger_sync import HostingerSyncManager
    result=HostingerSyncManager(BASE_DIR).sync_data_merge_artifacts()
    print("[Hostinger] data_merge:", result.get("status", "unknown"),
          "| arquivos enviados:", len(result.get("uploaded_files", [])), flush=True)
    return result


'''+needle)
a='    # The local research pipeline replaces street-cache warmup, legacy\n    # 14-day validation and external artifact publication.\n    rebuild_research()'
assert s.count(a)==1
s=s.replace(a,'''    # Rebuild the current local research artifacts before the existing data sync.
    rebuild_research()
    sync_merged_data()''')
compile(s,str(p),'exec')
p.write_text(s,encoding='utf-8')
print('HOSTINGER_DATA_HOOK_RESTORED')

