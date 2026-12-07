from pathlib import Path
root=Path.cwd()
def patch(path,repls):
    p=root/path;s=p.read_text(encoding='utf-8-sig')
    for a,b in repls:
        assert a in s,(path,a)
        s=s.replace(a,b)
    compile(s,str(p),'exec');p.write_text(s,encoding='utf-8')
patch('src/core/stgat_85d7_runtime.py',[("with np.load(directory/'observed.npz') as z:","with np.load(directory/cfg.get('observations_file','observed.npz')) as z:"),("certified_through=r['cfg']['observed_through'],","certified_through=r['cfg']['observed_through'],coverage_basis=r['cfg'].get('observation_source',{}).get('coverage_basis','frozen_benchmark'),coverage_independently_verified=False,")])
patch('src/core/research_views.py',[("with np.load(ACTIVE/'observed.npz') as z:","with np.load(ACTIVE/cfg.get('observations_file','observed.npz')) as z:")])
patch('src/core/stgat_85d7_web.py',[("observed_through=cfg['observed_through'],version=cfg['version'],","observed_through=cfg['observed_through'],version=cfg['version'],observation_source=cfg.get('observation_source',{}),benchmark_observed_through=cfg.get('benchmark_observed_through','2026-11-30'),")])
patch('research/benchmarks/research_daily_maintenance_20261206.py',[("with np.load(ACTIVE/'observed.npz') as z:","with np.load(ACTIVE/cfg.get('observations_file','observed.npz')) as z:"),("data=data[(data.cidade.str.upper().str.strip()=='FORTALEZA')","latest_all=pd.to_datetime(data.data,errors='coerce').max()\n    data=data[(data.cidade.str.upper().str.strip()=='FORTALEZA')"),("source_latest_date=str(data.day.max().date()) if data.day.notna().any() else None,","source_latest_date=str(latest_all.date()) if pd.notna(latest_all) else None,latest_cvli_date=str(data.day.max().date()) if data.day.notna().any() else None,coverage_basis=cfg.get('observation_source',{}).get('coverage_basis','frozen_benchmark'),coverage_independently_verified=False,"),("updated_active_snapshot=False","updated_active_snapshot=bool(cfg.get('observations_file'))")])
print('DYNAMIC_CONSUMERS_OK')

