from pathlib import Path
p=Path('src/core/data_processing.py')
s=p.read_text(encoding='utf-8-sig')
a='        process_stgat_data(args.occurrences_file,args.processed_dir,args.observed_through)'
b="""        report=process_stgat_data(args.occurrences_file,args.processed_dir,args.observed_through)
        if report['active_snapshot_updated']:
            import subprocess
            subprocess.run([sys.executable,"research/benchmarks/research_daily_maintenance_20261206.py"],check=True)"""
assert s.count(a)==1
s=s.replace(a,b)
compile(s,str(p),'exec')
p.write_text(s,encoding='utf-8')
print('PIPELINE_FEEDBACK_LINK_OK')

