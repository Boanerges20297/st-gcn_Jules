import sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.core.stgat_data_processing import process_stgat_data
if __name__=="__main__":
    process_stgat_data()
    subprocess.run([sys.executable,str(ROOT/"research/benchmarks/research_daily_maintenance_20261206.py")],cwd=ROOT,check=True)
