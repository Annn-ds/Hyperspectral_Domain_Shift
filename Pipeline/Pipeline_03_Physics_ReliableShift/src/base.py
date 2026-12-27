"""Paths and the Pipeline 02 modules that Pipeline 03 reuses unchanged (data, tasks, splits, metrics)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
import sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
P02 = ROOT.parent / "Pipeline_02_DomainShift_Quantum"
for _p in (P02 / "src", ROOT / "src"):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(P02 / "src")])
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
RUNS, TABLES, FIGS, EXT = ROOT / "results/runs", ROOT / "results/tables", ROOT / "results/figures", ROOT / "external"
