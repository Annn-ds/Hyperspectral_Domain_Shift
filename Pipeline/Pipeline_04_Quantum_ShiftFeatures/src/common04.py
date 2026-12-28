"""Paths; everything about data, tasks and statistics comes from Pipelines 02/03 unchanged."""
import sys
from pathlib import Path
R4 = Path(__file__).resolve().parents[1]; P03 = R4.parent / "Pipeline_03_Physics_ReliableShift"
sys.path[:0] = [str(P03 / "src"), str(P03)]
import base
sys.path.insert(0, str(R4 / "src"))
RUN4, TAB4, FIG4 = R4 / "results/runs", R4 / "results/tables", R4 / "results/figures"
