"""Run the complete analysis: python run_all.py   (about 15-20 minutes on a laptop)"""
import runpy
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

for step in ["s1_loto_importance", "s2_baselines", "s3_timing", "s4_figures", "s5_bootstrap", "s6_label_budget",
             "s7_protocol_comparison"]:
    t0 = time.time()
    print(f"\n######## {step} ########", flush=True)
    runpy.run_path(str(SRC / f"{step}.py"), run_name="__main__")
    print(f"-- {step} finished in {time.time() - t0:.0f} s", flush=True)
print("\nAll done. Tables are in results/, figures in figures/.")
