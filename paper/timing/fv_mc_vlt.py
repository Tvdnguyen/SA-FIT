"""fv_mc.py unchanged, with the simulator swapped: the same testbench and RTL compiled by Verilator.

VLT_BIN is the binary built by vlt_build.sh for this dataflow and width. Draws, chain and verdict code are
fv_mc's, so that the same seed gives the same upsets as the Icarus run and the verdicts can be compared.
"""
import os
import runpy
import subprocess
import sys
import types

VLT_BIN = os.environ["VLT_BIN"]
real = subprocess.run


def run(cmd, **kw):
    if cmd[0] == "iverilog":
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    if cmd[0] == "vvp":
        return real([VLT_BIN, *cmd[3:]], **kw)
    return real(cmd, **kw)


subprocess.run = run
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(script))
if os.environ.get("CHUNKS"):
    # a package exported at 8x8 only: the streamed chunks of this array come from the T-map
    sys.path.insert(0, os.path.join(os.path.dirname(script), "..", "host"))
    import fv_replay
    chunks = [int(x) for x in os.environ["CHUNKS"].split(",")]
    fv_replay.df_meta = lambda pkg, pe, df: {"chunk": chunks}
runpy.run_path(script, run_name="__main__")
