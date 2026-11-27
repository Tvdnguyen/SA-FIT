"""One SCALE-Sim v2 run of a topology on an 8x8 array (the simulator Saca-AVF extends), default buffers."""
import sys
import time

from scalesim.scale_sim import scalesim

cfg, topo, out = sys.argv[1:4]
c0, w0 = time.process_time(), time.time()
s = scalesim(save_disk_space=False, verbose=True, config=cfg, topology=topo, input_type_gemm=False)
s.run_scale(top_path=out)
print("SCALESIM_RESULT cpu_s", time.process_time() - c0, "wall_s", time.time() - w0)
