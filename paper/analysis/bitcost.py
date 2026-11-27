"""CPU time of Stage 2 per judged bit flip, per network and dataflow (8x8, 32-bit run of 2026-10-23).
Bits judged = sum over layers and registers of samples x register width (8 for input and weight, 32 for the
accumulator), plus the load-interval stratum (gate_samples x 8 for a held operand; x 32 for the OS accumulator)."""
import json, csv, glob
T = "/speed-scratch/n_trinh2/SEULine/runs/2026-10-23/papertiming_1521331/paper_timing.csv"
tim = {(r["network"], r["dataflow"]): r for r in csv.DictReader(open(T))}
W = {"input": 8, "weight": 8, "partial_sum": 32}
tot = {}
for f in sorted(glob.glob("/speed-scratch/n_trinh2/SEULine/runs/2026-10-23/acefit_*/acefit_*_PE8.json")):
    j = json.load(open(f))
    net, df = j["map"].rsplit("_", 1)
    bits = 0; samples = 0; gate = 0
    for L in j["layers"]:
        for g, d in L.get("registers", {}).items():
            bits += int(d.get("samples") or 0) * W[g]; samples += int(d.get("samples") or 0)
            gs = d.get("gate_samples")
            if gs:
                bits += int(gs) * W[g]; gate += int(gs)
    t = tim.get((net, df))
    if t is None:
        print("no timing", net, df); continue
    s2 = float(t["stage2_cpu_s"]); s1 = float(t["stage1_cpu_s"])
    print(f"{net:18s} {df} samples={samples:7d} gate={gate:6d} bits={bits:9d} stage2_cpu_s={s2:9.1f} ms_per_bit={1000*s2/bits:7.3f} ms_per_sample={1000*s2/(samples+gate):7.2f} stage1_cpu_s={s1:8.0f}")
    a = tot.setdefault(net, [0, 0.0, 0.0, 0])
    a[0] += bits; a[1] += s2; a[2] += s1; a[3] += samples + gate
print("per network, three dataflows:")
for net, (bits, s2, s1, n) in tot.items():
    print(f"{net:18s} bits={bits:10d} samples={n:8d} stage2_cpu_h={s2/3600:6.2f} stage1_cpu_h={s1/3600:6.2f} total_cpu_h={(s1+s2)/3600:6.2f} ms_per_bit={1000*s2/bits:6.3f} stage1_share={100*s1/(s1+s2):5.1f}%")
