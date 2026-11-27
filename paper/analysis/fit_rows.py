"""Real Stage-2 rows of layer 2, traffic-sign CNN, IS, 8x8, 32-bit (acepop_1515069/70), for the FIT explainer page."""
import glob
import numpy as np
R = "/speed-scratch/n_trinh2/SEULine/runs/2026-10-23"
files = sorted(glob.glob(f"{R}/acepop_1515069/traffic_sign_net_IS/acepop8/L02_b*.npz") + glob.glob(f"{R}/acepop_1515070/traffic_sign_net_IS/acepop8/L02_b*.npz"))
cols = ["sample", "image", "p", "k", "r", "c", "reg", "fail_exact"]
A = {c: np.concatenate([np.load(f)[c] for f in files]) for c in cols}
n = len(A["reg"])
kappa = np.array([bin(int(x)).count("1") for x in A["fail_exact"]])
print("files", len(files), "rows", n)
for g, name in enumerate(["input", "weight", "accumulator"]):
    m = A["reg"] == g
    print(f"{name}: n={m.sum()} failing_samples={(kappa[m] > 0).sum()} sum_kappa={kappa[m].sum()} mean_kappa={kappa[m].mean():.6f}")
    hist = np.bincount(kappa[m], minlength=33)
    print("   kappa histogram (kappa:count):", {i: int(v) for i, v in enumerate(hist) if v})
    bits = np.zeros(32, int)
    for x in A["fail_exact"][m]:
        for b in range(32):
            if int(x) >> b & 1:
                bits[b] += 1
    print("   failures per bit position (bit:count):", {b: int(v) for b, v in enumerate(bits) if v})
def show(idx):
    i = int(idx)
    mask = int(A["fail_exact"][i])
    fb = [b for b in range(32) if mask >> b & 1]
    print(f"   sample={A['sample'][i]} image={A['image'][i]} pass={A['p'][i]} edge={A['k'][i]} PE=({A['r'][i]},{A['c'][i]}) reg={A['reg'][i]} kappa={kappa[i]} failing_bits={fb}")
rng = np.random.default_rng(1)
for g, name in enumerate(["input", "weight", "accumulator"]):
    m = np.where((A["reg"] == g) & (kappa > 0))[0]
    z = np.where((A["reg"] == g) & (kappa == 0))[0]
    print(f"== {name} rows with failing bits (first 4 of {len(m)}):")
    for i in m[:4]:
        show(i)
    print(f"== {name} rows without failing bits (first 2 of {len(z)}):")
    for i in z[:2]:
        show(i)
