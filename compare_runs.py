"""Side-by-side table of pilot_real runs: python compare_runs.py results/pilot_real_*_ply*.json"""
import json
import sys

rows = []
for path in sys.argv[1:]:
    r = json.load(open(path))
    a, res = r["args"], r["results"]
    best_k = min((k for k in res if k.startswith("k=")), key=lambda k: res[k]["nll"])
    rows.append((f"{a.get('goals', '1ply')} ply {a.get('ply', 1)}", res, best_k))

sf = rows[0][1]["stockfish"]
print(f"{'version':16s} {'k=0':>6s} {'best k':>11s} {'sticky':>7s} {'h':>5s} {'top1':>5s} "
      f"{'off-engine':>10s} {'beta':>5s}")
for name, res, best_k in rows:
    st = res.get("sticky", {})
    print(f"{name:16s} {res['k=0']['nll']:6.3f} {best_k:>5s} {res[best_k]['nll']:5.3f} "
          f"{st.get('nll', float('nan')):7.3f} {st.get('h', float('nan')):5.2f} {st.get('top1', float('nan')):5.2f} "
          f"{st.get('off_engine', {}).get('nll', float('nan')):10.3f} {st.get('beta', float('nan')):5.2f}")
print(f"{'stockfish':16s} {sf['nll']:6.3f} {'':>11s} {'':>7s} {'':>5s} {sf['top1']:5.2f} "
      f"{sf['off_engine']['nll']:10.3f} {sf['beta']:5.2f}")
print(f"{'uniform':16s} {rows[0][1]['uniform']['nll']:6.3f}")
print("\nNLL = error per move (lower is better). top1/off-engine/beta columns are for the sticky model.")
