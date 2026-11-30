"""E22 pre-registered analysis (§4.2, §4.5, freeze record). Frozen before the
sealed run. Usage: python3 -I e22_analyse.py <sealed_results dir>

Per-board TSV columns: idx, clues, solved, cells, best_of_valid, clamped,
[NCM only: 12 per-level cells-correct counts].
"""
import sys
from math import comb

d = sys.argv[1]
R = {}
for v in ["ncm", "k1", "mp", "ar"]:
    R[v] = {}
    for line in open(f"{d}/{v}.tsv"):
        f = [int(x) for x in line.split()]
        R[v][f[0]] = f


def mcnemar(b, c):
    """Exact two-sided McNemar p on discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def bin_ids(b):
    return [i for i, f in R["ncm"].items() if f[1] == b]


def rate(v, ids, col=2):
    return 100.0 * sum(R[v][i][col] for i in ids) / len(ids)


def compare(other, ids):
    b = sum(1 for i in ids if R["ncm"][i][2] and not R[other][i][2])
    c = sum(1 for i in ids if not R["ncm"][i][2] and R[other][i][2])
    return rate("ncm", ids) - rate(other, ids), b, c, mcnemar(b, c)


print("Primary metric: exact solve, raw greedy decode (percent)")
for b in [40, 35, 30]:
    ids = bin_ids(b)
    print(f"  bin {b} (n={len(ids)}): " + "  ".join(f"{v.upper()} {rate(v, ids):.1f}" for v in R))

hard = bin_ids(30)
print("\nPre-registered hypotheses (hard bin = 30 clues; McNemar exact, two-sided, alpha 0.05)")
for name, other, margin in [("H1 NCM > AR", "ar", 0.0), ("H2 NCM > K1 by >= 5 points", "k1", 5.0), ("H3 NCM > MP", "mp", 0.0)]:
    diff, nb, nc, p = compare(other, hard)
    passed = diff > 0 and diff >= margin and p < 0.05
    print(f"  {name}: diff {diff:+.1f} pts, discordant NCM-only {nb} / {other.upper()}-only {nc}, p={p:.3g} -> {'PASS' if passed else 'NOT SUPPORTED'}")

print("\nSecondary (descriptive): per-bin paired comparisons vs NCM")
for b in [40, 35]:
    ids = bin_ids(b)
    for other in ["ar", "k1", "mp"]:
        diff, nb, nc, p = compare(other, ids)
        print(f"  bin {b} NCM vs {other.upper()}: diff {diff:+.1f}, discordant {nb}/{nc}, p={p:.3g}")

print("\nSecondary: clamped decode, best-of-16 validity (Oracle@16), cell accuracy")
for b in [40, 35, 30]:
    ids = bin_ids(b)
    for v in R:
        cells = sum(R[v][i][3] for i in ids) / len(ids)
        bo = f"  oracle@16 {rate(v, ids, 4):.1f}" if v != "ar" else ""
        print(f"  bin {b} {v.upper():3}: clamped {rate(v, ids, 5):.1f}  cells {cells:.2f}{bo}")

print("\nSecondary: NCM per-level trajectory and late-dominance")
print("  late-dominance (operationalised at the freeze): net cells gained at the last level / cells correct at the end")
for b in [40, 35, 30]:
    ids = bin_ids(b)
    traj = [sum(R["ncm"][i][6 + k] for i in ids) / len(ids) for k in range(12)]
    ld = (traj[11] - traj[10]) / traj[11] if traj[11] else 0.0
    print(f"  bin {b}: " + " ".join(f"{t:.1f}" for t in traj) + f"   late-dominance {ld:.3f}")
