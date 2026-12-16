import itertools
import pulp

# ---------------- VERİ ----------------
P = [
    [5, 10,  3,  3],
    [5, 12,  5, 10],
    [10, 2,  6, 12],
    [5,  8, 10,  2],
    [9, 11,  9,  4],
]
n_jobs, n_mach = len(P), len(P[0])
M = sum(sum(r) for r in P)   # Big-M

# True : t[i,j+1] >= t[i,j] + p[i,j]  (önceki makinede bitmeden sonrakinde başlayamaz)
# False: t[i,j+1] >= t[i,j]           (sadece başlangıç sırası, sizin yazdığınız hali)
STRICT = True

def rhs(i, j):
    return P[i][j] if STRICT else 0

# ------------- LINGO METNİ -------------
def lingo_text():
    L = ["MIN = cmax;"]
    for j in range(n_mach):
        L.append(f"\n! Machine {j+1};")
        for i, k in itertools.combinations(range(n_jobs), 2):
            y = f"y{i+1}{k+1}{j+1}"
            L.append(f"t{i+1}{j+1}-t{k+1}{j+1} >= {P[k][j]} - M*{y};")
            L.append(f"t{k+1}{j+1}-t{i+1}{j+1} >= {P[i][j]} - M*(1-{y});")

    L.append("\n! Makineler arası sıra kısıtı;")
    for i in range(n_jobs):
        for j in range(n_mach - 1):
            r = f" + {rhs(i, j)}" if rhs(i, j) else ""
            L.append(f"t{i+1}{j+2} >= t{i+1}{j+1}{r};")

    L.append("\n! Makespan;")
    for i in range(n_jobs):
        L.append(f"cmax >= t{i+1}{n_mach} + {P[i][n_mach-1]};")

    L.append(f"\nM = {M};")
    for j in range(n_mach):
        for i, k in itertools.combinations(range(n_jobs), 2):
            L.append(f"@BIN(y{i+1}{k+1}{j+1});")
    return "\n".join(L)

print(lingo_text())

# ------------- PuLP MODELİ -------------
#prob = pulp.LpProblem("Makine_Cizelgeleme", pulp.LpMinimize)

#t = {(i, j): pulp.LpVariable(f"t_{i+1}_{j+1}", lowBound=0)
#     for i in range(n_jobs) for j in range(n_mach)}
#y = {(i, k, j): pulp.LpVariable(f"y_{i+1}_{k+1}_{j+1}", cat="Binary")
#     for j in range(n_mach)
#     for i, k in itertools.combinations(range(n_jobs), 2)}
#cmax = pulp.LpVariable("cmax", lowBound=0)

#prob += cmax

# Aynı makinede iki iş çakışmasın
#for j in range(n_mach):
#    for i, k in itertools.combinations(range(n_jobs), 2):
#        prob += t[i, j] - t[k, j] >= P[k][j] - M * y[i, k, j]
#        prob += t[k, j] - t[i, j] >= P[i][j] - M * (1 - y[i, k, j])

# Bir işin makineler arası sırası: t_i,j+1 >= t_i,j (+ p_i,j)
#for i in range(n_jobs):
#    for j in range(n_mach - 1):
#        prob += t[i, j + 1] >= t[i, j] + rhs(i, j)

# Makespan
#for i in range(n_jobs):
#    prob += cmax >= t[i, n_mach - 1] + P[i][n_mach - 1]

#prob.solve(pulp.PULP_CBC_CMD(msg=0))

#print("\nDurum:", pulp.LpStatus[prob.status])
#print("Cmax =", pulp.value(cmax))
#for j in range(n_mach):
#    seq = sorted(range(n_jobs), key=lambda i: t[i, j].value())
#    print(f"M{j+1}: " + " -> ".join(
#        f"J{i+1}[{t[i,j].value():.0f}-{t[i,j].value()+P[i][j]:.0f}]" for i in seq))