import numpy as np
import matplotlib.pyplot as plt

# Model parameters
D = 2400       # Annual demand (tires/year)
S_o = 150      # Ordering cost ($/order)
H = 8          # Holding cost ($/tire/year)
P = 32         # Backorder cost ($/tire/year)
days_per_year = 365

# Optimal policy
Q = np.sqrt(2 * D * S_o * (H + P) / (H * P))
B = Q * H / (H + P)
I_max = Q - B

# Cycle durations (days)
daily_demand = D / days_per_year
T = Q / daily_demand
t_positive = I_max / daily_demand
t_shortage = B / daily_demand

# Two cycles, including instantaneous replenishment
time = [
    0,
    t_positive,
    T,
    T,
    T + t_positive,
    2 * T,
    2 * T,
]

inventory = [
    I_max,
    0,
    -B,
    I_max,
    0,
    -B,
    I_max,
]

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(time, inventory, color="#1955A0", linewidth=2.5)

# Reference levels
ax.axhline(0, color="black", linewidth=1)
ax.axhline(I_max, color="gray", linestyle=":", alpha=0.6)
ax.axhline(-B, color="gray", linestyle=":", alpha=0.6)

# Highlight positive inventory and backorders
for cycle in range(2):
    start = cycle * T

    ax.fill_between(
        [start, start + t_positive],
        [I_max, 0],
        0,
        color="#1955A0",
        alpha=0.12,
    )

    ax.fill_between(
        [start + t_positive, start + T],
        [0, -B],
        0,
        color="tomato",
        alpha=0.20,
    )

# First-cycle annotations
ax.text(
    t_positive / 2,
    I_max * 0.60,
    f"Positive inventory\n{t_positive:.1f} days",
    ha="center",
    color="#1955A0",
)

ax.annotate(
    f"Backorders accumulate\n{t_shortage:.1f} days",
    xy=((t_positive + T) / 2, -B / 2),
    xytext=(T + 12, -B - 45),
    ha="center",
    arrowprops={"arrowstyle": "->", "color": "tomato"},
    color="firebrick",
)

ax.annotate(
    f"Replenishment\nQ = {Q:.1f} tires",
    xy=(T, I_max * 0.55),
    xytext=(T + 12, I_max * 0.82),
    arrowprops={"arrowstyle": "->", "color": "#1955A0"},
    color="#1955A0",
)

# Labels and formatting
ax.set_title("Bicycle Shop: Inventory with Planned Backorders")
ax.set_xlabel("Time (days)")
ax.set_ylabel("Net inventory (tires)")

ax.set_xticks([0, t_positive, T, T + t_positive, 2 * T])
ax.set_xticklabels(
    [f"{t:.1f}" for t in [0, t_positive, T, T + t_positive, 2 * T]]
)

ax.set_yticks([-B, 0, I_max])
ax.set_yticklabels([
    f"−B = −{B:.1f}",
    "0",
    f"Imax = {I_max:.1f}",
])

ax.set_xlim(0, 2 * T + 3)
ax.set_ylim(-B - 75, I_max + 45)
ax.grid(True, linestyle="--", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig("bicycle_inventory_cycle.png", dpi=300, bbox_inches="tight")
plt.show()

print(f"Optimal order quantity: {Q:.2f} tires")
print(f"Maximum backorder:     {B:.2f} tires")
print(f"Maximum inventory:     {I_max:.2f} tires")
print(f"Full cycle:            {T:.2f} days")