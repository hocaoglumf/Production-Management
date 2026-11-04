import math

data = [
    (x, round(10 * math.log(x) + 5, 4))
    for x in range(1, 51)
]

# Generate the equations
for i, (x, y) in enumerate(data, start=1):
    y_text = f"{y:.4f}".rstrip("0").rstrip(".")
    print(f"e{i}p-e{i}m={y_text}-a*@Log({x})+b;")

# Generate the minimization objective
objective = " + ".join(
    f"(e{i}p+e{i}m)^2"
    for i in range(1, len(data) + 1)
)
print(f"\nmin={objective}")