def wagner_whitin(demand, setup_cost, holding_cost):
    n = len(demand)

    # Hafta numaralarını 1'den başlat. F[0] = 0.
    d = [0] + list(demand)
    F = [0] + [float("inf")] * n
    best_start = [0] * (n + 1)
    candidates = [[None] * n for _ in range(n)]

    for t in range(1, n + 1):
        lot_quantity = 0
        holding = 0

        # Son partinin olası teslim haftalarını geriye doğru tara.
        for i in range(t, 0, -1):
            # Teslimi bir hafta öne çekince partideki mevcut
            # birimler bir hafta daha stokta kalır.
            holding += holding_cost * lot_quantity
            lot_quantity += d[i]

            # Talebi sıfır olan bir parti için sipariş açılmaz.
            setup = setup_cost if lot_quantity > 0 else 0
            cost = F[i - 1] + setup + holding
            candidates[t - 1][i - 1] = cost

            # Eşit maliyette daha erken teslim haftasını seç.
            if cost <= F[t]:
                F[t] = cost
                best_start[t] = i

    # Son haftadan başlayıp seçilen partileri geriye doğru bul.
    receipts = [0] * n
    t = n
    while t > 0:
        i = best_start[t]
        receipts[i - 1] = sum(d[i:t + 1])
        t = i - 1

    inventory = []
    on_hand = 0
    for receipt, weekly_demand in zip(receipts, demand):
        on_hand += receipt - weekly_demand
        inventory.append(on_hand)

    return F, best_start, candidates, receipts, inventory


demand = [40, 30, 33, 10, 60]
F, best_start, candidates, receipts, inventory = wagner_whitin(
    demand, setup_cost=100, holding_cost=1
)

headers = [f"W{i}" for i in range(1, len(demand) + 1)]
print(f"{'Hafta':<8}" + "".join(f"{w:>8}" for w in headers)
      + f"{'Minimum':>10}{'Son parti':>12}")

for t, row in enumerate(candidates, start=1):
    cells = ["-" if cost is None else f"{cost:g}" for cost in row]
    print(f"{'W' + str(t):<8}" + "".join(f"{cell:>8}" for cell in cells)
          + f"{F[t]:>10g}{best_start[t]:>12}")

print("\nPlanlanan teslimatlar:", receipts)
print("Hafta sonu stokları:   ", inventory)
print(f"Minimum toplam maliyet: ${F[-1]:.2f}")