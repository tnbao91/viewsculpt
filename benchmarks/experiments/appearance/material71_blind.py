from material71_cases import cache, render

new = ["SheenChair", "SciFiHelmet", "FlightHelmet"]
rotated = ["Avocado", "BarramundiFish"]
blind = [k + "-base" for k in new + [s + "Turn" for s in rotated]]
if __name__ == "__main__":
    for k in new:
        render(k)
    for k in rotated:
        render(k, angle=31, label=k + "Turn", light=(0.74, 0.42, 0.52))
    print("rendered", flush=True)
    cache(blind)
