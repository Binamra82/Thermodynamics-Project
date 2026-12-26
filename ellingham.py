import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

R = 8.314

n = np.nan
data = pd.DataFrame(
    [["Cu", "Cu2O", -337, 0.152, n, n, n],
     ["Ni", "NiO", -471, 0.172, n, n, n],
     ["Fe", "FeO", -529, 0.129, n, n, n],
     ["C", "CO", -221, -0.179, n, n, n],
     ["CO", "CO2", -566, 0.173, n, n, n],
     ["H2", "H2O", -495, 0.112, n, n, n],
     ["Cr", "Cr2O3", -746, 0.170, n, n, n],
     ["Si", "SiO2", -908, 0.176, n, n, n],
     ["Ti", "TiO2", -944, 0.177, n, n, n],
     ["Al", "Al2O3", -1117, 0.209, n, n, n],
     ["Mg", "MgO", -1203, 0.215, 1363, -1465, 0.408],
     ["Ca", "CaO", -1268, 0.197, 1757, -1580, 0.374]],
    columns=["element", "oxide", "A", "B", "Tb", "A2", "B2"]).set_index("oxide")


def delta_g(oxide, T):
    d = data.loc[oxide]
    T = np.asarray(T, dtype=float)
    low = d.A + d.B * T
    return low if np.isnan(d.Tb) else np.where(T > d.Tb, d.A2 + d.B2 * T, low)


def table(T):
    g = pd.Series({ox: float(delta_g(ox, T)) for ox in data.index})
    out = pd.DataFrame({"dG_kJ": g, "pO2_atm": np.exp(g * 1000 / (R * T))})
    return out.sort_values("dG_kJ")


def can_reduce(reducer_oxide, target_oxide, T):
    dg = float(delta_g(reducer_oxide, T) - delta_g(target_oxide, T))
    grid = np.arange(300, 2201)
    diff = delta_g(reducer_oxide, grid) - delta_g(target_oxide, grid)
    cross = grid[:-1][np.diff(diff < 0)]
    return dg < 0, dg, cross


def plot(T_mark):
    T = np.linspace(300, 2200, 500)
    plt.figure(figsize=(10, 7))
    for ox, color in zip(data.index, plt.cm.tab20.colors):
        plt.plot(T, delta_g(ox, T), label=ox, color=color)
    plt.axvline(T_mark, ls="--", color="black", lw=1)
    plt.xlabel("Temperature (K)")
    plt.ylabel("ΔG° (kJ per mol O₂)")
    plt.title("Ellingham diagram")
    plt.legend(ncol=2, fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("ellingham.png", dpi=150)


if __name__ == "__main__":
    T = 1200
    reducer, target = "CO", "FeO"

    result = table(T)
    print(f"Oxide stability at {T} K:\n{result.to_string(float_format='{:.3g}'.format)}")
    ok, dg, cross = can_reduce(reducer, target, T)
    print(f"\nReducer forming {reducer} on {target}: "
          f"{'feasible' if ok else 'not feasible'}, dG = {dg:.0f} kJ per mol O2")
    print("Crossover temperature(s), K:", cross.tolist())
    result.to_csv("oxide_stability.csv")
    plot(T)
