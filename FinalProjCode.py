import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def compute_S(row):
    class_weights = {
        'frameshift': 0.05,
        'nonsense': 0.05,
        'large_rearrangement': 0.05,
        'splice_site': 0.10,
        'missense': 0.4,
        'synonymous': 0.9,
        'none': 1.0
    }
    C = class_weights.get(str(row.get("variant_type", "none")), 0.4)
    I = float(row.get("in_silico_score", 0.0))
    F = float(row.get("functional_assay_score", 0.5))
    AF = float(row.get("pop_af", 0.0))

    A = 1.0 - min(AF * 1000.0, 0.9)
    D = (1.0 - C) * 0.4 + I * 0.35 + (1.0 - F) * 0.25
    S = 1.0 - D * A
    return max(0.0, min(1.0, S))

def simulate_tumor_growth(S, days=365, start_volume=1.0, K=10.0):
    t = np.arange(days)
  
    base_rate = 0.03  # baseline daily growth rate
    treatment_start = 180

    alpha = 0.20  # PARP inhibitor (strong synthetic lethal effect)
    beta  = 0.18  # Platinum chemo (strong effect in BRCA loss)
    gamma = 0.02  # Immunotherapy (weaker and S-independent)
    delta = 0.015 # Hormone therapy (weak, only helpful when S high)

    treatments = {
        "No treatment": lambda s: 0,

        "PARP inhibitor": lambda s: alpha * (1 - s)**2,

        "Platinum chemo": lambda s: beta * (1 - s)**2,

        "Immunotherapy": lambda s: gamma,

        "Hormone therapy": lambda s: delta * (0.3 + 0.7 * s)
    }


    results = {}

    for name, effect in treatments.items():
        V = np.zeros(days)
        V[0] = start_volume

        resistance_rate = 0.001

        for i in range(1, days):
            # Logistic growth
            growth_factor = base_rate * (1 + (0.5 - S))  
            r = growth_factor * (1 - V[i - 1] / K)

            if i >= treatment_start:
                # Resistance gradually builds over the treatment period
                resistance = 1 - min((i - treatment_start) * resistance_rate, 0.6)
                r -= effect(S) * resistance

            r = max(r, -0.2)  # tumor shrink limit
            V[i] = V[i-1] * (1 + r)

        results[name] = V

    return t, results

df = pd.read_csv("C:\\Users\\vruti\\Desktop\\BioCode\\brca_functional_dataset.csv")
df["S"] = df.apply(compute_S, axis=1)
patients = df.head(50)

combined_stats = []

for idx, row in patients.iterrows():
    S = row["S"]
    t, results = simulate_tumor_growth(S)

    plt.figure(figsize=(10, 6))
    
    for name, V in results.items():
        plt.plot(t, V, linewidth=2, label=name)

        combined_stats.append({
            "patient_id": row["patient_id"],
            "gene": row["gene"],
            "variant_type": row["variant_type"],
            "S": S,
            "treatment": name,
            "final_volume": V[-1],
            "min_volume": np.min(V)
        })

    plt.axvline(180, color="gray", linestyle="--", label="Treatment start")

    plt.title(f"Tumor Simulation – {row['patient_id']} ({row['gene']}, {row['variant_type']}), S={S:.2f}")
    plt.xlabel("Days")
    plt.ylabel("Relative Tumor Volume")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

stats_df = pd.DataFrame(combined_stats)

plt.figure(figsize=(7,5))
plt.hist(df["S"], bins=10, edgecolor='black')
plt.title("Distribution of BRCA Functionality (S)")
plt.xlabel("S score")
plt.ylabel("Frequency")
plt.grid(alpha=0.3)
plt.show()


stats_df["damage_level"] = pd.cut(stats_df["S"], 
                                  bins=[0,0.3,0.6,1.0],
                                  labels=["High damage","Moderate","Low damage"])
best_treatment = stats_df.loc[
    stats_df.groupby(["damage_level", "patient_id"], observed=True)["final_volume"].idxmin()
]

print(best_treatment.groupby("damage_level")["treatment"].value_counts())
