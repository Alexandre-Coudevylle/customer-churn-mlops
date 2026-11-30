"""Analyse exploratoire : statistiques en console et graphiques dans figures/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from preprocessing import NUMERIC, ROOT, load_clean, load_raw

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


raw = load_raw()
print("Dimensions :", raw.shape)
print(raw.dtypes)
print("\nValeurs manquantes (NaN) :", int(raw.isna().sum().sum()))
blank = pd.to_numeric(raw["TotalCharges"], errors="coerce").isna()
print("TotalCharges vides :", int(blank.sum()))
print("Doublons customerID :", int(raw["customerID"].duplicated().sum()))


df = load_clean()
print("\nRépartition de Churn :\n", df["Churn"].value_counts(normalize=True))
print("\nStatistiques numériques :\n", df[NUMERIC].describe())

df["Churn"].value_counts().plot.bar(title="Répartition de Churn")
plt.tight_layout(); plt.savefig(FIG / "churn.png"); plt.close()

for col in NUMERIC:
    for label in (0, 1):
        plt.hist(df.loc[df["Churn"] == label, col], bins=30, alpha=0.6, label=f"Churn={label}")
    plt.title(col); plt.legend(); plt.tight_layout()
    plt.savefig(FIG / f"{col}.png"); plt.close()

for col in ["Contract", "InternetService", "PaymentMethod"]:
    rate = df.groupby(col)["Churn"].mean()
    print(f"\nTaux de churn par {col} :\n{rate}")
    rate.plot.barh(title=f"Taux de churn par {col}")
    plt.tight_layout(); plt.savefig(FIG / f"{col}.png"); plt.close()