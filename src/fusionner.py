import pandas as pd

normal = pd.read_excel("donnees/dataset_normal.xlsx")
attaque = pd.read_excel("donnees/dataset_attaque.xlsx")
df = pd.concat([normal, attaque], ignore_index=True)

print(df["label"].value_counts())
df.to_excel("donnees/dataset.xlsx", index=False)