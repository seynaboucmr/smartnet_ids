import pandas as pd, joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, ConfusionMatrixDisplay)

# 1. Données
normal = pd.read_excel("donnees/dataset_normal.xlsx")
attaque = pd.read_excel("donnees/dataset_attaque.xlsx")
df = pd.concat([normal, attaque], ignore_index=True)
X, y = df.drop(columns="label"), df["label"]
print("Lignes par classe :", y.value_counts().to_dict())

# 2. Séparation 70 % / 30 % (classes en même proportion)
Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

# 3. Quatre modèles (normalisation + algorithme dans un pipeline)
modeles = {"SVM": SVC(), "Random Forest": RandomForestClassifier(random_state=42),
           "KNN": KNeighborsClassifier(), "Decision Tree": DecisionTreeClassifier(random_state=42)}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
res, meilleur, f1_max = [], None, -1
fig, axes = plt.subplots(2, 2, figsize=(8, 7))
for (nom, m), ax in zip(modeles.items(), axes.flat):
    p = make_pipeline(StandardScaler(), m).fit(Xa, ya)
    pred = p.predict(Xt)
    f1 = f1_score(yt, pred)
    scores = cross_val_score(make_pipeline(StandardScaler(), m), X, y, cv=cv, scoring="f1")
    res.append([nom, accuracy_score(yt, pred), precision_score(yt, pred),
                recall_score(yt, pred), f1, scores.mean(), scores.std()])
    ConfusionMatrixDisplay.from_predictions(yt, pred, ax=ax, colorbar=False)
    ax.set_title(nom)
    if f1 > f1_max:                      # en cas d'égalité, le premier modèle est conservé
        meilleur, f1_max, nom_meilleur = p, f1, nom

r = pd.DataFrame(res, columns=["Modèle", "Accuracy", "Précision", "Rappel", "F1",
                               "F1 validation croisée (moy.)", "F1 validation croisée (écart-type)"])
print(r.round(4).to_string(index=False))
r.to_excel("resultats/resultats.xlsx", index=False)
plt.tight_layout(); plt.savefig("resultats/matrices.png", dpi=150)
joblib.dump(meilleur, "modele/modele.joblib")
print("Modèle enregistré :", nom_meilleur)

# 4. Contrôles de plausibilité (scores parfaits = à vérifier)
stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
print("\nArbre de profondeur 1 :\n", export_text(stump, feature_names=list(X.columns)))
print("F1 de cet arbre à une seule règle :", round(f1_score(y, stump.predict(X)), 4))
for c in X.columns:
    sep = normal[c].max() < attaque[c].min() or attaque[c].max() < normal[c].min()
    print(f"{c:11s} sépare seule les deux classes : {sep}")

def debut_fin(d, k=0.7):                 # split chronologique : début = train, fin = test
    i = int(len(d) * k); return d.iloc[:i], d.iloc[i:]
(n1, n2), (a1, a2) = debut_fin(normal), debut_fin(attaque)
tr, te = pd.concat([n1, a1]), pd.concat([n2, a2])
p = make_pipeline(StandardScaler(), SVC()).fit(tr.drop(columns="label"), tr["label"])
print("SVM, split chronologique, F1 :", round(f1_score(te["label"], p.predict(te.drop(columns="label"))), 4))