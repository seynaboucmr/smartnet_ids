from pathlib import Path
from flask import Flask, request, render_template
import joblib, pandas as pd

RACINE = Path(__file__).resolve().parent.parent
app = Flask(__name__)
modele = joblib.load(RACINE / "modele" / "modele.joblib")
COLS = ["nb_paquets", "octets", "taille_moy", "nb_syn", "nb_ack", "nb_ports", "nb_icmp"]
EXEMPLES = {   # lignes réelles du dataset, pour tester rapidement
    "normal":  dict(nb_paquets=74, octets=5496, taille_moy=74.3, nb_syn=6, nb_ack=68, nb_ports=1, nb_icmp=0),
    "attaque": dict(nb_paquets=19, octets=1140, taille_moy=60, nb_syn=19, nb_ack=0, nb_ports=1, nb_icmp=0),
}

@app.route("/", methods=["GET", "POST"])
def index():
    resultat, valeurs = None, EXEMPLES.get(request.args.get("exemple"), {})
    if request.method == "POST":
        valeurs = request.form
        try:
            x = pd.DataFrame([[float(request.form[c]) for c in COLS]], columns=COLS)
            resultat = "ATTAQUE" if modele.predict(x)[0] == 1 else "Trafic normal"
        except (ValueError, KeyError):
            resultat = "Valeurs invalides"
    return render_template("index.html", cols=COLS, resultat=resultat, valeurs=valeurs)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
