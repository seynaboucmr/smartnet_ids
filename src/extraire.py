import sys, io, shutil, subprocess, pandas as pd

if len(sys.argv) != 6:
    sys.exit("Usage : python src/extraire.py capture.pcapng IP_SERVEUR IP_CLIENT IP_ATTAQUANT sortie.xlsx")
pcap, srv, client, att, sortie = sys.argv[1:6]

# tshark : dans le PATH, sinon chemin Windows par dÃ©faut
TSHARK = r"D:\Program Files\Wireshark\tshark.exe"

champs = ["frame.time_epoch", "ip.src", "ip.proto", "frame.len",
          "tcp.dstport", "tcp.flags.syn", "tcp.flags.ack"]
cmd = [TSHARK, "-r", pcap, "-Y", f"ip.dst=={srv}", "-T", "fields",
       "-E", "separator=,", "-E", "occurrence=f"]
for c in champs:
    cmd += ["-e", c]

df = pd.read_csv(io.StringIO(subprocess.check_output(cmd, text=True)), names=champs)
df = df[df["ip.src"].isin([client, att])].copy()
for c in ["tcp.flags.syn", "tcp.flags.ack"]:
    df[c] = df[c].astype(str).str.lower().isin(["1", "1.0", "true"]).astype(int)
df["seconde"] = df["frame.time_epoch"].astype(int)

f = df.groupby(["seconde", "ip.src"]).agg(
    nb_paquets=("frame.len", "size"),
    octets=("frame.len", "sum"),
    taille_moy=("frame.len", "mean"),
    nb_syn=("tcp.flags.syn", "sum"),
    nb_ack=("tcp.flags.ack", "sum"),
    nb_ports=("tcp.dstport", "nunique"),
    nb_icmp=("ip.proto", lambda s: int((s == 1).sum())),
).reset_index()
f["label"] = (f["ip.src"] == att).astype(int)   # 0 = normal, 1 = attaque
f.drop(columns=["seconde", "ip.src"]).to_excel(sortie, index=False)
print(f["label"].value_counts())
