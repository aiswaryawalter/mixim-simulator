"""Export Nym pairwise link delays from Nym_data.json for use in MiXiM.

In-set values are RTTs in milliseconds. One-way delay = RTT / 2.
Outputs (in this folder):
  nodes.csv           index, i_key, host, location, lat, lon
  rtt_ms.csv          NxN RTT matrix (ms), diagonal 0
  oneway_delay_ms.csv NxN one-way delay matrix (ms), diagonal 0
  link_delays.csv     edge list: src, dst, src_key, dst_key, rtt_ms, oneway_ms
  link_delays.json    {"nodes": [...], "oneway_delay_ms": [[...]]}
"""
import csv, json, os, sys

here = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "Nym_data.json")
data = json.load(open(src))
keys = [n["i_key"] for n in data]
N = len(keys)

rtt = [[0.0] * N for _ in range(N)]
for i, n in enumerate(data):
    m = n["latency_measurements"]
    for j, k in enumerate(keys):
        if i != j:
            rtt[i][j] = float(m[k])
oneway = [[v / 2 for v in row] for row in rtt]

with open(os.path.join(here, "nodes.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["index", "i_key", "host", "location", "latitude", "longitude"])
    for i, n in enumerate(data):
        w.writerow([i, n["i_key"], n.get("host",""), n.get("location",""), n.get("latitude",""), n.get("longitude","")])
for name, M in (("rtt_ms.csv", rtt), ("oneway_delay_ms.csv", oneway)):
    with open(os.path.join(here, name), "w", newline="") as f:
        csv.writer(f).writerows(M)
with open(os.path.join(here, "link_delays.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["src", "dst", "src_key", "dst_key", "rtt_ms", "oneway_ms"])
    for i in range(N):
        for j in range(N):
            if i != j:
                w.writerow([i, j, keys[i], keys[j], rtt[i][j], oneway[i][j]])
json.dump({"nodes": [{"index": i, "i_key": k, "host": data[i].get("host",""),
                      "location": data[i].get("location","")} for i, k in enumerate(keys)],
           "unit": "ms", "oneway_delay_ms": oneway},
          open(os.path.join(here, "link_delays.json"), "w"))
print(f"{N} nodes, {N*(N-1)} directed links written to {here}")
