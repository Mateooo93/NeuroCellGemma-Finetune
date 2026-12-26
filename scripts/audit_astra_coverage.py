"""Read only frozen split metadata. Run from cellgemma-finetune, Python 3.10+."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

root = Path("data/processed")
studies = "GSE186301 GSE250378 GSE292644 GSE309354 GSE311173 GSE319096 IGVF".split()
meta = json.loads(Path("runs/v_astra/data.json").read_text())
rows = [(study, r) for study in studies for r in json.loads((root/study/"splits.json").read_text())]
assert len(rows) == meta["examples"]
train = [(s,r["perturbation"]) for s,r in rows if r["split"]=="train"]
freq = Counter(g for s,g in train)
assert len(freq) == meta["train_targets"]
for power in (0, .5, .25):
    mass = Counter()
    for study,g in train:
        mass[study] += freq[g]**(-power)
    print("Exponent",power,{s:round(100*w/mass.total(),2) for s,w in mass.most_common()})
# Metadata-only reconstruction for this build. TNF is its only test cytokine.
primary = [(s,r["perturbation"]) for s,r in rows if r["split"]=="test"
           and r["regime"]=="unconditioned" and r["perturbation"] not in meta["v3_train"]+["TNF"]]
assert len(primary)==193 and len(set(g for _,g in primary))==103
for name,pairs in [("train",train),("primary",primary)]:
    all_genes = {g for _,g in pairs}
    others = {g for study,g in pairs if study!="IGVF"}
    print(name,len(all_genes),"IGVF-only",len(all_genes-others),"non-IGVF support",len(others))
locked = {r["perturbation"] for s,r in rows if r["split"] in ("dev","dev_both","test","both")}
assert not locked.intersection(freq)
# Inputs are public annotation files only. Exact symbols, without alias resolution.
def symbols(path):
    with gzip.open(path,"rt") as f:
        reader = csv.reader(f)
        next(reader)
        return {r[0] for r in reader}
folder = root/"astra_research"
ding = {g.split("_")[0] for g in symbols(folder/"ding.gz")} - {"non-targeting"}
veh = [symbols(p) for p in sorted(folder.glob("GSM552648[78]*.gz"))]
assert len(veh)==2 and veh[0]==veh[1] and {"NTC_1","NTC_2"}<=veh[0]
astro = veh[0]-{"NTC_1","NTC_2","unknown"}
for label,names in [("GSE284197",ding),("GSE182308",astro),("union",ding|astro)]:
    print(label,len(names),"train",len(names&freq.keys()),"locked",sorted(names&locked),
          "new",len(names-locked-freq.keys()))
