"""Revision analyses - data layer: loaders with sample metadata (age, sex, participant, region).
Uses the loaders of the released pipeline (pipeline.py, v1.1.0) unchanged for expression values."""
import gzip, re, os, pickle, numpy as np, pandas as pd
import pipeline as P

DATA = os.environ.get("OAC_DATA", "data")

def sm_meta(path):
    """Per-sample dict of characteristics (key -> value) plus title, from a GEO series matrix."""
    def clean(s): return re.sub(r'[^\x20-\x7e]', '', s).strip().strip('"').strip()
    titles = None; per = None
    for l in gzip.open(path, 'rt', encoding='latin1'):
        if l.startswith("!Sample_title"):
            titles = [clean(x) for x in l.rstrip("\n").split("\t")[1:]]; per = [dict() for _ in titles]
        elif l.startswith("!Sample_characteristics_ch1") or l.startswith("!Sample_source_name_ch1"):
            vals = [clean(x) for x in l.rstrip("\n").split("\t")[1:]]
            for i, v in enumerate(vals):
                if l.startswith("!Sample_source"): per[i]["source"] = v
                elif ":" in v:
                    k, val = v.split(":", 1); per[i][k.strip().lower()] = val.strip()
        elif l.startswith("!series_matrix_table_begin"): break
    df = pd.DataFrame(per); df.insert(0, "title", titles); return df

def num(s):
    m = re.search(r"[-+]?\d*\.?\d+", str(s)); return float(m.group()) if m else np.nan

def load_all():
    cache = f"{os.environ.get('CS_WORKDIR','/tmp')}/.cache/rev_data.pkl"
    if os.path.exists(cache): return pickle.load(open(cache, "rb"))
    D = {}
    # ---- GSE114007 (RNA-seq; two sequencing platforms) ----
    oa = pd.read_csv(f"{DATA}/GSE114007_OA_normalized.counts.txt.gz", sep="\t")
    nm = pd.read_csv(f"{DATA}/GSE114007_normal_normalized.counts.txt.gz", sep="\t")
    cols = [c for c in oa.columns[1:] if c not in ("Average OA", "Max")] + [c for c in nm.columns[1:] if c not in ("Average Normal", "Max")]
    X, g, y = P.load_gse114007(DATA)
    m = pd.concat([sm_meta(f"{DATA}/GSE114007-GPL11154_series_matrix.txt.gz").assign(platform=0),
                   sm_meta(f"{DATA}/GSE114007-GPL18573_series_matrix.txt.gz").assign(platform=1)]).set_index("title")
    m = m.loc[cols]
    D["OA_cartilage_114007"] = dict(X=X, genes=np.array(g), y=y, samples=cols,
        age=m["age"].map(num).values, male=(m["sex"].str.upper().str[0] == "M").astype(int).values,
        platform=m["platform"].values, group=np.arange(len(y)))
    # ---- GSE117999 (Agilent) ----
    X, g, y, samp = P.load_gse117999(DATA)
    m = sm_meta(f"{DATA}/GSE117999_series_matrix.txt.gz"); m["id"] = m["title"].str.extract(r"^(\d+)")[0]
    m = m.set_index("id"); ids = [re.search(r"(\d{3})$", s.strip()).group(1) if re.search(r"(\d{3})$", s.strip()) else None for s in samp]
    mm = m.loc[ids]
    D["OA_cartilage_117999"] = dict(X=X, genes=np.array(g), y=y, samples=samp, titles=list(mm["title"]),
        age=mm[[c for c in mm.columns if c.startswith("age")][0]].map(num).values,
        male=(mm["sex"].str.lower() == "male").astype(int).values,
        bmi=mm[[c for c in mm.columns if c.startswith("bmi")][0]].map(num).values, group=np.arange(len(y)))
    # ---- GSE57218 (Illumina; paired) ----
    X, g, y, info = P.load_gse57218(DATA)
    m = sm_meta(f"{DATA}/GSE57218_series_matrix.txt.gz")
    pid = m["title"].str.extract(r"RAAK_(\d+)_")[0].astype(int).values
    D["OA_cartilage_57218"] = dict(X=X, genes=np.array(g), y=y, samples=list(m["title"]), state=np.array(info["dstate"]),
        age=np.array(info["age"]), male=(m["sex"].str.lower() == "male").astype(int).values, group=pid)
    # ---- series-matrix (probe-level) datasets ----
    for key in ["OA_synovium_55235", "RA_synovium_55235", "OA_synovium_55457", "RA_synovium_55457", "AD_brain_5281"]:
        _, fn, field, case, ctrl = P.DATASETS[key]
        X, probes, y, _ = P.load_series_matrix(f"{DATA}/{fn}", field, case, ctrl)
        m = sm_meta(f"{DATA}/{fn}")
        # recompute the loader's keep mask to align metadata
        vals = m[field.lower()].fillna("").str.lower() if field.lower() in m.columns else None
        lab = np.array([1 if any(c.lower() in v for c in case) else (0 if any(c.lower() in v for c in ctrl) else -1) for v in vals])
        keep = np.where(lab >= 0)[0]; assert (lab[keep] == y).all(), key
        m = m.iloc[keep].reset_index(drop=True)
        d = dict(X=X, genes=np.array(probes), y=y, samples=list(m["title"]), group=np.arange(len(y)))
        if key.endswith("55457"):
            d["age"] = m["age"].map(num).values; d["male"] = (m["gender"].str.lower() == "male").astype(int).values
        if key == "AD_brain_5281":
            d["age"] = m["age"].map(num).values; d["male"] = (m["sex"].str.lower().str.strip() == "male").astype(int).values
            d["region"] = m["organ region"].str.strip().str.lower().str.replace("singulate", "cingulate").values
            # pseudo-donor: samples of one diagnosis with identical sex and age are treated as one donor
            dn = (m["disease state"].str.strip() + "|" + m["sex"].str.strip() + "|" + m["age"].str.strip())
            d["group"] = pd.factorize(dn)[0]
        D[key] = d
    os.makedirs(os.path.dirname(cache), exist_ok=True); pickle.dump(D, open(cache, "wb"))
    return D
