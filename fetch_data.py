#!/usr/bin/env python3
"""
Download and assemble the Bolero Zeng2024 Brain caQTL (Neuron + Glia) benchmark
with real precomputed sequence-to-function variant-effect scores:
  1. Bolero's exact Zeng2024 caQTL evaluation sets (arcinstitute/bolero-data, MIT)
  2. DeepMind Enformer 1000G PC20 variant-effect scores (gs://dm-enformer, 5,313 tracks PCA)
  3. CADD v1.7 GRCh38 inclAnno (RawScore, PHRED, RegSeq0..7, GC, CpG, phyloP, ENCODE chromatin,
     minDistTSS, Consequence, EnsembleRegulatoryFeature, RemapOverlapTF/CL)
  4. MyVariant.info hg19 coordinates & gnomAD genome AF
"""
import json
import os
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = str(Path(__file__).resolve().parent / "data")
os.makedirs(DATA_DIR, exist_ok=True)


# 0. Download Bolero's Zeng2024 caQTL evaluation sets if not already present
HF_BASE = "https://huggingface.co/datasets/arcinstitute/bolero-data/resolve/main/qtl/zeng2024"
for remote, local in [
    ("Zeng2024Science.Neuron.all_caqtl.fine_mapped.feather", "zeng_neuron_all.feather"),
    ("Zeng2024Science.Glia.all_caqtl.fine_mapped.feather", "zeng_glia_all.feather"),
]:
    dst = Path(DATA_DIR) / local
    if not dst.exists():
        urllib.request.urlretrieve(f"{HF_BASE}/{remote}", dst)
        print(f"Downloaded {remote} -> data/{local}")

# 1. Load Bolero Zeng2024 Neuron & Glia caQTLs
neuron = pd.read_feather(f"{DATA_DIR}/zeng_neuron_all.feather")
glia = pd.read_feather(f"{DATA_DIR}/zeng_glia_all.feather")
df = pd.concat([neuron, glia], ignore_index=True)
# 1-based hg38 position: verified on rs4908554 (Start+pos2start = 6508326 -> 1-based 6508327)
df["pos_hg38"] = (df["Start"] + df["pos2start"] + 1).astype(int)
df["chrom_num"] = df["Chromosome"].str.replace("chr", "", regex=False)
df["peak_width"] = (df["PeakEnd"] - df["PeakStart"]).astype(int)
df["peak_center_dist"] = np.abs((df["pos_hg38"] - 0.5 * (df["PeakStart"] + df["PeakEnd"])) / np.maximum(df["peak_width"], 1))
df["label"] = (df["PIP"] > 0.5).astype(int)
print(f"Loaded Zeng2024: {len(df)} rows ({(df['Tissue']=='Neuron').sum()} Neuron, {(df['Tissue']=='Glia').sum()} Glia), unique rsids={df['variant_id'].nunique()}")

# 2. Query MyVariant.info (hg19) in batches of 500 for hg19 coords + gnomAD AF
rsids = sorted(df["variant_id"].dropna().unique().tolist())
mv_records = {}
for i in range(0, len(rsids), 500):
    batch = rsids[i:i+500]
    payload = json.dumps({"q": batch, "scopes": "dbsnp.rsid"}).encode("utf-8")
    req = urllib.request.Request(
        "https://myvariant.info/v1/query?assembly=hg19&fields=dbsnp.rsid,dbsnp.hg19,dbsnp.ref,dbsnp.alt,gnomad_genome.af.af",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        hits = json.loads(resp.read().decode("utf-8"))
    for h in hits:
        q = h.get("query")
        if h.get("notfound") or q not in set(batch):
            continue
        hg19 = (h.get("dbsnp") or {}).get("hg19")
        if not hg19 or "start" not in hg19:
            continue
        af = ((h.get("gnomad_genome") or {}).get("af") or {}).get("af")
        # Keep first hit or prefer one with AF
        if q not in mv_records or (mv_records[q]["gnomad_af"] is None and af is not None):
            mv_records[q] = {
                "pos_hg19": int(hg19["start"]),
                "gnomad_af": float(af) if af is not None else np.nan,
            }

mv_df = pd.DataFrame.from_dict(mv_records, orient="index").reset_index().rename(columns={"index": "variant_id"})
df = df.merge(mv_df, on="variant_id", how="left")
print(f"MyVariant hg19 matched: {df['pos_hg19'].notna().sum()}/{len(df)} ({df['pos_hg19'].notna().mean():.1%}), gnomAD AF: {df['gnomad_af'].notna().sum()}")

# 3. Query Enformer 1000G PC20 via remote tabix per chromosome (parallel)
ENF_COLS = ["CHROM", "POS", "ID", "REF", "ALT"] + [f"PC{i}" for i in range(20)]

def fetch_enformer_chr(chrom_num, sub_df):
    sub = sub_df.dropna(subset=["pos_hg19"]).copy()
    if len(sub) == 0:
        return []
    sub["pos_hg19"] = sub["pos_hg19"].astype(int)
    # Build BED (0-based start, 1-based end) sorted
    positions = sorted(sub["pos_hg19"].unique())
    url = f"https://storage.googleapis.com/dm-enformer/variant-scores/1000-genomes/enformer/PC20/1000G.MAF_threshold%3D0.005.{chrom_num}.PCA.tsv.bgz"
    with tempfile.NamedTemporaryFile("w", suffix=".bed", delete=False) as tf:
        for p in positions:
            tf.write(f"chr{chrom_num}\t{p-1}\t{p}\n")
        bed_path = tf.name
    try:
        # Work in a temp dir so .tbi downloads don't collide
        with tempfile.TemporaryDirectory() as td:
            out = subprocess.check_output(
                ["tabix", "-R", bed_path, url],
                cwd=td,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=180,
            )
        rows = []
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) >= 25:
                rows.append(parts[:25])
        return rows
    except Exception as e:
        print(f"  Enformer chr{chrom_num} error: {e}")
        return []
    finally:
        os.unlink(bed_path)

enf_rows = []
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = {ex.submit(fetch_enformer_chr, c, g): c for c, g in df.groupby("chrom_num")}
    for fut in as_completed(futs):
        c = futs[fut]
        r = fut.result()
        enf_rows.extend(r)
        print(f"  Enformer chr{c}: {len(r)} rows")

enf_df = pd.DataFrame(enf_rows, columns=ENF_COLS)
enf_df["POS"] = enf_df["POS"].astype(int)
for i in range(20):
    enf_df[f"PC{i}"] = enf_df[f"PC{i}"].astype(float)
# Match by rsid first, fallback to chrom+pos_hg19
enf_by_rsid = enf_df.drop_duplicates(subset=["ID"]).rename(columns={"ID": "variant_id"})[["variant_id"] + [f"PC{i}" for i in range(20)]]
enf_by_pos = enf_df.drop_duplicates(subset=["CHROM", "POS"]).rename(columns={"CHROM": "Chromosome", "POS": "pos_hg19"})[["Chromosome", "pos_hg19"] + [f"PC{i}" for i in range(20)]]

df_enf = df.merge(enf_by_rsid, on="variant_id", how="left")
missing_mask = df_enf["PC0"].isna()
if missing_mask.any():
    fill = df.loc[missing_mask, ["Chromosome", "pos_hg19"]].merge(enf_by_pos, on=["Chromosome", "pos_hg19"], how="left")
    for i in range(20):
        df_enf.loc[missing_mask, f"PC{i}"] = fill[f"PC{i}"].values

df_enf.to_parquet(f"{DATA_DIR}/zeng2024_enformer_cache.parquet", index=False)
print(f"Enformer PC20 matched: {df_enf['PC0'].notna().sum()}/{len(df_enf)} ({df_enf['PC0'].notna().mean():.1%})")

# 4. Query CADD v1.7 GRCh38 inclAnno via remote tabix per chromosome (parallel)
CADD_URL = "https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/whole_genome_SNVs_inclAnno.tsv.gz"
# Download .tbi once locally into DATA_DIR so tabix doesn't re-fetch it 22 times
TBI_LOCAL = f"{DATA_DIR}/whole_genome_SNVs_inclAnno.tsv.gz.tbi"
if not os.path.exists(TBI_LOCAL):
    urllib.request.urlretrieve(CADD_URL + ".tbi", TBI_LOCAL)
    print("Downloaded CADD .tbi index")

# Get exact CADD header
hdr_proc = subprocess.check_output(
    f'curl -sL "{CADD_URL}" | zcat 2>/dev/null | head -n 2',
    shell=True,
    text=True,
)
cadd_header = [l for l in hdr_proc.splitlines() if l.startswith("#Chrom")][0].lstrip("#").split("\t")
KEEP_CADD = [
    "Chrom", "Pos", "Ref", "Alt", "AnnoType", "Consequence", "ConsScore", "GC", "CpG",
    "minDistTSS", "minDistTSE", "priPhCons", "mamPhCons", "verPhCons",
    "priPhyloP", "mamPhyloP", "verPhyloP", "GerpS",
    "EncodeH3K4me1-max", "EncodeH3K4me3-max", "EncodeH3K27ac-max", "EncodeH3K27me3-max",
    "EncodeDNase-max", "EncodetotalRNA-max",
    "EnsembleRegulatoryFeature", "RemapOverlapTF", "RemapOverlapCL",
    "RegSeq0", "RegSeq1", "RegSeq2", "RegSeq3", "RegSeq4", "RegSeq5", "RegSeq6", "RegSeq7",
    "ZooPriPhyloP", "ZooVerPhyloP", "Roulette-MR", "RawScore", "PHRED",
]
keep_idx = [cadd_header.index(c) for c in KEEP_CADD]

def fetch_cadd_chr(chrom_num, sub_df):
    positions = sorted(sub_df["pos_hg38"].unique())
    with tempfile.NamedTemporaryFile("w", suffix=".bed", delete=False) as tf:
        for p in positions:
            tf.write(f"{chrom_num}\t{p-1}\t{p}\n")
        bed_path = tf.name
    try:
        out = subprocess.check_output(
            ["tabix", "-R", bed_path, CADD_URL],
            cwd=DATA_DIR,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=240,
        )
        rows = []
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) == len(cadd_header):
                rows.append([parts[i] for i in keep_idx])
        return rows
    except Exception as e:
        print(f"  CADD chr{chrom_num} error: {e}")
        return []
    finally:
        os.unlink(bed_path)

cadd_rows = []
with ThreadPoolExecutor(max_workers=12) as ex:
    futs = {ex.submit(fetch_cadd_chr, c, g): c for c, g in df_enf.groupby("chrom_num")}
    for fut in as_completed(futs):
        c = futs[fut]
        r = fut.result()
        cadd_rows.extend(r)
        print(f"  CADD chr{c}: {len(r)} rows")

cadd_df = pd.DataFrame(cadd_rows, columns=KEEP_CADD)
cadd_df["Pos"] = cadd_df["Pos"].astype(int)
# Note: Zeng2024 Ref/Alt may be flipped relative to hg38 Ref/Alt (e.g. rs4908554 is T>C in hg38, C/T in Zeng2024)
# Match exact (Chrom, Pos, Ref, Alt) first, then flipped (Chrom, Pos, Alt, Ref)
cadd_df["key_exact"] = cadd_df["Chrom"] + ":" + cadd_df["Pos"].astype(str) + ":" + cadd_df["Ref"] + ":" + cadd_df["Alt"]
cadd_df["key_flip"] = cadd_df["Chrom"] + ":" + cadd_df["Pos"].astype(str) + ":" + cadd_df["Alt"] + ":" + cadd_df["Ref"]

cadd_exact = cadd_df.drop_duplicates("key_exact").set_index("key_exact")[KEEP_CADD[4:]]
cadd_flip = cadd_df.drop_duplicates("key_flip").set_index("key_flip")[KEEP_CADD[4:]]

df_enf["key_exact"] = df_enf["chrom_num"] + ":" + df_enf["pos_hg38"].astype(str) + ":" + df_enf["Ref"] + ":" + df_enf["Alt"]
# exact then flipped match

cadd_joined = df_enf[["key_exact"]].join(cadd_exact, on="key_exact")
miss_cadd = cadd_joined["PHRED"].isna()
if miss_cadd.any():
    flip_joined = df_enf.loc[miss_cadd, ["key_exact"]].join(cadd_flip, on="key_exact")
    for col in KEEP_CADD[4:]:
        cadd_joined.loc[miss_cadd, col] = flip_joined[col].values

for col in KEEP_CADD[4:]:
    df_enf[f"cadd_{col}"] = cadd_joined[col].values

# Convert numeric CADD columns
cat_cols = {"AnnoType", "Consequence", "EnsembleRegulatoryFeature"}
for col in KEEP_CADD[4:]:
    if col not in cat_cols:
        df_enf[f"cadd_{col}"] = pd.to_numeric(df_enf[f"cadd_{col}"], errors="coerce")

df_enf.drop(columns=["key_exact"], inplace=True)
out_path = f"{DATA_DIR}/zeng2024_bolero_enriched.parquet"
df_enf.to_parquet(out_path, index=False)
print(f"Saved {out_path}: shape={df_enf.shape}")
print(f"  Enformer non-null: {df_enf['PC0'].notna().sum()}/{len(df_enf)} ({df_enf['PC0'].notna().mean():.1%})")
print(f"  CADD non-null:     {df_enf['cadd_PHRED'].notna().sum()}/{len(df_enf)} ({df_enf['cadd_PHRED'].notna().mean():.1%})")
print(f"  Both non-null:     {(df_enf['PC0'].notna() & df_enf['cadd_PHRED'].notna()).sum()}/{len(df_enf)}")
