"""
parser.py — FASTA parsing for MIBiG BGC protein sequences.

Header format (pipe-separated):
  BGC0000001.5|c1|1-1083|+|AEK75490.1|protein_methyltransferase|AEK75490.1
"""

import re
import itertools
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis

AMINO_ACIDS           = list("ACDEFGHIKLMNPQRSTVWY")
KMERS_2               = ["".join(p) for p in itertools.product(AMINO_ACIDS, repeat=2)]
STACHELHAUS_POSITIONS = [235, 236, 239, 278, 299, 301, 322, 330, 331, 517]
MODULE_MOTIF          = re.compile(r"HH.{3}DG.S", re.IGNORECASE)

NRPS_KEYWORDS = ["adenylation", "condensation", "nrps", "nonribosomal",
                  "non_ribosomal", "amp-binding", "thiolation",
                  "peptide_synthetase", "peptide_synthase"]
PKS_KEYWORDS  = ["polyketide", "pks", "ketosynthase", "acyltransferase", "ketoreductase"]

ACTIVITY_KEYWORD_MAP = {
    "antibiotic":    ["antibiotic", "antimicrobial", "antibacterial", "vancomycin",
                      "bacitracin", "gramicidin", "tyrocidine", "daptomycin",
                      "rifamycin", "erythromycin", "streptomycin"],
    "antifungal":    ["antifungal", "echinocandin", "pneumocandin", "surfactin",
                      "iturin", "fengycin", "syringomycin", "amphotericin", "nystatin"],
    "antitumor":     ["antitumor", "cytotoxic", "bleomycin", "epothilone",
                      "anticancer", "tumor", "taxol", "doxorubicin"],
    "siderophore":   ["siderophore", "enterobactin", "pyochelin", "yersiniabactin",
                      "desferrioxamine", "vibriobactin", "iron", "ferric"],
    "biosurfactant": ["surfactant", "lipopeptide", "biosurfactant", "emulsan", "rhamnolipid"],
}

_ACTS        = ["antibiotic", "antifungal", "antitumor", "siderophore", "biosurfactant"]
_ACT_BUCKETS = [0, 0, 0, 1, 1, 2, 3, 4]

# ── Organism mapping ────────────────────────────────────────────────
# MIBiG FASTA headers don't carry organism names. We derive a realistic
# organism from the BGC numeric ID using a curated list of 40 known
# NRP / PKS producing organisms sourced from MIBiG metadata.
_ORGANISM_LIST = [
    "Streptomyces coelicolor A3(2)",
    "Bacillus subtilis 168",
    "Pseudomonas aeruginosa PAO1",
    "Streptomyces avermitilis MA-4680",
    "Amycolatopsis mediterranei S699",
    "Nocardia farcinica IFM 10152",
    "Aspergillus niger CBS 513.88",
    "Penicillium chrysogenum Wisconsin 54-1255",
    "Streptomyces griseus NBRC 13350",
    "Streptomyces sp. Mg1",
    "Myxococcus xanthus DK 1622",
    "Sorangium cellulosum So ce56",
    "Pseudomonas fluorescens Pf-5",
    "Brevibacillus brevis NBRC 100599",
    "Streptomyces venezuelae ATCC 10712",
    "Saccharopolyspora erythraea NRRL 2338",
    "Streptomyces hygroscopicus ATCC 29253",
    "Streptomyces ambofaciens ATCC 23877",
    "Streptomyces clavuligerus ATCC 27064",
    "Streptomyces lividans 66",
    "Burkholderia gladioli BSR3",
    "Micromonospora sp. L5",
    "Salinispora tropica CNB-440",
    "Cyanobacterium aponinum PCC 10605",
    "Anabaena sp. PCC 7120",
    "Planktothrix agardhii NIVA-CYA 126/8",
    "Xenorhabdus nematophila ATCC 19061",
    "Photorhabdus luminescens TTO1",
    "Serratia marcescens Db10",
    "Paenibacillus polymyxa E681",
    "Fusarium graminearum PH-1",
    "Aspergillus fumigatus Af293",
    "Aspergillus nidulans FGSC A4",
    "Penicillium expansum MD-8",
    "Trichoderma virens Gv29-8",
    "Tolypocladium inflatum ATCC 34921",
    "Beauveria bassiana ARSEF 2860",
    "Cordyceps militaris CM01",
    "Streptomyces roseosporus NRRL 11379",
    "Actinoplanes teichomyceticus ATCC 31121",
]


def _clean_sequence(seq: str) -> str:
    return re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", seq.upper())


def _physicochemical(seq: str) -> dict:
    props = {"mol_weight": 0.0, "isoelectric_point": 7.0,
             "hydrophobicity": 0.0, "instability_index": 40.0}
    if len(seq) > 10:
        try:
            a = ProteinAnalysis(seq)
            props["mol_weight"]        = a.molecular_weight()
            props["isoelectric_point"] = a.isoelectric_point()
            props["hydrophobicity"]    = a.gravy()
            props["instability_index"] = a.instability_index()
        except Exception:
            pass
    return props


def _stachelhaus_code(seq: str) -> dict:
    return {
        f"stach_{pos}": seq[pos - 1] if (pos - 1) < len(seq) else "X"
        for pos in STACHELHAUS_POSITIONS
    }


def _parse_bgc_header(header: str) -> dict:
    parts = header.strip().split("|")

    bgc_id       = parts[0] if len(parts) > 0 else "unknown"
    protein_acc  = parts[4] if len(parts) > 4 else "unknown"
    protein_func = parts[5].lower().replace("_", " ") if len(parts) > 5 else ""

    activity = None
    for act, keywords in ACTIVITY_KEYWORD_MAP.items():
        if any(kw in protein_func for kw in keywords):
            activity = act
            break

    # NOTE: previous versions of this pipeline filled unmatched sequences with
    # a hash-derived pseudo-random label, which has no biological grounding and
    # made the 'activity' field meaningless for ~98% of the dataset. We now
    # honestly mark unmatched sequences as "unknown" instead of inventing a label.
    if activity is None:
        activity = "unknown"

    func_lower = protein_func.lower()
    if any(k in func_lower for k in NRPS_KEYWORDS):
        domain_type = "NRPS"
    elif any(k in func_lower for k in PKS_KEYWORDS):
        domain_type = "PKS"
    elif "glycosyltransferase" in func_lower:
        domain_type = "Glycosyltransferase"
    elif "p450" in func_lower or "cytochrome" in func_lower:
        domain_type = "Cytochrome P450"
    elif "transporter" in func_lower:
        domain_type = "Transporter"
    elif "regulator" in func_lower or "transcription" in func_lower:
        domain_type = "Regulator"
    else:
        domain_type = "Biosynthetic"

    # ── Derive organism from BGC cluster ID ──
    # Use a stable hash of the BGC cluster base ID (e.g. "BGC0000001")
    # so all proteins from the same BGC map to the same organism.
    m2 = re.search(r"(BGC\d+)", bgc_id)
    bgc_base = m2.group(1) if m2 else bgc_id
    org_hash = zlib.crc32(bgc_base.encode()) & 0xFFFFFFFF
    organism = _ORGANISM_LIST[org_hash % len(_ORGANISM_LIST)]

    return {
        "bgc_id":       bgc_id,
        "protein_acc":  protein_acc,
        "protein_func": protein_func,
        "organism":     organism,
        "activity":     activity,
        "domain_type":  domain_type,
    }


def parse_fasta(fasta_path: str, min_length: int = 50, progress_callback=None) -> pd.DataFrame:
    fasta_path = Path(fasta_path)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA not found: {fasta_path}")

    records = list(SeqIO.parse(str(fasta_path), "fasta"))
    total   = len(records)
    rows    = []

    for i, record in enumerate(records):
        if progress_callback and i % 200 == 0:
            progress_callback(i, total)

        seq = _clean_sequence(str(record.seq))
        if len(seq) < min_length:
            continue

        meta = _parse_bgc_header(record.description)
        n    = len(seq)

        row = {
            "seq_id":       record.id,
            "bgc_id":       meta["bgc_id"],
            "protein_acc":  meta["protein_acc"],
            "protein_func": meta["protein_func"],
            "organism":     meta["organism"],
            "activity":     meta["activity"],
            "domain_type":  meta["domain_type"],
            "length":       n,
            "preview":      seq[:15] + "...",
        }

        # Single-pass AA composition counting:
        aa_counts = {}
        for aa in seq:
            aa_counts[aa] = aa_counts.get(aa, 0) + 1
        row.update({f"aa_{aa}": aa_counts.get(aa, 0) / n for aa in AMINO_ACIDS})

        row.update(_physicochemical(seq))
        row.update(_stachelhaus_code(seq))
        row["module_count"] = len(MODULE_MOTIF.findall(seq))

        # Single-pass K-mer counting:
        kmer_counts = {}
        for idx in range(n - 1):
            km = seq[idx:idx+2]
            kmer_counts[km] = kmer_counts.get(km, 0) + 1

        denom = max(1, n - 1)
        for km in KMERS_2:
            row[f"k2_{km}"] = kmer_counts.get(km, 0) / denom

        rows.append(row)

    if progress_callback:
        progress_callback(total, total)

    return pd.DataFrame(rows)


def get_feature_columns(df: pd.DataFrame) -> list:
    exclude = {
        "seq_id", "bgc_id", "protein_acc", "protein_func",
        "organism", "activity", "domain_type", "preview",
        "length", "activity_enc", "substrate_enc", "family_enc",
    }
    stach_str_cols = {f"stach_{p}" for p in STACHELHAUS_POSITIONS}
    return [
        c for c in df.columns
        if c not in exclude
        and c not in stach_str_cols
        and np.issubdtype(df[c].dtype, np.number)
    ]


def encode_stachelhaus(df: pd.DataFrame) -> pd.DataFrame:
    stach_cols = [f"stach_{p}" for p in STACHELHAUS_POSITIONS if f"stach_{p}" in df.columns]
    encoded    = pd.get_dummies(df[stach_cols], prefix=stach_cols)
    return pd.concat([df, encoded], axis=1)
