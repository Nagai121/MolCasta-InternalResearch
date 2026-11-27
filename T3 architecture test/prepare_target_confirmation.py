"""Freeze a confirmation panel using metadata only; never load prediction labels."""
import csv
import hashlib
import json

from Bio.Align import PairwiseAligner

from train_t3i0001 import ATLAS, E05, PRIOR, roster
from train_target_boosted import OUT

DEST = OUT / "confirmation_roster_v2.json"


def pdb(protein):
    return protein.split("_")[0].lower()


def digest(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(f"Confirmation roster is already frozen: {DEST}")
    with (PRIOR / "atlas-info.tsv").open(encoding="utf-8") as source:
        rows = {r["PDB"]: r for r in csv.DictReader(source, delimiter="\t")}
    known = set().union(*roster().values())
    known.update(p.stem for p in (E05 / "cache_real").glob("*.npz"))
    source = PRIOR / "runs/hb_single_structure"
    panel_paths = [*source.glob("*panel.json"), source / "validation10.json",
                   source / "selections/T1I2007/test.json"]
    for panel in panel_paths:
        known.update(json.loads(panel.read_text())["proteins"])
    data = {protein: rows[protein] for protein in known}
    ids = {pdb(p) for p in data}
    uniprot = {row["UniProt"] for row in data.values() if row["UniProt"] not in ("", "-")}
    aligner = PairwiseAligner(mode="global", match_score=2, mismatch_score=-1,
                             open_gap_score=-10, extend_gap_score=-1)

    def similarity(a, b):
        left, right = a["sequence"], b["sequence"]
        alignment = aligner.align(left, right)[0]
        return alignment.counts().identities / min(len(left), len(right))

    options = sorted(
        (p.name for p in ATLAS.iterdir() if (p / "done.json").exists() and p.name in rows),
        key=lambda p: digest("T3-confirmation-2026-11-27:"+p),
    )
    selected, excluded = {}, {}
    for protein in options:
        row = rows[protein]
        if pdb(protein) in ids or row["UniProt"] in uniprot:
            excluded[protein] = "known PDB or UniProt"
            continue
        if not row["sequence"] or int(row["length"]) > 250:
            excluded[protein] = "missing sequence or length exceeds 250"
            continue
        similarity_score, nearest = max((similarity(row, r), p) for p, r in data.items())
        if similarity_score >= 0.30:
            excluded[protein] = {"identity_over_shorter": similarity_score, "match": nearest}
            continue
        selected[protein] = {
            "sequence_sha256": digest(row["sequence"]), "length": int(row["length"]),
            "uniprot": row["UniProt"], "max_identity_over_shorter": similarity_score,
            "nearest_known_protein": nearest,
        }
        data[protein] = row
        ids.add(pdb(protein))
        if row["UniProt"] not in ("", "-"):
            uniprot.add(row["UniProt"])
        if len(selected) == 10:
            break
    if len(selected) != 10:
        raise ValueError(f"Only {len(selected)} eligible PDBs found")
    DEST.write_text(json.dumps({
        "selection": "metadata-only hash order; no score or outcome reads",
        "identity_rule": "global affine; identity matches divided by shorter sequence length < 0.30",
        "known_proteins": sorted(known),
        "selected": selected, "excluded_before_selection": excluded,
    }, indent=2) + "\n")
    print("Frozen PDBs:", list(selected), "known:", len(known))


if __name__ == "__main__":
    main()
