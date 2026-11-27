"""Build config/raga_chakra_mapping.json from the therapist's two spreadsheets.

Inputs  (config/raga_sources/)
  Raaga_Connection.xlsx  - chakra x raga table ("Musical Treat", Shreyas Joshi). Each raga sits under
                           two chakra columns: the plain cell is the Vadi swar's chakra, the cell
                           marked "*" is the Sanvaadi swar's chakra.
  Raga_List.xlsx         - 93 ragas with Vadi / Samvadi and the traditional performance time.

Output  config/raga_chakra_mapping.json (+ docs/RAGA_MAPPING_REPORT.md)

Rules (nothing is invented):
  * The chakra links come ONLY from Raaga_Connection.xlsx.
  * Raga_List.xlsx adds the performance time, and only when the two sheets agree: names match
    (normalised or via ALIASES) AND the Vadi/Samvadi swars of the list map, through the sheet's own
    swar->chakra header, to exactly the chakras the connection table gives. Otherwise time stays null.
  * Where the connection table does not say which chakra is Vadi and which Sanvaadi (both or neither
    cell marked) the role stays "unspecified" unless a validated Raga_List match settles it.

Run from the engine folder:  python scripts/build_raga_chakra_mapping.py
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "config" / "raga_sources"
OUT = ROOT / "config" / "raga_chakra_mapping.json"
REPORT = ROOT / "docs" / "RAGA_MAPPING_REPORT.md"

CHAKRAS = ["Root Chakra", "Sacral Chakra", "Solar Plexus Chakra", "Heart Chakra",
           "Throat Chakra", "Third Eye Chakra", "Crown Chakra"]
SWAR_TO_IDX = {"Sa": 0, "Re": 1, "Ga": 2, "Ma": 3, "Pa": 4, "Dha": 5, "Ni": 6}
IDX_TO_SWAR = {v: k for k, v in SWAR_TO_IDX.items()}

# Spelling variants of the SAME raga across the two sheets. An alias only helps find a candidate;
# the swar cross-check below still has to agree before the list's time is attached.
ALIASES = {
    "bhoop": "bhupali", "yamanibilawal": "yaman", "yamankalyan": "yaman", "doorga": "durga",
    "natbilawal": "nat", "tilaksham": "tilakkamod", "khambavati": "kalavati", "sarang": "shuddhsarang",
    "hansdhwani": "hansdwani", "pooriyakalyan": "puriyakalyan", "madhuwanti": "madhuvanti",
    "megmalhar": "meghmalhar", "soormalhar": "surmalhar", "shuddhkalyan": "shuddhkalyan",
}


def norm(s: str) -> str:
    s = str(s).lower().replace("*", "").replace("#", "").strip()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"[^a-z]", "", s)
    for a, b in [("aa", "a"), ("ee", "i"), ("oo", "u"), ("w", "v"), ("kh", "k"), ("sh", "s"),
                 ("ii", "i"), ("uu", "u")]:
        s = s.replace(a, b)
    return re.sub(r"(.)\1", r"\1", s)


def load_connection():
    ws = openpyxl.load_workbook(SRC / "Raaga_Connection.xlsx").active
    header = {}
    for r in range(1, 12):
        label = str(ws.cell(r, 1).value or "")
        if label.startswith("Chakra Swar"):
            header["swar"] = [str(ws.cell(r, c).value).strip() for c in range(2, 9)]
        if label.startswith("Chakra Scale ( IND"):
            header["scale_ind"] = [str(ws.cell(r, c).value).strip() for c in range(2, 9)]
        if label.startswith("Chakra Scale (WEST"):
            header["scale_west"] = [str(ws.cell(r, c).value).strip() for c in range(2, 9)]
    rows = []
    for r in range(12, ws.max_row + 1):
        cells = [(c - 2, str(ws.cell(r, c).value).strip()) for c in range(2, 9) if ws.cell(r, c).value is not None]
        if cells:
            rows.append((r, cells))
    return header, rows


def load_list():
    ws = openpyxl.load_workbook(SRC / "Raga_List.xlsx")["Sheet1"]
    out = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[1] and r[2] in SWAR_TO_IDX and r[3] in SWAR_TO_IDX:
            out.append({"sr": int(r[0]), "name": str(r[1]).strip(), "vadi": r[2], "samvadi": r[3],
                        "time": (r[4] or "").strip() or None})
    return out


def flagged_safety_names():
    p = ROOT / "knowledge_base/ANAHAT_KnowledgeBase_v3/raaga/structured/raga_safety_metadata.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    names = set()
    for item in d.get("condition_flagged_ragas", []):
        for part in str(item.get("raga", "")).split("/"):
            names.add(norm(part))
    return names


def main():
    header, rows = load_connection()
    lst = load_list()
    by_norm = {}
    for x in lst:
        by_norm.setdefault(norm(x["name"]), []).append(x)
    flagged = flagged_safety_names()

    ragas, stats = [], {"time_attached": 0, "time_mismatch": 0, "time_no_match": 0}
    notes = {"time_mismatch": [], "incomplete": [], "role_unspecified": [], "unmatched": [], "marker_hash": []}

    for row_no, cells in rows:
        raw_name = re.sub(r"^[*#]\s*", "", cells[0][1]).strip()
        name = re.sub(r"\s+", " ", raw_name)
        links = []
        for idx, text in cells:
            marker = "*" if text.startswith("*") else "#" if text.startswith("#") else ""
            links.append({"chakra": CHAKRAS[idx], "chakra_index": idx, "swar": IDX_TO_SWAR[idx], "marker": marker})
        stars = [l for l in links if l["marker"] == "*"]
        plain = [l for l in links if l["marker"] == ""]
        flags = []
        if len(links) == 2 and len(stars) == 1 and len(plain) == 1:
            plain[0]["role"], stars[0]["role"] = "vadi", "sanvadi"
            for l in links:
                l["role_source"] = "connection_table"
        else:
            for l in links:
                l["role"] = "sanvadi" if l["marker"] == "*" and len(links) == 1 else "unspecified"
                l["role_source"] = "connection_table"
            if len(links) == 1:
                flags.append("incomplete_in_source: only one chakra is given for this raga")
                notes["incomplete"].append(name)
            if any(l["marker"] == "#" for l in links):
                flags.append("source_marker_#_undefined: '#' is not explained in the table; treated as a linked chakra with unspecified role")
                notes["marker_hash"].append(name)
        chakra_set = {l["chakra_index"] for l in links}

        # --- attach the list's performance time, only when both sheets agree -----------------
        key = norm(name)
        cand = by_norm.get(key) or by_norm.get(ALIASES.get(key, "\0"))
        if not cand:
            close = difflib.get_close_matches(key, list(by_norm), 1, 0.84)
            cand = by_norm[close[0]] if close else None
        time_info, list_names = None, []
        if cand:
            good = [x for x in cand if {SWAR_TO_IDX[x["vadi"]], SWAR_TO_IDX[x["samvadi"]]} == chakra_set]
            if good:
                list_names = [x["name"] for x in good]
                times = []
                for x in good:
                    if x["time"] and x["time"] not in times:
                        times.append(x["time"])
                time_info = times
                stats["time_attached"] += 1
                if any(l["role"] == "unspecified" for l in links) and len(links) == 2:
                    x = good[0]
                    for l in links:
                        l["role"] = "vadi" if l["swar"] == x["vadi"] else "sanvadi"
                        l["role_source"] = "raga_list"
            else:
                stats["time_mismatch"] += 1
                notes["time_mismatch"].append(f"{name} (row {row_no}) vs list '{cand[0]['name']}' {cand[0]['vadi']}/{cand[0]['samvadi']}")
        else:
            stats["time_no_match"] += 1
        if any(l["role"] == "unspecified" for l in links) and len(links) > 1:
            notes["role_unspecified"].append(name)
        if not time_info:
            notes["unmatched"].append(name)

        ragas.append({
            "id": f"RC-{len(ragas) + 1:03d}", "name": name, "source_row": row_no,
            "norm_name": key, "links": links,
            "traditional_performance_times": time_info or [],
            "traditional_performance_time": " / ".join(time_info) if time_info else None,
            "raga_list_names": list_names,
            "safety_review_flag": key in flagged,
            "data_flags": flags,
            "review_status": "therapist_provided_mapping",
        })

    mapping = {
        "_schema_version": "1.0",
        "_note": ("Chakra -> raga table supplied by the therapist (Musical Treat, Shreyas Joshi; 'Raaga Connection.xlsx'). "
                  "Each raga is linked to the chakra of its Vadi swar and of its Sanvaadi swar. Performance times come from "
                  "'Raga List.xlsx' and are attached only where both sheets agree. The table does not say whether a raga "
                  "suits a Deficient or an Excess chakra: direction is left to the therapist. Decision support only; "
                  "a therapist approves every raga."),
        "source_files": ["Raaga_Connection.xlsx", "Raga_List.xlsx"],
        "chakras": [{"name": CHAKRAS[i], "swar": header["swar"][i], "scale_ind": header["scale_ind"][i],
                     "scale_west": header["scale_west"][i], "primary_swar": IDX_TO_SWAR[i]} for i in range(7)],
        "ranking": {"role_weight": {"vadi": 1.0, "sanvadi": 0.6, "unspecified": 0.8},
                    "multi_chakra_bonus": 0.25, "per_chakra_limit": 5, "total_limit": 12,
                    "_note": "Ranking heuristics for ordering only (not clinical). Tunable by the therapist."},
        "ragas": ragas,
    }
    OUT.write_text(json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8")

    per = {c: {"vadi": 0, "sanvadi": 0, "unspecified": 0} for c in CHAKRAS}
    for r in ragas:
        for l in r["links"]:
            per[l["chakra"]][l["role"]] += 1
    lines = ["# Raga mapping build report", "",
             f"Ragas in the connection table: **{len(ragas)}**  ", f"With a validated performance time from the Raga List: **{stats['time_attached']}**  ",
             f"Name found but swars disagree between the sheets (time NOT attached): **{stats['time_mismatch']}**  ",
             f"No matching name in the Raga List: **{stats['time_no_match']}**", "", "## Ragas per chakra", "",
             "| Chakra | Vadi | Sanvadi | Role unspecified | Total |", "|---|---|---|---|---|"]
    for c in CHAKRAS:
        p = per[c]
        lines.append(f"| {c} | {p['vadi']} | {p['sanvadi']} | {p['unspecified']} | {sum(p.values())} |")
    lines += ["", "## Needs the therapist's attention", "",
              "### Role (Vadi/Sanvaadi) not clear in the connection table", ", ".join(notes["role_unspecified"]) or "none", "",
              "### Only one chakra given", ", ".join(notes["incomplete"]) or "none", "",
              "### '#' marker with no legend", ", ".join(notes["marker_hash"]) or "none", "",
              "### Same raga name, but the two sheets give different Vadi/Samvadi (time not attached)", ""]
    lines += [f"- {x}" for x in notes["time_mismatch"]] or ["none"]
    lines += ["", "### Ragas without a performance time", ", ".join(notes["unmatched"]) or "none", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(stats), "ragas:", len(ragas))


if __name__ == "__main__":
    main()
