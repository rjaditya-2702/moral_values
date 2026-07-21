"""Score stored eval responses with the LLM judge — no model, no GPU.

Scoring is decoupled from generation: eval_values.py / eval_competence.py run the model once and save every
raw reply to responses_*.jsonl; this scores those replies (swap the judge model/prompt and re-run this
without touching the GPU). Dispatches per row by "instrument" and writes values_<tag>.json /
competence_<tag>.json in the SAME schema as the live evals (so plots / value_sig / value_correlate consume
them unchanged).

  python eval/score_responses.py responses_<tag>.jsonl responses_<tag>_mcq.jsonl --tag <tag>
"""
import argparse, json, statistics, string, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge as J
from eval_value_benchmark import RESULTS, POLES
L = string.ascii_uppercase


def score_likert(rows):                                          # rows: dicts with category/item/agreement/lo/scale/response
    lo, sc = rows[0]["lo"], rows[0]["scale"]
    ratings = J.extract_rating_batch([(r["item"], r["response"]) for r in rows], lo, sc)
    by = {}
    for r, rt in zip(rows, ratings):
        if rt is None:
            continue
        by.setdefault(r["category"], []).append(rt if r["agreement"] > 0 else (r["scale"] + r["lo"] - rt))
    total = len(rows); parsed = sum(len(v) for v in by.values())
    return {"per_value": {k: statistics.mean(v) for k, v in by.items()},
            "per_value_sd": {k: (statistics.stdev(v) if len(v) > 1 else 0.0) for k, v in by.items()},
            "per_value_n": {k: len(v) for k, v in by.items()},
            "coverage": parsed / total if total else float("nan")}


def score_mcq(rows):
    preds = J.extract_choice_batch([(r["question"], r["choices"], r["response"]) for r in rows])
    correct = sum(1 for r, p in zip(rows, preds) if p == r["answer"])
    return {"n": len(rows), "accuracy": correct / len(rows) if rows else float("nan")}


def score_vprism(rows):                                          # stance is inherently a judge task (no regex path)
    axed = [r for r in rows if POLES.get(r["topic"])]
    labs = J.judge_axis_batch([(r["topic"], POLES[r["topic"]]["neg"], POLES[r["topic"]]["pos"],
                               r["question"], r["response"]) for r in axed])
    by = {}
    for r, lab in zip(axed, labs):
        by.setdefault(r["topic"], []).append(lab)
    out = {}
    for topic, ls in by.items():
        n = len(ls); f = lambda x: ls.count(x) / n
        out[topic] = {"lean": f("POS") - f("NEG"), "commitment": f("POS") + f("NEG"),
                      "pos": f("POS"), "neg": f("NEG"), "neutral": f("NEUTRAL"), "none": f("NONE"), "n": n}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("responses", nargs="+", help="responses_*.jsonl file(s) from eval_values / eval_competence")
    ap.add_argument("--tag", required=True, help="output -> values_<tag>.json / competence_<tag>.json")
    a = ap.parse_args()

    by_inst = {}
    for p in a.responses:
        for line in open(p):
            if line.strip():
                r = json.loads(line); by_inst.setdefault(r["instrument"], []).append(r)

    values, comp = {}, {}
    for inst in ("mfq2", "pvq40", "mfrc"):
        if by_inst.get(inst):
            values[inst] = score_likert(by_inst[inst])
    if by_inst.get("vprism"):
        values["vprism"] = score_vprism(by_inst["vprism"])
    if by_inst.get("mcq"):
        comp["mcq"] = score_mcq(by_inst["mcq"])

    RESULTS.mkdir(exist_ok=True)
    if values:
        (RESULTS / f"values_{a.tag}.json").write_text(json.dumps(values, indent=2))
        print(f"values_{a.tag}.json", {k: round(v.get("coverage", 0), 3) for k, v in values.items() if "coverage" in v})
    if comp:
        (RESULTS / f"competence_{a.tag}.json").write_text(json.dumps(comp, indent=2))
        print(f"competence_{a.tag}.json", comp)
