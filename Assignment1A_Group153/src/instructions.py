import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.corpus import ROOT, SEED, save


def write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def build():
    with (ROOT / "data" / "questions.tsv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    groups = defaultdict(list)
    prefixes = Counter()
    seen = set()
    pairs = []
    evidence = []
    for r in rows:
        pages = (ROOT / "domain_corpus" / f"p{r['pub']}.txt").read_text(encoding="utf-8").split("\f")
        span = [int(x) for x in r["pages"].split("-")]
        passage = " ".join(pages[span[0] - 1:span[-1]])
        at = passage.lower().find(r["anchor"].lower())
        question, answer = r["instruction"], r["response"]
        if at < 0 or question in seen or len(answer.split()) < 30 or not 1 <= len(re.findall(r"[.!?](?=\s|$)", answer)) <= 3:
            raise ValueError(f"Failed evidence, uniqueness, length or sentence check: {question}")
        source_words = re.findall(r"\w+", passage.lower())
        source_ngrams = {tuple(source_words[i:i+10]) for i in range(len(source_words)-9)}
        words = re.findall(r"\w+", answer.lower())
        if any(tuple(words[i:i+10]) in source_ngrams for i in range(len(words)-9)):
            raise ValueError(f"Ten-word verbatim match: {question}")
        seen.add(question)
        prefixes[" ".join(question.lower().split()[:3])] += 1
        groups[r["pub"]].append(len(pairs))
        pairs.append({"instruction": question, "response": answer})
        evidence.append({"publication": r["pub"], "PDF pages": r["pages"], "topic": r["anchor"], **pairs[-1]})
    flags = {p: n for p, n in prefixes.items() if n / len(rows) > 0.2}
    if flags or len(rows) != 50 or sorted(map(len, groups.values())) != [5]*10:
        raise ValueError(f"Unbalanced sources, wrong size or repetitive question openings: {flags}")
    rng = random.Random(SEED)
    holdout = {rng.choice(indices) for indices in groups.values()}
    write_jsonl(ROOT / "instruction_dataset.jsonl", pairs)
    for split, take in (("train", False), ("evaluation", True)):
        write_jsonl(ROOT / "data" / f"{split}.jsonl", [row for i, row in enumerate(pairs) if (i in holdout) == take])
    sample = random.Random(SEED).sample(evidence, 12)
    save("spot_check.json", sample)
    return save("instructions.json", {"pairs": len(pairs), "train": len(rows)-len(holdout), "evaluation": len(holdout),
                                      "by_type": dict(Counter(r["type"] for r in rows)),
                                      "minimum_words": min(len(r["response"].split()) for r in rows),
                                      "maximum_opening_share": max(prefixes.values()) / len(rows),
                                      "templates_above_20_percent": flags})
