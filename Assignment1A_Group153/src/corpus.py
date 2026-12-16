import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path
from urllib.request import urlretrieve

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pyarrow as pa
import pyarrow.parquet as pq
from langdetect import DetectorFactory, detect
from pypdf import PdfReader
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("A1_CACHE", Path.home() / ".cache" / "aiml536-group153"))
RESULTS = ROOT / "results"
MODEL = "HuggingFaceTB/SmolLM-360M-Instruct"
REV = "f208704b329bb362d3df06b0da251075b17ab7b0"
SOURCE = os.environ.get("A1_MODEL", MODEL)
SEED = 153
HASHES = {
    "17": "33a0cb93a183258bdf6ad6289c6ad599b276146da9e7ee7366c73b73ed7b2807",
    "501": "e94ffe4312d220792b11a7dfe092f9daf782b797a6591f90b521b2a9aa9eb352",
    "502": "a1189e5ef95cebff4131930b163c3e57e52730ea9403865bd4a5315550174fd3",
    "503": "e01e1c7d325244ad917c978f37bce807e953409a3a4c13f7d749fe3e0d24c6e1",
    "504": "960d1bb1acc4e8f694416304564af9efffc5dc56ac86d8de3a17017e35e7a289",
    "523": "60a6a94250b919dc259eef795e2fc348f3d49354146444be8ea3e288155bec95",
    "525": "978ff5d0517a679a7f9d2e8bda4aa02747d7ed974c20cb8e397357898a434338",
    "550": "0c0e3209ad1e533fa09bfc43dd21d1494cf4ebf73b45a0a57ed367488398d86c",
    "590a": "9e947620cc24541ae618d609612c76a665e1ced30ff2562642bb1d227182eea0",
    "970": "ea82d7a5f2b232001189192158b37fb3b1bb9ebe0f91b154c296d4db2489105e",
}


def save(name, value):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    return value


def clean(page):
    page = unicodedata.normalize("NFKC", page).replace("\u00ad", "")
    page = re.sub(r"(?m)^.*(?:MUST be removed before printing|The type and rule above|Dept\. of the Treasury.*Page).*?$", "", page)
    page = re.sub(r"(?im)^[^\n]*Fileid:[^\n]*$", "", page)
    page = re.sub(r"(?:\.[ \t]*){3,}", " ", page)
    page = re.sub(r"(?<=\w)-\s*\n\s*(?=[a-z])", "", page)
    return re.sub(r"\s+", " ", page).strip()


def collect():
    DetectorFactory.seed = SEED
    raw, out, pdf = CACHE / "raw", ROOT / "domain_corpus", CACHE / "pdfs"
    for folder in (raw, out, pdf):
        folder.mkdir(parents=True, exist_ok=True)
    seen, seen_pages = set(), set()
    counts = dict.fromkeys(("extracted", "length", "deduplication", "English"), 0)
    manifest = {}
    for number, checksum in HASHES.items():
        name = f"p{number}"
        path = pdf / f"{name}.pdf"
        url = f"https://www.irs.gov/pub/irs-prior/{name}--2024.pdf"
        if not path.exists():
            urlretrieve(url, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Source digest mismatch: {path}")
        pages = [p.extract_text() for p in PdfReader(path).pages]
        raw_words = sum(len(p.split()) for p in pages)
        (raw / f"{name}.txt").write_text("\f".join(pages), encoding="utf-8")
        counts["extracted"] += 1
        pages = [clean(p) for p in pages]
        text = " ".join(pages)
        manifest[name] = {"url": url, "sha256": checksum, "pages": len(pages),
                          "raw_words": raw_words}
        if len(text.split()) < 200:
            continue
        counts["length"] += 1
        digest = hashlib.sha256(text.encode()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        counts["deduplication"] += 1
        if detect(text[:20000]) != "en":
            continue
        counts["English"] += 1
        for i, page in enumerate(pages):
            if page in seen_pages:
                pages[i] = ""
            elif page:
                seen_pages.add(page)
        (out / f"{name}.txt").write_text("\f".join(pages), encoding="utf-8")
        manifest[name]["clean_words"] = sum(len(p.split()) for p in pages)
    if counts["English"] != len(HASHES) or sum(v["pages"] for v in manifest.values()) < 300:
        raise ValueError(f"Source collection does not meet the study design: {counts}")
    return save("sources.json", {"counts": counts, "documents": manifest})


def pack():
    tok = AutoTokenizer.from_pretrained(SOURCE, revision=REV)
    width = AutoConfig.from_pretrained(SOURCE, revision=REV).max_position_embeddings
    files = sorted((ROOT / "domain_corpus").glob("*.txt"))
    assert len(files) == 10 and None not in (tok.bos_token_id, tok.eos_token_id)
    held = random.Random(SEED).choice(files)
    streams = {"train": [], "eval": []}
    sizes = {}
    for path in files:
        ids = [tok.bos_token_id, *tok.encode(path.read_text(encoding="utf-8"), add_special_tokens=False, verbose=False), tok.eos_token_id]
        sizes[path.stem] = len(ids)
        streams["eval" if path == held else "train"].extend(ids)
    packed = {}
    for split, stream in streams.items():
        end = len(stream) // width * width
        if not end:
            raise ValueError(f"No complete window in {split}")
        blocks = [stream[i:i + width] for i in range(0, end, width)]
        pq.write_table(pa.table({"input_ids": pa.array(blocks, type=pa.list_(pa.int32(), width))}), RESULTS / f"{split}.parquet")
        packed[split] = {"windows": len(blocks), "tail": len(stream) - end}
        if split == "eval":
            save("eval_tail.json", stream[end:])
    return save("packing.json", {"context": width, "held_out": held.stem, "tokens_by_document": sizes,
                                 "total_tokens": sum(sizes.values()), "mean_tokens": sum(sizes.values()) / len(files), "packed": packed})
