"""Parse ManyThings cmn-eng.zip, keep all credits, split by normalized source, fit on train only."""
from __future__ import annotations
from collections import Counter
import datetime as dt
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import unicodedata as ud
import zipfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
SOURCE = "https://www.manythings.org/anki/cmn-eng.zip"
RAW_HASH = {
    "cmn-eng.zip":"d606361aa7312dcdfb15ef4fc51cb1e7ed8bc2dc608a7b192626cd36e8403106",
    "cmn.txt":"d766002332a8f21099afd7427138d44f06bed7486a18f7f0f26f217092667d73",
    "_about.txt":"262eaba34251ebb2e7c5d514c5a2b856fe6eec058cee957d22a6c6129947a228",
}
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD, BOS, EOS, UNK = range(4)
TOKEN = re.compile(r"\w+|[^\w\s]",re.UNICODE)
MIN_FREQ = 2
SPLITS = ("train", "val", "test")
DEMO = "Where is your dog?"
EXAMPLE_RULE = "test groups 1,126,251,376,501,626,751,876 in SHA256 order + predeclared dog demo"
POSITIONS = [1 + 125*i for i in range(8)]

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")

def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf-8"))
    os.replace(tmp,path)

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def jsonlines(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        for obj in rows:
            out.write(json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    os.replace(tmp,path)

def source_tokens(s):
    return TOKEN.findall(ud.normalize("NFKC",s).lower().replace("’","'").replace("‘","'"))

def key(s):
    return " ".join(source_tokens(s))

def digest(k):
    return hashlib.sha256(k.encode("utf-8")).hexdigest()

def partition(k):
    # This one public classroom prompt must stay out of training and tuning.
    if k == key(DEMO):
        return "test"
    bucket = int(digest(k),16) % 10
    return "train" if bucket < 8 else ("val" if bucket == 8 else "test")

def vocab(rows):
    result = {}
    for k in ("en","zh"):
        freq = Counter(t for row in rows for t in (row["key"].split() if k=="en" else row["zh"]))
        result[k] = SPECIAL + sorted((t for t,n in freq.items() if n >= MIN_FREQ), key=lambda t:(-freq[t],t))
    return result

def group(rows):
    groups = {}
    for r in rows:
        obj = groups.setdefault(r["key"], dict(en=r["en"],key=r["key"],refs=[],originals=[],lines=[],attributions=[]))
        if r["zh"] not in obj["refs"]:
            obj["refs"].append(r["zh"])
        obj["lines"].append(r["line"])
        obj["originals"].append(r["zh_raw"])
        obj["attributions"].append(r["attribution"])
    return list(groups.values())

def read(k):
    stats = load(DATA/"audit.json")["splits"][k]
    path = DATA/(k+".jsonl")
    if sha(path) != stats["sha256"]:
        raise ValueError("SHA-256 mismatch: "+k)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows)==stats["pairs"] and all(key(r["en"])==r["key"] and partition(r["key"])==k for r in rows)
    return rows

def encode(values, index):
    return [BOS] + [index.get(t,UNK) for t in values] + [EOS]

def prepare():
    from opencc import OpenCC
    converter = OpenCC("t2s")
    assert version("opencc-python-reimplemented") == "0.1.7"
    for name, h in RAW_HASH.items():
        if sha(RAW/name) != h:
            raise ValueError(f"Raw corpus checksum mismatch {name}")
    with zipfile.ZipFile(RAW/"cmn-eng.zip") as z:
        for name in ["cmn.txt","_about.txt"]:
            assert z.read(name) == (RAW/name).read_bytes()
    raw = (RAW/"cmn.txt").read_text(encoding="utf-8").splitlines()
    assert len(raw)==32028
    parts = {k:[] for k in SPLITS}
    changed = 0
    for i,line in enumerate(raw,1):
        en, zh, credit = line.split("\t")
        assert en.strip() and zh.strip() and credit.startswith("CC-BY 2.0 (France) Attribution: tatoeba.org ")
        clean = converter.convert(ud.normalize("NFC",zh))
        clean = "".join(clean.split())
        assert clean
        changed += clean != zh
        k = key(en)
        assert k
        parts[partition(k)].append(dict(line=i, en=en, key=k, zh_raw=zh, zh=clean, attribution=credit))
    voc = vocab(parts["train"])
    dump(DATA/"vocab.json", voc)
    tok = dict(source="English NFKC, lower, curly apostrophes to straight, regex, join tokens with one space",
               regex=TOKEN.pattern, target="Chinese NFC, OpenCC t2s, strip all whitespace, Unicode characters including punctuation",
               opencc="opencc-python-reimplemented==0.1.7", min_frequency=MIN_FREQ, special=SPECIAL,
               order="frequency descending, ties ascending Unicode; separate train vocabularies",
               split="int(SHA256(UTF8(key)).hexdigest(),16)%10; 0..7 train; 8 val; 9 test; dog demo always test",
               example_rule=EXAMPLE_RULE, demo=DEMO)
    dump(DATA/"tokenizer.json",tok)
    audit = dict(source=SOURCE, raw=RAW_HASH, file_date="2026-02-13",
                 download_utc="2026-12-27T17:46:24.740478+00:00", download_done_utc="2026-12-27T17:46:25.813066+00:00",
                 download_basis="Creation and last-write times of supplied .agent/cmn-eng.zip on this computer, not server timestamps",
                 checked_utc=now(), license="CC BY 2.0 France per line; see raw/_about.txt and per-line attribution",
                 raw_lines=len(raw), columns=["en","zh","attribution"], validated_credits=len(raw), rows_changed_zh=changed,
                 filtered=0, truncated=0, splits={}, train_vocab={k:len(v) for k,v in voc.items()},
                 vocab_sha256=sha(DATA/"vocab.json"),tokenizer_sha256=sha(DATA/"tokenizer.json"),parser_sha256=sha(__file__),
                 dog_hash_bucket=int(digest(key(DEMO)),16)%10)
    sets = {}
    for name, rows in parts.items():
        rows.sort(key=lambda r:(digest(r["key"]),r["line"]))
        path = DATA/(name+".jsonl")
        jsonlines(path,rows)
        groups = group(rows)
        sets[name] = {g["key"] for g in groups}
        stats = dict(pairs=len(rows), unique_raw_en=len({r["en"] for r in rows}), groups=len(groups),
                     multi_ref=sum(len(g["refs"])>1 for g in groups), max_refs=max(len(g["refs"]) for g in groups),
                     distinct_refs=sum(len(g["refs"]) for g in groups), sha256=sha(path))
        for k in ("en","zh"):
            units = [r["key"].split() if k=="en" else list(r["zh"]) for r in rows]
            known = set(voc[k])
            n = sum(map(len,units))
            stats[k] = dict(total=n,mean=n/len(units),max=max(map(len,units)),oov=sum(t not in known for s in units for t in s))
            if k=="en":
                stats[k]["mean_words"] = sum(t[0].isalnum() for s in units for t in s)/len(rows)
        audit["splits"][name] = stats
    audit["pairwise_intersections"] = {a+"_"+b:len(sets[a]&sets[b]) for i,a in enumerate(SPLITS) for b in SPLITS[i+1:]}
    assert not any(audit["pairwise_intersections"].values())
    audit["unique_en"] = len(set.union(*sets.values()))
    audit["unique_raw_en"] = len({r["en"] for rows in parts.values() for r in rows})
    assert sum(len(v) for v in parts.values()) == len(raw)
    dump(DATA/"audit.json", audit)
    print(json.dumps(audit,ensure_ascii=False,indent=2))

if __name__=="__main__":
    prepare()
