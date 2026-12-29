"""Read-only replay of the parsing checks, with an independent line-to-split and attribution audit."""
from collections import Counter
from zipfile import ZipFile
from hashlib import sha256
import re, unicodedata as u
from opencc import OpenCC
from corpus import ROOT, DATA, RAW, SPECIAL, sha, load, group, read, dump
def check():
    audit=load(DATA/"audit.json")
    raw=(RAW/"cmn.txt").read_bytes()
    assert sha256(raw).hexdigest()==audit["raw"]["cmn.txt"]
    with ZipFile(RAW/"cmn-eng.zip") as z:
        assert z.testzip() is None
        for f in ["cmn.txt","_about.txt"]:assert z.read(f)==(RAW/f).read_bytes()
    for f,h in audit["raw"].items():assert sha(RAW/f)==h
    lines=raw.decode().splitlines()
    assert len(lines)==audit["raw_lines"]
    norm=OpenCC("t2s")
    owners={}
    rows=set()
    counts={}
    freq=[Counter(),Counter()]
    n_changed=0
    for split in ["train","val","test"]:
        data=read(split)
        entries=group(data)
        s=audit["splits"][split]
        order=[]
        for row in data:
            j=row["line"]
            assert j not in rows
            rows.add(j)
            en,zh,attribution=lines[j-1].split("\t")
            assert (row["en"],row["zh_raw"],row["attribution"])==(en,zh,attribution)
            assert attribution.startswith("CC-BY 2.0 (France) Attribution: tatoeba.org ")
            target=re.sub(r"\s+","",norm.convert(u.normalize("NFC",zh)))
            n_changed+=int(target!=zh)
            words=re.findall(r"\w+|[^\w\s]",u.normalize("NFKC",en).lower().translate({8216:39,8217:39}))
            key=" ".join(words)
            assert target==row["zh"] and key==row["key"] and target and words
            assert owners.setdefault(key,split)==split
            digest=sha256(key.encode()).digest()
            bucket=int.from_bytes(digest,"big")%10
            expected="test" if key=="where is your dog ?" else (["train"]*8+["val","test"])[bucket]
            assert split==expected
            order.append((digest,j))
            if split=="train":
                freq[0].update(words)
                freq[1].update(target)
        assert order==sorted(order)
        counts[split]=dict(pairs=len(data),groups=len(entries),distinct_refs=sum(len(x["refs"]) for x in entries),
                           multi_ref=sum(len(x["refs"])>1 for x in entries))
        assert all(v==s[k] for k,v in counts[split].items())
    assert n_changed==audit["rows_changed_zh"]
    assert rows==set(range(1,len(lines)+1)) and len(owners)==audit["unique_en"]
    voc=load(DATA/"vocab.json")
    for language,f in zip(("en","zh"),freq):
        assert voc[language]==SPECIAL+[w for w,c in sorted(f.items(),key=lambda p:(-p[1],p[0])) if c>=2]
    assert sha(DATA/"vocab.json")==audit["vocab_sha256"] and sha(DATA/"tokenizer.json")==audit["tokenizer_sha256"]
    result=dict(source_sha256=sha(RAW/"cmn.txt"),rows_verified=len(rows),unique_en=len(owners),
                splits=counts,bad_attributions=0,overlap=0,changed_zh=n_changed,missing_or_duplicated_lines=0,
                train_vocab_exact=True,dog_split=owners["where is your dog ?"])
    dump(ROOT/"artifacts"/"corpus_check.json",result)
    print(result)
if __name__=="__main__":check()
