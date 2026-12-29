"""Multi-reference Chinese corpus BLEU-4 (SacreBLEU, explicitly separated characters)."""
from sacrebleu.metrics import BLEU

def characters(sentence):
    return " ".join("".join(sentence.split()))

def score(predictions, references):
    assert len(predictions)==len(references)>0 and all(rs for rs in references)
    metric = BLEU(lowercase=False, tokenize="none", smooth_method="exp", effective_order=False, force=True)
    hyps = [characters(s) for s in predictions]
    # None means this sentence has fewer reference translations than another one.
    refs = [[characters(rs[j]) if j<len(rs) else None for rs in references]
            for j in range(max(map(len,references)))]
    result = metric.corpus_score(hyps,refs)
    return dict(bleu=result.score,signature=str(metric.get_signature()),sentences=len(hyps),
                distinct_references=sum(map(len,references)), counts=result.counts, totals=result.totals,
                precisions=result.precisions,brevity_penalty=result.bp,
                hyp_chars=result.sys_len, effective_ref_chars=result.ref_len)

def rescore(rows):
    return score([r["prediction"] for r in rows],[r["refs"] for r in rows])
