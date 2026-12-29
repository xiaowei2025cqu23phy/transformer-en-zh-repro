"""Read-only CPU probe of eight fixed test groups. Run with Python 3.12 and -B."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path.insert(0, str(V2))

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

import corpus
import network

RUN = V2 / "runs" / "完整"
VOCAB = V2 / "data" / "vocab.json"
DECODE = dict(beam=4, alpha=0.8, max_len=48, trace=True)
ATOL = 5e-6

# Fixed from the task's example list, before inspecting weights. Target positions
# count generated Unicode characters from one. First source anchor is the encoder
# query. Expectations do NOT affect decoding, the ranking or which rows survive.
CASES = {
    138: ("地点疑问", [(4, "哪", "where"), (5, "里", "where")]),
    27: ("否定", [(5, "不", "not")]),
    123: ("条件", [(1, "如", "if"), (2, "果", "if")]),
    228: ("时间从句", [(7, "前", "before")]),
    126: ("时间从句误译", [(6, "前", "before"), (7, "面", "before")]),
    70: ("距离疑问", [(5, "多", "how"), (6, "远", "far")]),
    2753: ("原因从句", [(1, "因", "because"), (2, "为", "because")]),
    409: ("原示例复核", [(5, "哪", "where")]),
}


def verify_inputs():
    """Check the official files and all group identities, without re-decoding them."""
    lock = corpus.load(V2 / "locked.json")
    record = lock["models"]["完整"]
    metrics = corpus.load(RUN / "test_metrics.json")
    config = corpus.load(RUN / "config.json")
    assert record["epoch"] == metrics["best_epoch"] == 26
    assert config["positions"] and not config["pretrained"]
    assert config["heads"] == network.HEADS == 4
    assert config["decoder_layers"] == config["encoder_layers"] == network.DEPTH == 2
    assert DECODE == dict(beam=config["beam"], alpha=config["length_penalty"],
                          max_len=config["max_output"], trace=True)
    assert all(config[k] == v for k, v in lock["params"].items())
    assert metrics["checkpoint_sha256"] == record["best_sha256"]
    assert metrics["test_sha256"] == lock["test_sha256"]
    expected = {
        V2 / "locked.json": metrics["lock_sha256"],
        V2 / "network.py": lock["scripts"]["network.py"],
        V2 / "corpus.py": lock["scripts"]["corpus.py"],
        V2 / "data" / "audit.json": lock["corpus_sha256"],
        V2 / "data" / "test.jsonl": lock["test_sha256"],
        VOCAB: record["vocab_sha256"],
        RUN / "config.json": record["config_sha256"],
        RUN / "best.pt": record["best_sha256"],
        RUN / "test_predictions.jsonl": metrics["predictions_sha256"],
    }
    for path, digest in expected.items():
        assert corpus.sha(path) == digest, f"Input hash mismatch: {path}"
    sources = {p.relative_to(V2).as_posix(): h for p, h in expected.items()}
    for path in (RUN / "test_metrics.json", RUN / "cross_attention.npz",
                 V2 / "artifacts" / "attention.json", Path(__file__).resolve()):
        sources[path.relative_to(V2).as_posix()] = corpus.sha(path)
    vocab = corpus.load(VOCAB)
    groups = corpus.group(corpus.read("test"))
    with (RUN / "test_predictions.jsonl").open(encoding="utf-8") as fp:
        rows = [json.loads(line) for line in fp]
    assert len(groups) == len(rows) == metrics["sentences"] == 3010
    for i, (g, row) in enumerate(zip(groups, rows), 1):
        assert row["id"] == i and all(row[k] == v for k, v in g.items()), i
        assert "".join(vocab["zh"][t] for t in row["generated_ids"]) == row["prediction"], i
    return config, vocab, rows, sources


class ProbeTranslator(network.Translator):
    """Observe the tensors that the original translate() actually consumes."""
    def decode_step(self, last, offset, projected, mask, cache):
        logits, cross, updated = super().decode_step(last, offset, projected, mask, cache)
        assert offset == len(self.cross_steps)
        self.cross_steps.append(cross[:, :, 0, :].clone())  # parent, head, source
        self.last_ids.append(last[:, 0].tolist())
        return logits, cross, updated


class BeamChoices(TorchFunctionMode):
    """Pass through all torch operations, observing the original beam's topk.

    The flat index in network.translate is parent * target_vocab_size + token.
    No replacement of scoring, masking, tie breaking or beam pruning is needed.
    """
    def __init__(self):
        self.steps = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.topk:
            assert result.indices.shape == (1, DECODE["beam"])
            self.steps.append((result.indices[0].tolist(), result.values[0].tolist()))
        return result


def selected_path(model, choices, tokens, target_vocab):
    """Follow beam parents from the final choice back to BOS, including first EOS."""
    assert len(choices.steps) == len(model.cross_steps) == len(model.last_ids)
    paths = [[corpus.BOS] for _ in range(DECODE["beam"])]
    history = []
    for (indices, scores), last in zip(choices.steps, model.last_ids):
        assert [seq[-1] for seq in paths] == last
        edges = [divmod(j, len(target_vocab)) for j in indices]
        paths = [paths[parent] + [word] for parent, word in edges]
        history.append((edges, scores))
    pick = next(i for i, seq in enumerate(paths) if corpus.EOS in seq)
    assert paths[pick][1:paths[pick].index(corpus.EOS)] == tokens
    slot, reverse_path, reverse_weights = pick, [], []
    for t in reversed(range(len(history))):
        edges, scores = history[t]
        parent, word = edges[slot]
        # Finished beams retain EOS at no cost. Ignore these artificial repeats.
        if t <= len(tokens):
            reverse_path.append(dict(step=t+1, parent_slot=parent, child_slot=slot,
                                     input_id=model.last_ids[t][parent], emitted_id=word,
                                     emitted=target_vocab[word], normalized_score=scores[slot]))
            reverse_weights.append(model.cross_steps[t][parent])
        slot = parent
    path = reverse_path[::-1]
    assert slot == 0
    assert [p["emitted_id"] for p in path] == tokens + [corpus.EOS]
    assert [p["input_id"] for p in path] == [corpus.BOS] + tokens
    beam = dict(total_steps=len(history), selected_final_slot=pick,
                final_hypotheses=[dict(ids=seq[1:seq.index(corpus.EOS)] if corpus.EOS in seq
                                       else seq[1:], finished=corpus.EOS in seq,
                                       normalized_score=history[-1][1][j])
                                  for j, seq in enumerate(paths)], path=path)
    # The terminal target EOS is not a generated Chinese character.
    return beam, torch.stack(reverse_weights[::-1][:-1], dim=1)


def checked_error(observed, expected):
    actual = np.asarray(observed)
    reference = np.asarray(expected)
    np.testing.assert_allclose(actual, reference, rtol=0, atol=ATOL, equal_nan=False)
    return float(np.max(np.abs(actual - reference)))


def ranked(row, src, k=2):
    order = np.argsort(-row, kind="stable")[:k]
    return [dict(position=int(j), token=src[j], weight=float(row[j])) for j in order]


def summarize_heads(per_head, src, labels, first_index):
    heads = per_head.numpy()
    mean = per_head.mean(0).numpy()
    assert heads.shape == (4, len(labels), len(src))
    assert np.isfinite(heads).all() and heads.min() >= 0 and heads.max() <= 1
    errors = [checked_error(x.sum(-1), np.ones(x.shape[:-1])) for x in (heads, mean)]
    rows = []
    for i, label in enumerate(labels):
        top2 = ranked(mean[i], src)
        tops = [ranked(h[i], src, 1)[0] for h in heads]
        rows.append(dict(index=i+first_index, token=label, top1=top2[0], top2=top2[1],
                         head_top1=tops, heads_matching_top1=sum(
                             p["position"] == top2[0]["position"] for p in tops)))
    return dict(layer=network.DEPTH, per_head=heads.tolist(), mean=mean.tolist(),
                rows=rows, max_row_sum_error=max(errors))


def probe(model, row, vocab, src_index, archived):
    number = row["id"]
    phenomenon, focus = CASES[number]
    words = corpus.source_tokens(row["en"])
    assert " ".join(words) == row["key"] and corpus.partition(row["key"]) == "test"
    src_ids = corpus.encode(words, src_index)
    src = [vocab["en"][j] for j in src_ids]
    assert src_ids.count(corpus.UNK) == row["source_unk"] == 0
    source = torch.tensor([src_ids], dtype=torch.long, device="cpu")
    model.cross_steps, model.last_ids, encoder = [], [], []
    hook = model.enc[-1].self_attn.register_forward_hook(
        lambda module, args, result: encoder.append(result[1][0].clone()))
    try:
        with BeamChoices() as choices:
            ids, ended, trace = network.translate(model, source, **DECODE)[0]
    finally:
        hook.remove()
    chars = [vocab["zh"][t] for t in ids]
    prediction = "".join(chars)
    same_text = prediction == row["prediction"]
    same_ids = ids == row["generated_ids"]
    assert same_text and same_ids, number
    assert ended and not row["stopped_by_limit"] and len(encoder) == 1
    beam, heads = selected_path(model, choices, ids, vocab["zh"])
    # Independent causal replay of the *generated* prefix, never the reference.
    prefix = torch.tensor([[corpus.BOS] + ids[:-1]], dtype=torch.long, device="cpu")
    _, replay = model(source, prefix, return_weights=True)
    cross = summarize_heads(heads, src, chars, 1)
    enc = summarize_heads(encoder[0], src, src, 0)
    checks = dict(prediction_equal=same_text, generated_ids_equal=same_ids, reached_eos=ended,
                  mean_vs_translate_max_abs=checked_error(cross["mean"], trace),
                  per_head_vs_prefix_max_abs=checked_error(heads, replay[0]),
                  mean_vs_npz_max_abs=checked_error(cross["mean"], archived[str(number)]))
    if number == 409:
        old = corpus.load(V2 / "artifacts" / "attention.json")
        assert old["test_id"] == number and old["source_labels"] == src and old["output"] == chars
        checks["mean_vs_409_json_max_abs"] = checked_error(cross["mean"], old["weights"])
    enc["query_position"] = src.index(focus[0][2])
    for step, char, anchor in focus:
        r = cross["rows"][step-1]
        assert r["token"] == char and src.count(anchor) == 1
        pos = src.index(anchor)
        values = cross["mean"][step-1]
        ranking = sorted(range(len(src)), key=lambda j: -values[j])
        r["anchor"] = dict(token=anchor, position=pos, weight=values[pos],
                           rank=ranking.index(pos)+1,
                           heads_matching=sum(h["position"] == pos for h in r["head_top1"]))
    result = dict(id=number, phenomenon=phenomenon, en=row["en"], key=row["key"],
                  source_tokens=src, source_ids=src_ids, target_tokens=chars, generated_ids=ids,
                  prediction=prediction, saved_prediction=row["prediction"], refs=row["refs"],
                  originals=row["originals"], lines=row["lines"], attributions=row["attributions"],
                  focus_steps=[f[0] for f in focus], beam=beam,
                  cross_attention=cross, encoder_self_attention=enc, checks=checks)
    return result


def write_focus(cases):
    """Spreadsheet-friendly overview. All raw tensors and positions remain in JSON."""
    records = []
    for case in cases:
        for step in case["focus_steps"]:
            r = case["cross_attention"]["rows"][step-1]
            record = dict(test_id=case["id"], phenomenon=case["phenomenon"], step=step,
                          character=r["token"], prediction=case["prediction"])
            for name in ("anchor", "top1", "top2"):
                record.update({f"{name}_{k}": v for k, v in r[name].items()})
            for i, h in enumerate(r["head_top1"], 1):
                record.update({f"H{i}_{k}": v for k, v in h.items()})
            records.append(record)
            print(f'#{case["id"]} {r["token"]}  ' + "  ".join(
                f'{r[k]["token"]} {r[k]["weight"]:.6%}' for k in ("top1", "top2")))
    with (HERE / "focus.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


@torch.inference_mode()
def main(data_only=False):
    if not __debug__:
        raise RuntimeError("Run without -O so all consistency checks are active.")
    torch.set_num_threads(1)
    config, vocab, rows, sources = verify_inputs()
    ck = torch.load(RUN / "best.pt", map_location="cpu", weights_only=True)
    assert ck["epoch"] == 26 and ck["config"] == config
    model = ProbeTranslator(len(vocab["en"]), len(vocab["zh"]), positions=True).cpu()
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == config["parameters"]
    src_index = {t: i for i, t in enumerate(vocab["en"])}
    with np.load(RUN / "cross_attention.npz", allow_pickle=False) as archived:
        cases = [probe(model, rows[n-1], vocab, src_index, archived) for n in CASES]
    checks = dict(test_groups_verified=len(rows), decoded_groups=len(cases),
                  generated_steps=sum(len(c["generated_ids"]) for c in cases),
                  predictions_equal=sum(c["checks"]["prediction_equal"] for c in cases),
                  absolute_tolerance=ATOL)
    for key in ("mean_vs_translate_max_abs", "mean_vs_npz_max_abs", "per_head_vs_prefix_max_abs"):
        checks[key] = max(c["checks"][key] for c in cases)
    checks["max_row_sum_error"] = max(c[k]["max_row_sum_error"] for c in cases
                                      for k in ("cross_attention", "encoder_self_attention"))
    for rel, digest in sources.items():
        assert corpus.sha(V2 / rel) == digest, f"Input changed during probe: {rel}"
    result = dict(model="完整", epoch=ck["epoch"], parameters=config["parameters"],
                  runtime=dict(device="cpu", precision="float32", python=sys.version.split()[0],
                               torch=str(torch.__version__), numpy=np.__version__, threads=1),
                  decode=DECODE, selected_test_ids=list(CASES), main_panels=[138, 27, 123],
                  before_panels=[228, 126], encoder_panel=70,
                  input_sha256_relative_to_v2=sources, checks=checks,
                  layout=dict(source="0-based incl. <bos>, punctuation, <eos>",
                              target="1-based generated characters, excluding <bos> and <eos>",
                              per_head="[head, query, source], head order H1..H4",
                              mean="[query, source], float32 arithmetic mean of four heads",
                              query="cross: emitted target step; encoder: source position",
                              beam="0-based slots; path includes first EOS, excludes repeated EOS",
                              rank="all source positions, descending weight, stable by position"),
                  cases=cases)
    corpus.dump(HERE / "summary.json", result)
    write_focus(cases)
    print(json.dumps(checks, ensure_ascii=False))
    if not data_only:
        from plot_panels import render
        render(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true", help="Skip plotting and font loading.")
    main(parser.parse_args().data_only)
