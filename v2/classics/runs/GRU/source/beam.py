"""Same beam selection and label smoothing as the main translation run."""
import torch
from torch.nn import functional
from corpus import PAD,BOS,EOS,UNK
MAXIMUM=128

def smooth_loss(logits, labels, smooth=0.1):
    """Uniform smoothing over all classes. Only non-PAD positions count."""
    p = functional.log_softmax(logits, dim=-1)
    nll = -p.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    per_token = (1.0 - smooth) * nll - smooth * p.mean(-1)
    valid = labels.ne(PAD).float()
    return (per_token * valid).sum() / valid.sum()


def repeat(tensor, count):
    return tensor.unsqueeze(1).expand(-1, count, *tensor.shape[1:]).reshape(-1, *tensor.shape[1:]).contiguous()


@torch.no_grad()
def translate(model, source, beam=4, alpha=0.8, max_len=48, trace=False):
    """Batched beam search, retaining finished paths with length-normalized scores.

    Each beam accumulates log probabilities. Finished paths can only emit EOS
    again at zero cost; their length and score stay fixed. The first EOS ends a
    sentence.
    """
    assert not model.training and 0 < max_len <= MAXIMUM
    b = source.size(0)
    dev = source.device
    bank,cache=model.start(source,beam)
    vocab_size = model.tgt.num_embeddings
    size = b * beam
    cursor = torch.arange(b, device=dev).view(-1, 1) * beam
    seq = torch.full((size, 1), BOS, dtype=torch.long, device=dev)
    blocked = torch.zeros(vocab_size, dtype=torch.float32)
    blocked[PAD] = blocked[BOS] = blocked[UNK] = -1e9
    blocked = blocked.to(dev)
    keep = torch.full((vocab_size,), -1e9)
    keep[EOS] = 0
    keep = keep.to(dev)
    raw = torch.full((b, beam), -1e9)
    raw[:, 0] = 0.
    raw = raw.to(dev)
    lengths = torch.zeros_like(raw)
    done = torch.zeros((size,), device=dev, dtype=torch.bool)
    assert not trace
    for step in range(max_len):
        logits, updated = model.step(seq[:,-1].contiguous(),step,bank,cache)
        logp = functional.log_softmax(logits, dim=-1) + blocked
        logp = torch.where(done[:, None], keep[None, :], logp)
        candidate = raw[:, :, None] + logp.view(b, beam, -1)
        new_lengths = lengths + (~done).float().view(b, beam)
        factor = ((5. + new_lengths) / 6.) ** alpha
        scores = candidate / factor.unsqueeze(-1)
        best = torch.topk(scores.reshape(b, -1), beam, dim=1).indices
        prev = torch.div(best, vocab_size, rounding_mode="floor")
        words = (best - prev * vocab_size).reshape(-1)
        parent = (cursor + prev).reshape(-1)
        lengths = new_lengths.gather(1, prev)
        raw = candidate.reshape(b, -1).gather(1, best)
        seq = torch.cat((seq.index_select(0, parent), words[:, None]), dim=1)
        done = words.eq(EOS)
        cache=[z.index_select(0,parent) for z in updated]
        if (step+1) % 4 == 0 and bool(done.all().item()):
            break
    # Scores already sorted. Prefer the best completed hypothesis if available.
    outputs = seq.view(b, beam, -1).cpu().tolist()
    att = None
    result = []
    for i, options in enumerate(outputs):
        pick = next((j for j, seq in enumerate(options) if EOS in seq), 0)
        path = options[pick][1:]
        ended = EOS in path
        chosen = path[:path.index(EOS)] if ended else path
        result.append((chosen, ended, None if att is None else att[i, pick, :len(chosen)]))
    return result
