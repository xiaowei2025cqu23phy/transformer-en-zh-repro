"""English words to Chinese characters, a small hand-written Post-LN Transformer."""
import math
import os
VARIANT = os.environ['NMT_VARIANT']
import torch
from torch import nn
import torch.nn.functional as functional
from corpus import PAD, BOS, EOS, UNK

WIDTH, HEADS, INNER, DEPTH, DROP = 256, 4, 1024, 2, 0.1
if VARIANT=='等宽单头': HEADS=1
if VARIANT=="前馈减半": INNER=512
if VARIANT=="关闭随机失活": DROP=0.
DK=32 if VARIANT=="查询键减半" else WIDTH//HEADS
MAXIMUM = 128

def sinusoid():
    position = torch.arange(MAXIMUM, dtype=torch.float32).unsqueeze(1)
    omega = torch.exp(torch.arange(0, WIDTH, 2) * (-math.log(10000.) / WIDTH))
    table = torch.zeros(MAXIMUM, WIDTH)
    table[:, 0::2] = torch.sin(position * omega)
    table[:, 1::2] = torch.cos(position * omega)
    return table.unsqueeze(0)


class Attention(nn.Module):
    """Manual scaled dot-product attention. Mask entries are 0 or a large negative."""
    def __init__(self):
        super().__init__()
        self.query, self.key = [nn.Linear(WIDTH, HEADS*DK) for _ in range(2)]
        self.value, self.out = [nn.Linear(WIDTH, WIDTH) for _ in range(2)]
        self.dropout = nn.Dropout(DROP)

    def heads(self, x):
        return x.reshape(x.size(0), x.size(1), HEADS, x.size(-1)//HEADS).transpose(1, 2)

    def project(self, context):
        return self.heads(self.key(context)), self.heads(self.value(context))

    def attend(self, x, kv, mask):
        q = self.heads(self.query(x))
        k, v = kv
        logits = (q @ k.transpose(-2, -1)) * (1. if VARIANT=='不缩放点积' else DK ** -0.5)
        if mask is not None:
            logits = logits + mask
        weights = torch.softmax(logits, dim=-1)
        mix = self.dropout(weights) @ v
        mix = mix.transpose(1, 2).contiguous().view(x.size(0), x.size(1), WIDTH)
        return self.out(mix), weights

    def forward(self, x, context, mask):
        return self.attend(x, self.project(context), mask)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(WIDTH, INNER)
        self.dropout = nn.Dropout(DROP)
        self.output = nn.Linear(INNER, WIDTH)

    def forward(self, x):
        return self.output(self.dropout(torch.relu(self.input(x))))


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.ff = FeedForward()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.dropout = nn.Dropout(DROP)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, src_mask)[0]))
        return self.norm2(x + self.dropout(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.cross_attn = Attention(), Attention()
        self.ff = FeedForward()
        self.norm1, self.norm2, self.norm3 = [nn.LayerNorm(WIDTH) for _ in range(3)]
        self.dropout = nn.Dropout(DROP)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, tgt_mask)[0]))
        delta, weights = self.cross_attn(x, memory, src_mask)
        x = self.norm2(x + self.dropout(delta))
        return self.norm3(x + self.dropout(self.ff(x))), weights

    def step(self, x, projected, src_mask, past):
        # At time t only keys 0..t exist. No future position can be read.
        kv = self.self_attn.project(x)
        if past is not None:
            kv = tuple(torch.cat((old, new), 2) for old, new in zip(past, kv))
        x = self.norm1(x + self.self_attn.attend(x, kv, None)[0])
        delta, weights = self.cross_attn.attend(x, projected, src_mask)
        x = self.norm2(x + delta)
        return self.norm3(x + self.ff(x)), weights, kv


class Translator(nn.Module):
    def __init__(self, n_src, n_tgt, positions=True):
        super().__init__()
        self.positions = positions
        self.src = nn.Embedding(n_src, WIDTH, padding_idx=PAD)
        self.tgt = nn.Embedding(n_tgt, WIDTH, padding_idx=PAD)
        self.enc = nn.ModuleList(EncoderLayer() for _ in range(DEPTH))
        self.dec = nn.ModuleList(DecoderLayer() for _ in range(DEPTH))
        self.dropout = nn.Dropout(DROP)
        # Reconstructed buffers. Both variants have identical trainable parameters.
        self.register_buffer("pe", sinusoid(), persistent=False)
        self.register_buffer("future", torch.triu(torch.full((MAXIMUM, MAXIMUM), -1e9), 1), persistent=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=WIDTH ** -0.5)
                with torch.no_grad():
                    m.weight[PAD].zero_()

        if VARIANT=="可学习位置":
            # Match the baseline's initial sinusoids and sharing. Only trainability changes.
            del self.pe
            self.pe=nn.Parameter(sinusoid())

    def embed(self, table, ids, offset=0):
        x = table(ids) * math.sqrt(WIDTH)
        if self.positions:
            x = x + self.pe[:, offset:offset + ids.size(1)]
        return self.dropout(x)

    def encode(self, source):
        mask = source.eq(PAD).float()[:, None, None, :] * -1e9
        x = self.embed(self.src, source)
        for layer in self.enc:
            x = layer(x, mask)
        return x, mask

    def forward(self, source, prefix, return_weights=False):
        memory, mask = self.encode(source)
        length = prefix.size(1)
        tgt_mask = prefix.eq(PAD).float()[:, None, None, :] * -1e9 + self.future[:length, :length]
        x = self.embed(self.tgt, prefix)
        for layer in self.dec:
            x, weights = layer(x, memory, mask, tgt_mask)
        # No second output embedding: exactly the same Parameter is used twice.
        logits = functional.linear(x, self.tgt.weight)
        return (logits, weights) if return_weights else logits

    def decode_step(self, last, offset, projected, mask, cache):
        assert not self.training
        x = self.embed(self.tgt, last, offset)
        new = []
        for layer, kv, past in zip(self.dec, projected, cache):
            x, weights, pair = layer.step(x, kv, mask, past)
            new.append(pair)
        return functional.linear(x[:, 0], self.tgt.weight), weights, new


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
    sentence. When requested, trace exactly the attention used to emit each token.
    """
    assert not model.training and 0 < max_len <= MAXIMUM
    b = source.size(0)
    dev = source.device
    memory, mask = model.encode(source)
    projected = [tuple(repeat(t, beam) for t in l.cross_attn.project(memory)) for l in model.dec]
    mask = repeat(mask, beam)
    cache = [None] * len(model.dec)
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
    trail = None
    for step in range(max_len):
        logits, cross, updated = model.decode_step(seq[:, -1:].contiguous(), step, projected, mask, cache)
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
        cache = [tuple(z.index_select(0, parent) for z in kv) for kv in updated]
        if trace:
            a = cross.mean(dim=1)
            trail = (a if trail is None else torch.cat((trail, a), dim=1)).index_select(0, parent)
        if (step+1) % 4 == 0 and bool(done.all().item()):
            break
    # Scores already sorted. Prefer the best completed hypothesis if available.
    outputs = seq.view(b, beam, -1).cpu().tolist()
    att = None if trail is None else trail.view(b, beam, trail.size(1), -1).cpu().numpy()
    result = []
    for i, options in enumerate(outputs):
        pick = next((j for j, seq in enumerate(options) if EOS in seq), 0)
        path = options[pick][1:]
        ended = EOS in path
        chosen = path[:path.index(EOS)] if ended else path
        result.append((chosen, ended, None if att is None else att[i, pick, :len(chosen)]))
    return result
