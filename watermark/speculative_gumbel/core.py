"""Experimental exact-rejection speculative sampler (batch size one).

Original implementation, Apache-2.0. See docs/speculative_gumbel_ko.md for
ideal-randomness guarantees versus the finite experimental PRF backend.
"""
from dataclasses import dataclass, asdict
import hashlib
import hmac
import math
import time

import torch

MODES = ('target', 'target_gumbel', 'speculative', 'speculative_gumbel')


@dataclass
class Options:
    block_size: int = 4
    max_new_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    seed: int = 42
    master_key: str = 'research-key'
    context_width: int = 4

    def __post_init__(self):
        if self.block_size < 1 or self.max_new_tokens < 0 or self.context_width < 1:
            raise ValueError('Invalid block size, budget, or context width')
        if not math.isfinite(self.temperature) or self.temperature <= 0 or not 0 < self.top_p <= 1:
            raise ValueError('Require finite temperature > 0 and 0 < top_p <= 1')


def probabilities(logits, temperature=1., top_p=1.):
    """Identical processing for p and the actual proposal q; float64 arithmetic."""
    z = logits.double() / temperature
    if torch.isnan(z).any() or torch.isposinf(z).any() or not torch.isfinite(z).any():
        raise FloatingPointError('Invalid logits')
    if top_p < 1:
        values, indices = z.sort(descending=True, stable=True)
        cumulative = values.softmax(-1).cumsum(-1)
        remove = cumulative - values.softmax(-1) >= top_p
        z = z.clone().scatter(-1, indices, values.masked_fill(remove, -torch.inf))
    return z.softmax(-1)


def residual(p, q):
    r = (p.double() - q.to(p.device).double()).clamp_min(0)
    mass = r.sum()
    if not torch.isfinite(mass) or mass <= 0:
        raise FloatingPointError('Rejection has no positive residual mass; no fallback permitted')
    return r / mass


def accepts(p, q, token, uniform):
    qx, px = float(q[token]), float(p[token])
    if qx <= 0:
        raise FloatingPointError('Proposed token has q(x)=0')
    return uniform < min(1., px / qx)


class KeyedRandom:
    """HMAC-SHA256 context subkey + RFC 8439 ChaCha20 stream, O(V).

    Ideal uniform independence is replaced by the HMAC/ChaCha PRF assumption.
    Finite precision and unaudited implementation caveats remain; see docs.
    """
    version = 'hmac-sha256-chacha20-v1'

    def __init__(self, master_key, width):
        self.width = width
        self.keys = {d: hmac.digest(str(master_key).encode(), ('SpeculativeGumbel/v1/' + d).encode(), 'sha256')
                     for d in ('A', 'B')}

    def uniforms(self, context, token_ids, domain, dense=False):
        suffix = tuple(context[-self.width:])
        if len(suffix) != self.width:
            raise ValueError('Insufficient PRF context')
        data = b''.join(int(t).to_bytes(8, 'little', signed=False) for t in suffix)
        from .prf import uniforms
        key = hmac.digest(self.keys[domain], data, 'sha256')
        return uniforms(key, token_ids, dense=dense)

    def sample(self, probs, context, domain):
        u = self.uniforms(context, torch.arange(probs.numel(), device=probs.device), domain, dense=True)
        return int((probs.log() - (-u.log()).log()).argmax())


class Randomness:
    def __init__(self, options):
        self.keyed = KeyedRandom(options.master_key, options.context_width)
        self.width = options.context_width
        self.seen = {'A': set(), 'B': set()}
        self.generators = {}
        self.seed = options.seed
        self.accept_rng = torch.Generator().manual_seed((self.seed + 104729) % (1 << 63))
        self.fallbacks = 0

    def ordinary(self, p):
        device = str(p.device)
        if device not in self.generators:
            self.generators[device] = torch.Generator(device=p.device).manual_seed(self.seed)
        return int(torch.multinomial(p, 1, generator=self.generators[device]))

    def sample(self, p, context, domain=None):
        if domain is None:
            return self.ordinary(p)
        suffix = tuple(context[-self.width:])
        if len(suffix) < self.width or suffix in self.seen[domain]:
            self.fallbacks += 1
            return self.ordinary(p)
        # Burn immediately, INCLUDING proposals later discarded. Never roll back.
        self.seen[domain].add(suffix)
        return self.keyed.sample(p, context, domain)

    def uniform(self):
        return torch.rand((), generator=self.accept_rng, dtype=torch.float64).item()


class CachedModel:
    """Full-cache invariant: next_logits predicts the token after cached IDs.

    Supports HF DynamicCache.crop and legacy GPT2 tuple caches in 4.46.3.
    Sliding/static caches are intentionally rejected rather than mis-cropped.
    """
    def __init__(self, model):
        self.model = model.eval()
        self.device = model.get_input_embeddings().weight.device
        self.cache = None
        self.length = 0
        self.calls = 0
        self.next_logits = None

    def append(self, ids):
        if not ids:
            raise ValueError('Empty append')
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        positions = torch.arange(self.length, self.length + len(ids), device=self.device)
        out = self.model(input_ids=x, past_key_values=self.cache, use_cache=True,
                         attention_mask=torch.ones((1, self.length + len(ids)), device=self.device, dtype=torch.long),
                         position_ids=positions.unsqueeze(0))
        self.cache = out.past_key_values
        if self.cache is None:
            raise RuntimeError('Model did not return a KV cache')
        self.length += len(ids)
        self.calls += 1
        self.next_logits = out.logits[0, -1]
        return out.logits[0]

    def crop(self, length):
        if not 0 <= length <= self.length:
            raise ValueError('Invalid cache rollback')
        if hasattr(self.cache, 'crop'):
            if type(self.cache).__name__ != 'DynamicCache':
                raise TypeError('Only DynamicCache and legacy tuple cache supported')
            self.cache.crop(length)
            if self.cache.get_seq_length() != length:
                raise RuntimeError('Cache rollback failed')
        elif isinstance(self.cache, tuple):
            self.cache = tuple(tuple(t[..., :length, :] for t in layer) for layer in self.cache)
        else:
            raise TypeError('Unsupported cache API')
        self.length = length
        self.next_logits = None  # caller must append the correction before reuse


def check_compatibility(target, draft, target_tokenizer, draft_tokenizer):
    if set(target_tokenizer.get_vocab().values()) != set(range(len(target_tokenizer))):
        raise ValueError('Tokenizer IDs must be contiguous from zero')
    if target_tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError('Token-to-ID mappings differ')
    for name in ('bos_token_id', 'eos_token_id', 'pad_token_id', 'unk_token_id', 'all_special_ids'):
        if getattr(target_tokenizer, name, None) != getattr(draft_tokenizer, name, None):
            raise ValueError('Incompatible tokenizer ' + name)
    for model in (target, draft):
        if model.get_output_embeddings().weight.shape[0] != len(target_tokenizer):
            # Qwen has padded output vocab: permitted if both models agree; CLI masks padding.
            if model.get_output_embeddings().weight.shape[0] < len(target_tokenizer):
                raise ValueError('Model vocabulary too small')
    for name in ('eos_token_id', 'bos_token_id', 'pad_token_id'):
        if getattr(target.generation_config, name, None) != getattr(draft.generation_config, name, None):
            raise ValueError('Incompatible model special tokens: ' + name)


def synchronize(models):
    for device in {m.get_input_embeddings().weight.device for m in models if m is not None}:
        if device.type == 'cuda':
            torch.cuda.synchronize(device)


class SpeculativeGumbel:
    def __init__(self, target, draft=None, options=None, vocab_size=None, eos_token_ids=()):
        self.target, self.draft = target, draft
        self.options = options or Options()
        self.vocab_size = vocab_size or target.get_output_embeddings().weight.shape[0]
        self.eos = set(eos_token_ids)

    @torch.inference_mode()
    def generate(self, prompt_token_ids, mode='speculative_gumbel', trace=False):
        if mode not in MODES or not prompt_token_ids:
            raise ValueError('Unknown mode or empty prompt')
        spec, keyed = mode.startswith('speculative'), mode.endswith('gumbel')
        if spec and self.draft is None:
            raise ValueError('Speculative mode requires a draft')
        o = self.options
        rng = Randomness(o)
        target = CachedModel(self.target)
        draft = CachedModel(self.draft) if spec else None
        stats = dict(proposed_tokens=0, verified_tokens=0, acceptance_tests=0, accepted_tokens=0,
                     rejected_tokens=0, discarded_tokens=0, residual_tokens=0, bonus_tokens=0, blocks=0)
        history, generated, traces = list(prompt_token_ids), [], []
        def prob(z):
            return probabilities(z[:self.vocab_size], o.temperature, o.top_p)
        synchronize([self.target, self.draft if spec else None])
        start = time.perf_counter()
        if o.max_new_tokens:
            target.append(history)
            if draft:
                draft.append(history)
        while len(generated) < o.max_new_tokens:
            before = len(history)
            stats['blocks'] += 1
            if not spec:
                token = rng.sample(prob(target.next_logits), history, 'B' if keyed else None)
                committed = [token]
            else:
                candidates, qs = [], []
                for _ in range(min(o.block_size, o.max_new_tokens - len(generated))):
                    q = prob(draft.next_logits)
                    token = rng.sample(q, history + candidates, 'A' if keyed else None)
                    qs.append(q)
                    candidates.append(token)
                    draft.append([token])
                    if token in self.eos:
                        break
                first = target.next_logits
                logits = target.append(candidates)
                ps = [prob(first)] + [prob(z) for z in logits]
                stats['proposed_tokens'] += len(candidates)
                stats['verified_tokens'] += len(candidates)  # scored in batched target forward
                committed, rejected = [], False
                for j, token in enumerate(candidates):
                    stats['acceptance_tests'] += 1
                    q = qs[j].to(ps[j].device)
                    if accepts(ps[j], q, token, rng.uniform()):
                        committed.append(token)
                        stats['accepted_tokens'] += 1
                        if token in self.eos:
                            break
                    else:
                        rejected = True
                        stats['rejected_tokens'] += 1
                        stats['discarded_tokens'] += len(candidates) - j - 1
                        replacement = rng.sample(residual(ps[j], q), history + committed, 'B' if keyed else None)
                        committed.append(replacement)
                        stats['residual_tokens'] += 1
                        target.crop(before + j)
                        draft.crop(before + j)
                        # Restore full-cache invariant with the actual correction.
                        target.append([replacement])
                        draft.append([replacement])
                        break
                if not rejected and committed[-1] not in self.eos and len(generated) + len(committed) < o.max_new_tokens:
                    bonus = rng.sample(ps[len(candidates)], history + committed, 'B' if keyed else None)
                    committed.append(bonus)
                    stats['bonus_tokens'] += 1
                    target.append([bonus])
                    draft.append([bonus])
                if trace:
                    traces.append(dict(candidates=candidates, committed=committed[:], rejected=rejected,
                                       target_cache_length=target.length, draft_cache_length=draft.length))
            generated.extend(committed)
            history.extend(committed)
            if committed[-1] in self.eos or len(generated) == o.max_new_tokens:
                break
            if not spec:
                target.append(committed)
        synchronize([self.target, self.draft if spec else None])
        elapsed = time.perf_counter() - start
        stats.update(target_forward_calls=target.calls, draft_forward_calls=draft.calls if draft else 0,
                     mean_committed_per_block=len(generated) / stats['blocks'] if stats['blocks'] else 0,
                     acceptance_rate=stats['accepted_tokens'] / stats['acceptance_tests'] if stats['acceptance_tests'] else None,
                     acceptance_rate_denominator='acceptance_tests (excludes untested suffix after first rejection)',
                     keyed_fallbacks=rng.fallbacks)
        return dict(mode=mode, prompt_token_ids=list(prompt_token_ids), generated_token_ids=generated,
                    termination_reason='eos' if generated and generated[-1] in self.eos else 'budget',
                    generation_seconds=elapsed, tokens_per_second=len(generated) / elapsed,
                    statistics=stats, trace=traces, options=asdict(o))

    def detect_token_ids(self, generated_token_ids, prompt_token_ids=(), calibration=None):
        return detect_token_ids(generated_token_ids, prompt_token_ids, self.options, calibration)


def detect_token_ids(generated_token_ids, prompt_token_ids=(), options=None, calibration=None):
    o = options or Options()
    prf = KeyedRandom(o.master_key, o.context_width)
    context, seen, a, b, positions = list(prompt_token_ids), set(), [], [], []
    repeated, short = 0, 0
    for pos, token in enumerate(generated_token_ids):
        suffix = tuple(context[-o.context_width:])
        if len(suffix) < o.context_width:
            short += 1
        elif suffix in seen:
            repeated += 1
        else:
            seen.add(suffix)
            for domain, scores in (('A', a), ('B', b)):
                u = prf.uniforms(context, torch.tensor([token]), domain).item()
                scores.append(-math.log1p(-u))
            positions.append(pos)
        context.append(token)
    n = len(a)
    score = (sum(a) + sum(b)) / (2 * n) if n else None
    verdict = None
    if calibration is not None:
        if calibration['prf_version'] != prf.version or calibration['context_width'] != o.context_width:
            raise ValueError('Calibration configuration mismatch')
        if score is not None:
            verdict = score > calibration['threshold']
    return dict(score_a=sum(a) / n if n else None, score_b=sum(b) / n if n else None,
                combined_score=score, token_scores_a=a, token_scores_b=b, positions=positions,
                num_tokens_scored=n, repeated_contexts_skipped=repeated, initial_context_skipped=short,
                is_watermarked=verdict, p_value=None, prf_version=prf.version,
                calibration=calibration)


def calibrate(null_scores, context_width, alpha=.01):
    """Split-conformal order statistic under exchangeability; strict > threshold.

    Inputs must be independent unwatermarked documents, disjoint from evaluation.
    No empirical low-FPR validation is implied by this rank rule.
    """
    values = sorted(float(x) for x in null_scores)
    if not 0 < alpha < 1 or not values or not all(math.isfinite(x) for x in values):
        raise ValueError('Invalid null scores/alpha')
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    if rank > len(values):
        raise ValueError('Insufficient calibration documents for requested alpha')
    return dict(threshold=values[rank - 1], alpha=alpha, n=len(values), context_width=context_width,
                prf_version=KeyedRandom.version, method='split_conformal_strict_greater',
                warning='Requires exchangeable independent null documents; held-out FPR not validated')
