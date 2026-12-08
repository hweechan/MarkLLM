"""Original RFC 8439 ChaCha20 block implementation (Apache-2.0).

CPU scalar path and tensor device path share the RFC arithmetic. This is a
research implementation, not an audited cryptographic library. No encryption API.
"""
import struct

import torch

MASK = 0xffffffff
CONSTANTS = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574]
ROUNDS = ((0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
          (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14))


def _permute(state):
    x = list(state)
    def rotate(v, n):
        return ((v << n) & MASK) | (v >> (32 - n))
    for _ in range(10):
        for a, b, c, d in ROUNDS:
            x[a] = (x[a] + x[b]) & MASK
            x[d] = rotate(x[d] ^ x[a], 16)
            x[c] = (x[c] + x[d]) & MASK
            x[b] = rotate(x[b] ^ x[c], 12)
            x[a] = (x[a] + x[b]) & MASK
            x[d] = rotate(x[d] ^ x[a], 8)
            x[c] = (x[c] + x[d]) & MASK
            x[b] = rotate(x[b] ^ x[c], 7)
    return [(a + b) & MASK for a, b in zip(x, state)]


def block_words(key, counter, nonce=b'\0' * 12):
    if not 0 <= counter <= MASK:
        raise ValueError('ChaCha block counter exhausted')
    state = CONSTANTS + list(struct.unpack('<8I', key)) + [counter] + list(struct.unpack('<3I', nonce))
    return _permute(state)


def tensor_words(key_words, counters):
    # A context-derived key and a fixed all-zero nonce. Independent subkeys per
    # (domain, context); each token consumes two distinct words of the stream.
    state = [torch.full_like(counters, c) for c in CONSTANTS]
    state += [torch.zeros_like(counters) + key_words[j] for j in range(8)]
    state += [counters, torch.zeros_like(counters), torch.zeros_like(counters), torch.zeros_like(counters)]
    return torch.stack(_permute(state), dim=1)


_compiled_words = None


def uniforms(key, token_ids, dense=False):
    global _compiled_words
    if token_ids.device.type == 'cpu':
        blocks = {}
        numbers = []
        for token in token_ids.tolist():
            counter, offset = divmod(token, 8)
            if counter not in blocks:
                blocks[counter] = block_words(key, counter)
            words = blocks[counter]
            number = ((words[2 * offset] << 20) | (words[2 * offset + 1] >> 12))
            numbers.append((number + .5) / (1 << 52))
        return torch.tensor(numbers, dtype=torch.float64, device=token_ids.device)
    # CPU transfers only eight key words, never the full vocabulary random vector.
    key_tensor = torch.tensor(struct.unpack('<8I', key), device=token_ids.device, dtype=torch.int64)
    counters = token_ids // 8
    # Unique consecutive counters avoid computing a block eight times for arange(V).
    if dense:
        blocks = torch.arange((token_ids.numel() + 7) // 8, device=token_ids.device)
        inverse = counters
    else:
        blocks, inverse = torch.unique(counters, sorted=True, return_inverse=True)
    if token_ids.device.type == 'cuda':
        if _compiled_words is None:
            _compiled_words = torch.compile(tensor_words, fullgraph=True, dynamic=True)
        words = _compiled_words(key_tensor, blocks)
    else:
        words = tensor_words(key_tensor, blocks)
    offset = (token_ids % 8) * 2
    high, low = words[inverse, offset], words[inverse, offset + 1]
    return (((high << 20) | (low >> 12)).double() + .5) / (1 << 52)
