"""Offline numerical checks, not proofs or GPU speed/detection benchmarks."""
import itertools
import json
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

from examples.speculative_gumbel import main, tiny_models
from watermark.speculative_gumbel import Options, SpeculativeGumbel, KeyedRandom, calibrate, detect_token_ids
from watermark.speculative_gumbel.core import (CachedModel, Randomness, accepts, residual, probabilities,
                                              check_compatibility)


torch.set_num_threads(1)


class ToyModel(torch.nn.Module):
    """Exact Markov logits, with a real append/crop-compatible legacy cache."""
    def __init__(self, transition):
        super().__init__()
        self.embedding = torch.nn.Embedding(2, 2)
        self.register_buffer('table', torch.tensor(transition, dtype=torch.float64).log())
    def get_input_embeddings(self):
        return self.embedding
    def get_output_embeddings(self):
        return self.embedding
    def forward(self, input_ids, past_key_values=None, **kwargs):
        old = 0 if past_key_values is None else past_key_values[0][0].shape[-2]
        cache = torch.zeros(1, 1, old + input_ids.shape[1], 1)
        return SimpleNamespace(logits=self.table[input_ids], past_key_values=((cache, cache),))


class DistributionTests(unittest.TestCase):
    def test_equal_acceptance_and_frequencies(self):
        p = torch.tensor([.1, .3, .6], dtype=torch.float64)
        g = torch.Generator().manual_seed(21)
        x = torch.multinomial(p, 50000, replacement=True, generator=g)
        self.assertTrue(all(accepts(p, p, i, .99999) for i in range(3)))
        torch.testing.assert_close(torch.bincount(x, minlength=3) / 50000, p.float(), atol=.008, rtol=0)
        with self.assertRaises(FloatingPointError):
            residual(p, p)

    def test_unequal_and_zero_q(self):
        g = torch.Generator().manual_seed(77)
        for q in [torch.tensor([.8, .1, .1]), torch.tensor([0., .8, .2])]:
            p = torch.tensor([.2, .3, .5])
            x = torch.multinomial(q, 60000, replacement=True, generator=g)
            keep = torch.rand(60000, generator=g) < (p[x] / q[x]).clamp(max=1)
            out = torch.where(keep, x, torch.multinomial(residual(p, q), 60000, True, generator=g))
            torch.testing.assert_close(torch.bincount(out, minlength=3) / 60000, p, atol=.009, rtol=0)
        with self.assertRaises(FloatingPointError):
            accepts(p, torch.tensor([0., .5, .5]), 0, .1)
        self.assertEqual(residual(torch.tensor([1e-14, 1.]), torch.tensor([0., 1.]))[0], 1.)

    def test_nucleus_and_invalid_logits(self):
        p = probabilities(torch.tensor([1., 2., 3.]), .8, .7)
        self.assertEqual(float(p.sum()), 1.)
        self.assertEqual(float(p[0]), 0.)
        for z in [torch.tensor([float('nan'), 1.]), torch.tensor([-torch.inf, -torch.inf])]:
            with self.assertRaises(FloatingPointError):
                probabilities(z)

    def test_chacha_rfc8439_vector_and_tensor_path(self):
        import struct
        from watermark.speculative_gumbel.prf import block_words, tensor_words, uniforms
        key = bytes(range(32))
        nonce = bytes.fromhex('000000090000004a00000000')
        expected = bytes.fromhex(
            '10f1e7e4d13b5915500fdd1fa32071c4'
            'c7d1f4c733c068030422aa9ac3d46c4e'
            'd2826446079faa0914c2d705d98b02a2'
            'b5129cd1de164eb9cbd083e8a2503c4e')
        self.assertEqual(struct.pack('<16I', *block_words(key, 1, nonce)), expected)
        counters = torch.arange(3)
        words = tensor_words(torch.tensor(struct.unpack('<8I', key)), counters)
        self.assertEqual(words.tolist(), [block_words(key, i) for i in range(3)])
        compiled = torch.compile(tensor_words, backend='eager', fullgraph=True)
        torch.testing.assert_close(compiled(torch.tensor(struct.unpack('<8I', key)), counters), words)
        ids = torch.arange(24)
        u = uniforms(key, ids)
        index = (ids % 8) * 2
        expected_u = (((words[ids // 8, index] << 20) | (words[ids // 8, index + 1] >> 12)).double() + .5) / (1 << 52)
        torch.testing.assert_close(u, expected_u, rtol=0, atol=0)

    def test_prf_reproduction_domains_and_devices(self):
        k = KeyedRandom('secret', 2)
        ids = torch.arange(100)
        u = k.uniforms([3, 4], ids, 'A')
        self.assertTrue(((u > 0) & (u < 1)).all())
        self.assertFalse(torch.equal(u, k.uniforms([3, 4], ids, 'B')))
        torch.testing.assert_close(u[8:9], k.uniforms([0, 3, 4], torch.tensor([8]), 'A'), rtol=0, atol=0)
        if torch.cuda.is_available():
            torch.testing.assert_close(u, k.uniforms([3, 4], ids.cuda(), 'A').cpu(), rtol=0, atol=0)
        result = detect_token_ids([8], [3, 4], Options(master_key='secret', context_width=2))
        self.assertAlmostEqual(result['token_scores_a'][0], -torch.log1p(-u[8]).item())
        rng = Randomness(Options(context_width=1))
        rng.sample(torch.tensor([.3, .7]), [3], 'A')
        rng.sample(torch.tensor([.3, .7]), [3], 'A')
        self.assertEqual(rng.fallbacks, 1)
        self.assertIn((3,), rng.seen['A'])

    def test_multikey_gumbel_and_joint_sequence(self):
        # Three autoregressive binary positions. Repeated context 0 exercises burn/fallback.
        n = 5000
        counts = torch.zeros(8)
        marginal = torch.zeros(2)
        for key in range(n):
            rng = Randomness(Options(master_key=str(key), seed=key + 997, context_width=1))
            history, seq = [0], []
            for j in range(3):
                p = torch.tensor([.7, .3]) if history[-1] == 0 else torch.tensor([.2, .8])
                q = torch.tensor([.4, .6])
                x = rng.sample(q, history, 'A')
                y = x if accepts(p, q, x, rng.uniform()) else rng.sample(residual(p, q), history, 'B')
                history.append(y)
                seq.append(y)
            counts[seq[0] * 4 + seq[1] * 2 + seq[2]] += 1
            marginal[KeyedRandom(str(key), 1).sample(torch.tensor([.7, .3]), [0], 'A')] += 1
        expected = []
        for seq in itertools.product(range(2), repeat=3):
            prev, mass = 0, 1.
            for x in seq:
                mass *= ([.7, .3] if prev == 0 else [.2, .8])[x]
                prev = x
            expected.append(mass)
        torch.testing.assert_close(counts / n, torch.tensor(expected), atol=.022, rtol=0)
        torch.testing.assert_close(marginal / n, torch.tensor([.7, .3]), atol=.022, rtol=0)

    def test_actual_block_loop_joint_distribution(self):
        target = ToyModel([[.7, .3], [.2, .8]])
        for equal in (False, True):
            draft = target if equal else ToyModel([[.4, .6], [.6, .4]])
            counts = torch.zeros(8)
            runner = SpeculativeGumbel(target, draft, vocab_size=2)
            n = 1800
            for key in range(n):
                runner.options = Options(block_size=2, max_new_tokens=3, context_width=1,
                                         master_key=str(key), seed=key + 10007)
                out = runner.generate([0])
                seq = out['generated_token_ids']
                counts[seq[0] * 4 + seq[1] * 2 + seq[2]] += 1
                if equal:
                    self.assertEqual(out['statistics']['rejected_tokens'], 0)
            expected = []
            for seq in itertools.product(range(2), repeat=3):
                prev, mass = 0, 1.
                for x in seq:
                    mass *= ([.7, .3] if prev == 0 else [.2, .8])[x]
                    prev = x
                expected.append(mass)
            torch.testing.assert_close(counts / n, torch.tensor(expected), atol=.04, rtol=0)

    def test_detection_and_calibration(self):
        o = Options(context_width=2)
        d = detect_token_ids([2, 2, 2, 2, 2], options=o)
        self.assertEqual(d['initial_context_skipped'], 2)
        self.assertEqual(d['num_tokens_scored'], 1)
        self.assertEqual(d['repeated_contexts_skipped'], 2)
        self.assertIsNone(d['is_watermarked'])
        self.assertIsNone(d['p_value'])
        with self.assertRaises(ValueError):
            calibrate([1., 2.], 2, .01)
        c = calibrate([float(x) for x in range(100)], 2, .05)
        self.assertIsInstance(detect_token_ids([3], [1, 2], o, c)['is_watermarked'], bool)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.target, self.draft, self.tok, _ = tiny_models()
        self.options = Options(max_new_tokens=13, context_width=2)
        self.runner = SpeculativeGumbel(self.target, self.draft, self.options, 19)

    def test_compatibility(self):
        check_compatibility(self.target, self.draft, self.tok, self.tok)
        other = type(self.tok)()
        other.eos_token_id = 2
        with self.assertRaises(ValueError):
            check_compatibility(self.target, self.draft, self.tok, other)

    @torch.inference_mode()
    def test_alignment_rollback_gpt2_and_qwen(self):
        models = [self.target, Qwen2ForCausalLM(Qwen2Config(vocab_size=19, hidden_size=16,
                  intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                  num_key_value_heads=1, max_position_embeddings=64)).eval()]
        for model in models:
            c = CachedModel(model)
            prefix, proposal = [2, 3, 4], [5, 6, 7]
            c.append(prefix)
            first = c.next_logits.clone()
            actual = c.append(proposal)
            ref = model(torch.tensor([prefix + proposal])).logits[0]
            torch.testing.assert_close(first, ref[2], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(actual, ref[3:], atol=1e-6, rtol=1e-5)
            c.crop(4)
            after = c.append([8, 9])
            ref = model(torch.tensor([prefix + [5, 8, 9]])).logits[0]
            torch.testing.assert_close(after, ref[4:], atol=1e-6, rtol=1e-5)
            self.assertEqual(c.length, 6)
            self.assertEqual(c.calls, 3)

    def check_every_forward_against_reference(self, decisions):
        original_append, original_crop = CachedModel.append, CachedModel.crop
        lengths = []
        def append(cache, ids):
            previous = getattr(cache, '_oracle_ids', [])
            lengths.append((len(previous), len(ids)))
            cache._oracle_ids = previous + list(ids)
            actual = original_append(cache, ids)
            reference = cache.model(torch.tensor([cache._oracle_ids])).logits[0, -len(ids):]
            torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
            return actual
        def crop(cache, n):
            cache._oracle_ids = cache._oracle_ids[:n]
            original_crop(cache, n)
        with patch.object(CachedModel, 'append', append), patch.object(CachedModel, 'crop', crop), \
             patch('watermark.speculative_gumbel.core.accepts', side_effect=decisions):
            out = self.runner.generate([2, 3, 4], trace=True)
        for t in out['trace']:
            self.assertEqual(t['target_cache_length'], t['draft_cache_length'])
        self.assertEqual(len(out['generated_token_ids']), 13)
        self.assertEqual(sum(prev == 0 for prev, _ in lengths), 2)
        return out

    def test_first_rejection_and_next_block(self):
        out = self.check_every_forward_against_reference(itertools.repeat(False))
        self.assertGreater(out['statistics']['discarded_tokens'], 0)
        self.assertEqual(out['statistics']['residual_tokens'], 13)

    def test_middle_rejection(self):
        out = self.check_every_forward_against_reference(itertools.cycle([True, False]))
        self.assertEqual(out['trace'][0]['committed'][0], out['trace'][0]['candidates'][0])
        self.assertTrue(out['trace'][0]['rejected'])

    def test_all_accept_bonus_and_budget(self):
        out = self.check_every_forward_against_reference(itertools.repeat(True))
        self.assertEqual(out['statistics']['rejected_tokens'], 0)
        self.assertGreater(out['statistics']['bonus_tokens'], 0)
        self.assertEqual(out['statistics']['acceptance_rate'], 1.)

    def test_eos_and_zero_budget(self):
        self.runner.eos = set(range(19))
        for mode in ['target', 'target_gumbel', 'speculative', 'speculative_gumbel']:
            result = self.runner.generate([2, 3, 4], mode)
            self.assertEqual(len(result['generated_token_ids']), 1)
            self.assertEqual(result['termination_reason'], 'eos')
        self.runner.options = Options(max_new_tokens=0)
        result = self.runner.generate([2])
        self.assertEqual(result['generated_token_ids'], [])
        self.assertEqual(result['statistics']['target_forward_calls'], 0)

    def test_eos_bonus_and_replacement_and_one_token_budget(self):
        self.runner.eos = {1}
        with patch.object(Randomness, 'sample', side_effect=[2, 3, 4, 5, 1]), \
             patch('watermark.speculative_gumbel.core.accepts', return_value=True):
            out = self.runner.generate([2, 3, 4])
        self.assertEqual(out['generated_token_ids'], [2, 3, 4, 5, 1])
        self.assertEqual(out['statistics']['bonus_tokens'], 1)
        with patch.object(Randomness, 'sample', side_effect=[2, 3, 4, 5, 1]), \
             patch('watermark.speculative_gumbel.core.accepts', return_value=False):
            out = self.runner.generate([2, 3, 4])
        self.assertEqual(out['generated_token_ids'], [1])
        self.assertEqual(out['statistics']['residual_tokens'], 1)
        self.runner.options = Options(max_new_tokens=1)
        with patch('watermark.speculative_gumbel.core.accepts', return_value=True):
            out = self.runner.generate([2, 3, 4])
        self.assertEqual(len(out['generated_token_ids']), 1)
        self.assertEqual(out['statistics']['bonus_tokens'], 0)
        self.assertEqual(out['statistics']['proposed_tokens'], 1)

    def test_cli_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.json'
            main(['--tiny', '--compare', '--max-new-tokens', '7', '--output', str(path), '--fixed-lengths', '2', '8'])
            result = json.loads(path.read_text())
            self.assertEqual(len(result['runs']), 4)
            self.assertIn('transformers', result['versions'])
            calibration_path = Path(directory) / 'threshold.json'
            main(['--calibrate-from', str(path), '--alpha', '0.5', '--output', str(calibration_path)])
            self.assertIn('source_sha256', json.loads(calibration_path.read_text()))
            heldout = Path(directory) / 'heldout.json'
            main(['--tiny', '--prompt', 'A different prompt', '--max-new-tokens', '7',
                  '--calibration', str(calibration_path), '--output', str(heldout)])
            self.assertIsInstance(json.loads(heldout.read_text())['runs'][0]['detection']['is_watermarked'], bool)
            for row in result['runs']:
                for field in ['statistics', 'detection', 'generated_token_ids', 'prompt_token_ids',
                              'generation_seconds', 'detection_seconds', 'tokens_per_second', 'termination_reason']:
                    self.assertIn(field, row)
                self.assertFalse(row['fixed_length_detection']['8']['available'])


if __name__ == '__main__':
    unittest.main()
