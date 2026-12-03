import threading
import unittest

from server.specprefill import (
    ScoringPlan,
    SpecPrefillUnsupported,
    plan_scoring,
    select_chunks,
    validate_tokenizer_compat,
)

try:
    import mlx.core as mx

    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False


def chunk_means(importance, chunk_size):
    means = []
    for start in range(0, len(importance), chunk_size):
        part = importance[start : start + chunk_size]
        means.append(sum(part) / len(part))
    return means


class SelectChunksTests(unittest.TestCase):
    def test_keep_all_returns_every_index(self):
        self.assertEqual(select_chunks([0.1] * 100, keep_pct=1.0), list(range(100)))

    def test_empty_input_selects_nothing(self):
        self.assertEqual(select_chunks([], keep_pct=0.5), [])

    def test_result_is_sorted_python_ints(self):
        indices = select_chunks([0.5, 0.1] * 64, keep_pct=0.5)
        self.assertEqual(indices, sorted(indices))
        self.assertTrue(all(type(index) is int for index in indices))

    def test_accepts_tuple_input(self):
        indices = select_chunks(tuple([0.5] * 32), keep_pct=0.5)
        self.assertEqual(indices, list(range(32)))

    def test_highest_scoring_chunks_are_kept(self):
        # Four chunks of 32; chunk 1 is hot, chunks 0/2 lukewarm. Disabling
        # the tail floor isolates the ranking.
        importance = [1.0] * 32 + [10.0] * 32 + [2.0] * 32 + [1.0] * 32
        indices = select_chunks(importance, keep_pct=0.25, chunk_size=32, tail_tokens=0)
        self.assertEqual(indices, list(range(32, 64)))

    def test_tail_chunks_survive_low_scores(self):
        # The hot chunk is first; the final chunk is cold but inside the
        # mandatory tail window.
        importance = [10.0] * 32 + [0.0] * 32 * 14 + [0.0] * 32
        indices = select_chunks(
            importance, keep_pct=0.2, chunk_size=32, tail_tokens=512
        )
        self.assertIn(32 * 15, indices)
        self.assertIn(511, indices)

    def test_budget_covers_tail_before_ranking(self):
        # 32 chunks, keep_pct 0.5 -> 16 kept. The tail floor is 16 chunks,
        # so the entire budget is tail and nothing ranked survives.
        importance = [10.0] * 32 + [0.0] * 32 * 31
        indices = select_chunks(
            importance, keep_pct=0.5, chunk_size=32, tail_tokens=512
        )
        self.assertEqual(indices, list(range(32 * 16, 32 * 32)))
        self.assertNotIn(0, indices)

    def test_ranked_chunks_fill_budget_beyond_tail(self):
        # 64 chunks, keep_pct 0.5 -> 32 kept, 16 of them the tail; the
        # remaining 16 go to the highest-ranked chunks.
        importance = [0.0] * 32 * 64
        for chunk in range(16):
            importance[chunk * 32 : chunk * 32 + 32] = [float(100 - chunk)] * 32
        indices = select_chunks(
            importance, keep_pct=0.5, chunk_size=32, tail_tokens=512
        )
        self.assertEqual(len(indices), 32 * 32)
        self.assertIn(0, indices)
        self.assertIn(15 * 32, indices)
        self.assertNotIn(16 * 32, indices)
        self.assertIn(63 * 32, indices)

    def test_tail_floor_overrides_keep_pct_on_small_inputs(self):
        # Two chunks total; keep_pct would keep one, but both tail chunks
        # must survive.
        importance = [0.0] * 64
        indices = select_chunks(
            importance, keep_pct=0.2, chunk_size=32, tail_tokens=512
        )
        self.assertEqual(indices, list(range(64)))

    def test_partial_final_chunk_is_included_whole(self):
        # 40 tokens: a full first chunk plus an 8-token tail chunk.
        importance = [5.0] * 40
        indices = select_chunks(
            importance, keep_pct=0.5, chunk_size=32, tail_tokens=0
        )
        self.assertTrue(all(index < 40 for index in indices))
        tail = select_chunks(importance, keep_pct=0.01, chunk_size=32, tail_tokens=32)
        self.assertEqual(tail, list(range(32, 40)))

    def test_zero_tail_disables_the_floor(self):
        importance = [0.0] * 32 * 8
        indices = select_chunks(
            importance, keep_pct=0.25, chunk_size=32, tail_tokens=0
        )
        # Two chunks of eight, no mandatory tail.
        self.assertEqual(len(indices), 2 * 32)

    def test_at_least_one_chunk_is_kept(self):
        indices = select_chunks([0.0] * 32 * 10, keep_pct=0.01, chunk_size=32)
        self.assertGreaterEqual(len(indices), 32)


class PlanScoringTests(unittest.TestCase):
    def test_short_prompt_is_rejected(self):
        self.assertIsNone(
            plan_scoring(remaining_tokens=list(range(100)), threshold=100, keep_pct=0.2)
        )
        self.assertIsNone(
            plan_scoring(remaining_tokens=list(range(99)), threshold=100, keep_pct=0.2)
        )

    def test_long_prompt_is_admitted(self):
        tokens = list(range(101))
        plan = plan_scoring(remaining_tokens=tokens, threshold=100, keep_pct=0.2)
        self.assertIsInstance(plan, ScoringPlan)
        self.assertEqual(plan.tokens_to_score, tokens)
        self.assertEqual(plan.effective_system, 0)
        self.assertEqual(plan.keep_pct, 0.2)
        self.assertEqual(plan.n_to_score, 101)

    def test_system_prefix_is_excluded_from_scoring(self):
        tokens = list(range(1000))
        plan = plan_scoring(
            remaining_tokens=tokens,
            threshold=100,
            keep_pct=0.2,
            system_prompt_end=200,
        )
        self.assertEqual(plan.effective_system, 200)
        self.assertEqual(plan.tokens_to_score, tokens[200:])
        self.assertEqual(plan.n_to_score, 800)

    def test_prompt_that_is_only_system_is_rejected(self):
        tokens = list(range(500))
        plan = plan_scoring(
            remaining_tokens=tokens,
            threshold=100,
            keep_pct=0.2,
            system_prompt_end=450,
        )
        self.assertIsNone(plan)

    def test_cached_tokens_shrink_the_system_exclusion(self):
        tokens = list(range(1000))
        plan = plan_scoring(
            remaining_tokens=tokens,
            threshold=100,
            keep_pct=0.2,
            system_prompt_end=200,
            cached_tokens=150,
        )
        self.assertEqual(plan.effective_system, 50)
        self.assertEqual(plan.tokens_to_score, tokens[50:])

    def test_cache_past_the_system_end_excludes_nothing(self):
        tokens = list(range(1000))
        plan = plan_scoring(
            remaining_tokens=tokens,
            threshold=100,
            keep_pct=0.2,
            system_prompt_end=200,
            cached_tokens=400,
        )
        self.assertEqual(plan.effective_system, 0)
        self.assertEqual(plan.tokens_to_score, tokens)


class _FakeTokenizer:
    def __init__(self, vocab):
        self._vocab = vocab
        self.vocab_size = len(vocab)

    def get_vocab(self):
        return dict(self._vocab)


class TokenizerCompatTests(unittest.TestCase):
    def test_matching_tokenizers_pass(self):
        vocab = {"a": 0, "b": 1}
        validate_tokenizer_compat(_FakeTokenizer(vocab), _FakeTokenizer(vocab))

    def test_vocab_size_mismatch_raises(self):
        draft = _FakeTokenizer({"a": 0})
        target = _FakeTokenizer({"a": 0, "b": 1})
        with self.assertRaises(SpecPrefillUnsupported):
            validate_tokenizer_compat(draft, target)

    def test_same_size_different_vocab_raises(self):
        draft = _FakeTokenizer({"a": 0, "b": 1})
        target = _FakeTokenizer({"a": 0, "c": 1})
        with self.assertRaises(SpecPrefillUnsupported):
            validate_tokenizer_compat(draft, target)

    def test_tokenizers_without_vocab_probes_pass_on_size(self):
        class Bare:
            def __init__(self, size):
                self.vocab_size = size

        validate_tokenizer_compat(Bare(10), Bare(10))
        with self.assertRaises(SpecPrefillUnsupported):
            validate_tokenizer_compat(Bare(10), Bare(11))


class _FakeLinear:
    def __init__(self, out_features):
        self.out_features = out_features


class _FakeNorm:
    def __init__(self, dim):
        import types

        self.weight = types.SimpleNamespace(shape=(dim,))


class _FakeRope:
    pass


def fake_attention(n_heads=8, head_dim=64, q_mult=1, q_norm=False, rope=True):
    import types

    attn = types.SimpleNamespace()
    attn.num_attention_heads = n_heads
    attn.head_dim = head_dim
    attn.q_proj = _FakeLinear(q_mult * n_heads * head_dim)
    if q_norm:
        attn.q_norm = _FakeNorm(head_dim)
    if rope:
        attn.rope = _FakeRope()
    return attn


class QueryExtractorDetectionTests(unittest.TestCase):
    def test_llama_layout(self):
        from server.specprefill import _detect_query_extractor, _extract_llama_queries

        self.assertIs(_detect_query_extractor(fake_attention()), _extract_llama_queries)

    def test_qwen_qnorm_layout(self):
        from server.specprefill import _detect_query_extractor, _extract_qnorm_queries

        attn = fake_attention(q_norm=True)
        self.assertIs(_detect_query_extractor(attn), _extract_qnorm_queries)

    def test_qwen_gated_layout_wins_over_qnorm(self):
        from server.specprefill import (
            _detect_query_extractor,
            _extract_gated_qnorm_queries,
        )

        attn = fake_attention(q_mult=2, q_norm=True)
        self.assertIs(_detect_query_extractor(attn), _extract_gated_qnorm_queries)

    def test_qnorm_without_rope_is_unsupported(self):
        from server.specprefill import _detect_query_extractor

        attn = fake_attention(q_norm=True, rope=False)
        with self.assertRaises(SpecPrefillUnsupported):
            _detect_query_extractor(attn)

    def test_missing_widths_fail_closed(self):
        import types

        from server.specprefill import _detect_query_extractor

        with self.assertRaises(SpecPrefillUnsupported):
            _detect_query_extractor(types.SimpleNamespace())


class ImportGuardTests(unittest.TestCase):
    def test_module_imports_without_mlx_at_top_level(self):
        import subprocess
        import sys

        code = (
            "import sys; "
            "sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
            "sys.modules['mlx_lm'] = None; "
            "import server.specprefill as sp; "
            "print(len(sp.select_chunks([1.0] * 64, keep_pct=0.5)))"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=None
        )
        # Importing with mlx blocked must not fail; selection still works.
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertTrue(out.stdout.strip().isdigit())


@unittest.skipUnless(MLX_AVAILABLE, "mlx not installed")
class MlxKernelTests(unittest.TestCase):
    def test_avg_pool_matches_numpy_reference(self):
        from server.specprefill import _avg_pool

        x = mx.arange(10, dtype=mx.float32)[None, None, :]
        pooled = _avg_pool(mx, x, 3)
        mx.eval(pooled)
        values = pooled[0, 0].tolist()
        # kernel 3 pads by one zero on each side.
        source = [0.0] + list(range(10)) + [0.0]
        expected = [
            (source[i] + source[i + 1] + source[i + 2]) / 3 for i in range(10)
        ]
        for got, want in zip(values, expected):
            self.assertAlmostEqual(got, want, places=5)

    def test_avg_pool_kernel_one_is_identity(self):
        from server.specprefill import _avg_pool

        x = mx.arange(5, dtype=mx.float32)
        self.assertEqual(_avg_pool(mx, x, 1).tolist(), x.tolist())

    def test_compute_importance_aggregates_over_heads_and_steps(self):
        import types

        from server.specprefill import _compute_importance

        n_prompt = 16
        # One layer, two heads, three lookahead steps; the queries of head 0
        # align with the keys of the first half of the prompt.
        keys = mx.zeros((1, 2, n_prompt, 4))
        keys[0, 0, :8, 0] = 1.0
        keys[0, 0, 8:, 1] = 1.0
        keys[0, 1, :, 2] = 1.0
        mx.eval(keys)

        captures = []
        for step in range(3):
            q = mx.zeros((1, 2, 1, 4))
            q[0, 0, 0, 0] = 1.0
            q[0, 1, 0, 2] = 1.0
            mx.eval(q)
            captures.append(q)

        cache = types.SimpleNamespace(keys=keys)
        importance = _compute_importance(
            mx, [captures], [cache], n_prompt, 1, pool_kernel=0
        )
        mx.eval(importance)
        self.assertEqual(importance.shape, (n_prompt,))
        first_half = importance[:8].tolist()
        second_half = importance[8:].tolist()
        self.assertGreater(min(first_half), max(second_half))

    def test_compute_importance_raises_without_captures(self):
        import types

        from server.specprefill import _compute_importance

        keys = mx.zeros((1, 1, 8, 4))
        cache = types.SimpleNamespace(keys=keys)
        with self.assertRaises(SpecPrefillUnsupported):
            _compute_importance(mx, [[]], [cache], 8, 1, pool_kernel=0)

    def test_scorer_load_failure_raises(self):
        from server.specprefill import MlxSpecPrefillScorer

        with self.assertRaises(Exception) as ctx:
            MlxSpecPrefillScorer("definitely-not/a-real-model-repo-xyz")
        self.assertNotIsInstance(ctx.exception, KeyboardInterrupt)


if __name__ == "__main__":
    unittest.main()


class FrontendSpecPrefillTests(unittest.TestCase):
    def test_reduced_tokens_keep_original_positions(self):
        from server.frontend import Frontend

        class Scorer:
            def score(self, tokens):
                scores = [0.0] * len(tokens)
                scores[100] = 1.0
                return scores

        frontend = object.__new__(Frontend)
        frontend.specprefill_scorer = Scorer()
        frontend.specprefill_threshold = 8192
        frontend.specprefill_keep_pct = 0.2
        frontend.specprefill_lock = threading.Lock()
        prompt = list(range(8300))
        positions, reduced = frontend._apply_specprefill(prompt, 64, False)
        self.assertTrue(positions)
        self.assertEqual(positions[:64], tuple(range(64)))
        self.assertEqual(list(positions), sorted(positions))
        self.assertEqual(reduced, [prompt[index] for index in positions])
        self.assertLess(len(reduced), len(prompt))
        self.assertIn(164, positions)
        self.assertEqual(positions[-1], len(prompt) - 1)

    def test_media_and_short_prompts_stay_dense(self):
        from server.frontend import Frontend

        class Scorer:
            def score(self, tokens):
                raise AssertionError("unexpected scoring")

        frontend = object.__new__(Frontend)
        frontend.specprefill_scorer = Scorer()
        frontend.specprefill_threshold = 4
        frontend.specprefill_keep_pct = 0.2
        frontend.specprefill_lock = threading.Lock()
        prompt = list(range(20))
        self.assertEqual(frontend._apply_specprefill(prompt, 0, True), ((), prompt))
        self.assertEqual(frontend._apply_specprefill(prompt[:4], 0, False), ((), prompt[:4]))
