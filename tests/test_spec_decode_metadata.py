# SPDX-License-Identifier: Apache-2.0
"""Tests for paged speculative decode metadata helpers."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

from vllm_metal.v1.sampling_batch import SamplingBatch, native_sampling_key
from vllm_metal.v1.spec_decode import (
    PagedDecodeSegment,
    SpeculativeDecodeController,
)
from vllm_metal.v1.spec_decode.gemma4_mtp import Gemma4MTPDraftSeed


def _state(token_ids: list[int], block_ids: list[int]) -> SimpleNamespace:
    return SimpleNamespace(token_ids=token_ids, block_ids=[block_ids])


def _request_state(
    temperature: float = 0.0,
    *,
    max_tokens: int | None = 16,
    generated_tokens: int = 1,
    stop_token_ids: list[int] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        sampling_params=SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            stop_token_ids=stop_token_ids,
        ),
        generated_tokens=generated_tokens,
    )


def _scheduler_output(
    *,
    scheduled_spec_decode_tokens: dict[str, list[int]],
    num_scheduled_tokens: dict[str, int] | None = None,
) -> SchedulerOutput:
    num_scheduled = num_scheduled_tokens or {
        req_id: len(tokens) + 1
        for req_id, tokens in scheduled_spec_decode_tokens.items()
    }
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens=num_scheduled,
        total_num_scheduled_tokens=sum(num_scheduled.values()),
        scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def _gemma4_mtp_speculative_config() -> SimpleNamespace:
    return SimpleNamespace(
        method="mtp",
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="gemma4_assistant",
                architectures=["Gemma4AssistantForCausalLM"],
            )
        ),
    )


def _logits(token_ids: list[int], vocab_size: int = 16) -> mx.array:
    rows = []
    for token_id in token_ids:
        row = [0.0] * vocab_size
        row[token_id] = 10.0
        rows.append(row)
    return mx.array([rows])


class TestPagedDecodeSegment:
    def test_freezes_single_row_decode_shape(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(9,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=7,
            block_ids=((11, 12),),
        )

        assert segment.req_id == "r0"
        assert segment.input_token_ids == (9,)
        assert segment.draft_token_ids == ()

        with pytest.raises(FrozenInstanceError):
            segment.start_row = 1  # type: ignore[misc]


class TestBuildPagedDecodeSegments:
    def test_single_row_decode_matches_current_shape(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [("r0", _state([5, 9], [41, 42]))],
            scheduled_spec_decode_tokens={},
            paged_request_seq_lens={"r0": 7},
        )

        assert len(segments) == 1
        segment = segments[0]
        assert segment.req_id == "r0"
        assert segment.input_token_ids == (9,)
        assert segment.start_row == 0
        assert segment.num_query_tokens == 1
        assert segment.draft_token_ids == ()
        assert segment.cache_start_pos == 7
        assert segment.block_ids == ((41, 42),)

    def test_single_row_decode_uses_len_minus_one_fallback(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [("r0", _state([5, 9, 17], [41, 42]))],
            scheduled_spec_decode_tokens=None,
            paged_request_seq_lens={},
        )

        assert segments[0].cache_start_pos == 2

    def test_draft_tokens_expand_the_row_span(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [("r0", _state([5, 9], [41, 42]))],
            scheduled_spec_decode_tokens={"r0": [23, 24]},
            paged_request_seq_lens={"r0": 7},
        )

        segment = segments[0]
        assert segment.input_token_ids == (9, 23, 24)
        assert segment.num_query_tokens == 3
        assert segment.draft_token_ids == (23, 24)
        assert segment.start_row == 0

    def test_mixed_batch_uses_cumulative_start_rows(self) -> None:
        segments = SpeculativeDecodeController().build_decode_segments(
            [
                ("r0", _state([1, 2], [10])),
                ("r1", _state([3, 4, 5], [11])),
                ("r2", _state([6], [12])),
            ],
            scheduled_spec_decode_tokens={
                "r1": [21, 22],
                "r2": [31],
            },
            paged_request_seq_lens={"r0": 1, "r1": 2, "r2": 0},
        )

        assert [segment.start_row for segment in segments] == [0, 1, 4]
        assert [segment.num_query_tokens for segment in segments] == [1, 3, 2]
        assert [segment.draft_token_ids for segment in segments] == [
            (),
            (21, 22),
            (31,),
        ]

    def test_rejects_handoff_for_request_outside_decode_set(self) -> None:
        with pytest.raises(ValueError, match="outside the current decode set"):
            SpeculativeDecodeController().build_decode_segments(
                [("r0", _state([1, 2], [10]))],
                scheduled_spec_decode_tokens={"missing": [3]},
                paged_request_seq_lens={"r0": 1},
            )

    def test_rejects_invalid_draft_token_sentinel(self) -> None:
        with pytest.raises(NotImplementedError, match="invalid draft-token"):
            SpeculativeDecodeController().build_decode_segments(
                [("r0", _state([1, 2], [10]))],
                scheduled_spec_decode_tokens={"r0": [-1]},
                paged_request_seq_lens={"r0": 1},
            )


class TestSpecDecodePolicy:
    @pytest.mark.parametrize(
        "generated,max_tokens,eligible",
        [(1, 1, False), (4, 4, False), (4, 2, False), (1, 2, True), (32, None, True)],
    )
    def test_output_budget_controls_draft_eligibility(
        self, generated, max_tokens, eligible
    ) -> None:
        state = _request_state(generated_tokens=generated, max_tokens=max_tokens)
        assert (
            SpeculativeDecodeController().can_draft_greedy("r0", state, [1]) is eligible
        )

    @pytest.mark.parametrize(
        "params",
        [
            SamplingParams(temperature=0.0, logit_bias={1: 5.0}),
            SamplingParams(temperature=0.0, min_tokens=2),
        ],
        ids=["logit-bias", "min-tokens"],
    )
    def test_logits_processor_controls_are_not_drafted(
        self, params: SamplingParams
    ) -> None:
        state = SimpleNamespace(sampling_params=params, generated_tokens=1)
        assert not SpeculativeDecodeController().can_draft_greedy("r0", state, [1])

    def test_min_tokens_request_is_drafted_once_reached(self) -> None:
        params = SamplingParams(temperature=0.0, min_tokens=2)
        controller = SpeculativeDecodeController()
        pending = SimpleNamespace(sampling_params=params, generated_tokens=1)
        reached = SimpleNamespace(sampling_params=params, generated_tokens=2)
        assert not controller.can_draft_greedy("r0", pending, [1])
        assert controller.can_draft_greedy("r0", reached, [1])

    @pytest.mark.parametrize(
        "sampled,ignore_eos,stop_tokens,eligible",
        [
            ([2], False, [], False),
            ([2, 8], False, [], False),
            ([2, 8], True, [], True),
            ([2, 8], True, [2], False),
            ([7, 8], True, [7], False),
            ([8], False, [7], True),
        ],
        ids=[
            "eos",
            "eos-before-bonus",
            "ignored-eos",
            "ignored-eos-as-explicit-stop",
            "stop-before-bonus",
            "nonterminal",
        ],
    )
    def test_eos_and_stop_tokens_control_draft_eligibility(
        self, sampled, ignore_eos, stop_tokens, eligible
    ) -> None:
        state = _request_state()
        state.sampling_params = SamplingParams(
            temperature=0, ignore_eos=ignore_eos, stop_token_ids=stop_tokens
        )
        state.sampling_params.update_from_generation_config({}, eos_token_id=2)
        assert (
            SpeculativeDecodeController().can_draft_greedy("r0", state, sampled)
            is eligible
        )

    @pytest.mark.parametrize(
        "token_id,eligible", [(2, False), (8, True)], ids=["eos", "live"]
    )
    def test_prefill_eligibility_uses_current_token(self, token_id, eligible) -> None:
        state = _request_state()
        state.sampling_params.update_from_generation_config({}, eos_token_id=2)
        result = SpeculativeDecodeController().draft_eligible_requests(
            decode_reqs=[],
            decode_token_ids=[],
            prefill_reqs=[SimpleNamespace(req_id="r0")],
            prefill_token_ids=[token_id],
            prefill_result_modes=["final"],
            request_states={"r0": state},
        )
        assert result == ([("r0", state)] if eligible else [])

    def test_empty_scheduled_tokens_are_supported(self) -> None:
        SpeculativeDecodeController().validate_supported(
            _scheduler_output(scheduled_spec_decode_tokens={}),
            (),
            is_hybrid=True,
        )

    def test_gemma4_mtp_rejects_async_scheduling(self) -> None:
        with pytest.raises(NotImplementedError, match="no-async-scheduling"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={}),
                (),
                is_hybrid=False,
                use_async_scheduling=True,
                speculative_config=_gemma4_mtp_speculative_config(),
            )

    def test_hybrid_scheduled_tokens_are_accepted(self) -> None:
        # Hybrid GDN targets verify n-gram drafts through packed decode spans
        # with a post-verify state fixup (gdn_spec), so the handoff validates.
        SpeculativeDecodeController().validate_supported(
            _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
            [("r0", _request_state())],
            is_hybrid=True,
            speculative_config=SimpleNamespace(method="ngram"),
            hybrid_family="gdn",
        )

    def test_hybrid_rejects_non_gdn_state_family(self) -> None:
        # The verify-span staging and acceptance rollback live in the GDN
        # state wrapper only; other hybrid families have no rollback.
        with pytest.raises(
            NotImplementedError, match="GDN and Qwen4 state families only"
        ):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
                [("r0", _request_state())],
                is_hybrid=True,
                speculative_config=SimpleNamespace(method="ngram"),
                hybrid_family="mamba2",
            )

    def test_hybrid_accepts_qwen_mtp_speculator(self) -> None:
        SpeculativeDecodeController().validate_supported(
            _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
            [("r0", _request_state())],
            is_hybrid=True,
            speculative_config=SimpleNamespace(
                method="mtp",
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(model_type="qwen3_5_mtp")
                ),
            ),
        )

    def test_hybrid_rejects_non_ngram_speculator(self) -> None:
        with pytest.raises(NotImplementedError, match="ngram method and Qwen3.5 MTP"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [1]}),
                [("r0", _request_state())],
                is_hybrid=True,
                speculative_config=SimpleNamespace(method="draft_model"),
            )

    def test_hybrid_rejects_invalid_draft_token_sentinel(self) -> None:
        with pytest.raises(NotImplementedError, match="invalid draft-token"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [7, -1]}),
                [("r0", _request_state())],
                is_hybrid=True,
                speculative_config=SimpleNamespace(method="ngram"),
            )

    def test_rejects_invalid_draft_token_sentinel(self) -> None:
        with pytest.raises(NotImplementedError, match="invalid draft-token"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"r0": [7, -1]}),
                [("r0", _request_state())],
                is_hybrid=False,
            )

    def test_rejects_handoff_for_request_outside_decode_set(self) -> None:
        with pytest.raises(ValueError, match="outside the current decode set"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"missing": [1]}),
                [("r0", _request_state())],
                is_hybrid=False,
            )

    def test_rejects_empty_handoff_for_request_outside_decode_set(self) -> None:
        with pytest.raises(ValueError, match="outside the current decode set"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(scheduled_spec_decode_tokens={"missing": []}),
                [("r0", _request_state())],
                is_hybrid=False,
            )

    def test_rejects_mismatched_scheduler_token_accounting(self) -> None:
        with pytest.raises(ValueError, match="inconsistent token accounting"):
            SpeculativeDecodeController().validate_supported(
                _scheduler_output(
                    scheduled_spec_decode_tokens={"r0": [1, 2]},
                    num_scheduled_tokens={"r0": 2},
                ),
                [("r0", _request_state())],
                is_hybrid=False,
            )


class TestGemma4MTPDraftSeeds:
    @pytest.mark.parametrize("skip_reason", ["sampled", "output_budget", "stop_token"])
    def test_decode_seeds_use_last_accepted_target_row(self, skip_reason) -> None:
        seeds = SpeculativeDecodeController().build_gemma4_mtp_draft_seeds(
            decode_reqs=[
                ("r0", _request_state()),
                (
                    "r1",
                    _request_state(
                        temperature=0.7 if skip_reason == "sampled" else 0.0,
                        max_tokens=1 if skip_reason == "output_budget" else 16,
                        stop_token_ids=[9] if skip_reason == "stop_token" else None,
                    ),
                ),
            ],
            decode_segments=[
                PagedDecodeSegment(
                    req_id="r0",
                    input_token_ids=(5, 6),
                    start_row=0,
                    num_query_tokens=2,
                    draft_token_ids=(6,),
                    cache_start_pos=4,
                    block_ids=((1,),),
                ),
                PagedDecodeSegment(
                    req_id="r1",
                    input_token_ids=(7,),
                    start_row=2,
                    num_query_tokens=1,
                    draft_token_ids=(),
                    cache_start_pos=9,
                    block_ids=((2,),),
                ),
            ],
            decode_token_ids=[[6, 8], [9]],
            prefill_reqs=[],
            prefill_token_ids=[],
            prefill_result_modes=[],
            request_states={},
            cu_seqlens=[0, 2, 3],
            num_decode_segments=2,
        )

        assert seeds == (
            Gemma4MTPDraftSeed(
                req_id="r0",
                token_id=8,
                target_hidden_row=1,
                target_position=5,
                block_ids=((1,),),
            ),
        )

    @pytest.mark.parametrize(
        "skip_reason", ["intermediate", "output_budget", "stop_token"]
    )
    def test_prefill_seeds_skip_ineligible_rows(self, skip_reason) -> None:
        final_prefill = SimpleNamespace(
            req_id="p0",
            token_ids=[1, 2, 3],
            block_ids=[[4]],
            start_pos=10,
        )
        intermediate_prefill = SimpleNamespace(
            req_id="p1",
            token_ids=[4, 5],
            block_ids=[[5]],
            start_pos=20,
        )

        seeds = SpeculativeDecodeController().build_gemma4_mtp_draft_seeds(
            decode_reqs=[],
            decode_segments=[],
            decode_token_ids=[],
            prefill_reqs=[final_prefill, intermediate_prefill],
            prefill_token_ids=[11, 12],
            prefill_result_modes=[
                "final",
                "intermediate" if skip_reason == "intermediate" else "final",
            ],
            request_states={
                "p0": _request_state(),
                "p1": _request_state(
                    max_tokens=1 if skip_reason == "output_budget" else 16,
                    stop_token_ids=[12] if skip_reason == "stop_token" else None,
                ),
            },
            cu_seqlens=[0, 3, 5],
            num_decode_segments=0,
        )

        assert seeds == (
            Gemma4MTPDraftSeed(
                req_id="p0",
                token_id=11,
                target_hidden_row=2,
                target_position=12,
                block_ids=((4,),),
            ),
        )


class TestVerifyGreedySpecDecode:
    def test_specific_token_logprobs_are_not_draft_eligible(self) -> None:
        state = SimpleNamespace(
            sampling_params=SamplingParams(
                temperature=0.0,
                logprob_token_ids=[0, 3],
            ),
            generated_tokens=1,
        )

        assert not SpeculativeDecodeController().can_draft_greedy("r0", state, [1])

    def test_accepts_all_drafts_and_emits_bonus_token(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7, 8),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(7, 8),
            cache_start_pos=1,
            block_ids=((0,),),
        )

        output = SpeculativeDecodeController().verify_greedy(
            _logits([7, 8, 9]),
            [("r0", _request_state())],
            (segment,),
        )

        assert output == [[7, 8, 9]]

    def test_rejects_first_mismatched_draft_and_stops_before_bonus(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7, 8),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(7, 8),
            cache_start_pos=1,
            block_ids=((0,),),
        )

        output = SpeculativeDecodeController().verify_greedy(
            _logits([7, 5, 9]),
            [("r0", _request_state())],
            (segment,),
        )

        assert output == [[7, 5]]

    def test_rejects_non_greedy_sampling(self) -> None:
        segment = PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(7,),
            cache_start_pos=1,
            block_ids=((0,),),
        )

        with pytest.raises(NotImplementedError, match="greedy sampling"):
            SpeculativeDecodeController().verify_greedy(
                _logits([7, 9]),
                [("r0", _request_state(temperature=0.7))],
                (segment,),
            )


class TestSchedulerPaddedDrafts:
    """vLLM 0.25 pads a newly admitted decode request with placeholder drafts."""

    def test_padded_drafts_are_dropped(self) -> None:
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"r0": [-1, -1]},
        )

        active = SpeculativeDecodeController.active_spec_decode_tokens(scheduler_output)

        assert active == {}

    @pytest.mark.parametrize(
        ("spec_tokens", "num_scheduled"),
        [
            ([7, 8], None),
            ([-2, -2], None),
            ([-1, -1], {"r0": 5}),
        ],
        ids=[
            "real_drafts",
            "foreign_sentinel",
            "mismatched_accounting",
        ],
    )
    def test_non_padding_handoffs_are_kept(
        self,
        spec_tokens: list[int],
        num_scheduled: dict[str, int] | None,
    ) -> None:
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"r0": spec_tokens},
            num_scheduled_tokens=num_scheduled,
        )

        active = SpeculativeDecodeController.active_spec_decode_tokens(scheduler_output)

        assert active == {"r0": tuple(spec_tokens)}

    def test_padded_request_outside_decode_set_is_accepted(self) -> None:
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"new": [-1, -1]},
        )

        SpeculativeDecodeController().validate_supported(
            scheduler_output,
            [],
            is_hybrid=False,
        )

    def test_padded_drafts_reach_build_decode_segments_as_zero_drafts(self) -> None:
        controller = SpeculativeDecodeController()
        scheduler_output = _scheduler_output(
            scheduled_spec_decode_tokens={"r0": [-1, -1]},
        )
        decode_reqs = [("r0", _state([5, 9], [41, 42]))]

        segments = controller.build_decode_segments(
            decode_reqs,
            controller.active_spec_decode_tokens(scheduler_output),
            paged_request_seq_lens={"r0": 7},
        )

        assert len(segments) == 1
        assert segments[0].num_query_tokens == 1
        assert segments[0].input_token_ids == (9,)
        assert segments[0].draft_token_ids == ()
        assert segments[0].start_row == 0


def test_plain_scheduler_output_without_invalid_token_metadata():
    """vLLM rc0 removed invalid-token counts, including for plain generation."""
    output = _scheduler_output(
        num_scheduled_tokens={"r0": 1}, scheduled_spec_decode_tokens={}
    )
    controller = SpeculativeDecodeController()
    assert controller.active_spec_decode_tokens(output) == {}
    controller.validate_supported(output, [], is_hybrid=False)


class TestSampledVerification:
    """One-hot (greedy-draft) rejection sampling against the native sampler."""

    @staticmethod
    def _state(params, generated=3):
        return SimpleNamespace(sampling_params=params, generated_tokens=generated)

    @staticmethod
    def _segment(drafts, start_row=0):
        return PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(1, *drafts),
            start_row=start_row,
            num_query_tokens=len(drafts) + 1,
            draft_token_ids=tuple(drafts),
            cache_start_pos=0,
            block_ids=((0,),),
        )

    def test_sampled_requests_are_draftable_only_with_sampled_verification(self):
        sampled = self._state(SamplingParams(temperature=0.7, top_p=0.9, seed=1))
        penalised = self._state(SamplingParams(temperature=0.7, presence_penalty=0.5))
        assert not SpeculativeDecodeController().can_draft("r0", sampled, [1])
        controller = SpeculativeDecodeController(sampled_verification=True)
        assert controller.can_draft("r0", sampled, [1])
        assert not controller.can_draft("r0", penalised, [1])
        # The greedy-only predicate keeps its meaning.
        assert not controller.can_draft_greedy("r0", sampled, [1])

    def test_seeded_rows_draw_what_plain_decode_draws_at_each_position(self):
        params = SamplingParams(temperature=1.0, seed=7)
        logits = mx.random.normal((1, 3, 64), key=mx.random.key(3))

        def plain(row, output_length):
            return int(
                SamplingBatch.native_sample_tokens(
                    logits[0, row : row + 1],
                    [params],
                    next_native_rng_key=lambda: mx.random.key(0),
                    output_lengths=[output_length],
                ).item()
            )

        first, second = plain(0, 3), plain(1, 4)
        controller = SpeculativeDecodeController(sampled_verification=True)
        out = controller.verify(
            logits,
            [("r0", self._state(params, generated=3))],
            [self._segment([first, (second + 1) % 64])],
            next_native_rng_key=lambda: mx.random.key(0),
        )
        # Draft 1 matches the target's draw and is kept; draft 2 does not and
        # is replaced by the draw at that position.
        assert out == [[first, second]]

    def test_emitted_tokens_follow_the_target_distribution(self):
        # Lossless regardless of the draft: the first emitted token is the
        # target's sample, so its frequencies follow softmax(logits[0]).
        params = SamplingParams(temperature=1.0)
        row0 = mx.array([2.0, 1.0, 0.0, -1.0])
        logits = mx.stack([row0, mx.zeros(4)])[None]
        probs = np.array(mx.softmax(row0))
        controller = SpeculativeDecodeController(sampled_verification=True)
        counter = iter(range(10**9))
        trials, counts = 4000, np.zeros(4)
        for _ in range(trials):
            out = controller.verify(
                logits,
                [("r0", self._state(params))],
                [self._segment([3])],  # an unlikely draft
                next_native_rng_key=lambda: native_sampling_key(
                    0, next(counter), domain="engine"
                ),
            )
            counts[out[0][0]] += 1
        sigma = np.sqrt(trials * probs * (1 - probs))
        assert np.all(np.abs(counts - trials * probs) < 4 * sigma + 1)

    def test_mixed_greedy_and_sampled_rows(self):
        greedy = SimpleNamespace(
            sampling_params=SamplingParams(temperature=0.0), generated_tokens=2
        )
        sampled = self._state(SamplingParams(temperature=1.0, seed=5))
        logits = mx.zeros((1, 4, 16))
        logits = logits.at[0, 0, 9].add(10.0).at[0, 1, 4].add(10.0)
        controller = SpeculativeDecodeController(sampled_verification=True)
        g_seg = PagedDecodeSegment(
            req_id="g",
            input_token_ids=(1, 9),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(9,),
            cache_start_pos=0,
            block_ids=((0,),),
        )
        s_seg = PagedDecodeSegment(
            req_id="s",
            input_token_ids=(1, 3),
            start_row=2,
            num_query_tokens=2,
            draft_token_ids=(3,),
            cache_start_pos=0,
            block_ids=((1,),),
        )
        out = controller.verify(
            logits,
            [("g", greedy), ("s", sampled)],
            [g_seg, s_seg],
            next_native_rng_key=lambda: mx.random.key(0),
        )
        assert out[0] == [9, 4]  # greedy rows: argmax, draft accepted, bonus argmax
        assert 1 <= len(out[1]) <= 2

    def test_sampled_rows_need_the_native_key(self):
        controller = SpeculativeDecodeController(sampled_verification=True)
        with pytest.raises(RuntimeError, match="native sampling key"):
            controller.verify(
                mx.zeros((1, 2, 8)),
                [("r0", self._state(SamplingParams(temperature=1.0)))],
                [self._segment([1])],
            )
