"""Regression pins for prompts, few-shot messages, refusal patterns, and ablation signatures."""

import hashlib
import json

from eval import ablation, metrics

PINNED_ANSWER_SYSTEM_PROMPT_SHA256 = (
    "9f6b4392a7a05a05108c4d8e4ba253624cae8ee6efa7ca507e403899f8391fc7"
)
PINNED_ABLATION_REF_PROMPT_SHA256 = (
    "98f96145539fbefd24cb5d99ca32607b2c94bd68a23004afd04a3539ac72244f"
)
PINNED_ABLATION_FEW_SHOT_SHA256 = (
    "14341b8a37724c76cb7444525e47e64f74ca86f9090cc22a3d85d3758a86f63e"
)
PINNED_REFUSAL_PATTERNS_SHA256 = (
    "7d9661b3f079c45a118eee027d1aab048600e51180d310b35e89b07f605aabe1"
)
PINNED_VARIANT_CONFIG_SIGS: dict[str, str] = {
    "A_baseline": "1a1be8df75e24413",
    "A2_baseline_repeat": "d14f57084d89bd4c",
    "B_ref_prompt": "6e70cb05142daad3",
    "C_ref_prompt_few_shot": "ca2d556b4db4c0fc",
    "D_top_k_3": "27d0132fbde438fd",
    "E_top_k_3_rerank": "57f58887bbf0dbff",
    "F_larger_model_gpu": "455f0d2bd0620db2",
    "G_think_true": "57e49d0d88dd250e",
    "H_ref_prompt_few_shot_think": "95a4fe5d1c1f67f4",
    "I_cascade_c_to_think": "9c2ffb601cc82d65",
}


def test_pinned_prompts_and_few_shot_digests() -> None:
    ans_sha = hashlib.sha256(metrics._ANSWER_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    ref_sha = hashlib.sha256(ablation._ABLATION_REF_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    few_sha = hashlib.sha256(
        json.dumps(list(ablation._ABLATION_FEW_SHOT_MESSAGES), sort_keys=True).encode("utf-8")
    ).hexdigest()

    assert ans_sha == PINNED_ANSWER_SYSTEM_PROMPT_SHA256
    assert ref_sha == PINNED_ABLATION_REF_PROMPT_SHA256
    assert few_sha == PINNED_ABLATION_FEW_SHOT_SHA256


def test_pinned_refusal_patterns_digest() -> None:
    serialized = json.dumps(
        [(name, pat.pattern, int(pat.flags)) for name, pat in metrics._REFUSAL_PATTERNS],
        sort_keys=True,
    ).encode("utf-8")
    assert hashlib.sha256(serialized).hexdigest() == PINNED_REFUSAL_PATTERNS_SHA256


def test_pinned_ablation_variant_config_signatures() -> None:
    specs = ablation.build_ablation_variants(base_model="qwen3:1.7b")
    actual = {
        spec.variant_id: ablation._variant_config_sig(
            spec,
            embedder_key="ollama",
            embed_model="nomic-embed-text",
            judge_model="qwen3:1.7b",
        )
        for spec in specs
    }
    assert actual == PINNED_VARIANT_CONFIG_SIGS
