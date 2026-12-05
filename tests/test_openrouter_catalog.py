from dataclasses import replace
from unittest.mock import Mock, patch

import requests

from llm_launchpad.core.hf_models import ModelCandidate, _normalize_candidate
from llm_launchpad.core.openrouter_catalog import OPENROUTER_MODELS_URL, load_openrouter_rankings
from llm_launchpad.core.quick_deploy_refresh import _enrich_trending_profiles
from tests.catalog_fixtures import STATIC_LIKE_PROFILES


def test_openrouter_model_listing_returns_ranked_open_weights_without_credentials() -> None:
    def row(repo_id: str, score: object, *, open_weight: bool = True) -> dict:
        return {
            "hugging_face_id": repo_id,
            "is_open_weight": open_weight,
            "benchmarks": {"artificial_analysis": {"intelligence_index": score}},
        }

    response = Mock()
    response.json.return_value = {"data": [
        row("Qwen/Qwen4-35B-A3B", 25),
        row("Qwen/qwen4-35b-a3b", 22),
        row("other/Model", 39),
        row("closed/Model", 100, open_weight=False),
        row("unscored/Model", None),
        row("invalid/Model", "NaN"),
    ]}
    with patch("llm_launchpad.core.openrouter_catalog.requests.get", return_value=response) as get:
        rankings = load_openrouter_rankings()

    get.assert_called_once_with(OPENROUTER_MODELS_URL, timeout=4)
    assert rankings is not None
    assert [(m.base_repo_id, m.intelligence_score, m.rank) for m in rankings] == [
        ("other/Model", 39, 1), ("Qwen/Qwen4-35B-A3B", 25, 2),
    ]


def test_an_unavailable_score_feed_is_optional() -> None:
    with patch("llm_launchpad.core.openrouter_catalog.requests.get", side_effect=requests.Timeout):
        assert load_openrouter_rankings() is None


def test_trending_scores_match_a_named_conversion_without_scoring_a_derivative() -> None:
    base = "Qwen/Qwen4-35B-A3B"
    qwen = "unsloth/Qwen4-35B-A3B-GGUF"
    derivative = "community/Qwen4-35B-A3B-Abliterated-GGUF"
    candidates = [
        _normalize_candidate(Mock(id=repo_id, pipeline_tag="text-generation", tags=[
            "gguf", f"base_model:{base}", f"base_model:quantized:{base}",
        ], siblings=[]), target="llamacpp")
        for repo_id in (qwen, derivative)
    ]
    models = [row for row in candidates if isinstance(row, ModelCandidate)]
    assert [model.quantized_base_repo_id for model in models] == [base, base]
    profiles = tuple(replace(STATIC_LIKE_PROFILES[0], repo_id=model.repo_id) for model in models)
    response = Mock()
    response.json.return_value = {"data": [{
        "hugging_face_id": base, "is_open_weight": True,
        "benchmarks": {"artificial_analysis": {"intelligence_index": 25}},
    }]}
    with patch("llm_launchpad.core.openrouter_catalog.requests.get", return_value=response):
        rankings = load_openrouter_rankings()
    assert rankings is not None
    enriched = _enrich_trending_profiles(profiles, models, rankings)
    assert [(p.repo_id, p.benchmark_score) for p in enriched] == [(qwen, 25), (derivative, None)]
