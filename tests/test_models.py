"""Tests for model drivers."""

import pytest
from modelradar.models.base import BaseModel, ModelResponse
from modelradar.models import get_model


class TestModelResponse:
    def test_model_response_creation(self):
        resp = ModelResponse(
            content="Hello world",
            model_id="test/model",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0001,
            latency_ms=500.0,
        )
        assert resp.content == "Hello world"
        assert resp.total_tokens == 15
        assert resp.cost_usd == 0.0001
        assert resp.latency_ms == 500.0


class TestGetModel:
    def test_get_openai_model(self):
        model = get_model("openai/gpt-4o-mini")
        assert model.model_id == "openai/gpt-4o-mini"

    def test_get_anthropic_model(self):
        model = get_model("anthropic/claude-3-5-sonnet")
        assert model.model_id == "anthropic/claude-3-5-sonnet"

    def test_get_deepseek_model(self):
        model = get_model("deepseek/deepseek-chat")
        assert model.model_id == "deepseek/deepseek-chat"

    def test_get_gemini_model(self):
        model = get_model("gemini/gemini-2.0-flash")
        assert model.model_id == "gemini/gemini-2.0-flash"

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown model provider"):
            get_model("unknown/model-name")


class TestOpenAIPricing:
    def test_cost_estimation_gpt4o(self):
        from modelradar.models import OpenAIModel

        model = OpenAIModel("openai/gpt-4o")
        cost = model.estimate_cost(1000, 500)
        # gpt-4o: $2.5/1M input, $10/1M output
        expected = (1000 * 2.5 + 500 * 10) / 1_000_000
        assert cost == expected

    def test_cost_estimation_gpt4o_mini(self):
        from modelradar.models import OpenAIModel

        model = OpenAIModel("openai/gpt-4o-mini")
        cost = model.estimate_cost(1000, 500)
        # gpt-4o-mini: $0.15/1M input, $0.60/1M output
        expected = (1000 * 0.15 + 500 * 0.60) / 1_000_000
        assert cost == expected

    def test_pricing_method(self):
        from modelradar.models import OpenAIModel

        model = OpenAIModel("openai/gpt-4o")
        pricing = model.get_pricing()
        assert pricing["input_per_1m"] == 2.5
        assert pricing["output_per_1m"] == 10.0


class TestAnthropicPricing:
    def test_cost_estimation(self):
        from modelradar.models import AnthropicModel

        model = AnthropicModel("anthropic/claude-3-5-sonnet")
        cost = model.estimate_cost(1000, 500)
        # claude-3-5-sonnet: $3/1M input, $15/1M output
        expected = (1000 * 3.0 + 500 * 15.0) / 1_000_000
        assert cost == expected

    def test_pricing_method(self):
        from modelradar.models import AnthropicModel

        model = AnthropicModel("anthropic/claude-3-5-haiku")
        pricing = model.get_pricing()
        assert pricing["input_per_1m"] == 0.8
        assert pricing["output_per_1m"] == 4.0


class TestDeepSeekPricing:
    def test_cost_estimation(self):
        from modelradar.models import DeepSeekModel

        model = DeepSeekModel("deepseek/deepseek-chat")
        cost = model.estimate_cost(1000, 500)
        # deepseek: $0.27/1M input, $2.19/1M output
        expected = (1000 * 0.27 + 500 * 2.19) / 1_000_000
        assert cost == expected

    def test_pricing_method(self):
        from modelradar.models import DeepSeekModel

        model = DeepSeekModel("deepseek/deepseek-chat")
        pricing = model.get_pricing()
        assert pricing["input_per_1m"] == 0.27
        assert pricing["output_per_1m"] == 2.19
