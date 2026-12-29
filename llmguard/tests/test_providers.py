"""Test suite for LLM providers."""

import unittest
from unittest.mock import MagicMock, patch

from llmguard.providers import (
    AnthropicProvider,
    AzureOpenAIProvider,
    OpenAIProvider,
    get_provider,
)


class TestOpenAIProvider(unittest.TestCase):
    """Tests for OpenAI provider."""

    @patch("llmguard.providers.requests.post")
    def test_generate_success(self, mock_post):
        """Test successful API call."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "Hello, world!"}}]}
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        provider = OpenAIProvider(api_key="test-key", model="gpt-4")
        result = provider.generate("Test prompt")

        self.assertEqual(result, "Hello, world!")
        mock_post.assert_called_once()

    def test_generate_no_api_key(self):
        """Test that missing API key raises error."""
        import os

        with patch.dict(os.environ):
            os.environ.pop("OPENAI_API_KEY", None)
            provider = OpenAIProvider()
        with self.assertRaises(ValueError):
            provider.generate("Test prompt")


class TestAnthropicProvider(unittest.TestCase):
    """Tests for Anthropic provider."""

    @patch("llmguard.providers.requests.post")
    def test_generate_success(self, mock_post):
        """Test successful API call."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"content": [{"text": "Hello from Claude!"}]}
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        provider = AnthropicProvider(api_key="test-key", model="claude-2")
        result = provider.generate("Test prompt")

        self.assertEqual(result, "Hello from Claude!")
        mock_post.assert_called_once()

    def test_generate_no_api_key(self):
        """Test that missing API key raises error."""
        import os

        with patch.dict(os.environ):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            provider = AnthropicProvider()
        with self.assertRaises(ValueError):
            provider.generate("Test prompt")


class TestAzureOpenAIProvider(unittest.TestCase):
    """Tests for Azure OpenAI provider."""

    @patch("llmguard.providers.requests.post")
    def test_generate_success(self, mock_post):
        """Test successful API call."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"choices": [{"message": {"content": "Azure response!"}}]}
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        provider = AzureOpenAIProvider(
            api_key="test-key",
            api_base="https://test.openai.azure.com/",
            deployment="gpt-4",
        )
        result = provider.generate("Test prompt")

        self.assertEqual(result, "Azure response!")
        mock_post.assert_called_once()


class TestGetProvider(unittest.TestCase):
    """Tests for get_provider function."""

    def test_get_openai(self):
        """Test getting OpenAI provider."""
        provider = get_provider("openai", api_key="test")
        self.assertIsInstance(provider, OpenAIProvider)

    def test_get_anthropic(self):
        """Test getting Anthropic provider."""
        provider = get_provider("anthropic", api_key="test")
        self.assertIsInstance(provider, AnthropicProvider)

    def test_get_azure_openai(self):
        """Test getting Azure OpenAI provider."""
        provider = get_provider("azure-openai", api_key="test", api_base="https://test/")
        self.assertIsInstance(provider, AzureOpenAIProvider)

    def test_get_invalid(self):
        """Test getting invalid provider."""
        provider = get_provider("invalid")
        self.assertIsNone(provider)
