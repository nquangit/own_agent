"""
Tests for the SummarizerAgent.
"""

import pytest
from unittest.mock import patch, MagicMock

from own_agent.agents import SummarizerAgent
from own_agent.config import AgentConfig


@pytest.mark.unit
class TestSummarizerAgent:
    """Unit tests for SummarizerAgent."""
    
    def test_initialization(self, test_config):
        """Test agent initialization."""
        agent = SummarizerAgent(test_config.summarizer_config)
        assert agent.name == "summarizer"
        assert agent.config.name == "summarizer"
        assert "summarizes user input" in agent.config.system_prompt
    
    def test_initialization_with_default_config(self):
        """Test agent initialization with default config."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            agent = SummarizerAgent()
            assert agent.name == "summarizer"
            assert agent.config.name == "summarizer"
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_process_basic_input(self, mock_openai, sample_user_input):
        """Test basic input processing."""
        # Mock LLM response
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Test summary of user input"
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = SummarizerAgent()
        result = agent.process(sample_user_input)
        
        assert result.success is True
        assert "Test summary" in result.content
        assert result.metadata["agent_type"] == "summarizer"
        assert "input_length" in result.metadata
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_process_with_context(self, mock_openai, sample_user_input, sample_context):
        """Test processing with context."""
        # Mock LLM response
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Summary with context information"
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = SummarizerAgent()
        result = agent.process(sample_user_input, sample_context)
        
        assert result.success is True
        assert result.metadata["has_context"] is True
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_process_llm_failure(self, mock_openai, sample_user_input):
        """Test handling of LLM failure."""
        # Mock LLM to raise exception
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("LLM API error")
        mock_openai.return_value = mock_llm
        
        agent = SummarizerAgent()
        result = agent.process(sample_user_input)
        
        assert result.success is False
        assert result.error == "LLM API error"
        assert result.content == ""
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_summarize_conversation(self, mock_openai):
        """Test conversation summarization."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Conversation summary"
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = SummarizerAgent()
        messages = ["Hello", "How are you?", "I'm fine, thanks"]
        result = agent.summarize_conversation(messages)
        
        assert result.success is True
        assert "summary" in result.content.lower()
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_create_abstract(self, mock_openai):
        """Test abstract creation."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Brief abstract of the content"
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = SummarizerAgent()
        content = "This is a long piece of content that needs to be summarized into a brief abstract."
        result = agent.create_abstract(content, max_length=50)
        
        assert result.success is True
        assert "word_count" in result.metadata
        assert "max_length" in result.metadata
        assert result.metadata["max_length"] == 50
    
    def test_parse_summary(self, summarizer_agent):
        """Test summary parsing and cleaning."""
        raw_content = """System: You are a helpful assistant.
        
        Main Intent: Create a web scraper
        Key Requirements: Extract product data
        Context: E-commerce website
        Clarity Notes: Need more details"""
        
        cleaned = summarizer_agent._parse_summary(raw_content)
        
        assert "System:" not in cleaned
        assert "Main Intent:" in cleaned
        assert "Key Requirements:" in cleaned
    
    def test_agent_info(self, summarizer_agent):
        """Test agent information retrieval."""
        info = summarizer_agent.get_info()
        
        assert info["name"] == "summarizer"
        assert "model" in info
        assert "temperature" in info
        assert "max_iterations" in info


@pytest.mark.integration
class TestSummarizerIntegration:
    """Integration tests for SummarizerAgent."""
    
    @pytest.mark.slow
    def test_end_to_end_summarization(self, sample_user_input):
        """Test end-to-end summarization (requires API key)."""
        # Skip if no API key
        import os
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OpenAI API key not available")
        
        agent = SummarizerAgent()
        result = agent.process(sample_user_input)
        
        assert result.success is True
        assert len(result.content) > 0
        assert len(result.content) < len(sample_user_input)  # Should be shorter
