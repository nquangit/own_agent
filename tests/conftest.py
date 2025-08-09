"""
Pytest configuration and fixtures for the multi-agent system tests.
"""

import pytest
import os
from unittest.mock import MagicMock, patch
from typing import Dict, Any

from own_agent.config import SystemConfig, AgentConfig
from own_agent.agents import SummarizerAgent, PlannerAgent, NavigatorAgent
from own_agent.core import Orchestrator


@pytest.fixture
def mock_openai_api_key():
    """Mock OpenAI API key for testing."""
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        yield "test-key"


@pytest.fixture
def test_config(mock_openai_api_key):
    """Test configuration fixture."""
    return SystemConfig(
        openai_api_key="test-key",
        log_level="DEBUG",
        enable_checkpointing=False
    )


@pytest.fixture
def mock_llm_response():
    """Mock LLM response for testing."""
    mock_response = MagicMock()
    mock_response.content = "Test response content"
    return mock_response


@pytest.fixture
def summarizer_agent(test_config):
    """Summarizer agent fixture."""
    return SummarizerAgent(test_config.summarizer_config)


@pytest.fixture
def planner_agent(test_config):
    """Planner agent fixture."""
    return PlannerAgent(test_config.planner_config)


@pytest.fixture
def navigator_agent(test_config):
    """Navigator agent fixture."""
    return NavigatorAgent(test_config.navigator_config)


@pytest.fixture
def orchestrator(test_config):
    """Orchestrator fixture."""
    with patch("own_agent.config.get_config", return_value=test_config):
        return Orchestrator()


@pytest.fixture
def sample_user_input():
    """Sample user input for testing."""
    return "Create a simple web scraper to collect product information from an e-commerce website"


@pytest.fixture
def sample_summary():
    """Sample summary for testing."""
    return """Main Intent: Create a web scraper for e-commerce product data collection
Key Requirements: Extract product information, handle website structure, store data
Context: E-commerce focused, needs to be simple and functional
Clarity Notes: Need to specify target website and required data fields"""


@pytest.fixture
def sample_plan():
    """Sample plan for testing."""
    return """Step 1: Analyze target website structure
Step 2: Set up web scraping environment
Step 3: Implement data extraction logic
Step 4: Test and validate scraper
Step 5: Document usage instructions"""


@pytest.fixture
def sample_context():
    """Sample context for testing."""
    return {
        "user_preferences": "Python-based solution",
        "constraints": "Must be ethical and respect robots.txt",
        "timeline": "2 days"
    }


class MockLLMAgent:
    """Mock LLM agent for testing."""
    
    def __init__(self, response_content: str = "Mock response"):
        self.response_content = response_content
        self.name = "mock_agent"
    
    def process(self, input_data: str, context=None):
        """Mock process method."""
        from own_agent.agents.base_agent import AgentResponse
        return AgentResponse(
            content=self.response_content,
            success=True,
            metadata={"agent_type": "mock"}
        )


@pytest.fixture
def mock_agent():
    """Mock agent fixture."""
    return MockLLMAgent()


# Test data fixtures
@pytest.fixture
def test_execution_results():
    """Test execution results."""
    return [
        {
            "task_id": "step_1",
            "status": "completed",
            "result": "Website structure analyzed successfully",
            "duration": 1.5
        },
        {
            "task_id": "step_2", 
            "status": "completed",
            "result": "Environment set up with required libraries",
            "duration": 2.0
        }
    ]


# Pytest marks
pytest.mark.unit = pytest.mark.unit
pytest.mark.integration = pytest.mark.integration
pytest.mark.slow = pytest.mark.slow
