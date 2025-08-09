"""
Tests for the PlannerAgent.
"""

import pytest
from unittest.mock import patch, MagicMock

from own_agent.agents import PlannerAgent
from own_agent.agents.planner_agent import TaskStep


@pytest.mark.unit
class TestPlannerAgent:
    """Unit tests for PlannerAgent."""
    
    def test_initialization(self, test_config):
        """Test agent initialization."""
        agent = PlannerAgent(test_config.planner_config)
        assert agent.name == "planner"
        assert agent.config.name == "planner"
        assert "strategic planning" in agent.config.system_prompt
    
    def test_initialization_with_default_config(self):
        """Test agent initialization with default config."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            agent = PlannerAgent()
            assert agent.name == "planner"
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_process_basic_input(self, mock_openai, sample_summary):
        """Test basic input processing."""
        # Mock LLM response
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = """Step 1: Analyze requirements
Step 2: Design solution
Step 3: Implement code
Step 4: Test functionality
Step 5: Deploy system"""
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = PlannerAgent()
        result = agent.process(sample_summary)
        
        assert result.success is True
        assert "Step 1" in result.content
        assert result.metadata["agent_type"] == "planner"
        assert "plan_steps" in result.metadata
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_process_with_context(self, mock_openai, sample_summary, sample_context):
        """Test processing with context."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Detailed plan with context"
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = PlannerAgent()
        result = agent.process(sample_summary, sample_context)
        
        assert result.success is True
        assert result.metadata["has_context"] is True
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_process_llm_failure(self, mock_openai, sample_summary):
        """Test handling of LLM failure."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("Planning failed")
        mock_openai.return_value = mock_llm
        
        agent = PlannerAgent()
        result = agent.process(sample_summary)
        
        assert result.success is False
        assert result.error == "Planning failed"
    
    def test_parse_plan(self, planner_agent):
        """Test plan parsing."""
        plan_content = """Step 1: Analyze the target website
Step 2: Set up development environment
Task 3: Implement scraping logic
Action 4: Test the scraper
Step 5: Document the solution"""
        
        parsed_steps = planner_agent._parse_plan(plan_content)
        
        assert len(parsed_steps) >= 3  # Should find at least 3 steps
        assert all(isinstance(step, TaskStep) for step in parsed_steps)
        assert any("analyze" in step.description.lower() for step in parsed_steps)
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_create_detailed_plan(self, mock_openai, sample_summary):
        """Test detailed plan creation."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Detailed plan with constraints"
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = PlannerAgent()
        constraints = {"budget": "$1000", "timeline": "2 weeks"}
        result = agent.create_detailed_plan(sample_summary, constraints)
        
        assert result.success is True
        assert "detailed plan" in result.content.lower()
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_refine_plan(self, mock_openai, sample_plan):
        """Test plan refinement."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Refined plan based on feedback"
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = PlannerAgent()
        feedback = "Please add more detail to step 3"
        result = agent.refine_plan(sample_plan, feedback)
        
        assert result.success is True
        assert "refined" in result.content.lower()
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_estimate_timeline(self, mock_openai, sample_plan):
        """Test timeline estimation."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Timeline: 5 days total with detailed breakdown"
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = PlannerAgent()
        result = agent.estimate_timeline(sample_plan)
        
        assert result.success is True
        assert "timeline" in result.content.lower()


@pytest.mark.unit
class TestTaskStep:
    """Unit tests for TaskStep class."""
    
    def test_task_step_creation(self):
        """Test task step creation."""
        step = TaskStep(
            id="step_1",
            description="Test task",
            dependencies=["step_0"],
            estimated_duration="2 hours",
            priority="high"
        )
        
        assert step.id == "step_1"
        assert step.description == "Test task"
        assert step.dependencies == ["step_0"]
        assert step.estimated_duration == "2 hours"
        assert step.priority == "high"
        assert step.status == "pending"
    
    def test_task_step_to_dict(self):
        """Test task step serialization."""
        step = TaskStep(
            id="step_1",
            description="Test task",
            dependencies=["step_0"]
        )
        
        step_dict = step.to_dict()
        
        assert step_dict["id"] == "step_1"
        assert step_dict["description"] == "Test task"
        assert step_dict["dependencies"] == ["step_0"]
        assert step_dict["status"] == "pending"
        assert step_dict["result"] is None
        assert step_dict["error"] is None


@pytest.mark.integration
class TestPlannerIntegration:
    """Integration tests for PlannerAgent."""
    
    @pytest.mark.slow
    def test_end_to_end_planning(self, sample_summary):
        """Test end-to-end planning (requires API key)."""
        import os
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OpenAI API key not available")
        
        agent = PlannerAgent()
        result = agent.process(sample_summary)
        
        assert result.success is True
        assert len(result.content) > 0
        assert any(keyword in result.content.lower() for keyword in ["step", "task", "action"])
