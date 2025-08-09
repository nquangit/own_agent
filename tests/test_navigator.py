"""
Tests for the NavigatorAgent.
"""

import pytest
from unittest.mock import patch, MagicMock

from own_agent.agents import NavigatorAgent
from own_agent.agents.navigator_agent import TaskStatus, ExecutionResult


@pytest.mark.unit
class TestNavigatorAgent:
    """Unit tests for NavigatorAgent."""
    
    def test_initialization(self, test_config):
        """Test agent initialization."""
        agent = NavigatorAgent(test_config.navigator_config)
        assert agent.name == "navigator"
        assert agent.config.name == "navigator"
        assert "task execution" in agent.config.system_prompt
        assert len(agent.execution_history) == 0
        assert len(agent.available_functions) > 0
    
    def test_initialization_with_default_config(self):
        """Test agent initialization with default config."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            agent = NavigatorAgent()
            assert agent.name == "navigator"
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_process_basic_task(self, mock_openai):
        """Test basic task processing."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Task completed successfully"
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = NavigatorAgent()
        result = agent.process("Create a simple web scraper")
        
        assert result.success is True
        assert "completed" in result.content.lower()
        assert result.metadata["agent_type"] == "navigator"
        assert "execution_result" in result.metadata
        assert len(agent.execution_history) == 1
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_process_with_context(self, mock_openai):
        """Test processing with context."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Task executed with context"
        mock_llm.invoke.return_value = mock_response
        mock_openai.return_value = mock_llm
        
        agent = NavigatorAgent()
        context = {"task_id": "task_1", "dependencies": ["task_0"]}
        result = agent.process("Execute task", context)
        
        assert result.success is True
        assert result.metadata["has_context"] is True
        assert result.metadata["execution_result"]["task_id"] == "task_1"
    
    @patch("own_agent.agents.base_agent.ChatOpenAI")
    def test_process_llm_failure(self, mock_openai):
        """Test handling of LLM failure."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("Execution failed")
        mock_openai.return_value = mock_llm
        
        agent = NavigatorAgent()
        result = agent.process("Execute task")
        
        assert result.success is False
        assert result.error == "Execution failed"
    
    def test_process_execution_result_success(self, navigator_agent):
        """Test processing successful execution result."""
        content = "Task completed successfully"
        context = {"task_id": "test_task"}
        
        result = navigator_agent._process_execution_result(content, context)
        
        assert result.task_id == "test_task"
        assert result.status == TaskStatus.COMPLETED
        assert result.result == content
        assert result.error is None
    
    def test_process_execution_result_failure(self, navigator_agent):
        """Test processing failed execution result."""
        content = "Task failed due to network error"
        context = {"task_id": "test_task"}
        
        result = navigator_agent._process_execution_result(content, context)
        
        assert result.task_id == "test_task"
        assert result.status == TaskStatus.FAILED
        assert result.result == content
        assert result.error == "Task execution failed based on response content"
    
    def test_execute_plan(self, navigator_agent):
        """Test plan execution."""
        plan = [
            {"id": "task_1", "description": "First task", "dependencies": []},
            {"id": "task_2", "description": "Second task", "dependencies": ["task_1"]},
            {"id": "task_3", "description": "Third task", "dependencies": ["task_2"]}
        ]
        
        with patch.object(navigator_agent, 'process') as mock_process:
            mock_response = MagicMock()
            mock_response.success = True
            mock_response.metadata = {"execution_result": ExecutionResult("task_1", TaskStatus.COMPLETED)}
            mock_process.return_value = mock_response
            
            results = navigator_agent.execute_plan(plan)
            
            assert len(results) == 3
            assert all(isinstance(result, ExecutionResult) for result in results)
    
    def test_execute_plan_with_dependency_failure(self, navigator_agent):
        """Test plan execution with dependency failure."""
        plan = [
            {"id": "task_1", "description": "First task", "dependencies": []},
            {"id": "task_2", "description": "Second task", "dependencies": ["task_1"]},
        ]
        
        with patch.object(navigator_agent, 'process') as mock_process:
            # First task fails
            mock_response = MagicMock()
            mock_response.success = False
            mock_response.error = "Task failed"
            mock_process.return_value = mock_response
            
            results = navigator_agent.execute_plan(plan)
            
            assert len(results) == 2
            assert results[0].status == TaskStatus.FAILED
            assert results[1].status == TaskStatus.SKIPPED
    
    def test_register_function(self, navigator_agent):
        """Test function registration."""
        def custom_function(param):
            return f"Custom result: {param}"
        
        navigator_agent.register_function("custom_func", custom_function)
        
        assert "custom_func" in navigator_agent.available_functions
        assert navigator_agent.available_functions["custom_func"] == custom_function
    
    def test_default_functions(self, navigator_agent):
        """Test default function availability."""
        expected_functions = [
            "web_search", "file_operation", "api_call", 
            "data_analysis", "send_email", "create_document"
        ]
        
        for func_name in expected_functions:
            assert func_name in navigator_agent.available_functions
    
    def test_simulate_functions(self, navigator_agent):
        """Test simulation functions."""
        # Test web search simulation
        result = navigator_agent._simulate_web_search("Python tutorials")
        assert "Python tutorials" in result
        
        # Test file operation simulation
        result = navigator_agent._simulate_file_operation("create", "test.txt")
        assert "create" in result and "test.txt" in result
        
        # Test API call simulation
        result = navigator_agent._simulate_api_call("https://api.example.com", {"key": "value"})
        assert "api.example.com" in result
    
    def test_get_execution_history(self, navigator_agent):
        """Test execution history retrieval."""
        # Add some execution results
        navigator_agent.execution_history.append(
            ExecutionResult("task_1", TaskStatus.COMPLETED, "Result 1")
        )
        navigator_agent.execution_history.append(
            ExecutionResult("task_2", TaskStatus.FAILED, "Result 2", "Error")
        )
        
        history = navigator_agent.get_execution_history()
        
        assert len(history) == 2
        assert history[0]["task_id"] == "task_1"
        assert history[0]["status"] == "completed"
        assert history[1]["task_id"] == "task_2"
        assert history[1]["status"] == "failed"
    
    def test_get_execution_summary(self, navigator_agent):
        """Test execution summary."""
        # Add some execution results
        navigator_agent.execution_history.extend([
            ExecutionResult("task_1", TaskStatus.COMPLETED),
            ExecutionResult("task_2", TaskStatus.COMPLETED),
            ExecutionResult("task_3", TaskStatus.FAILED)
        ])
        
        summary = navigator_agent.get_execution_summary()
        
        assert summary["total_tasks"] == 3
        assert summary["completed"] == 2
        assert summary["failed"] == 1
        assert summary["success_rate"] == 2/3


@pytest.mark.unit
class TestExecutionResult:
    """Unit tests for ExecutionResult class."""
    
    def test_execution_result_creation(self):
        """Test execution result creation."""
        result = ExecutionResult(
            task_id="task_1",
            status=TaskStatus.COMPLETED,
            result="Success",
            duration=1.5
        )
        
        assert result.task_id == "task_1"
        assert result.status == TaskStatus.COMPLETED
        assert result.result == "Success"
        assert result.duration == 1.5
        assert result.error is None
        assert result.timestamp is not None
    
    def test_execution_result_to_dict(self):
        """Test execution result serialization."""
        result = ExecutionResult(
            task_id="task_1",
            status=TaskStatus.FAILED,
            error="Task failed"
        )
        
        result_dict = result.to_dict()
        
        assert result_dict["task_id"] == "task_1"
        assert result_dict["status"] == "failed"
        assert result_dict["error"] == "Task failed"
        assert "timestamp" in result_dict


@pytest.mark.integration
class TestNavigatorIntegration:
    """Integration tests for NavigatorAgent."""
    
    @pytest.mark.slow
    def test_end_to_end_execution(self):
        """Test end-to-end task execution (requires API key)."""
        import os
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OpenAI API key not available")
        
        agent = NavigatorAgent()
        result = agent.process("Create a simple Python script that prints 'Hello World'")
        
        assert result.success is True
        assert len(result.content) > 0
        assert len(agent.execution_history) == 1
