"""
Navigator agent for executing tasks and managing their completion.
"""

import json
import logging
import time
from typing import Any, Dict, List, Optional, Callable
from enum import Enum

from .base_agent import BaseLLMAgent, AgentResponse
from ..config import AgentConfig


class TaskStatus(Enum):
    """Task execution status."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ExecutionResult:
    """Result of task execution."""
    
    def __init__(self, task_id: str, status: TaskStatus, result: Any = None, 
                 error: Optional[str] = None, duration: Optional[float] = None):
        self.task_id = task_id
        self.status = status
        self.result = result
        self.error = error
        self.duration = duration
        self.timestamp = time.time()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "task_id": self.task_id,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "duration": self.duration,
            "timestamp": self.timestamp
        }


class NavigatorAgent(BaseLLMAgent):
    """Agent responsible for executing tasks and managing their completion."""
    
    def __init__(self, config: Optional[AgentConfig] = None):
        """Initialize the navigator agent."""
        if config is None:
            raise ValueError("Navigator agent requires a configuration")

        super().__init__(config)
        self.execution_history: List[ExecutionResult] = []
        self.available_functions: Dict[str, Callable] = {}
        self._register_default_functions()
    
    def _register_default_functions(self):
        """Register default functions that can be executed."""
        self.available_functions.update({
            "web_search": self._simulate_web_search,
            "file_operation": self._simulate_file_operation,
            "api_call": self._simulate_api_call,
            "data_analysis": self._simulate_data_analysis,
            "send_email": self._simulate_send_email,
            "create_document": self._simulate_create_document,
        })
    
    def process(self, input_data: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Process and execute a task."""
        self.logger.info(f"Executing task: {input_data[:100]}...")
        
        # Prepare context information
        context_str = ""
        if context:
            if "task_id" in context:
                context_str += f"Task ID: {context['task_id']}\n"
            if "dependencies" in context:
                context_str += f"Dependencies: {context['dependencies']}\n"
            if "plan" in context:
                context_str += f"Full plan context: {context['plan']}\n"
        
        # Enhanced prompt for task execution
        execution_prompt = f"""Execute the following task:

{input_data}

{context_str if context_str else ''}

Please:
1. Analyze what needs to be done
2. Execute the task (or simulate execution if it's a complex operation)
3. Provide clear results
4. Report any issues or errors
5. Suggest next steps if applicable

If this is a simulation, provide realistic outputs that would result from actual execution."""
        
        # Prepare messages for LLM
        messages = self._prepare_messages(execution_prompt, context_str if context_str else None)
        
        # Invoke LLM
        # response = self._safe_invoke(messages)
        from ..output_structure.task_execution_structure import TaskExecutionOutput
        response = self._safe_invoke(messages, TaskExecutionOutput)
        
        if response.success:
            # Process the execution result
            print(response.content)
            execution_result = json.loads(response.content)
            # execution_result = self._process_execution_result(response.content, context)
            response.metadata.update({
                "agent_type": "navigator",
                "execution_result": execution_result,
                # "execution_result": execution_result.to_dict(),
                "has_context": context is not None
            })
            
            # Store execution history
            self.execution_history.append(execution_result)
        
        return response
    
    def run_step(self, step: dict, context: dict) -> dict:
        """
        Execute a single plan step.

        Args:
            step: Step dictionary (must contain 'description' and 'step_id').
            context: Mutable execution context shared across steps.

        Returns:
            Dict with keys: step_id, success, output, error.
        """
        prompt = (
            "You are an execution agent. "
            f"Perform the following task:\n\n{step['description']}\n\n"
            "If external resources are required, describe (simulate) them."
        )
        try:
            out = self._safe_invoke(prompt)
            context.setdefault("outputs", {})[step["step_id"]] = out
            return {
                "step_id": step["step_id"],
                "success": True,
                "output": out,
                "error": None,
            }
        except Exception as e:
            return {
                "step_id": step["step_id"],
                "success": False,
                "output": None,
                "error": str(e),
            }

    def _process_execution_result(self, content: str, context: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """Process the execution result and create an ExecutionResult object."""
        task_id = context.get("task_id", f"task_{len(self.execution_history) + 1}") if context else f"task_{len(self.execution_history) + 1}"
        
        # Simple heuristic to determine if execution was successful
        success_indicators = ["completed", "success", "done", "finished", "achieved"]
        failure_indicators = ["failed", "error", "unable", "cannot", "impossible"]
        
        content_lower = content.lower()
        
        if any(indicator in content_lower for indicator in failure_indicators):
            status = TaskStatus.FAILED
            error = "Task execution failed based on response content"
        elif any(indicator in content_lower for indicator in success_indicators):
            status = TaskStatus.COMPLETED
            error = None
        else:
            status = TaskStatus.COMPLETED  # Default to completed if unclear
            error = "Task execution status unclear based on response content"
        
        return ExecutionResult(
            task_id=task_id,
            status=status,
            result=content,
            error=error,
            duration=None  # Would be calculated in real execution
        )
    
    def execute_plan(self, plan: List[Dict[str, Any]], plan_description: Optional[str] = None) -> List[ExecutionResult]:
        """Execute a complete plan with dependency management."""
        results = []
        completed_tasks = set()
        
        for task in plan:
            task_id = task.get("step_id", f"task_{len(results) + 1}")
            dependencies = task.get("dependencies", [])
            
            # Check if dependencies are met
            if not all(dep in completed_tasks for dep in dependencies):
                results.append(ExecutionResult(
                    task_id=task_id,
                    status=TaskStatus.SKIPPED,
                    error="Dependencies not met"
                ))
                continue
            
            # Execute the task
            context = {
                "task_id": task_id,
                "dependencies": dependencies,
                "plan": plan
            }
            
            response = self.process(task["description"], context)
            
            if response.success:
                completed_tasks.add(task_id)
                results.append(response.metadata["execution_result"])
            else:
                results.append(ExecutionResult(
                    task_id=task_id,
                    status=TaskStatus.FAILED,
                    error=response.error
                ))
        
        return AgentResponse(
            success=True,
            metadata={"task_results": results},
            content=plan_description if plan_description else json.dumps(results)
        )
    
    def register_function(self, name: str, func: Callable):
        """Register a custom function that can be executed."""
        self.available_functions[name] = func
    
    def _simulate_web_search(self, query: str) -> str:
        """Simulate a web search operation."""
        return f"Simulated search results for: {query}"
    
    def _simulate_file_operation(self, operation: str, filename: str) -> str:
        """Simulate a file operation."""
        return f"Simulated {operation} on file: {filename}"
    
    def _simulate_api_call(self, endpoint: str, data: Dict[str, Any]) -> str:
        """Simulate an API call."""
        return f"Simulated API call to {endpoint} with data: {data}"
    
    def _simulate_data_analysis(self, data_description: str) -> str:
        """Simulate data analysis."""
        return f"Simulated analysis of: {data_description}"
    
    def _simulate_send_email(self, recipient: str, subject: str) -> str:
        """Simulate sending an email."""
        return f"Simulated email sent to {recipient} with subject: {subject}"
    
    def _simulate_create_document(self, doc_type: str, content: str) -> str:
        """Simulate document creation."""
        return f"Simulated creation of {doc_type} document with content: {content[:100]}..."
    
    def get_execution_history(self) -> List[Dict[str, Any]]:
        """Get the execution history."""
        return [result.to_dict() for result in self.execution_history]
    
    def get_execution_summary(self) -> Dict[str, Any]:
        """Get a summary of execution statistics."""
        total_tasks = len(self.execution_history)
        completed = sum(1 for r in self.execution_history if r.status == TaskStatus.COMPLETED)
        failed = sum(1 for r in self.execution_history if r.status == TaskStatus.FAILED)
        
        return {
            "total_tasks": total_tasks,
            "completed": completed,
            "failed": failed,
            "success_rate": completed / total_tasks if total_tasks > 0 else 0
        }
