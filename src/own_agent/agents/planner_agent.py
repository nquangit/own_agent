"""
Planner agent for breaking down tasks into actionable steps.
"""

import json
import logging
from typing import Any, Dict, List, Optional, Union

from .base_agent import BaseLLMAgent, AgentResponse
from ..config import AgentConfig
from ..output_structure.task_structure import TaskStructure


class TaskStep:
    """Represents a single task step."""
    
    def __init__(self, id: str, description: str, dependencies: Optional[List[str]] = None, 
                 estimated_duration: Optional[str] = None, priority: str = "medium"):
        self.id = id
        self.description = description
        self.dependencies = dependencies or []
        self.estimated_duration = estimated_duration
        self.priority = priority
        self.status = "pending"
        self.result = None
        self.error = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "description": self.description,
            "dependencies": self.dependencies,
            "estimated_duration": self.estimated_duration,
            "priority": self.priority,
            "status": self.status,
            "result": self.result,
            "error": self.error
        }


class PlannerAgent(BaseLLMAgent):
    """Agent responsible for breaking down tasks into actionable steps."""
    
    def __init__(self, config: Optional[AgentConfig] = None):
        """Initialize the planner agent."""
        if config is None:
            config = AgentConfig(
                name="planner",
                system_prompt="""You are a strategic planning assistant that breaks down complex tasks into actionable steps.

Your task is to:
1. Analyze the user's request and summary
2. Break it down into specific, actionable sub-tasks
3. Identify dependencies between tasks
4. Estimate difficulty and duration for each task
5. Prioritize tasks appropriately

For each task, provide:
- A unique ID (step_1, step_2, etc.)
- Clear description of what needs to be done
- Any dependencies on other tasks
- Estimated duration or difficulty
- Priority level (high, medium, low)

Format your response as a structured plan with clear steps that can be executed by other agents."""
            )
        
        super().__init__(config)
    
    def process(self, input_data: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Process input and generate a task plan."""
        self.logger.info(f"Creating plan for: {input_data[:100]}...")
        
        # Prepare context information
        context_str = ""
        if context:
            if "summary" in context:
                context_str += f"Summary: {context['summary']}\n"
            if "constraints" in context:
                context_str += f"Constraints: {context['constraints']}\n"
            if "resources" in context:
                context_str += f"Available resources: {context['resources']}\n"
        
        # Enhanced prompt for better planning
        planning_prompt = f"""Please create a detailed action plan for the following request:

{input_data}

{context_str if context_str else ''}

Break this down into specific, actionable steps. For each step, provide:
1. Step ID (step_1, step_2, etc.)
2. Clear description of the task
3. Dependencies (which other steps must be completed first)
4. Estimated duration or complexity
5. Priority level (high, medium, low)

Format your response as a structured plan that can be easily parsed and executed."""
        
        # Prepare messages for LLM
        messages = self._prepare_messages(planning_prompt, context_str if context_str else None)
        
        # Invoke LLM
        response = self._safe_invoke(messages, TaskStructure)

        if response.success:
            # Parse the plan into structured format
            plan = json.loads(response.content).get("steps")
            response.metadata.update({
                "agent_type": "planner",
                "plan_steps": len(plan),
                "has_context": context is not None,
                "structured_plan": list(plan)
            })
            # Keep the original response but add structured data
            # response.content = response.content
        
        return response
    
    def create_detailed_plan(self, summary: str, constraints: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Create a detailed plan based on a summary."""
        context = {"summary": summary}
        if constraints:
            context["constraints"] = constraints
        
        return self.process(summary, context)
    
    def refine_plan(self, original_plan: str, feedback: str) -> AgentResponse:
        """Refine an existing plan based on feedback."""
        prompt = f"""Please refine the following plan based on the feedback provided:

Original Plan:
{original_plan}

Feedback:
{feedback}

Provide an improved version of the plan that addresses the feedback while maintaining the same structure."""
        
        return self.process(prompt)
    
    def estimate_timeline(self, plan: str) -> AgentResponse:
        """Estimate timeline for a given plan."""
        prompt = f"""Please provide a timeline estimate for the following plan:

{plan}

For each step, provide:
- Estimated duration
- Potential blockers or risks
- Critical path analysis

Provide an overall timeline estimate."""
        
        return self.process(prompt)
