"""
Orchestrator for managing the multi-agent workflow using LangGraph.
"""

import logging
from typing import Any, Dict, List, Optional, TypedDict, Annotated
from enum import Enum
import json

from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

from ..agents import SummarizerAgent, PlannerAgent, NavigatorAgent, AgentResponse
from ..config import get_config,  SystemConfig
from .utils import Timer, setup_logging, create_execution_context, ValidationError, topo_sort


class WorkflowState(TypedDict):
    """State definition for the workflow."""
    user_input: str
    messages: Annotated[List[BaseMessage], lambda x, y: x + y]
    summary: str
    plan: Dict[str, Any]
    task_results: List[Dict[str, Any]]
    final_report: str
    current_step: str
    iteration_count: int
    context: Dict[str, Any]


class WorkflowStep(Enum):
    """Enum for workflow steps."""
    SUMMARIZE = "summarize"
    PLAN = "plan"
    NAVIGATE = "navigate"
    FINAL_REPORT = "final_report"
    END = "end"


class Orchestrator:
    """Main orchestrator for managing multi-agent workflows."""
    
    def __init__(self, config: Optional[SystemConfig] = None):
        """Initialize the orchestrator."""
        self.config = config if config is not None else get_config()
        self.logger = logging.getLogger(__name__)
        
        # Initialize agents
        self.summarizer = SummarizerAgent(self.config.agents.summarizer)
        self.planner = PlannerAgent(self.config.agents.planner)
        self.navigator = NavigatorAgent(self.config.agents.navigator)
        
        # Initialize LangGraph
        self.graph = None
        self.memory = MemorySaver() if self.config.enable_checkpointing else None
        self._build_graph()

    
    def _build_graph(self):
        """Build the LangGraph workflow."""
        # Create state graph
        workflow = StateGraph(WorkflowState)
        
        # Add nodes
        workflow.add_node("summarize", self._summarize_node)
        workflow.add_node("plan", self._plan_node)
        workflow.add_node("navigate", self._navigate_node)
        workflow.add_node("final_report", self._final_report_node)
        
        # Add edges
        workflow.add_edge(START, "summarize")
        workflow.add_edge("summarize", "plan")
        workflow.add_edge("plan", "navigate")
        workflow.add_edge("navigate", "final_report")
        workflow.add_edge("final_report", END)
        
        # Compile the graph
        self.graph = workflow.compile(checkpointer=self.memory)
    
    def _summarize_node(self, state: WorkflowState) -> WorkflowState:
        """Summarizer node implementation."""
        self.logger.info("Executing summarizer node")
        
        try:
            # Prepare context
            context = state.get("context", {})
            
            # Call summarizer agent
            response = self.summarizer.process(state["user_input"], context)
            
            if not response.success:
                raise ValueError(f"Summarizer failed: {response.error}")
            
            # Update state
            summary = response.content
            messages = state.get("messages", [])
            messages.append(HumanMessage(content=f"User: {state['user_input']}"))
            messages.append(AIMessage(content=f"Summary: {summary}"))
            
            return {
                "user_input": state["user_input"],
                "messages": messages,
                "summary": summary,
                "plan": state.get("plan", ""),
                "task_results": state.get("task_results", []),
                "final_report": state.get("final_report", ""),
                "current_step": WorkflowStep.SUMMARIZE.value,
                "iteration_count": state.get("iteration_count", 0) + 1,
                "context": context
            }
            
        except Exception as e:
            self.logger.error(f"Summarizer node failed: {e}")
            raise
    
    def _plan_node(self, state: WorkflowState) -> WorkflowState:
        """Planner node implementation."""
        self.logger.info("Executing planner node")
        
        try:
            # Prepare context with summary
            context = state.get("context", {})
            context["summary"] = state["summary"]
            
            # Call planner agent
            response = self.planner.process(state["summary"], context)
            
            if not response.success:
                raise ValueError(f"Planner failed: {response.error}")
            
            # Update state
            plan = json.loads(response.content)
            messages = state["messages"]
            messages.append(AIMessage(content=f"Plan: {plan}"))
            
            return {
                "user_input": state["user_input"],
                "messages": messages,
                "summary": state["summary"],
                "plan": plan,
                "task_results": state.get("task_results", []),
                "final_report": state.get("final_report", ""),
                "current_step": WorkflowStep.PLAN.value,
                "iteration_count": state["iteration_count"] + 1,
                "context": context
            }
            
        except Exception as e:
            self.logger.error(f"Planner node failed: {e}")
            raise
    
    def _navigate_node(self, state: WorkflowState) -> WorkflowState:
        """Navigator node implementation."""
        self.logger.info("Executing navigator node")
        
        try:
            # Prepare context with plan
            context = state.get("context", {})
            # context["plan"] = state["plan"]
            plan = state.get("plan", {})
            steps = plan.get("steps", [])
            if not steps:
                raise ValueError("Plan contains no steps")
    
            # Order steps respecting dependencies
            try:
                ordered_steps = topo_sort(steps)
            except ValueError as e:
                self.logger.error(str(e))
                state["task_results"] = {"success": False, "error": str(e)}
                return state
        
            context["summary"] = state["summary"]
            context.update({"plan_name": plan.get("plan_name"), "summary": state["summary"]})
            
            # Execute the plan
            # For now, we'll execute the plan as a single task
            # In a more complex implementation, you'd parse the plan and execute steps
            # execution_input = f"Execute this plan: {state['plan']}"
            # response = self.navigator.process(execution_input, context)
            response = self.navigator.execute_plan(ordered_steps)
            
            if not response.success:
                raise ValueError(f"Navigator failed: {response.error}")
            
            # Update state
            task_results = response.metadata.get("task_results", [])
            
            messages = state["messages"]
            messages.append(AIMessage(content=f"Execution Result: {response.content}"))
            
            return {
                "user_input": state["user_input"],
                "messages": messages,
                "summary": state["summary"],
                "plan": state["plan"],
                "task_results": task_results,
                "final_report": state.get("final_report", ""),
                "current_step": WorkflowStep.NAVIGATE.value,
                "iteration_count": state["iteration_count"] + 1,
                "context": context
            }
            
        except Exception as e:
            self.logger.error(f"Navigator node failed: {e}")
            raise
    
    def _final_report_node(self, state: WorkflowState) -> WorkflowState:
        """Final report node implementation."""
        self.logger.info("Executing final report node")
        
        try:
            # Prepare context for final report
            context = {
                "summary": state["summary"],
                "plan": state["plan"],
                "task_results": state["task_results"],
                "user_input": state["user_input"]
            }
            
            # Generate final report using summarizer
            report_input = f"""Please generate a final report based on the following:
            
Original Request: {state['user_input']}
Summary: {state['summary']}
Plan: {state['plan']}
Execution Results: {state['task_results']}

Provide a comprehensive report that summarizes what was accomplished."""
            
            response = self.summarizer.process(report_input, context)
            
            if not response.success:
                raise ValueError(f"Final report generation failed: {response.error}")
            
            # Update state
            final_report = response.content
            messages = state["messages"]
            messages.append(AIMessage(content=f"Final Report: {final_report}"))
            
            return {
                "user_input": state["user_input"],
                "messages": messages,
                "summary": state["summary"],
                "plan": state["plan"],
                "task_results": state["task_results"],
                "final_report": final_report,
                "current_step": WorkflowStep.FINAL_REPORT.value,
                "iteration_count": state["iteration_count"] + 1,
                "context": context
            }
            
        except Exception as e:
            self.logger.error(f"Final report node failed: {e}")
            raise
    
    def run(self, user_input: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run the complete workflow."""
        self.logger.info(f"Starting workflow for input: {user_input[:100]}...")
        
        # Validate input
        if not user_input or not user_input.strip():
            raise ValidationError("User input cannot be empty")
        
        # Create initial state
        initial_state = {
            "user_input": user_input.strip(),
            "messages": [],
            "summary": "",
            "plan": "",
            "task_results": [],
            "final_report": "",
            "current_step": "",
            "iteration_count": 0,
            "context": context or {}
        }
        
        # Execute workflow
        try:
            with Timer() as timer:
                result = self.graph.invoke(
                    initial_state,
                    config={"configurable": {"thread_id": "main"}} if self.memory else None
                )
            
            # Add execution metadata
            result["execution_time"] = timer.elapsed()
            result["success"] = True
            
            self.logger.info(f"Workflow completed successfully in {timer.elapsed():.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Workflow failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "user_input": user_input,
                "partial_result": initial_state
            }
    
    def get_workflow_info(self) -> Dict[str, Any]:
        """Get information about the workflow."""
        return {
            "agents": {
                "summarizer": self.summarizer.get_info(),
                "planner": self.planner.get_info(),
                "navigator": self.navigator.get_info()
            },
            "workflow_steps": [step.value for step in WorkflowStep],
            "checkpointing_enabled": self.config.enable_checkpointing,
            "max_iterations": self.config.max_workflow_iterations
        }
    
    def visualize_graph(self, output_path: str = "workflow_graph.png"):
        """Visualize the workflow graph."""
        try:
            self.logger.info("Workflow structure:")
            png_bytes = self.graph.get_graph().draw_mermaid_png()
            # save it to a file
            with open(output_path, "wb") as f:
                f.write(png_bytes)

            self.logger.info(f"Would save visualization to: {output_path}")
        except Exception as e:
            self.logger.warning(f"Could not create visualization: {e}")
