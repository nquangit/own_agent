from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from enum import Enum
import json

class TaskPriority(str, Enum):
    """Task priority levels"""
    LOW = "low"
    MEDIUM = "medium" 
    HIGH = "high"
    CRITICAL = "critical"

class TaskStep(BaseModel):
    """Individual task step within a structured plan"""
    
    step_id: str = Field(
        ..., 
        description="Unique identifier for this step (e.g., 'step_1', 'step_2')"
    )
    
    description: str = Field(
        ..., 
        description="Clear, actionable description of what needs to be accomplished in this step"
    )
    
    dependencies: List[str] = Field(
        default_factory=list,
        description="List of step_ids that must be completed before this step can begin"
    )
    
    estimated_duration: str = Field(
        ..., 
        description="Estimated time to complete this step using LLM Agent(e.g., '1 seconds', '30 seconds', '1 minute')"
    )
    
    priority: TaskPriority = Field(
        default=TaskPriority.MEDIUM,
        description="Priority level for this step"
    )
    
    # Optional fields for enhanced functionality
    assigned_to: Optional[str] = Field(
        None, 
        description="Person or role responsible for executing this step"
    )
    
    resources_needed: Optional[List[str]] = Field(
        default_factory=list,
        description="Required resources, tools, or materials for this step"
    )
    
    deliverables: Optional[List[str]] = Field(
        default_factory=list,
        description="Expected outputs or deliverables from this step"
    )
    
    success_criteria: Optional[str] = Field(
        None,
        description="Criteria for determining successful completion of this step"
    )

class TaskStructure(BaseModel):
    """Comprehensive task structure for LLM-generated plans"""
    
    plan_name: str = Field(
        ..., 
        description="Descriptive name for the overall plan or project"
    )
    
    description: str = Field(
        ..., 
        description="High-level description of the plan's purpose and objectives"
    )
    
    steps: List[TaskStep] = Field(
        ..., 
        description="Ordered list of steps required to complete the plan"
    )
    
    # Optional metadata fields
    total_estimated_duration: Optional[str] = Field(
        None,
        description="Total estimated time to complete all steps"
    )
    
    overall_priority: Optional[TaskPriority] = Field(
        default=TaskPriority.MEDIUM,
        description="Overall priority level for the entire plan"
    )
    
    prerequisites: Optional[List[str]] = Field(
        default_factory=list,
        description="General prerequisites or conditions that must be met before starting"
    )
    
    tags: Optional[List[str]] = Field(
        default_factory=list,
        description="Tags for categorizing and filtering the plan"
    )
    
    stakeholders: Optional[List[str]] = Field(
        default_factory=list,
        description="Key stakeholders involved in or affected by this plan"
    )
    
    risk_factors: Optional[List[str]] = Field(
        default_factory=list,
        description="Potential risks or challenges that could impact execution"
    )
    
    # Validation methods
    def validate_dependencies(self) -> bool:
        """Validate that all step dependencies reference existing steps"""
        step_ids = {step.step_id for step in self.steps}
        for step in self.steps:
            for dep in step.dependencies:
                if dep not in step_ids:
                    raise ValueError(f"Step '{step.step_id}' depends on non-existent step '{dep}'")
        return True
    
    def get_critical_path(self) -> List[str]:
        """Get the critical path of high-priority steps"""
        return [step.step_id for step in self.steps if step.priority == TaskPriority.HIGH]
    
    def get_steps_by_priority(self, priority: TaskPriority) -> List[TaskStep]:
        """Get all steps with specified priority level"""
        return [step for step in self.steps if step.priority == priority]
    
    # Custom JSON serialization method
    def to_json(self) -> dict:
        """
        Custom JSON serialization that wraps the model data in a structured format.           
        Returns:
            JSON string with content wrapped in standardized structure
        """
        return self.model_dump_json(by_alias=True, exclude_none=True)