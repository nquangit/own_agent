from pydantic import BaseModel, Field, validator, root_validator, model_validator
from typing import List, Optional, Dict, Any, Union
from datetime import datetime, timedelta
from enum import Enum
import json

class TaskStatus(str, Enum):
    """Task execution status enumeration"""
    PENDING = "pending"
    SCHEDULED = "scheduled"
    STARTED = "started"
    IN_PROGRESS = "in_progress"
    PAUSED = "paused"
    RESUMED = "resumed"
    COMPLETED = "completed"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    RETRY = "retry"
    SUSPENDED = "suspended"
    ABORTED = "aborted"

class SeverityLevel(str, Enum):
    """Error/Issue severity levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class LogLevel(str, Enum):
    """Log entry levels"""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

class ExecutionMode(str, Enum):
    """Execution mode indicators"""
    REAL = "real"
    SIMULATED = "simulated"
    DRY_RUN = "dry_run"
    TEST = "test"

class TaskError(BaseModel):
    """Individual error or issue encountered during task execution"""
    
    error_id: str = Field(..., description="Unique identifier for this error")
    error_type: str = Field(..., description="Type/category of error")
    error_code: Optional[str] = Field(None, description="Specific error code if available")
    message: str = Field(..., description="Human-readable error message")
    severity: SeverityLevel = Field(default=SeverityLevel.MEDIUM, description="Severity level")
    timestamp: datetime = Field(default_factory=datetime.now, description="When the error occurred")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional context")
    stack_trace: Optional[str] = Field(None, description="Stack trace if available")
    resolution_attempted: bool = Field(default=False, description="Whether resolution was attempted")
    resolution_details: Optional[str] = Field(None, description="Details about attempted resolution")

class ExecutionLog(BaseModel):
    """Individual log entry during task execution"""
    
    timestamp: datetime = Field(default_factory=datetime.now, description="When the log entry was created")
    level: LogLevel = Field(..., description="Log level")
    message: str = Field(..., description="Log message")
    component: Optional[str] = Field(None, description="Component/module that generated the log")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional context data")

class TaskMetrics(BaseModel):
    """Performance and execution metrics for the task"""
    
    start_time: Optional[datetime] = Field(None, description="When task execution started")
    end_time: Optional[datetime] = Field(None, description="When task execution completed")
    duration: Optional[timedelta] = Field(None, description="Total execution duration")
    cpu_usage_percent: Optional[float] = Field(None, description="CPU usage percentage")
    memory_usage_mb: Optional[float] = Field(None, description="Memory usage in MB")
    network_io_bytes: Optional[int] = Field(None, description="Network I/O in bytes")
    disk_io_bytes: Optional[int] = Field(None, description="Disk I/O in bytes")
    retry_count: int = Field(default=0, description="Number of retries attempted")
    progress_percentage: Optional[float] = Field(None, description="Task completion percentage (0-100)")

class SimulationResults(BaseModel):
    """Results specific to simulated task execution"""
    
    simulation_mode: ExecutionMode = Field(default=ExecutionMode.SIMULATED, description="Type of simulation")
    scenario_name: Optional[str] = Field(None, description="Name of the simulation scenario")
    simulation_parameters: Dict[str, Any] = Field(default_factory=dict, description="Simulation parameters")
    expected_vs_actual: Optional[Dict[str, Any]] = Field(None, description="Expected vs actual results")
    confidence_score: Optional[float] = Field(None, description="Confidence score (0-1)")
    baseline_comparison: Optional[Dict[str, Any]] = Field(None, description="Baseline comparison")
    environmental_factors: Optional[Dict[str, Any]] = Field(None, description="Environmental factors")

class TaskOutput(BaseModel):
    """Actual output/results produced by the task"""
    
    primary_result: str = Field(None, description="Primary result or output")
    secondary_results: Optional[Dict[str, Any]] = Field(None, description="Additional results")
    # artifacts_created: Optional[List[str]] = Field(default_factory=list, description="Artifacts created")
    # data_modified: Optional[Dict[str, Any]] = Field(None, description="Data modified during execution")
    # external_calls: Optional[List[Dict[str, Any]]] = Field(default_factory=list, description="External calls made")
    
    # CRITICAL FIX: Add validators to handle string inputs for dictionary fields
    @model_validator(mode='before')
    @classmethod
    def validate_dict_fields(cls, values):
        """Convert string inputs to dictionaries or None for dict fields"""
        if isinstance(values, dict):
            # Handle secondary_results
            if 'secondary_results' in values:
                if values['secondary_results'] == '' or values['secondary_results'] is None:
                    values['secondary_results'] = None
                elif isinstance(values['secondary_results'], str):
                    try:
                        # Try to parse as JSON first
                        values['secondary_results'] = json.loads(values['secondary_results'])
                    except (json.JSONDecodeError, ValueError):
                        # If not valid JSON, create a simple dict with the string
                        values['secondary_results'] = {"content": values['secondary_results']}
            
            # Handle data_modified
            if 'data_modified' in values:
                if values['data_modified'] == '' or values['data_modified'] is None:
                    values['data_modified'] = None
                elif isinstance(values['data_modified'], str):
                    try:
                        # Try to parse as JSON first
                        values['data_modified'] = json.loads(values['data_modified'])
                    except (json.JSONDecodeError, ValueError):
                        # If not valid JSON, create a simple dict with the string
                        values['data_modified'] = {"description": values['data_modified']}
        
        return values

class TaskExecutionOutput(BaseModel):
    """Comprehensive task execution output model"""
    
    # Core identification
    task_id: str = Field(..., description="Unique identifier for the task")
    task_name: str = Field(..., description="Human-readable name of the task")
    execution_id: str = Field(..., description="Unique identifier for this execution instance")
    
    # Task status and mode
    # status: TaskStatus = Field(..., description="Current status of the task")
    # execution_mode: ExecutionMode = Field(default=ExecutionMode.REAL, description="Mode of execution")
    
    # Timestamps
    # created_at: datetime = Field(default_factory=datetime.now, description="When the execution was created")
    # started_at: Optional[datetime] = Field(None, description="When execution started")
    # completed_at: Optional[datetime] = Field(None, description="When execution completed")
    
    # Results and outputs
    task_output: Optional[TaskOutput] = Field(None, description="Primary task outputs and results")
    # simulation_results: Optional[SimulationResults] = Field(None, description="Simulation-specific results")
    
    # Performance metrics
    # metrics: Optional[TaskMetrics] = Field(None, description="Performance and execution metrics")
    
    # Error handling
    # errors: List[TaskError] = Field(default_factory=list, description="Errors encountered")
    # warnings: List[str] = Field(default_factory=list, description="Warning messages")
    
    # Logging
    # execution_logs: List[ExecutionLog] = Field(default_factory=list, description="Detailed execution logs")
    
    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    # tags: List[str] = Field(default_factory=list, description="Tags for categorizing")
    
    # Dependencies and relationships
    # parent_task_id: Optional[str] = Field(None, description="ID of parent task")
    # child_task_ids: List[str] = Field(default_factory=list, description="IDs of child tasks")
    
    # Add model-level validator for string-to-dict conversion
    @model_validator(mode='before')
    @classmethod
    def handle_string_dict_fields(cls, values):
        """Handle cases where dict fields receive string inputs"""
        if isinstance(values, dict):
            # Convert empty strings to None for optional dict fields
            dict_fields = ['metadata']
            for field in dict_fields:
                if field in values and values[field] == '':
                    values[field] = None
                elif field in values and isinstance(values[field], str):
                    try:
                        values[field] = json.loads(values[field])
                    except (json.JSONDecodeError, ValueError):
                        values[field] = {"raw_content": values[field]}
        
        return values
    
    # Validation methods
    # @model_validator(mode='after')
    # @classmethod
    # def validate_execution_state(cls, values):
        # """Validate the overall execution state consistency"""
        # status = values.status
        # started_at = values.started_at
        # completed_at = values.completed_at
        
        # Validate timestamp consistency
        # if status in [TaskStatus.STARTED, TaskStatus.IN_PROGRESS] and started_at is None:
            # raise ValueError("Started tasks must have a started_at timestamp")
        
        # if status in [TaskStatus.COMPLETED, TaskStatus.SUCCESS, TaskStatus.FAILED] and completed_at is None:
            # raise ValueError("Completed tasks must have a completed_at timestamp")
        
        # if started_at and completed_at and started_at > completed_at:
            # raise ValueError("started_at cannot be after completed_at")
        
        # return values
    
    # Utility methods
    def is_completed(self) -> bool:
        """Check if task execution is completed"""
        return self.status in [TaskStatus.COMPLETED, TaskStatus.SUCCESS, TaskStatus.FAILED, TaskStatus.CANCELLED]
    
    def is_successful(self) -> bool:
        """Check if task execution was successful"""
        return self.status in [TaskStatus.SUCCESS, TaskStatus.COMPLETED] and not self.has_critical_errors()
    
    def has_errors(self) -> bool:
        """Check if task has any errors"""
        return len(self.errors) > 0
    
    def has_critical_errors(self) -> bool:
        """Check if task has critical errors"""
        return any(error.severity == SeverityLevel.CRITICAL for error in self.errors)
    
    def get_total_duration(self) -> Optional[timedelta]:
        """Get total execution duration"""
        if self.started_at and self.completed_at:
            return self.completed_at - self.started_at
        return None
    
    def add_error(self, error_type: str, message: str, severity: SeverityLevel = SeverityLevel.MEDIUM, **kwargs):
        """Add an error to the execution"""
        error = TaskError(
            error_id=f"err_{len(self.errors) + 1}",
            error_type=error_type,
            message=message,
            severity=severity,
            **kwargs
        )
        self.errors.append(error)
    
    def add_log(self, level: LogLevel, message: str, component: Optional[str] = None, **context):
        """Add a log entry to the execution"""
        log_entry = ExecutionLog(
            level=level,
            message=message,
            component=component,
            context=context
        )
        self.execution_logs.append(log_entry)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the task execution"""
        return {
            "task_id": self.task_id,
            "task_name": self.task_name,
            "status": self.status.value,
            "execution_mode": self.execution_mode.value,
            "duration": str(self.get_total_duration()) if self.get_total_duration() else None,
            "success": self.is_successful(),
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "log_entries": len(self.execution_logs)
        }
    
    def to_json(self) -> dict:
        return self.model_dump_json(by_alias=True, exclude_none=True)
