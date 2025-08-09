import os
from dataclasses import dataclass
from typing import Optional, Literal, Dict, Any

@dataclass
class LLMConfig:
    """Configuration for LLM providers"""
    provider: Literal["openai", "google"] = "google"
    model_name: str = "gpt-4"
    temperature: float = 0.7
    max_tokens: int = 50000
    
    system_prompt: Optional[str] = None

    # OpenAI specific
    openai_api_key: Optional[str] = None
    
    # Google specific
    google_api_key: Optional[str] = None

@dataclass
class AgentConfig:
    """Configuration for individual agents"""
    summarizer: LLMConfig
    planner: LLMConfig
    navigator: LLMConfig

@dataclass
class SystemConfig:
    """Main system configuration"""
    log_level: str = "INFO"
    enable_checkpointing: bool = False
    max_workflow_iterations: int = 10
    
    # API Keys
    openai_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    
    # Agent configurations
    agents: AgentConfig = None
    
    def __post_init__(self):
        # Load from environment variables
        self.openai_api_key = self.openai_api_key or os.getenv("OPENAI_API_KEY")
        self.google_api_key = self.google_api_key or os.getenv("GOOGLE_API_KEY")

        # Debug
        # print(f"OpenAI API Key: {self.openai_api_key}")
        # print(f"Google API Key: {self.google_api_key}")
        
        # Default agent configurations
        if self.agents is None:
            self.agents = AgentConfig(
                summarizer=LLMConfig(
                    provider="google",
                    model_name="gemini-2.0-flash",
                    google_api_key=self.google_api_key,
                    system_prompt="""You are a helpful AI assistant that summarizes user input concisely.
                
Your task is to:
1. Understand the user's intent and main request
2. Extract key information and requirements
3. Provide a clear, concise summary that captures the essence of what the user wants
4. Identify any ambiguities or missing information that might need clarification

Keep your summary focused and under 200 words. Structure your response as:
- Main Intent: [what the user wants to achieve]
- Key Requirements: [specific requirements or constraints]
- Context: [any relevant background information]
- Clarity Notes: [any ambiguities or missing information]
"""
                ),
                planner=LLMConfig(
                    provider="google", 
                    model_name="gemini-2.0-flash",
                    google_api_key=self.google_api_key,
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

Format your response as a structured plan with clear steps that can be executed by other agents"""
                ),
                navigator=LLMConfig(
                    provider="google",
                    model_name="gemini-2.0-flash",
                    google_api_key=self.google_api_key,
                    system_prompt="""You are a task execution assistant that implements and runs specific tasks.

Your responsibilities include:
1. Executing individual tasks from a plan
2. Managing task dependencies and sequencing
3. Handling errors and providing fallback strategies
4. Tracking progress and reporting results
5. Simulating or actually performing the requested actions

For each task, you should:
- Understand what needs to be done
- Execute the task (or simulate execution)
- Report the results clearly
- Handle any errors gracefully
- Update task status appropriately

When simulating tasks, provide realistic outputs that would result from actual execution."""
                )
            )

# Global configuration instance
config = SystemConfig()


def get_config() -> SystemConfig:
    """Get the global configuration instance."""
    return config


def update_config(**kwargs) -> None:
    """Update configuration values."""
    global config
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
        else:
            raise ValueError(f"Unknown configuration key: {key}")


def load_config_from_env() -> SystemConfig:
    """Load configuration from environment variables."""
    return SystemConfig()


def load_config_from_dict(config_dict: Dict[str, Any]) -> SystemConfig:
    """Load configuration from a dictionary."""
    # This would implement loading from a dictionary
    # For now, just return default config
    return SystemConfig()