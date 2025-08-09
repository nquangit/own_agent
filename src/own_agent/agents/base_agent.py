"""
Base class for all agents in the multi-agent system.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langchain_core.language_models import BaseChatModel
# from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.language_models import BaseLanguageModel
from pydantic import BaseModel, Field
from ..config import LLMConfig

from ..config import AgentConfig


class AgentResponse(BaseModel):
    """Response from an agent."""
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    success: bool = True
    error: Optional[str] = None
    
    
class BaseLLMAgent(ABC):
    """Base class for all LLM agents with multi-provider support"""
    
    def __init__(self, config: LLMConfig, name: str = "BaseAgent"):
        self.config = config
        self.name = name
        self.llm = self._initialize_llm()
        self.logger = logging.getLogger(f"{__name__}.{name}")
    
    def _initialize_llm(self) -> BaseLanguageModel:
        """Initialize LLM based on provider configuration"""
        if self.config.provider == "openai":
            if not self.config.openai_api_key:
                raise ValueError("OpenAI API key is required for OpenAI provider")
            
            raise NotImplementedError("OpenAI LLM not implemented yet")
            
            # return ChatOpenAI(
            #     model=self.config.model_name,
            #     temperature=self.config.temperature,
            #     max_tokens=self.config.max_tokens,
            #     openai_api_key=self.config.openai_api_key
            # )
        
        elif self.config.provider == "google":
            if not self.config.google_api_key:
                raise ValueError("Google API key is required for Google provider")
            
            return ChatGoogleGenerativeAI(
                model=self.config.model_name,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_tokens,
                google_api_key=self.config.google_api_key
            )
        
        else:
            raise ValueError(f"Unsupported provider: {self.config.provider}")
    
        
    def _prepare_messages(self, user_input: str, context: Optional[str] = None) -> List[BaseMessage]:
        """Prepare messages for LLM invocation."""
        messages = []
        
        # Add system message if provided
        if self.config.system_prompt:
            messages.append(
                HumanMessage(content=f"System: {self.config.system_prompt}")
            )
        
        # Add context if provided
        if context:
            messages.append(
                HumanMessage(content=f"Context: {context}")
            )
        
        # Add user input
        messages.append(HumanMessage(content=user_input))
        
        return messages

    @abstractmethod
    def process(self, input_data: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Process input and return response."""
        pass

    def _safe_invoke(self, messages: List[BaseMessage], output_structure: Optional[BaseModel] = None) -> AgentResponse:
        """Safely invoke the LLM with error handling."""
        try:
            self.logger.info(f"Agent {self.name} processing request")
            if output_structure:
                structure_llm = self.llm.with_structured_output(output_structure)
                response = structure_llm.invoke(messages)
                # response.validate_dependencies()

                return AgentResponse(
                    content=response.to_json(),
                    metadata={"model": self.config.model_name},
                    success=True
                )
            
            response = self.llm.invoke(messages)
            
            return AgentResponse(
                content=response.content,
                metadata={"model": self.config.model_name},
                success=True
            )
            
        except Exception as e:
            self.logger.error(f"Agent {self.name} failed: {str(e)}")
            return AgentResponse(
                content="",
                success=False,
                error=str(e)
            )
    
    def get_info(self) -> Dict[str, Any]:
        """Get agent information."""
        return {
            "name": self.name,
            "model": self.config.model_name,
            "temperature": self.config.temperature,
            "max_iterations": self.config.max_iterations
        }