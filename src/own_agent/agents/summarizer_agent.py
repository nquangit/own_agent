from typing import Dict, Any, Optional, List
from .base_agent import BaseLLMAgent, AgentResponse
from ..config import LLMConfig

class SummarizerAgent(BaseLLMAgent):
    """Agent for summarizing user input and task results"""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config, "Summarizer")
    
    def process(self, input_data: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Process user input or task results into summary"""
        
        # TODO: remove
        with open("output.json", "w") as f:
            import json
            f.write(json.dumps(context, indent=4))

        self.logger.info(f"Summarizing input: {input_data[:100]}...")
        
        # Prepare context information
        context_str = ""
        if context:
            if "previous_summary" in context:
                context_str += f"Previous summary: {context['previous_summary']}\\n"
            if "additional_context" in context:
                context_str += f"Additional context: {context['additional_context']}\\n"
        
        # Prepare messages for LLM
        messages = self._prepare_messages(input_data, context_str if context_str else None)
        
        # Invoke LLM
        response = self._safe_invoke(messages)
        
        if response.success:
            # Parse and validate summary
            summary = self._parse_summary(response.content)
            response.metadata.update({
                "agent_type": "summarizer",
                "input_length": len(input_data),
                "summary_length": len(summary),
                "has_context": context is not None
            })
            response.content = summary
        
        return response
    

    def _parse_summary(self, content: str) -> str:
        """Parse and validate the summary content."""
        # Basic validation and cleaning
        lines = content.strip().split('\\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line and not line.startswith('System:'):
                cleaned_lines.append(line)
        
        return '\\n'.join(cleaned_lines)

    def summarize_conversation(self, messages: List[str]) -> AgentResponse:
        """Summarize a conversation or sequence of messages."""
        conversation_text = "\\n".join([f"Message {i+1}: {msg}" for i, msg in enumerate(messages)])
        
        prompt = f"""Please summarize the following conversation:

{conversation_text}

Provide a concise summary that captures the main points and any decisions made."""
        
        return self.process(prompt)
    

    def create_abstract(self, content: str, max_length: int = 150) -> AgentResponse:
        """Create a brief abstract of the content."""
        prompt = f"""Create a brief abstract (max {max_length} words) of the following content:

{content}

The abstract should capture the main idea and key points concisely."""
        
        response = self.process(prompt)
        
        if response.success:
            # Ensure the abstract meets length requirements
            word_count = len(response.content.split())
            response.metadata["word_count"] = word_count
            response.metadata["max_length"] = max_length
            response.metadata["within_limit"] = word_count <= max_length
        
        return response
