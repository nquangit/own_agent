"""
Utility functions and classes for the multi-agent system.
"""

import logging
import time
from typing import Any, Dict, List, Optional, Union, Sequence
from datetime import datetime
from collections import defaultdict, deque


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Set up logging configuration."""
    logging_config = {
        "level": getattr(logging, log_level.upper()),
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        "datefmt": "%Y-%m-%d %H:%M:%S"
    }
    
    if log_file:
        logging_config["filename"] = log_file
    
    logging.basicConfig(**logging_config)


class Timer:
    """Simple timer for measuring execution time."""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def start(self):
        """Start the timer."""
        self.start_time = time.time()
        return self
    
    def stop(self):
        """Stop the timer."""
        self.end_time = time.time()
        return self
    
    def elapsed(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time is None:
            return 0.0
        
        end_time = self.end_time or time.time()
        return end_time - self.start_time
    
    def __enter__(self):
        """Context manager entry."""
        return self.start()
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


class ValidationError(Exception):
    """Custom exception for validation errors."""
    pass


def validate_input(input_data: Any, input_type: str) -> None:
    """Validate input data."""
    if not input_data:
        raise ValidationError(f"Empty {input_type} provided")
    
    if isinstance(input_data, str) and not input_data.strip():
        raise ValidationError(f"Empty {input_type} string provided")


def sanitize_text(text: str, max_length: Optional[int] = None) -> str:
    """Sanitize and clean text input."""
    if not isinstance(text, str):
        text = str(text)
    
    # Remove extra whitespace
    text = " ".join(text.split())
    
    # Truncate if necessary
    if max_length and len(text) > max_length:
        text = text[:max_length].rsplit(" ", 1)[0] + "..."
    
    return text


def format_agent_response(response: Dict[str, Any]) -> str:
    """Format agent response for display."""
    if not response:
        return "No response"
    
    formatted = f"Agent: {response.get('agent_type', 'Unknown')}\n"
    formatted += f"Status: {'Success' if response.get('success', False) else 'Failed'}\n"
    formatted += f"Content: {response.get('content', 'No content')}\n"
    
    if response.get('error'):
        formatted += f"Error: {response['error']}\n"
    
    return formatted


def create_execution_context(
    user_input: str,
    summary: Optional[str] = None,
    plan: Optional[List[Dict[str, Any]]] = None,
    additional_context: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Create execution context for agents."""
    context = {
        "user_input": user_input,
        "timestamp": datetime.now().isoformat(),
    }
    
    if summary:
        context["summary"] = summary
    
    if plan:
        context["plan"] = plan
    
    if additional_context:
        context.update(additional_context)
    
    return context


def merge_contexts(context1: Dict[str, Any], context2: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two context dictionaries."""
    merged = context1.copy()
    merged.update(context2)
    return merged


class RateLimiter:
    """Simple rate limiter for API calls."""
    
    def __init__(self, max_requests: int = 10, time_window: int = 60):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = []
    
    def can_proceed(self) -> bool:
        """Check if a request can proceed."""
        now = time.time()
        
        # Remove old requests
        self.requests = [req_time for req_time in self.requests if now - req_time < self.time_window]
        
        # Check if we can make a new request
        if len(self.requests) < self.max_requests:
            self.requests.append(now)
            return True
        
        return False
    
    def wait_time(self) -> float:
        """Get the time to wait before next request."""
        if not self.requests:
            return 0.0
        
        oldest_request = min(self.requests)
        return max(0, self.time_window - (time.time() - oldest_request))


def retry_with_backoff(
    func,
    max_retries: int = 3,
    initial_delay: float = 1.0,
    backoff_multiplier: float = 2.0
):
    """Retry a function with exponential backoff."""
    def wrapper(*args, **kwargs):
        delay = initial_delay
        last_exception = None
        
        for attempt in range(max_retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < max_retries:
                    logging.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay} seconds...")
                    time.sleep(delay)
                    delay *= backoff_multiplier
        
        raise last_exception
    
    return wrapper


def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """Truncate text to maximum length."""
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix


def extract_key_phrases(text: str, max_phrases: int = 5) -> List[str]:
    """Extract key phrases from text (simple implementation)."""
    # This is a very basic implementation
    # In practice, you'd use more sophisticated NLP techniques
    words = text.lower().split()
    phrases = []
    
    # Simple bigram extraction
    for i in range(len(words) - 1):
        phrase = f"{words[i]} {words[i+1]}"
        if len(phrase) > 3 and phrase not in phrases:
            phrases.append(phrase)
    
    return phrases[:max_phrases]


def topo_sort(steps: Sequence[Dict]) -> List[Dict]:
    """
    Return plan steps in dependency-safe order using Kahn's algorithm.

    Args:
        steps: Iterable of step dicts, each with 'step_id' and 'dependencies'.

    Raises:
        ValueError: on circular dependency.
    """
    graph = defaultdict(set)          # child  -> {parents}
    inverse_graph = defaultdict(set)  # parent -> {children}
    indegree = {}

    for step in steps:
        step_id = step["step_id"]
        deps = set(step.get("dependencies", []))
        graph[step_id] = deps
        indegree[step_id] = len(deps)
        for parent in deps:
            inverse_graph[parent].add(step_id)

    queue = deque([s for s, d in indegree.items() if d == 0])
    ordered = []

    while queue:
        node = queue.popleft()
        # original dict reference – keep full metadata
        ordered.append(next(s for s in steps if s["step_id"] == node))

        for child in inverse_graph[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)

    if len(ordered) != len(steps):
        raise ValueError("Circular dependency detected in plan")

    return ordered