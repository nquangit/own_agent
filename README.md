# Multi-Agent System

A modular, extensible multi-agent system using LangChain and LangGraph for orchestrating complex workflows through specialized AI agents.

## Overview

This system implements a multi-agent architecture where:

1. **Summarizer Agent** - Processes and summarizes user input
2. **Planner Agent** - Breaks down tasks into actionable steps  
3. **Navigator Agent** - Executes tasks and manages completion
4. **Orchestrator** - Manages the workflow using LangGraph

## Architecture

```
User Input → Summarizer → Planner → Navigator → Final Report
```

The system uses LangGraph to orchestrate the workflow, enabling:
- Stateful execution with checkpointing
- Error handling and recovery
- Extensible agent architecture
- Comprehensive logging and monitoring

## Installation

### Prerequisites

- Python 3.9+
- OpenAI API key

### Setup

1. **Clone or download the project**
   ```bash
   cd own_agent
   ```

2. **Install dependencies**
   ```bash
   pip install -e .
   ```

   Or for development:
   ```bash
   pip install -e ".[dev]"
   ```

3. **Set environment variables**
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   export LANGSMITH_API_KEY="your-langsmith-key"  # Optional
   export LANGSMITH_PROJECT="multi-agent-system"  # Optional
   ```

## Usage

### Basic Usage

```python
from own_agent import Orchestrator

# Initialize the orchestrator
orchestrator = Orchestrator()

# Process a request
result = orchestrator.run("Create a web scraper for product data")

# Access results
print(result["summary"])
print(result["plan"])
print(result["final_report"])
```

### Command Line Interface

```bash
# Basic usage
python scripts/run_system.py "Create a REST API for user management"

# With verbose logging
python scripts/run_system.py "Build a data analysis pipeline" --verbose

# Save logs to file
python scripts/run_system.py "Design a chatbot system" --log-file demo.log

# Run sample workflows
python scripts/run_system.py --samples
```

### Configuration

The system can be configured through environment variables or code:

```python
from own_agent.config import update_config

# Update configuration
update_config(
    log_level="DEBUG",
    enable_checkpointing=True,
    max_workflow_iterations=15
)
```

## Project Structure

```
own_agent/
├── README.md
├── pyproject.toml
├── src/
│   └── own_agent/
│       ├── __init__.py
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── base_agent.py      # Base agent class
│       │   ├── summarizer_agent.py # Summarization agent
│       │   ├── planner_agent.py   # Task planning agent
│       │   └── navigator_agent.py # Task execution agent
│       ├── core/
│       │   ├── __init__.py
│       │   ├── orchestrator.py    # LangGraph orchestration
│       │   └── utils.py          # Utility functions
│       └── config.py             # Configuration management
├── tests/
│   ├── __init__.py
│   ├── conftest.py              # Test configuration
│   ├── test_summarizer.py       # Summarizer tests
│   ├── test_planner.py          # Planner tests
│   └── test_navigator.py        # Navigator tests
├── scripts/
│   └── run_system.py           # Demo script
└── pytest.ini                 # Test configuration
```

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run specific test categories
pytest -m unit          # Unit tests only
pytest -m integration   # Integration tests only
pytest -m "not slow"    # Skip slow tests

# Run with coverage
pytest --cov=own_agent --cov-report=html
```

### Test Categories

- **Unit tests** - Fast, isolated tests with mocked dependencies
- **Integration tests** - End-to-end tests with real API calls
- **Slow tests** - Tests that require external API calls

## Extending the System

### Adding New Agents

1. **Create a new agent class**:
   ```python
   from own_agent.agents.base_agent import BaseLLMAgent
   
   class MyCustomAgent(BaseLLMAgent):
       def __init__(self, config=None):
           super().__init__(config or AgentConfig(
               name="custom_agent",
               system_prompt="Your custom prompt here"
           ))
       
       def process(self, input_data, context=None):
           # Your agent logic here
           return self._safe_invoke(messages)
   ```

2. **Register in the orchestrator**:
   ```python
   # In orchestrator.py
   self.custom_agent = MyCustomAgent(self.config.custom_config)
   
   # Add to workflow
   workflow.add_node("custom_step", self._custom_node)
   ```

3. **Add tests**:
   ```python
   # In tests/test_custom_agent.py
   def test_custom_agent_process():
       agent = MyCustomAgent()
       result = agent.process("test input")
       assert result.success is True
   ```

### Adding Custom Functions

```python
# Register custom functions with the navigator
orchestrator.navigator.register_function("custom_function", my_function)

def my_function(param1, param2):
    """Custom function implementation."""
    return f"Processed {param1} and {param2}"
```

### Custom Workflows

```python
from langgraph.graph import StateGraph

# Create custom workflow
custom_workflow = StateGraph(WorkflowState)
custom_workflow.add_node("custom_step", custom_node_function)
# Add edges and compile...
```

## Configuration Options

### Environment Variables

- `OPENAI_API_KEY` - Required for LLM access
- `LANGSMITH_API_KEY` - Optional for tracing
- `LANGSMITH_PROJECT` - Optional project name
- `LOG_LEVEL` - Logging level (DEBUG, INFO, WARNING, ERROR)

### System Configuration

```python
from own_agent.config import SystemConfig

config = SystemConfig(
    # Model settings
    model_name="gpt-4",
    temperature=0.1,
    max_tokens=2000,
    
    # System settings
    log_level="INFO",
    enable_checkpointing=True,
    max_workflow_iterations=10,
    
    # Agent-specific settings
    summarizer_config=AgentConfig(
        name="summarizer",
        system_prompt="Custom summarizer prompt",
        max_iterations=3
    )
)
```

## Troubleshooting

### Common Issues

1. **Missing API Key**
   ```
   Error: OPENAI_API_KEY environment variable is required
   ```
   Solution: Set your OpenAI API key in environment variables

2. **Import Errors**
   ```
   ModuleNotFoundError: No module named 'own_agent'
   ```
   Solution: Install the package with `pip install -e .`

3. **Rate Limiting**
   ```
   Error: Rate limit exceeded
   ```
   Solution: The system includes rate limiting. Wait and retry.

### Debug Mode

Enable debug logging for detailed information:
```bash
python scripts/run_system.py "your request" --verbose
```

### Logging

Logs are structured with timestamps and include:
- Agent execution steps
- LLM interactions
- Error details
- Performance metrics

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Run the test suite
6. Submit a pull request

### Development Setup

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run code formatting
black src/ tests/
isort src/ tests/

# Run linting
flake8 src/ tests/
mypy src/

# Run tests
pytest --cov=own_agent
```

## License

This project is licensed under the MIT License.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the test examples
3. Create an issue on GitHub
4. Check the logs for detailed error information

## Roadmap

Future enhancements:
- [ ] Additional agent types (research, analysis, etc.)
- [ ] Web interface for workflow management
- [ ] Integration with more LLM providers
- [ ] Advanced workflow patterns
- [ ] Performance optimizations
- [ ] Distributed execution support
