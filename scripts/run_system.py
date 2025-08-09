import argparse
import os

import os, sys
# Thêm thư mục src vào đường dẫn tìm mô-đun
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "src")))

from own_agent import Orchestrator
from own_agent.config import SystemConfig, LLMConfig

from dotenv import load_dotenv
load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Run Multi-Agent System")
    parser.add_argument("input", help="User input")
    parser.add_argument("--provider", choices=["openai", "google"], default="google", 
                       help="LLM provider")
    parser.add_argument("--model", help="Model name")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Configure logging
    if args.verbose:
        import logging
        logging.basicConfig(level=logging.INFO)
    
    # Create configuration
    config = SystemConfig()
    
    # Override provider and model if specified
    if args.provider or args.model:
        model_name = args.model or ("gemini-2.0-flash" if args.provider == "google" else "gpt-4")
        
        # llm_config = LLMConfig(
        #     provider=args.provider,
        #     model_name=model_name,
        #     openai_api_key=config.openai_api_key,
        #     google_api_key=config.google_api_key
        # )
        
        # Update all agents to use same configuration
        # config.agents.summarizer = llm_config
        # config.agents.planner = llm_config
        # config.agents.navigator = llm_config
    
    # Verify API keys
    if args.provider == "google" and not config.google_api_key:
        print("Error: GOOGLE_API_KEY environment variable is required for Google provider")
        return
    
    if args.provider == "openai" and not config.openai_api_key:
        print("Error: OPENAI_API_KEY environment variable is required for OpenAI provider")
        return
    
    # Run orchestrator
    orchestrator = Orchestrator(config)
    result = orchestrator.run(args.input)
    
    print("=== FINAL REPORT ===")
    print(result.get("final_report", "No final report generated"))

if __name__ == "__main__":
    main()
