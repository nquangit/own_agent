import os
import sys

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = [
        "langchain",
        "langgraph", 
        "langchain_core",
        "langchain_openai",
        "langchain_google_genai",  # Thêm dòng này
        "pydantic"
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✓ {package}")
        except ImportError:
            missing.append(package)
            print(f"✗ {package}")
    
    return missing

def check_api_keys():
    """Check if API keys are configured"""
    keys = {
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "GOOGLE_API_KEY": os.getenv("GOOGLE_API_KEY")  # Thêm dòng này
    }
    
    for key_name, key_value in keys.items():
        if key_value:
            print(f"✓ {key_name} configured")
        else:
            print(f"⚠ {key_name} not configured")
    
    return keys

def test_integrations():
    """Test integrations with available APIs"""
    keys = check_api_keys()
    
    # Test Google Gemini
    if keys["GOOGLE_API_KEY"]:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                google_api_key=keys["GOOGLE_API_KEY"]
            )
            response = llm.invoke("Hello")
            print("✓ Google Gemini integration working")
        except Exception as e:
            print(f"✗ Google Gemini integration failed: {e}")
    
    # Test OpenAI
    if keys["OPENAI_API_KEY"]:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model="gpt-3.5-turbo",
                openai_api_key=keys["OPENAI_API_KEY"]
            )
            response = llm.invoke("Hello")
            print("✓ OpenAI integration working")
        except Exception as e:
            print(f"✗ OpenAI integration failed: {e}")

if __name__ == "__main__":
    print("=== Dependency Check ===")
    missing = check_dependencies()
    
    print("\n=== API Key Check ===")
    check_api_keys()
    
    print("\n=== Integration Test ===")
    test_integrations()
    
    if missing:
        print(f"\n⚠ Missing dependencies: {missing}")
        print("Run: pip install -e .")
        sys.exit(1)
    
    print("\n✓ All checks passed!")
