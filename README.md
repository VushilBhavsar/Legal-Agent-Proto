# Legal Agent Proto

A prototype AI-powered legal intake agent that automates client information gathering, case classification, and intelligent routing using conversational AI technology.

## 🎯 Overview

The Legal Agent Proto is an intelligent legal intake system designed to streamline the initial client consultation process. It uses advanced natural language processing to conduct structured interviews, extract key legal entities, classify cases by domain, assess urgency, and route cases to appropriate legal teams.

### Key Features

- **Conversational Intake**: Natural language chat interface that guides clients through structured questioning
- **Entity Extraction Pipeline**: Automatically extracts structured legal data from unstructured conversations
- **Domain Classification**: Categorizes cases into specific legal practice areas with confidence scoring
- **Priority Assessment**: Evaluates case urgency and value based on extracted information
- **Intelligent Routing**: Matches cases to appropriate legal teams with detailed recommendations
- **Multi-LLM Support**: Compatible with Azure OpenAI, Google Gemini, and Ollama local models

## 🚀 Quick Start

### Prerequisites

- Python 3.13 or higher
- One of the following LLM services configured:
  - Azure OpenAI API access
  - Google Gemini API key
  - Ollama running locally

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd Legal-Agent-Proto
   ```

2. **Create and activate virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   # source .venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies:**
   ```bash
   pip install -e .
   ```

4. **Configure environment variables:**
   Create a `.env` file in the root directory:
   ```env
   # Choose your LLM service
   LLM_ACTIVE_SERVICE=gemini  # Options: azure_openai, gemini, ollama
   
   # Google Gemini Configuration
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL_NAME=gemini-2.5-flash
   
   # Azure OpenAI Configuration (if using Azure)
   AZURE_OPENAI_API_KEY=your_azure_openai_api_key
   AZURE_OPENAI_BASE_URL=your_azure_openai_endpoint
   AZURE_OPENAI_DEPLOYMENT_NAME=your_deployment_name
   AZURE_OPENAI_API_VERSION=2024-02-01
   
   # Ollama Configuration (if using local Ollama)
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL_NAME=MFDoom/deepseek-r1-tool-calling:8b
   
   # Optional Authentication
   USE_AUTH=false
   SECRET_KEY=your-secret-key-here
   
   # Debug Mode
   DEBUG=false
   ```

### Running the Application

1. **Start the server:**
   ```bash
   python main.py
   ```

2. **Access the API:**
   - Server runs on: `http://127.0.0.1:8000`
   - API Documentation: `http://127.0.0.1:8000/docs`
   - Health Check: `http://127.0.0.1:8000/health`

## 📋 Supported Legal Domains

The system currently handles three primary legal practice areas:

### 1. Employment & Labor Law
- **Key Entities**: Employer name, employment dates, violation type, termination status, harassment incidents, damages, witnesses
- **Urgency Indicators**: Active termination, ongoing harassment, statute of limitations proximity
- **Common Cases**: Wrongful termination, workplace harassment, discrimination, wage disputes

### 2. Insurance Claims
- **Key Entities**: Incident date/location, injury type, medical treatment, insurance details, liable parties, medical costs, lost wages
- **Urgency Indicators**: Serious injuries, statute of limitations, ongoing medical issues
- **Common Cases**: Auto accidents, personal injury, medical malpractice, property damage

### 3. Real Estate & Property
- **Key Entities**: Property address, transaction type, parties involved, timeline, contract terms, closing deadlines, eviction status
- **Urgency Indicators**: Closing deadlines, eviction notices, breach situations
- **Common Cases**: Lease disputes, evictions, property transactions, commercial real estate

## 🔧 API Endpoints

### Core Endpoints

#### Chat Interface
```http
POST /chat/
Content-Type: application/json

{
    "user_input": "I was wrongfully terminated from my job last week..."
}

Response:
{
    "response": "I understand you're dealing with a potential wrongful termination. I'm here to help gather the necessary information for your case. Can you tell me your full name and the name of your employer?"
}
```

#### Health Check
```http
GET /health/
```

### Example Usage

```python
import requests

# Start a conversation
response = requests.post("http://127.0.0.1:8000/chat/", json={
    "user_input": "I was injured in a car accident and need legal help"
})

print(response.json()["response"])
```

## 🏗️ Architecture

### System Components

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Client Web    │    │   FastAPI Server │    │   Legal Agent   │
│   Interface     │───▶│   (REST API)     │───▶│   (Semantic     │
│                 │    │                  │    │    Kernel)      │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                         │
                                ▼                         ▼
                        ┌──────────────────┐    ┌─────────────────┐
                        │   Middleware     │    │   Entity Models │
                        │   & Routing      │    │   & Validators  │
                        └──────────────────┘    └─────────────────┘
```

### Core Modules

#### 1. **Agent System** (`src/core/`)
- **`agent.py`**: Main LegalAgent class with conversational orchestration
- **`agent_instance.py`**: Singleton agent instance for the application
- **`memory/`**: Conversation state management and history tracking

#### 2. **API Layer** (`src/api/`)
- **`routes/`**: RESTful API endpoints for chat, cases, and health
- **`middleware.py`**: Request processing and performance monitoring
- **`deps.py`**: Dependency injection and service configuration

#### 3. **Configuration** (`src/config/`)
- **`settings.py`**: Environment-based configuration management
- **`llm_config.py`**: LLM service configuration and switching

#### 4. **Services** (`src/services/`)
- **`llm_service.py`**: LLM provider abstraction and management

#### 5. **Models** (`src/models/`)
- **`entity.py`**: Pydantic models for domain-specific legal entities

#### 6. **Plugins** (`src/core/plugins/`)
- **`classification_plugin.py`**: Domain classification logic
- **`extraction_plugin.py`**: Entity extraction from conversations
- **`routing_plugin.py`**: Case routing and team assignment
- **`prompts.py`**: System prompts and templates

## 🧠 Technology Stack

### Core Technologies
- **Python 3.13**: Modern Python with latest features
- **FastAPI**: High-performance async web framework
- **Semantic Kernel**: Microsoft's AI orchestration framework
- **Pydantic**: Data validation and settings management
- **Uvicorn**: ASGI server for production deployment

### AI/ML Components
- **Multi-LLM Support**:
  - **Azure OpenAI**: Enterprise-grade GPT models
  - **Google Gemini**: Latest Google AI models
  - **Ollama**: Local model deployment (privacy-focused)
- **Semantic Kernel**: AI agent orchestration and memory management
- **Custom Extraction**: Domain-specific entity extraction pipelines

### Data Management
- **JSON Storage**: Conversation logs and extracted entities
- **File-based Results**: Structured case data export
- **Memory Management**: Conversation state persistence

## 📊 Workflow Process

### Phase 1: Initial Assessment
1. Client describes their legal situation
2. Agent welcomes and explains confidentiality
3. Initial domain identification based on keywords
4. Transition to structured information gathering

### Phase 2: Entity Extraction
1. **Grouped Collection**: Related entities collected together
2. **Domain-Specific Questions**: Tailored based on identified legal area
3. **Progressive Gathering**: Systematic collection of required information
4. **Validation**: Real-time entity extraction and verification

### Phase 3: Classification & Analysis
1. **Domain Classification**: Final legal area determination with confidence scores
2. **Urgency Assessment**: Critical/High/Medium/Low based on case factors
3. **Value Evaluation**: Case complexity and potential value analysis
4. **Team Matching**: Optimal legal team identification

### Phase 4: Routing & Handoff
1. **Final Report Generation**: Comprehensive case summary
2. **Team Assignment**: Specific department routing with reasoning
3. **Next Steps**: Clear action items and timeline
4. **File Export**: Structured data saved for legal team review

## 🧪 Testing

### Test Suite Structure
```
data/training/
├── test_suite_configuration.json      # Test configuration and benchmarks
├── run_tests.py                       # Test execution script
└── sample_conversations/              # Domain-specific test cases
    ├── employment_law_test_case_1.json
    ├── insurance_claims_test_case_1.json
    └── real_estate_test_case_1.json
```

### Running Tests
```bash
# Navigate to test directory
cd data/training

# Run the test suite
python run_tests.py

# Run conversational test (if available)
python test_conversational.py
```

### Performance Benchmarks
- **Entity Extraction Accuracy**: >90%
- **Domain Classification Accuracy**: >85%
- **Urgency Assessment Accuracy**: >80%
- **Team Routing Accuracy**: >85%
- **Average Intake Time**: <5 minutes

## 📁 Data Storage

### Results Directory (`data/results/`)
Processed cases are automatically saved as JSON files:
```
legal_intake_[ClientName]_[Timestamp].json
```

Example output structure:
```json
{
    "timestamp": "2025-09-17T12:58:22",
    "case_info": {
        "domain": "Employment & Labor Law",
        "phase": "complete",
        "total_conversation_turns": 8
    },
    "extracted_entities": {
        "full_name": "Sarah Johnson",
        "employer_name": "TechCorp Industries",
        "violation_type": "wrongful termination",
        "termination": true,
        "employment_dates": "January 2022 to September 2025"
    },
    "classification_result": "CLASSIFICATION COMPLETE\nDomain: Employment Law\nConfidence: 1.0\nUrgency: High\nValue: Medium\nTeam: Employment Law Department",
    "conversation_summary": {
        "total_messages": 8,
        "entities_count": 7
    }
}
```

## 🔧 Configuration Options

### LLM Service Configuration
The system supports multiple LLM providers. Configure via environment variables:

```env
# Set active service
LLM_ACTIVE_SERVICE=gemini  # Options: azure_openai, gemini, ollama

# Service-specific configurations
GEMINI_API_KEY=your_key
AZURE_OPENAI_API_KEY=your_key
OLLAMA_BASE_URL=http://localhost:11434
```

### Application Settings
```env
# Application behavior
DEBUG=true                    # Enable debug logging
USE_AUTH=false               # Enable authentication
APP_NAME="Legal Intake Agent"
APP_VERSION="1.0.0"
```

## 🚀 Deployment

### Development
```bash
python main.py
```

### Production (with Gunicorn)
```bash
pip install gunicorn
gunicorn src.client:app -w 4 -k uvicorn.workers.UnicornWorker --bind 0.0.0.0:8000
```

### Docker (Future Enhancement)
```dockerfile
FROM python:3.13-slim
WORKDIR /app
COPY . .
RUN pip install -e .
CMD ["python", "main.py"]
```

## 🔍 Monitoring & Logging

### Built-in Monitoring
- **Request Timing**: Automatic response time tracking
- **Conversation Logging**: Full conversation history maintained
- **Entity Tracking**: Real-time entity extraction progress
- **Phase Transitions**: Workflow stage monitoring

### Log Levels
```python
# Configure in your environment
logging.basicConfig(level=logging.INFO)  # INFO, DEBUG, WARNING, ERROR
```

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create a feature branch
3. Install development dependencies
4. Make your changes
5. Run tests
6. Submit a pull request

### Code Standards
- Follow PEP 8 style guidelines
- Add type hints for all functions
- Include docstrings for classes and methods
- Maintain test coverage

## 📄 License

This project is proprietary software developed for legal intake automation.

## 📞 Support

For technical support or questions about the Legal Agent Proto:
- Check the API documentation at `/docs`
- Review the test cases in `data/training/`
- Examine conversation logs in `data/results/`

---

*Legal Agent Proto v0.1.0 - Powered by AI for intelligent legal intake automation*