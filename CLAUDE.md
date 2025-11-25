# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Vinkeljernet is an AI-powered journalistic angle generator that creates news angles based on editorial DNA profiles. The application helps journalists and editors quickly identify promising story angles tailored to their publication's unique style and focus areas.

**Language Note**: The codebase uses Danish for domain-specific terminology (angle=vinkel, headline=overskrift, profile=profil) while code comments and documentation are mixed Danish/English.

## Build, Test, and Lint Commands

```bash
# Run all tests
python run_tests.py

# Run unit tests only
python run_tests.py --unit

# Run integration tests only
python run_tests.py --integration

# Run tests with coverage
python run_tests.py --coverage

# Run pytest directly for specific tests
pytest -v tests/unit/test_file.py::TestClass::test_function

# Lint checks
black . --check
isort . --check

# Type checking
mypy .

# Format code
black .
isort .
```

## Architecture Overview

### Entry Points
- **`app.py`**: Flask web interface (port 5000)
- **`main.py`**: CLI application with interactive mode via prompt_toolkit
- **`enkel_vinkel.py`**: Simplified CLI script

### Core Modules
| Module | Purpose |
|--------|---------|
| `models.py` | Pydantic data models (RedaktionelDNA, VinkelForslag, KildeModel, etc.) |
| `config_loader.py` | YAML profile loading and validation |
| `angle_processor.py` | Angle filtering, scoring, and ranking |
| `prompt_engineering.py` | LLM prompt construction for angle generation |
| `api_clients_wrapper.py` | Abstraction layer for API implementations |
| `api_clients_optimized.py` | Optimized async API client with caching |
| `json_parser.py` | Robust JSON parsing from LLM responses |

### Infrastructure Modules
| Module | Purpose |
|--------|---------|
| `error_handling.py` | Decorators and Circuit Breaker pattern |
| `fault_tolerance.py` | Fault-tolerant service wrappers |
| `cache_manager.py` | Request caching |
| `security.py` | Input sanitization, rate limiting, CSRF |
| `secure_yaml.py` | Safe YAML loading |
| `retry_manager.py` | Retry logic with exponential backoff |

### Directory Structure
```
vinkeljernet/
├── app.py                    # Flask web interface
├── main.py                   # CLI entry point
├── models.py                 # Pydantic data models
├── config_loader.py          # Profile loading
├── angle_processor.py        # Angle scoring/ranking
├── prompt_engineering.py     # LLM prompts
├── api_clients_wrapper.py    # API abstraction
├── api_clients_optimized.py  # Async API client
├── error_handling.py         # Error decorators, Circuit Breaker
├── config/                   # Editorial DNA profiles (YAML)
│   ├── dr_profil.yaml
│   ├── politiken_profil.yaml
│   └── ...
├── templates/                # Flask HTML templates
├── tests/                    # Test suite
│   ├── conftest.py          # Shared fixtures
│   ├── unit/                # Unit tests
│   └── integration/         # Integration tests
├── docs/                     # Documentation (Danish)
└── vinkeljernet_utils/       # Utility modules
    ├── common/
    ├── expertise/
    └── json_parsing/
```

## Code Style Guidelines

### Formatting
- **Black**: 100 character line length
- **isort**: Black profile for import sorting
- Config in `pyproject.toml`

### Naming Conventions
- `snake_case` for functions and variables
- `PascalCase` for classes
- `ALL_CAPS` for constants
- Danish field names in models (e.g., `overskrift`, `beskrivelse`, `nyhedskriterier`)

### Type Annotations
Use type hints for function parameters and return values:
```python
def filter_and_rank_angles(
    angles: List[Dict[str, Any]],
    profile: RedaktionelDNA,
    num_angles: int = 5
) -> List[Dict[str, Any]]:
```

### Docstrings
Triple quotes with descriptive text explaining purpose, args, and returns.

### Import Organization
Group imports in order:
1. Standard library
2. Third-party packages
3. Local modules

### Error Handling
Use specific exception types and decorators from `error_handling.py`:
- `@safe_execute` - Catch and log errors gracefully
- `@retry_with_backoff` - Retry with exponential backoff
- `@retry_with_circuit_breaker` - Circuit breaker pattern
- `@user_friendly_error` - Convert to user-friendly messages

## Key Data Models

### RedaktionelDNA (Editorial DNA Profile)
```python
class RedaktionelDNA(BaseModel):
    navn: str                           # Profile name
    beskrivelse: str                    # Description
    kerneprincipper: List[str]          # Core principles
    tone_og_stil: str                   # Tone and style (MUST be a string, not dict)
    nyhedsprioritering: Dict[str, int]  # News criteria weights
    fokusOmrader: List[str]             # Focus areas
    noGoOmrader: List[str] = []         # No-go areas
```

### VinkelForslag (Angle Suggestion)
```python
class VinkelForslag(BaseModel):
    overskrift: str              # Headline (max 100 chars)
    beskrivelse: str             # Description (max 500 chars)
    nyhedskriterier: List[str]   # News criteria matched
    begrundelse: str             # Rationale
    startSpørgsmål: List[str]    # Interview starter questions
    kilder: List[KildeModel]     # Sources
    # ... additional fields
```

## Configuration

### Environment Variables (.env)
```
OPENAI_API_KEY=your_key
ANTHROPIC_API_KEY=your_key
PERPLEXITY_API_KEY=your_key
FLASK_SECRET_KEY=your_key
```

### Profile Configuration
Editorial profiles are YAML files in `config/`. See `docs/PROFIL_FORMAT.md` for format details.

**Important**: The `tone_og_stil` field must be a plain string, not a dictionary.

## Testing

### Test Structure
- `tests/unit/` - Unit tests with `@pytest.mark.unit`
- `tests/integration/` - Integration tests with `@pytest.mark.integration`
- `tests/conftest.py` - Shared fixtures

### Key Fixtures (conftest.py)
- `sample_profile` - RedaktionelDNA instance
- `sample_angles` - Sample angle dictionaries
- `mock_perplexity_response` - Mock API response
- `mock_openai_response` - Mock OpenAI response

## External Dependencies

### AI/LLM APIs
- OpenAI (angle generation)
- Anthropic/Claude (alternative generation)
- Perplexity (topic research)

### PDF Generation
Requires `wkhtmltopdf` installed on system:
- macOS: `brew install wkhtmltopdf`
- Ubuntu: `sudo apt-get install wkhtmltopdf`

## Common Development Tasks

### Adding a New Editorial Profile
1. Create YAML file in `config/` following the format in `docs/PROFIL_FORMAT.md`
2. Test with: `python main.py --emne "test topic" --profil config/new_profile.yaml`

### Running the Web Interface
```bash
python app.py
# Visit http://localhost:5000
```

### Running Interactive CLI
```bash
python main.py --interactive
```

### Debugging API Issues
- Check logs in `vinkeljernet.log`
- Use `--debug` flag: `python main.py --debug --emne "topic" --profil config/dr_profil.yaml`
- Check circuit breaker status: `python main.py --show-circuits`

## Important Conventions

1. **Profile Field Types**: `tone_og_stil` is always a string, never a dict
2. **Circuit Breakers**: Used to prevent cascading failures in API calls
3. **Async Pattern**: API clients use asyncio for concurrent requests
4. **Caching**: Results are cached to reduce API costs; use `--bypass-cache` to force fresh calls
5. **Security**: All user input is sanitized via `security.py` before use
