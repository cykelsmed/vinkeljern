# Vinkeljernet Architecture Documentation

This document provides a comprehensive overview of Vinkeljernet's architecture, including module descriptions, data models, configuration, testing, and development guidelines.

## Table of Contents

1. [Project Overview](#project-overview)
2. [Directory Structure](#directory-structure)
3. [Core Data Models](#core-data-models)
4. [Module Descriptions](#module-descriptions)
5. [Execution Flow](#execution-flow)
6. [Configuration System](#configuration-system)
7. [API Integration](#api-integration)
8. [Caching System](#caching-system)
9. [Error Handling & Resilience](#error-handling--resilience)
10. [Testing Structure](#testing-structure)
11. [Code Style Guidelines](#code-style-guidelines)
12. [Common Development Tasks](#common-development-tasks)
13. [Debugging Tips](#debugging-tips)

---

## Project Overview

**Vinkeljernet** is an AI-driven Danish journalistic angle generator that creates news angles based on editorial DNA profiles. It helps journalists and editors quickly identify promising story angles that align with their publication's unique style and focus areas.

### Key Technologies

| Technology | Purpose |
|-----------|---------|
| Python 3.9+ | Core language |
| Flask | Web interface |
| Pydantic | Data validation |
| LangChain | AI orchestration |
| Rich | CLI formatting |
| YAML | Configuration |
| asyncio | Concurrent processing |

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    User Interfaces                           │
├─────────────────────────────────────────────────────────────┤
│   Flask Web (app.py)   │   CLI (main.py, vinkeljernet/cli)  │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                    Core Processing                           │
├─────────────────────────────────────────────────────────────┤
│  config_loader.py  │  api_clients_wrapper.py  │  angle_processor.py  │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                    Infrastructure                            │
├─────────────────────────────────────────────────────────────┤
│  models.py  │  cache_manager.py  │  error_handling.py  │  security.py  │
└─────────────────────────────────────────────────────────────┘
```

---

## Directory Structure

```
vinkeljern/
├── Entry Points & Web
│   ├── app.py                      # Flask web application
│   ├── main.py                     # CLI entry point
│   └── enkel_vinkel.py             # Simplified standalone script
│
├── Core Modules
│   ├── models.py                   # Pydantic data models (KEY FILE)
│   ├── angle_processor.py          # Angle filtering, ranking, scoring
│   ├── json_parser.py              # Robust JSON parsing from LLM responses
│   ├── prompt_engineering.py       # LLM prompt construction
│   ├── formatters.py               # Output formatting utilities
│   └── wizard.py                   # Interactive setup wizard
│
├── Configuration
│   ├── config.py                   # Environment configuration loader
│   ├── config_loader.py            # YAML profile loader & validator
│   └── config/                     # Editorial DNA profiles
│       ├── berlingske_profil.yaml
│       ├── dr_profil.yaml
│       ├── politiken_profil.yaml
│       ├── ekstrabladet_profil.yaml
│       ├── jyllandsposten_profil.yaml
│       ├── tv2_profil.yaml
│       ├── borsen_profil.yaml
│       ├── bt_profil.yaml
│       ├── information_profil.yaml
│       ├── kristeligt_dagblad_profil.yaml
│       ├── version2_profil.yaml
│       ├── tvflux_profile.yaml
│       ├── weekendavisen_profil.yaml
│       ├── arbejderen_profile.yaml
│       ├── config.development.yaml
│       ├── config.production.yaml
│       └── config.testing.yaml
│
├── API & External Services
│   ├── api_clients_wrapper.py      # Abstraction layer for API clients
│   ├── api_clients_optimized.py    # Performance-optimized API client
│   ├── api_clients.py              # Original API client implementation
│   ├── ai_providers_optimized.py   # Optimized AI provider integrations
│   ├── resilient_api.py            # Resilient API wrapper
│   └── parallel_api.py             # Parallel API processing
│
├── Caching & Performance
│   ├── cache_manager.py            # Caching system management
│   ├── enhanced_cache.py           # Enhanced caching with TTL
│   ├── profile_manager.py          # Profile management
│   └── optimized_core.py           # Core optimization layer
│
├── Error Handling & Resilience
│   ├── error_handling.py           # Comprehensive error handling
│   ├── fault_tolerance.py          # Circuit breaker, fault tolerance
│   ├── retry_manager.py            # Retry logic & backoff strategies
│   ├── enhanced_timeout.py         # Timeout management
│   ├── health_dashboard.py         # Application health monitoring
│   ├── app_status.py               # Status tracking
│   └── secure_yaml.py              # Secure YAML loading
│
├── Security
│   └── security.py                 # Security utilities & middleware
│
├── Modularized CLI Package
│   └── vinkeljernet/
│       ├── __init__.py
│       ├── __main__.py             # Module main entry
│       ├── core.py                 # Core processing logic
│       ├── cli.py                  # CLI dispatcher
│       ├── standard_mode.py        # Standard CLI mode
│       ├── interactive_mode.py     # Interactive CLI mode
│       ├── ui_utils.py             # UI utilities (Rich components)
│       └── utils.py                # General utilities
│
├── Templates
│   └── templates/                  # HTML/Jinja2 templates for Flask
│
├── Tests
│   └── tests/
│       ├── conftest.py             # Pytest fixtures
│       ├── unit/                   # Unit tests
│       ├── integration/            # Integration tests
│       ├── fixtures/               # Test fixtures
│       └── mocks/                  # Mock objects
│
├── Documentation
│   └── docs/
│       ├── ARCHITECTURE.md         # This document
│       ├── API_DOKUMENTATION.md
│       ├── FEJLFINDING.md
│       ├── CONTRIBUTING.md
│       ├── UDVIKLER_GUIDE.md
│       └── PROFIL_FORMAT.md
│
└── Project Files
    ├── CLAUDE.md                   # Claude Code instructions
    ├── readme.md                   # Project README
    ├── requirements.txt            # Python dependencies
    ├── requirements-dev.txt        # Development dependencies
    ├── pyproject.toml              # Modern Python project config
    ├── setup.py                    # Package setup
    └── run_tests.py                # Test runner script
```

---

## Core Data Models

All data models are defined in `models.py` using Pydantic for validation.

### RedaktionelDNA (Editorial DNA Profile)

The core model representing a publication's editorial identity:

```python
class RedaktionelDNA(BaseModel):
    navn: str                           # Profile name
    beskrivelse: str                    # Profile description
    kerneprincipper: List[str]          # Core principles/values
    tone_og_stil: str                   # Tone & style (PLAIN STRING)
    nyhedsprioritering: Dict[str, int]  # News criteria priority weights (1-5)
    fokusOmrader: List[str]             # Focus areas
    noGoOmrader: List[str] = []         # No-go areas (optional)
```

**Important Notes:**
- `tone_og_stil` is a plain string, NOT a dictionary
- `nyhedsprioritering` uses integer weights from 1-5
- `noGoOmrader` defaults to empty list

### VinkelForslag (News Angle Suggestion)

The central output model for generated angles:

```python
class VinkelForslag(BaseModel):
    # Core fields
    overskrift: str                     # Headline (max 100 chars)
    beskrivelse: str                    # Description (max 500 chars)
    nyhedskriterier: List[str]          # News criteria matched
    begrundelse: str                    # Justification for profile match
    startSpørgsmål: List[str]           # Interview starter questions
    flags: Optional[List[str]]          # Special properties
    kriterieScore: Optional[float]      # Calculated matching score

    # Knowledge & sources
    videnDistillat: Optional[VidendistillatModel]  # Structured knowledge
    kilder: List[KildeModel]            # Expert sources
    datakilder: Optional[List[DatakildeModel]]     # Data sources
    harVidenDistillat: Optional[bool]   # Flag: has knowledge distillate
    harKilder: Optional[bool]           # Flag: has sources
```

**Validation Rules:**
- `overskrift`: Maximum 100 characters
- `beskrivelse`: Maximum 500 characters
- `nyhedskriterier`: Must have at least one criterion

### Supporting Models

#### VidendistillatModel (Knowledge Distillate)
```python
class VidendistillatModel(BaseModel):
    hovedpunkter: List[str]                      # Main facts
    tidslinje: Optional[List[Dict[str, str]]]    # Chronological timeline
    nøglestatistikker: Optional[Dict[str, str]]  # Key statistics
    centrale_modsætninger: Optional[List[str]]   # Identified conflicts
```

#### KildeModel (Source)
```python
class KildeModel(BaseModel):
    navn: str           # Source name
    stilling: str       # Title/position
    organisation: str   # Organization
    kontakt: Optional[str]    # Contact info
    relevans: str       # Why relevant
    type: str           # Source type (ekspert, politiker, borger, etc.)
    ekspertise: Optional[str]  # Expertise description
```

#### DatakildeModel (Data Source)
```python
class DatakildeModel(BaseModel):
    navn: str           # Name
    beskrivelse: str    # Description
    relevans: str       # Relevance to angle
    adgang: Optional[str]  # Access information
```

### Model Relationships

```
VinkelForslag
├── Contains: 0..n KildeModel (kilder)
├── Contains: 0..n DatakildeModel (datakilder)
└── Contains: 0..1 VidendistillatModel (videnDistillat)

RedaktionelDNA
└── Used by: angle_processor, vinkeljernet/core.py
```

---

## Module Descriptions

### Entry Points

| Module | Purpose |
|--------|---------|
| `app.py` | Flask web application with security, CSRF, rate limiting |
| `main.py` | CLI entry point with argument parsing |
| `vinkeljernet/cli.py` | CLI mode dispatcher (interactive/standard) |

### Core Processing

| Module | Purpose | Key Functions |
|--------|---------|---------------|
| `config_loader.py` | Load and validate YAML profiles | `load_and_validate_profile()`, `validate_all_profiles()` |
| `angle_processor.py` | Filter, score, and rank angles | `filter_and_rank_angles()`, `calculate_angle_score()` |
| `prompt_engineering.py` | Construct LLM prompts | `construct_angle_prompt()`, `create_knowledge_prompt()` |
| `json_parser.py` | Parse LLM JSON responses | `robust_json_parse()`, `parse_angles_from_response()` |
| `formatters.py` | Format output as JSON/MD/HTML | Various formatting functions |

### API Integration

| Module | Purpose |
|--------|---------|
| `api_clients_wrapper.py` | Abstraction layer that falls back between implementations |
| `api_clients_optimized.py` | Performance-optimized API client |
| `api_clients.py` | Original API client implementation |
| `ai_providers_optimized.py` | Optimized AI provider integrations |

### Infrastructure

| Module | Purpose |
|--------|---------|
| `models.py` | Pydantic data models |
| `config.py` | Environment configuration |
| `cache_manager.py` | Cache management with TTL |
| `error_handling.py` | Custom exceptions, error decorators |
| `fault_tolerance.py` | Circuit breaker pattern |
| `security.py` | Input sanitization, security middleware |
| `secure_yaml.py` | Secure YAML loading (no object instantiation) |

---

## Execution Flow

### Angle Generation Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                 ANGLE GENERATION PIPELINE                    │
└─────────────────────────────────────────────────────────────┘

1. LOAD PROFILE
   └─ config_loader.load_and_validate_profile()
      └─ Returns: RedaktionelDNA object

2. FETCH BACKGROUND INFORMATION
   └─ api_clients_wrapper.fetch_topic_information()
      └─ Queries Perplexity or OpenAI for topic research
      └─ Returns: Detailed background text + sources

3. GENERATE KNOWLEDGE DISTILLATE
   └─ api_clients_wrapper.generate_knowledge_distillate()
      └─ Structures background info into:
         - Key statistics
         - Central claims
         - Perspectives
         - Important dates
      └─ Returns: VidendistillatModel

4. GENERATE INITIAL ANGLES
   └─ api_clients_wrapper.generate_angles()
      └─ LLM generates 10-15 potential angles
      └─ Returns: List[Dict]

5. FILTER & RANK ANGLES
   └─ angle_processor.filter_and_rank_angles()
      ├─ Remove angles hitting no-go areas
      ├─ Calculate scores based on news criteria
      ├─ Sort by score (descending)
      └─ Ensure diverse selection
      └─ Returns: Top 5 angles by default

6. GENERATE EXPERT SOURCES
   └─ api_clients_wrapper.generate_expert_source_suggestions()
      └─ Returns: KildeModel + DatakildeModel lists

7. FORMAT & RETURN OUTPUT
   └─ formatters.py or JSON/Markdown/HTML formatting
      └─ Returns: Final VinkelForslag objects
```

### Information Flow

```
User Input (topic + profile path)
        ↓
    config_loader.py ──→ RedaktionelDNA
        ↓
    api_clients_wrapper.py ──→ Background info + angles
        ↓
    json_parser.py ──→ Parsed VinkelForslag objects
        ↓
    angle_processor.py ──→ Filtered, scored, ranked angles
        ↓
    formatters.py ──→ JSON/Markdown/HTML output
```

---

## Configuration System

### Configuration Hierarchy

1. **Environment Variables** (`.env` file)
   - API keys (OpenAI, Anthropic, Perplexity)
   - Flask secret key
   - Debug mode flags

2. **Application Config** (`config.py`)
   - Timeouts, rate limits
   - Cache settings
   - Logging configuration

3. **Editorial Profiles** (`config/*.yaml`)
   - Publication-specific DNA profiles
   - See `docs/PROFIL_FORMAT.md` for format details

### Required Environment Variables

```bash
# API Keys (required)
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
PERPLEXITY_API_KEY=pplx-...

# Flask (required for web interface)
FLASK_SECRET_KEY=<generated-secure-key>
FLASK_ENV=development|production

# Optional
DEBUG=true|false
```

### Configuration Constants (config.py)

```python
# Cache settings
DEFAULT_CACHE_TTL = 3600          # 1 hour
MEMORY_CACHE_SIZE = 100           # Items in memory
CACHE_SIZE_MB = 500               # Disk cache size

# API timeouts
PERPLEXITY_TIMEOUT = 60
OPENAI_TIMEOUT = 60
ANTHROPIC_TIMEOUT = 90

# Concurrency
MAX_CONCURRENT_REQUESTS = 5
```

---

## API Integration

### Supported AI Providers

| Provider | Usage | Module |
|----------|-------|--------|
| OpenAI | Angle generation, knowledge distillate | `api_clients_optimized.py` |
| Anthropic Claude | Editorial considerations, complex reasoning | `ai_providers_optimized.py` |
| Perplexity | Real-time research, background information | `api_clients_optimized.py` |

### API Client Architecture

```
api_clients_wrapper.py (Abstraction Layer)
├─ Falls back to: api_clients_optimized.py (preferred)
└─ Falls back to: api_clients.py (original)
```

### Key API Functions

```python
# Background research
fetch_topic_information(topic, dev_mode, bypass_cache, detailed)

# Angle generation
generate_angles(emne, topic_info, profile, bypass_cache)

# Knowledge extraction
generate_knowledge_distillate(topic_info, topic, bypass_cache)

# Source suggestions
generate_expert_source_suggestions(angles, topic_info)

# Editorial analysis
generate_editorial_considerations(angles, profile)

# Complete pipeline
process_generation_request(topic, profile)
```

---

## Caching System

### Cache Architecture

**Primary Cache** (`cache_manager.py`):
- TTL-based expiration (default 1 hour)
- Size-limited memory cache (100 items)
- Disk-based persistence

**Enhanced Cache** (`enhanced_cache.py`):
- Semantic similarity matching (NLTK-based)
- Prevents duplicate API calls for similar queries

### Cache Control

| CLI Flag | Effect |
|----------|--------|
| `--bypass-cache` | Force fresh API calls |
| `--clear-cache` | Clear cache before running |

---

## Error Handling & Resilience

### Circuit Breaker Pattern

Implemented in `fault_tolerance.py`:

```python
CircuitBreaker(
    failure_threshold=5,      # Failures before opening
    recovery_timeout=60,      # Seconds before half-open
    half_open_max_calls=1     # Test calls in half-open state
)
```

**States:**
- `CLOSED`: Normal operation
- `OPEN`: Failing, rejecting calls
- `HALF_OPEN`: Testing recovery

### Error Decorators

```python
@safe_execute        # Wrapper with try/except
@retry_with_backoff  # Exponential backoff retry
@retry_with_circuit_breaker  # Circuit breaker + retry
@user_friendly_error # User-readable error messages
```

### Custom Exceptions

Defined in `error_handling.py`:
- `ConfigurationError`: Profile/config issues
- `APIConnectionError`: External API failures
- `ValidationError`: Data validation failures
- `CacheError`: Cache-related issues

---

## Testing Structure

### Test Organization

```
tests/
├── conftest.py          # Shared pytest fixtures
├── unit/                # Isolated unit tests
│   ├── test_angle_processor.py
│   ├── test_api_clients.py
│   ├── test_config_loader.py
│   ├── test_json_parser.py
│   └── test_pdf_generation.py
├── integration/         # Component integration tests
│   └── test_end_to_end.py
├── fixtures/            # Shared test data
└── mocks/               # Mock objects
```

### Key Test Fixtures (conftest.py)

```python
@pytest.fixture
def sample_profile():
    """Returns a valid RedaktionelDNA instance."""

@pytest.fixture
def sample_yaml_path(tmp_path):
    """Creates a temporary valid profile YAML."""

@pytest.fixture
def sample_topic_info():
    """Returns sample background information."""

@pytest.fixture
def sample_angles():
    """Returns sample angle dictionaries."""

@pytest.fixture
def mock_perplexity_response():
    """Returns mocked Perplexity API response."""

@pytest.fixture
def mock_openai_response():
    """Returns mocked OpenAI API response."""
```

### Running Tests

```bash
# All tests
python run_tests.py

# Unit tests only
python run_tests.py --unit

# Integration tests only
python run_tests.py --integration

# With coverage report
python run_tests.py --coverage

# Specific test file
pytest -v tests/unit/test_angle_processor.py

# Specific test function
pytest -v tests/unit/test_angle_processor.py::test_filter_and_rank_angles
```

### Test Markers

```python
@pytest.mark.unit         # Unit test
@pytest.mark.integration  # Integration test
@pytest.mark.slow         # Slow test (skipped by default)
```

---

## Code Style Guidelines

### Formatting Standards

| Tool | Configuration |
|------|---------------|
| Black | 100 character line length |
| isort | Black profile |
| mypy | Python 3.9+ |

### Naming Conventions

| Element | Convention | Example |
|---------|------------|---------|
| Functions | snake_case | `calculate_angle_score()` |
| Variables | snake_case | `topic_info` |
| Classes | PascalCase | `RedaktionelDNA` |
| Constants | ALL_CAPS | `MAX_RETRIES` |
| Modules | snake_case | `angle_processor.py` |

### Import Organization

```python
# 1. Standard library
import os
import sys
from typing import Dict, List, Optional

# 2. Third-party packages
import requests
from pydantic import BaseModel

# 3. Local modules
from models import RedaktionelDNA
from config_loader import load_and_validate_profile
```

### Docstring Format

```python
def calculate_angle_score(
    angle: Dict[str, Any],
    profile: RedaktionelDNA
) -> float:
    """
    Calculate a score for an angle based on profile priorities.

    Args:
        angle: Dictionary containing angle data with 'nyhedskriterier' key
        profile: RedaktionelDNA instance with nyhedsprioritering weights

    Returns:
        Float score between 0.0 and 25.0

    Raises:
        ValueError: If angle is missing required 'nyhedskriterier' key
    """
```

### Error Handling Pattern

```python
from error_handling import safe_execute, user_friendly_error

@safe_execute
@user_friendly_error
def my_function():
    try:
        # Specific operation
        result = perform_operation()
    except SpecificError as e:
        logger.error(f"Operation failed: {e}")
        raise CustomError(f"User-friendly message") from e
    return result
```

---

## Common Development Tasks

### Adding a New Editorial Profile

1. Create YAML file in `config/`:
```yaml
navn: "New Publication"
beskrivelse: "Description of the publication"
kerneprincipper:
  - "Principle 1"
tone_og_stil: "Description of tone and style"
nyhedsprioritering:
  Aktualitet: 5
  Væsentlighed: 4
fokusOmrader:
  - "Focus area 1"
noGoOmrader:
  - "No-go area 1"
```

2. Validate the profile:
```bash
python -c "from config_loader import validate_all_profiles; validate_all_profiles()"
```

### Adding a New API Provider

1. Add API key to `config.py`:
```python
NEW_API_KEY = os.getenv("NEW_API_KEY")
NEW_API_TIMEOUT = 60
```

2. Implement client in `api_clients.py` or `api_clients_optimized.py`:
```python
async def call_new_provider(prompt: str) -> str:
    """Call new AI provider with given prompt."""
    # Implementation
    return response
```

3. Add prompt templates in `prompt_engineering.py` if needed.

### Adding a New Export Format

1. Add formatter in `formatters.py`:
```python
def format_angles_as_xml(
    angles: List[Dict],
    profile_name: str,
    topic: str
) -> str:
    """Format angles as XML."""
    # Implementation
    return xml_content
```

2. Update CLI arguments in `main.py`.

3. Add download route in `app.py` if web support needed.

### Modifying Angle Ranking

Edit `angle_processor.py`:
- `calculate_criteria_score()`: Adjust scoring algorithm
- `filter_and_rank_angles()`: Modify filtering/ranking logic

---

## Debugging Tips

### Enable Debug Mode

```bash
# CLI
python main.py --debug --emne "topic" --profil config/dr_profil.yaml

# Or set environment variable
DEBUG=true python main.py ...
```

### Check API Connectivity

```python
# Quick test
python -c "from api_clients import test_api_connections; test_api_connections()"
```

### View Circuit Breaker Status

```bash
python main.py --show-circuits
```

### Reset Circuit Breakers

```bash
python main.py --reset-circuits
```

### Clear Cache

```bash
python main.py --clear-cache --emne "topic" --profil config/dr_profil.yaml
```

### Common Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| "Profile validation failed" | Invalid YAML format | Check `tone_og_stil` is string, not dict |
| "API timeout" | Slow API response | Increase timeout in `config.py` |
| "Circuit breaker open" | Too many failures | Wait for recovery or `--reset-circuits` |
| "Cache miss" | Expired or cleared | Normal behavior, will fetch fresh data |
| "Rate limit exceeded" | Too many API calls | Wait or reduce request frequency |

### Log Files

- Application log: `vinkeljernet.log`
- Location configured in `config.py`

### Profile Validation

```bash
# Validate single profile
python -c "
from config_loader import load_and_validate_profile
profile = load_and_validate_profile('config/dr_profil.yaml')
print(f'Loaded: {profile.navn}')
"

# Validate all profiles
python -c "
from config_loader import validate_all_profiles
validate_all_profiles()
print('All profiles valid')
"
```

---

## Security Considerations

### YAML Security

All YAML loading uses `secure_yaml.py`:
- No Python object instantiation
- Only safe scalar types allowed
- Protection against pickle gadgets

### Input Sanitization

`security.py` provides:
- `sanitize_input()`: HTML/script injection prevention
- `validate_url()`: URL validation
- `secure_filename()`: Safe filename generation

### Flask Security (app.py)

- CSRF protection enabled
- Secure session cookies (HTTPOnly, Secure, SameSite)
- Rate limiting (30 requests/minute default)
- Security headers (X-Content-Type-Options, X-Frame-Options)

---

## Performance Optimization

### Async Processing

- Event loop management via `api_clients_wrapper.ensure_event_loop()`
- Concurrent API calls with `asyncio.gather()`
- Non-blocking I/O for web requests

### Caching Strategy

1. Check in-memory cache (fastest)
2. Check disk cache if memory miss
3. Call API if cache miss
4. Store result in both caches

### Batch Processing

Where possible, multiple operations are batched:
- Parallel source generation for multiple angles
- Concurrent API calls for independent requests

---

*Last updated: 2025-11-25*
