# synth911gen

A Python project to create synthetic 911 calls lists.

## Requirements

- Python 3.9 or higher (Python 3.12 recommended)
- [uv](https://github.com/astral-sh/uv) for package management

## Setup Instructions

### 1. Install Python 3.12

If you don't have Python 3.12 installed, you can install it:

**On macOS (using Homebrew):**
```bash
brew install python@3.12
```

**On Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev
```

**On Windows:**
Download and install from [python.org](https://www.python.org/downloads/)

### 2. Install uv

```bash
# Using pip
pip install uv

# Or using pipx (recommended)
pipx install uv
```

### 3. Clone and Set Up the Project

```bash
# Clone your repository (or create directory if not using git yet)
mkdir -p my_project
cd my_project

# Copy all the project files into this directory

# Create a virtual environment and install dependencies using uv
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -e ".[dev]"
```

### 4. Run the Project

```bash
# Run directly
python -m my_project.main

# Or using the installed script
my-project
```

### 5. Run Tests

```bash
pytest
```

## Project Structure

```
my_project/
├── pyproject.toml       # Project configuration
├── .gitignore           # Git ignore file
├── .python-version      # Python version specification
├── README.md            # This file
├── src/                 # Source code
│   └── my_project/      # Main package
│       ├── __init__.py  # Package initialization
│       └── main.py      # Main application code
├── tests/               # Test directory
│   └── test_basic.py    # Basic tests
├── data/                # Data directory (gitignored)
└── docs/                # Documentation
```

## Development Workflow

1. Ensure you're in the virtual environment
2. Make changes to the code
3. Run `ruff check .` to lint your code
4. Run `ruff format .` to format your code
5. Run `pytest` to run tests
6. Commit your changes

## Key Components

- **uv**: Fast Python package installer and resolver
- **ruff**: Fast Python linter and formatter
- **fireducks**: Firebase wrapper
- **PyInquirer**: Interactive command-line interfaces
- **faker**: Fake data generation
- **numpy**: Scientific computing library
