# Contributing to Hindi Triple Extraction — GSoC 2026

Thank you for your interest in contributing! This project is a GSoC 2026 warm-up for the DBpedia Hindi Chapter.

---

## Table of Contents

- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [How to Contribute](#how-to-contribute)
- [Code Style](#code-style)
- [Running Tests](#running-tests)
- [Reporting Issues](#reporting-issues)

---

## Getting Started

```bash
git clone https://github.com/singhhnitin/hindi-triple-extraction-gsoc2026
cd hindi-triple-extraction-gsoc2026
pip install -r requirements.txt
```

Make sure you have Python 3.9+ and a GPU-enabled environment (Google Colab T4 works fine) for running Gemma-3 inference.

---

## Project Structure

```
├── src/                  # Core Python modules
├── notebooks/            # Step-by-step experiment notebooks
├── data/                 # Hindi BenchIE test sentences + gold annotations
├── results/              # Evaluation outputs (JSON)
├── tests/                # Unit tests
└── .github/workflows/    # CI pipeline
```

---

## How to Contribute

1. **Fork** the repository
2. **Create a branch** for your change:
   ```bash
   git checkout -b fix/predicate-alignment
   ```
3. **Make your changes** with clear, commented code
4. **Run tests** before pushing:
   ```bash
   pytest tests/
   ```
5. **Open a Pull Request** with a clear description of what you changed and why

### Good First Issues

- Adding more Hindi BenchIE test sentences to `data/test_sentences.json`
- Extending the DBpedia property list in the ontology aligner
- Improving confidence threshold calibration
- Adding support for additional Indic languages

---

## Code Style

- Follow **PEP 8** for all Python files
- Add **docstrings** to every function (NumPy style preferred)
- Use **type hints** wherever possible
- Keep functions focused — one responsibility per function

Example:

```python
def align_predicate(predicate: str, threshold: float = 0.5) -> dict:
    """
    Align a raw extracted predicate to a DBpedia ontology property.

    Parameters
    ----------
    predicate : str
        Raw predicate string extracted by the model (Hindi or English).
    threshold : float
        Cosine similarity threshold below which the triple is flagged for HITL.

    Returns
    -------
    dict
        Keys: 'dbo_property', 'confidence', 'needs_review'
    """
```

---

## Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage report
pytest tests/ --cov=src --cov-report=term-missing
```

Tests live in `tests/` and mirror the structure of `src/`. If you add a new function to `src/ontology_aligner.py`, add a corresponding test in `tests/test_ontology_aligner.py`.

---

## Reporting Issues

Please use GitHub Issues to report bugs or suggest improvements. When filing a bug report, include:

- Python version and OS
- GPU / hardware info (e.g., Colab T4, local RTX 3080)
- The full error traceback
- The input sentence that caused the issue

---

## Contact

**Nitin Singh** — nitinsingh3323@gmail.com  
GSoC 2026 Applicant | DBpedia Association — Hindi Chapter
