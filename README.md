# A-GRC: Active Geometric Risk Control for GUI Agent Grounding

Official core implementation of **A-GRC (Active Geometric Risk Control)**, a training-free, calibration-free, black-box framework for trustworthy and budget-aware GUI agent grounding.

A-GRC treats a frozen Vision-Language Model (VLM) as a pure image-to-coordinate oracle and wraps it in a closed-loop controller combining:

- **Complementary Visual Probes**: Spatial-equivariance off-center cropping (`MOVE`) and counterfactual local erasure (`ERASE`) to verify local visual support and recover from misleading spatial priors.
- **Non-Compensatory Risk Aggregation**: Noisy-OR fusion of spatial-equivariance and counterfactual-dependency violations into an ordinal risk score $\mathcal{L}^* \in [0, 1]$.
- **Global Lagrangian Control**: A single-parameter risk-budget objective ($\lambda$) coordinating early stopping (`STOP`), coarse-to-fine refinement (`MOVE`), budget-reserved exploration (`ERASE -> MOVE`), and comparative adjudication (`COMPARE`).

## Repository Structure

```text
A-GRC/
├── agrc/
│   ├── __init__.py        # Public API exports
│   ├── budget.py          # Visual-token and uniform per-call budget accounting
│   ├── controller.py      # Hypothesis bank, Noisy-OR risk, and Lagrangian controller
│   ├── interventions.py   # MOVE cropping, ERASE neutralization, and COMPARE views
│   └── vlm.py             # Black-box VLM interface, prompts, and OpenAI-compatible client
├── demo.py                # Single-image CLI and offline mock demonstration
├── requirements.txt       # Minimal Python dependencies
└── LICENSE                # MIT License
```

## Installation

Python 3.9+ is recommended. Only `numpy` and `Pillow` are required (HTTP requests use the Python standard library):

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Offline Mock Demo (No API Key Required)

Run a quick dry-run on a synthetic screenshot illustrating both single-step early stopping and active `ERASE -> MOVE` recovery:

```bash
python demo.py --mock
```

### 2. Run with an OpenAI-Compatible VLM Endpoint

Configure your endpoint through environment variables:

```bash
export AGRC_API_KEY="your_api_key"
export AGRC_BASE_URL="https://your-endpoint/v1"
export AGRC_MODEL="your-vlm-model"
```

Run single-image grounding from the command line:

```bash
python demo.py \
  --image screenshot.png \
  --instruction "Select the hand tool" \
  --save-vis grounded.png
```

For capped-token or uniform per-call budgets (e.g., 5 calls), pass `--uniform-calls --budget 5`.

### 3. Minimal Python Usage

```python
from PIL import Image
from agrc import OpenAICompatibleVLM, run_agrc

image = Image.open("screenshot.png")
vlm = OpenAICompatibleVLM()  # Reads AGRC_API_KEY, AGRC_BASE_URL, AGRC_MODEL

result = run_agrc(image, "Hide the icing layer.", vlm, budget_multiplier=3.0)
print(result.point, result.risk_score, result.actions)
```

## Key Parameters

All defaults in `AGRCConfig` match the paper:

| Parameter | Default | Role |
| :--- | :--- | :--- |
| `move_scales` | `(0.60, 0.45, 0.35)` | Coarse-to-fine `MOVE` crop scale schedule |
| `margin` | `0.50` | Symmetric off-center crop margin |
| `erase_radius` | `0.045` | Half-width of the local `ERASE` patch and escape radius |
| `explore_scale` | `0.45` | Pre-reserved `MOVE` scale after an `ERASE` escape |
| `eta` | `0.34` | Expected escape yield of `ERASE -> MOVE` |
| `lam` | `0.075` | Single Lagrangian risk-budget trade-off parameter |
| `max_steps` | `5` | Maximum outer controller steps |

## License

This project is licensed under the [MIT License](LICENSE).
