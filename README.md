# scarf-newton-fu
PyTorch/NumPy benchmark for SCARF-Newton-FU federated unlearning on financial fraud data
# SCARF-Newton-FU

Reference PyTorch/NumPy benchmark for **SCARF-Newton-FU**: decoupled self-supervised tabular embeddings (**Median-FedSCARF**) paired with SecAgg-compatible warm-started Gauss-Newton federated unlearning.

## Repository Layout
- `run_benchmark.py`: End-to-end 5-seed (`42–46`) `float64` benchmark on leakage-free **IEEE-CIS Fraud Detection** and **European Credit Card Fraud**, including online filter diagnostic ablations and recovery trajectory plots.
- `requirements.txt`: Minimal Python dependencies.

## 5-Line Quickstart
```bash
git clone https://github.com<YOUR_GITHUB_USERNAME>/scarf-newton-fu.git
cd scarf-newton-fu
pip install -r requirements.txt
export KAGGLE_USERNAME="your_kaggle_username" KAGGLE_KEY="your_kaggle_api_key"
python run_benchmark.py
