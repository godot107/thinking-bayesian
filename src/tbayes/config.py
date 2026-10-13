"""Single source of truth for paths and sampler defaults."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PRIVATE = DATA / "private"      # personal data (job applications, strategy returns); never committed
REPORTS = ROOT / "reports"

SEED = 42

# NUTS defaults for real runs. Tests pass smaller values.
WARMUP = 1000
SAMPLES = 1000
CHAINS = 4
TARGET_ACCEPT = 0.9

# Convergence gate (McElreath ch.9; Martin et al. ch.2): don't read a posterior that fails it.
MAX_RHAT = 1.01
MIN_ESS = 400

# Retail panel shared with kaggle-projects/retail-pricing (Suddharshan, Kaggle). Download:
#   kaggle datasets download -d suddharshan/retail-price-optimization -p data/raw --unzip
RETAIL_CSV_CANDIDATES = [
    DATA / "raw" / "retail_price.csv",
    ROOT.parent / "kaggle-projects" / "retail-pricing" / "data" / "raw" / "retail_price.csv",
]
COST_FRAC = 0.6   # unit cost as a share of the product's median price (same assumption as retail-pricing)
