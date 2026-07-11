"""Project-wide constants and default configuration.

Kept as plain module-level values (not a config file format) since the
project is a single-user research codebase at this stage, not a deployed
service -- notebooks and tests import these directly.
"""

from __future__ import annotations

# --- HMM ---
DEFAULT_N_STATES = 2  # calm / volatile regime; compare against 3 (adds a crisis regime) via BIC
N_STATES_CANDIDATES = (2, 3, 4)
BAUM_WELCH_N_RESTARTS = 5
BAUM_WELCH_MAX_ITER = 200
BAUM_WELCH_TOL = 1e-6

# --- Data ---
# One broad market index used to *define* the regimes (Ang & Bekaert style);
# conditional means/covariances for the full asset universe are then
# estimated per-regime across all of RISKY_ASSETS. Weekly log-returns,
# long enough history to span both 2008 and 2020.
REGIME_INDEX_TICKER = "^GSPC"
ASSET_UNIVERSE = ["^GSPC", "AGG", "GLD", "EFA"]  # equities, bonds, gold, intl equities
DATA_FREQUENCY = "1wk"
HISTORY_START = "2005-01-01"

# --- Filtering ---
# Compromise between statistical realism and compute: full Baum-Welch
# refit every REFIT_FREQUENCY steps, forward-only filtering with frozen
# parameters in between. Explicitly a modeling simplification to discuss.
REFIT_FREQUENCY_WEEKS = 13  # ~ quarterly

# --- Portfolio ---
RISK_FREE_RATE = 0.0
SHORT_SELLING_ALLOWED = False
