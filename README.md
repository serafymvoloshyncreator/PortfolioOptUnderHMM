# RegimeOpt

Filter-based portfolio optimization under Hidden Markov Models — Vorbereitung
und erste Implementierung für das Fachpraktikum bei Prof. Dr. Jörn Saß
(Lehrstuhl Finanzmathematik, RPTU Kaiserslautern).

## Idee

Zwei Dinge, sauber getrennt:

1. **Schätzen** verborgener Marktregime aus historischen Renditen via HMM und
   Bayes'scher Filterung.
2. **Nutzen** genau der *gefilterten* (nicht geglätteten) Regime-Wahrscheinlichkeiten
   als Input für die Portfoliokonstruktion, mit Backtest gegen klassisches
   Markowitz.

Der Unterschied zwischen Filtering und Smoothing ist hier keine
Implementierungsdetail, sondern Teil der Architektur:

- `P(X_t | Y_1:t)` — was zum Zeitpunkt t tatsächlich bekannt ist, und worauf
  eine Portfolioentscheidung basieren darf.
- `P(X_t | Y_1:T)` — Wissen über die gesamte Stichprobe, geeignet nur zur
  Parameterschätzung (Baum-Welch) und Rückblick-Analyse.

Eine Portfolioentscheidung, die auf geglätteten Wahrscheinlichkeiten beruht,
ist ein klassischer Look-Ahead-Bias. Deshalb leben diese beiden Objekte in
verschiedenen Modulen (`hmm/forward_backward.py` liefert beide als getrennte
Funktionen; `filtering/regime_detector.py` gibt ausschließlich die gefilterte
Variante nach außen).

## Projektstruktur

```
regimeopt/
├── config.py               # Konstanten, keine Magic Numbers verstreut im Code
├── data/loader.py           # yfinance -> wöchentliche Log-Renditen
├── hmm/                      # Kern: Level 1 der Vorbereitung, vollständig getestet
│   ├── model.py               # GaussianHMM-Parametercontainer
│   ├── numerics.py             # log-sum-exp, numerisch stabile Log-Raum-Arithmetik
│   ├── forward_backward.py     # Forward/Backward, filtering vs. smoothing
│   ├── viterbi.py               # MAP-Pfaddekodierung
│   └── baum_welch.py            # EM-Parameterschätzung
├── filtering/regime_detector.py  # kausale Walk-Forward-Filterung (einzige Quelle für Portfolio-Input)
├── portfolio/                # Level 2: Markowitz-Benchmark + regime-aware Varianten
│   ├── mean_variance.py         # unbedingtes Markowitz (Benchmark)
│   ├── regime_aware.py           # Moment-Mixing / Weight-Mixing
│   └── constraints.py
├── backtest/                 # Interfaces entworfen, Implementierung ist Fachpraktikum-Inhalt
│   ├── engine.py
│   ├── metrics.py               # Sharpe, Sortino, Max Drawdown, Turnover — implementiert
│   └── benchmarks.py
└── viz/plots.py

tests/            # Brute-Force-Enumeration, Kreuzvalidierung gegen hmmlearn, Synthetik-Recovery
notebooks/        # 01_synthetic_validation.ipynb ist die validierte Referenz
docs/             # Lese-Roadmap, Dependency-Graph, Zeitplan, Checkliste, Ausblick (Level 3)
```

## Stand

Die `hmm/`-Schicht ist implementiert und validiert:

- Brute-Force-Abgleich (kleine T, K per direkter Enumeration aller Zustandspfade)
- Kreuzvalidierung gegen `hmmlearn` (unabhängige Referenzimplementierung)
- Parameterrückgewinnung auf synthetischen Daten mit bekannter Ground Truth
- monotone Log-Likelihood über EM-Iterationen als Implementierungs-Korrektheitscheck

Siehe `notebooks/01_synthetic_validation.ipynb` für die durchgeführte
Validierung und `docs/math_checklist.md` für den Abgleich mit dem, was für das
Gespräch mit Prof. Saß am 13.07.2026 vorbereitet sein sollte.

`filtering/`, `portfolio/mean_variance.py`, `portfolio/constraints.py` und
`portfolio/regime_aware.py` sind implementiert. `backtest/engine.py` und
`backtest/benchmarks.py` sind als Interface entworfen, aber bewusst nicht
vollständig implementiert — das ist Inhalt des eigentlichen Fachpraktikums,
nicht der Vorbereitung.

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -e .
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pytest -q
```

## Dokumente

- [`docs/reading_roadmap.md`](docs/reading_roadmap.md) — dreistufiger Lehrplan
- [`docs/dependency_graph.md`](docs/dependency_graph.md) — Themen-Abhängigkeiten
- [`docs/study_schedule.md`](docs/study_schedule.md) — 4–6-Wochen-Plan
- [`docs/textbooks_papers.md`](docs/textbooks_papers.md) — Top-10-Literatur
- [`docs/math_checklist.md`](docs/math_checklist.md) — Checkliste vor dem Gespräch
- [`docs/future_extensions.md`](docs/future_extensions.md) — Level 3, Brücke zur Bachelorarbeit
