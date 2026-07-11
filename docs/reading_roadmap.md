# Reading Roadmap — Filter-Based Portfolio Optimization under Hidden Markov Models

Drei Ebenen, wie in der Selbststudium-Vorbereitung festgelegt. Ziel ist **nicht**,
die Projektidee selbst zu entwerfen, sondern das mathematische Fundament zu legen,
bevor das eigentliche Fachpraktikum beginnt.

## Level 1 — Hidden Markov Models & Bayes'sche Filterung (Kern, ~3 Wochen)

| # | Thema | Quelle (primär) | Ergänzend |
|---|---|---|---|
| 1.1 | Wahrscheinlichkeitsauffrischung: bedingte Erwartung, Bayes-Theorem, Exponentialfamilien | Cappé/Moulines/Rydén (CMR) Kap. 1–2 | Bishop Kap. 2, 8.1–8.2 |
| 1.2 | Markov-Ketten: Übergangsmatrizen, stationäre Verteilung, Ergodizität | CMR Kap. 2 | — |
| 1.3 | Hidden Markov Models: Definition, Gaußsche Emissionen, Identifizierbarkeit (Label-Switching) | CMR Kap. 2–3; Rabiner (1989), Sec. I–II | Bishop Kap. 13.1–13.2 |
| 1.4 | Bayes'sche Filterung allgemein (Filtering vs. Smoothing vs. Prediction) | CMR Kap. 3 | Cappé/Godsill/Moulines (2007) Survey, Sec. I–II |
| 1.5 | Forward-Algorithmus (α-Rekursion), Skalierung/Log-Space | Rabiner Sec. III.A; CMR Kap. 3.2 | — |
| 1.6 | Backward-Algorithmus (β-Rekursion) | Rabiner Sec. III.B | — |
| 1.7 | Forward-Backward: γ, ξ, Glättung | Rabiner Sec. III.B; CMR Kap. 3.2 | Bishop Kap. 13.2.2–13.2.3 |
| 1.8 | Viterbi-Algorithmus (MAP-Pfaddekodierung) | Rabiner Sec. III.C | Bishop Kap. 13.2.5 |
| 1.9 | Baum-Welch (EM für HMMs): E-Schritt, M-Schritt, Konvergenz | Rabiner Sec. III.C; CMR Kap. 10 | Bishop Kap. 13.2.1, 9.4 (EM allgemein) |
| 1.10 | EM als allgemeines Prinzip (Jensen-Ungleichung, ELBO) | Bishop Kap. 9.3–9.4 | Dempster/Laird/Rubin (1977) |

**Implementiert & getestet in diesem Projekt:** `regimeopt/hmm/*` — siehe
`notebooks/01_synthetic_validation.ipynb` für die numerische Validierung
gegen bekannte Ground-Truth-Parameter und gegen `hmmlearn`.

## Level 2 — Portfoliooptimierung unter Hidden Markov Models (~1.5 Wochen)

| # | Thema | Quelle (primär) | Ergänzend |
|---|---|---|---|
| 2.1 | Klassische Markowitz-Theorie: Effizienzlinie, Tangentialportfolio | Markowitz (1952) | Campbell & Viceira (2002), Kap. 1–2 |
| 2.2 | Markt-Regime und Regime-Switching-Modelle | Ang & Bekaert (2002) | Hamilton (1989) |
| 2.3 | Von der Filterung zur Entscheidung: πₜ als Input für Portfoliogewichte | eigene Synthese (siehe unten) | Sass & Haussmann (2004) |
| 2.4 | Moment-Mixing vs. Weight-Mixing bei partieller Information | eigene Formulierung, `regimeopt/portfolio/regime_aware.py` | Rieder & Bäuerle (2005) |
| 2.5 | Look-ahead Bias: warum gefilterte, nicht geglättete Wahrscheinlichkeiten | Elliott, Aggoun & Moore (1995), Kap. 1 | — |

**Implementiert (Interface + Kernlogik):** `regimeopt/filtering/regime_detector.py`,
`regimeopt/portfolio/*`. **Noch offen** (bewusst Fachpraktikum-Inhalt, nicht
Vorbereitung): vollständiger `backtest/engine.py`, empirische Auswertung auf
echten Marktdaten.

## Level 3 — Ausblick, nur Überblick (~2–3 Tage)

Siehe `docs/future_extensions.md`. Keine Herleitungen, nur Verständnis der
Begriffe und der Verbindung zur Bachelorarbeit:

- Risk-Sensitive Portfolio Optimization
- Stochastic Control / Dynamic Programming
- HJB-Gleichungen unter partieller Information
- Distributionally Robust Optimization

## Wie die Level sich zum Code verhalten

| Ebene | Theorie | Code | Daten |
|---|---|---|---|
| Level 1 | HMM + Filterung | `hmm/*`, `tests/*` | nur Synthetik |
| Level 2 | Portfolio unter HMM | `filtering/`, `portfolio/`, `backtest/` | reale Renditen |
| Level 3 | Ausblick | `docs/future_extensions.md` (Text, kein Code) | — |
