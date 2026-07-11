# 4–6-Wochen-Plan (Stand: 11.07.2026, Treffen mit Prof. Saß am 13.07.2026)

Realistischer Zeitplan. Das Treffen am 13.07. fällt mitten in Woche 1 — dafür
ist **nicht** alles fertig nötig, sondern: HMM-Schicht verstanden, entworfen
und auf Synthetik validiert (siehe unten, "Stand zum 13.07.").

## Woche 1 (bis 13.07.) — Level 1, Kern
- Wahrscheinlichkeitsauffrischung, Markov-Ketten, HMM-Definition (1.1–1.3)
- Bayes'sche Filterung, Forward/Backward-Algorithmus in Log-Space (1.4–1.7)
- Viterbi (1.8)
- `regimeopt/hmm/*` implementiert: `numerics.py`, `model.py`,
  `forward_backward.py`, `viterbi.py`, `baum_welch.py`
- Tests: Brute-Force-Abgleich (kleine T, K per Enumeration), Kreuzvalidierung
  gegen `hmmlearn`, Parameterrückgewinnung auf Synthetik

**Stand zum 13.07.:** hmm/-Schicht spezifiziert, implementiert und getestet.
Das ist der im Vorbereitungsplan als realistisch markierte Meilenstein.

## Woche 2 — Level 1 Vertiefung + Level 2 Start
- Baum-Welch/EM: Konvergenztheorie, Jensen-Ungleichung, ELBO (1.9–1.10)
- Eigene Herleitung der M-Schritt-Formeln von Hand (nicht nur Code)
- Markowitz-Theorie auffrischen (2.1)
- Regime-Switching-Literatur: Ang & Bekaert (2002) lesen (2.2)

## Woche 3 — Level 2
- Filterung → Portfolioentscheidung: mathematische Formulierung (2.3)
- Moment-Mixing vs. Weight-Mixing herleiten und vergleichen (2.4)
- Look-ahead-Bias explizit durchdenken (2.5)
- `regimeopt/portfolio/*`, `regimeopt/filtering/*` fertigstellen und testen

## Woche 4 — Reale Daten
- `data/loader.py` mit echten Kursdaten (yfinance) befüllen
- Erste explorative Analyse: passen die gefilterten Regime-Wahrscheinlichkeiten
  zu bekannten Krisenzeiten (2008, 2020)?
- BIC/AIC-Vergleich für K = 2 vs. K = 3 Zustände

## Woche 5 — Backtest
- `backtest/engine.py`: Walk-Forward-Schleife implementieren
- `backtest/metrics.py`, `backtest/benchmarks.py`
- Erste Backtest-Läufe, Vergleich regime-aware vs. statischer Markowitz

## Woche 6 — Level 3 Überblick + Abschlussgespräch vorbereiten
- Risk-Sensitive Control, HJB, DRO: nur lesen, keine Herleitung (`future_extensions.md`)
- Ergebnisse zusammenfassen, offene Fragen für Prof. Saß formulieren
- Entscheidung: welche konkrete Modellvariante wird das eigentliche
  Fachpraktikum-Thema
