# Dependency Graph

Welches Thema setzt welches voraus. Pfeil = "wird benötigt für".

```
Wahrscheinlichkeitsauffrischung (1.1)
        |
        v
   Markov-Ketten (1.2) ----------------------------+
        |                                          |
        v                                          |
Hidden Markov Models: Definition (1.3)              |
        |                                          |
        v                                          |
Bayes'sche Filterung, allgemein (1.4)                |
        |                                          |
        +--------------------+                     |
        v                    v                     |
 Forward-Algo (1.5)   [benötigt Log-Space/Skalierung]
        |                                          |
        v                                          |
 Backward-Algo (1.6)                                |
        |                                          |
        v                                          |
 Forward-Backward: gamma, xi (1.7)                   |
        |                    |                     |
        v                    v                     |
  Viterbi (1.8)        EM allgemein (1.10) <---------+
        |                    |
        |                    v
        |            Baum-Welch (1.9)
        |                    |
        +---------+----------+
                  v
     hmm/ Modul vollständig validiert (Synthetik + hmmlearn)
                  |
                  v
      Markowitz-Theorie (2.1)   Regime-Switching-Literatur (2.2)
                  \                    /
                   v                  v
         Filterung -> Portfolioentscheidung (2.3)
                       |
                       v
         Moment-Mixing / Weight-Mixing (2.4)
                       |
                       v
         Look-ahead-Bias verstehen (2.5)
                       |
                       v
              Fachpraktikum: Backtest, echte Daten
                       |
                       v
        Level 3 (nur Überblick, keine Herleitung):
        Risk-Sensitive Control -> Dynamic Programming
              -> HJB unter partieller Information
              -> Distributionally Robust Optimization
                       |
                       v
                 Bachelorarbeit
```

**Kritischer Pfad zur Vorbereitung auf das Gespräch mit Prof. Saß (13.07.):**
1.1 → 1.2 → 1.3 → 1.4 → 1.5 → 1.6 → 1.7 → 1.9 (Baum-Welch), mit 1.8 (Viterbi)
parallel dazu für die Interpretation. Das ist genau das, was `hmm/` bereits
implementiert und in `tests/` validiert — siehe `math_checklist.md` für den
Abgleich "verstanden vs. nur implementiert".
