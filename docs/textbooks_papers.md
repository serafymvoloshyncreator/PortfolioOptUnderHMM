# Top 10 Textbooks & Papers, nach Wichtigkeit sortiert

1. **Cappé, O., Moulines, E., Rydén, T. (2005). *Inference in Hidden Markov
   Models*. Springer.**
   Hauptreferenz für Level 1. Mathematisch streng, deckt Filterung, Glättung,
   Baum-Welch und Asymptotik ab. Kap. 1–3 und 10 sind der Kern für dieses
   Projekt.

2. **Rabiner, L. R. (1989). "A Tutorial on Hidden Markov Models and Selected
   Applications in Speech Recognition." *Proceedings of the IEEE*, 77(2).**
   Der klassische, sehr zugängliche Überblicksartikel. Beste Einstiegsquelle
   für Forward/Backward/Viterbi/Baum-Welch mit konkreten Formeln — Notation
   hier eng an Rabiner angelehnt.

3. **Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*.
   Springer, Kap. 9 & 13.**
   Kap. 9 (EM allgemein) liefert die Jensen-Ungleichung/ELBO-Sicht auf
   Baum-Welch; Kap. 13 behandelt HMMs direkt aus ML-Perspektive, gute
   Ergänzung zu Cappé/Moulines/Rydén.

4. **Markowitz, H. (1952). "Portfolio Selection." *Journal of Finance*, 7(1).**
   Historischer Ausgangspunkt für Level 2 — die unbedingte
   Mean-Variance-Optimierung, die als Benchmark in `backtest/benchmarks.py`
   dient.

5. **Ang, A., Bekaert, G. (2002). "International Asset Allocation with
   Regime Shifts." *Review of Financial Studies*, 15(4).**
   Zentrale Referenz für Regime-Switching in der Portfoliooptimierung; Vorbild
   für die Definition der Regime-Zustände über einen breiten Index.

6. **Campbell, J. Y., Viceira, L. M. (2002). *Strategic Asset Allocation*.
   Oxford University Press.**
   Breiterer Kontext zur intertemporalen Portfoliowahl, nützlich für Level 2
   und als Brücke zu Level 3 (dynamische/kontinuierliche Modelle).

7. **Elliott, R. J., Aggoun, L., Moore, J. B. (1995). *Hidden Markov Models:
   Estimation and Control*. Springer.**
   Verbindet HMM-Filterung explizit mit Kontrolltheorie — relevant für den
   Übergang von Level 2 zu Level 3.

8. **Dempster, A. P., Laird, N. M., Rubin, D. B. (1977). "Maximum Likelihood
   from Incomplete Data via the EM Algorithm." *JRSS B*, 39(1).**
   Originalarbeit zum EM-Algorithmus; für das Verständnis, warum Baum-Welch
   ein Spezialfall ist.

9. **Sass, J., Haussmann, U. G. (2004). "Optimizing the Terminal Wealth under
   Partial Information: The Drift Process as a Continuous Time Markov
   Chain." *Finance and Stochastics*, 8(4).**
   Arbeit aus dem Forschungsgebiet von Prof. Saß selbst — zeigt die
   kontinuierliche Zeit-Variante des hier diskreten Ansatzes; wichtig für den
   Level-3-Ausblick und ein natürlicher Gesprächseinstieg.

10. **Hamilton, J. D. (1989). "A New Approach to the Economic Analysis of
    Nonstationary Time Series and the Business Cycle." *Econometrica*, 57(2).**
    Die Originalarbeit zu Markov-Switching-Modellen in der Ökonometrie —
    historischer Hintergrund zu Ang & Bekaert.

**Nicht in der Top-10, aber im Code referenziert:** Cappé/Godsill/Moulines
(2007), "An Overview of Existing Methods and Recent Advances in Sequential
Monte Carlo" (*Proc. IEEE*, 95(5)) — guter Survey zum Filtering/Smoothing-
Unterschied allgemein, über HMMs hinaus (Kalman-Filter, Partikelfilter).
