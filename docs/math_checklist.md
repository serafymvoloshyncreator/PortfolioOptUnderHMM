# Checkliste: mathematische Fähigkeiten vor dem Gespräch mit Prof. Saß

Ziel-Aussage, die am Ende erreichbar sein soll:

> "Ich habe Hidden Markov Models, die Filteralgorithmen (Forward, Backward,
> Baum-Welch) studiert, verstanden, wie aus beobachteten Renditen verborgene
> Marktregime geschätzt werden, und nachvollzogen, wie diese Wahrscheinlichkeiten
> für die Portfoliowahl genutzt werden. Jetzt würde ich gern besprechen, welches
> konkrete Modell sich für das Fachpraktikum eignet."

## Level 1 — muss sitzen (von Hand erklärbar, nicht nur Code)

- [ ] Definition einer Markov-Kette und der Übergangsmatrix hinschreiben können
- [ ] HMM formal definieren: Zustandsraum, Übergangsmatrix, Emissionsdichte,
      Unabhängigkeitsannahme (Y_t ⊥ Y_{1:t-1} | X_t)
- [ ] Unterschied Filtering P(X_t|Y_1:t) vs. Smoothing P(X_t|Y_1:T) vs.
      Prediction P(X_{t+1}|Y_1:t) in eigenen Worten erklären
- [ ] Forward-Rekursion α_t(k) herleiten (nicht nur zitieren)
- [ ] Backward-Rekursion β_t(k) herleiten
- [ ] Erklären, warum Skalierung/Log-Space numerisch notwendig ist
      (Unterlauf bei langen Zeitreihen)
- [ ] γ_t(k) und ξ_t(i,j) aus α, β herleiten
- [ ] Viterbi-Rekursion (δ, ψ) und den Unterschied zu Forward-Backward erklären
      (MAP-Pfad vs. Marginalverteilungen)
- [ ] EM-Prinzip: Jensen-Ungleichung, warum Log-Likelihood monoton wächst
- [ ] Baum-Welch M-Schritt-Formeln für π₀, A, μ_k, Σ_k herleiten
- [ ] Label-Switching-Problem erklären können

## Level 2 — Grundverständnis reicht, aber Formeln parat haben

- [ ] Markowitz mean-variance Optimierungsproblem formal aufschreiben
- [ ] Warum Regime-Switching-Modelle die i.i.d.-Annahme klassischer
      Portfoliotheorie verletzen
- [ ] Moment-Mixing-Formel für μ_mix, Σ_mix herleiten und erklären, warum der
      Between-Regime-Term (μ_k − μ_mix)(μ_k − μ_mix)' *nicht* weggelassen
      werden darf
- [ ] Weight-Mixing als Alternative erklären und den konzeptionellen
      Unterschied zu Moment-Mixing benennen
- [ ] Look-ahead-Bias an einem konkreten Beispiel erklären können (warum
      geglättete statt gefilterte Wahrscheinlichkeiten ein Fehler wären)

## Level 3 — nur Wiedererkennen, keine Herleitung

- [ ] Begriff "Risk-Sensitive Control" einordnen können
- [ ] Begriff "Hamilton-Jacobi-Bellman-Gleichung" einordnen und wissen, wofür
      sie steht (Wertfunktion, dynamische Programmierung in stetiger Zeit)
- [ ] Wissen, dass "partielle Information" in stetiger Zeit über den
      Innovationsprozess/Kalman-Bucy-Filter behandelt wird (Analogon zum
      diskreten Forward-Algorithmus)
- [ ] Begriff "Distributionally Robust Optimization" einordnen können
      (Optimierung gegen das schlechteste Modell in einer Unsicherheitsmenge)

## Code-seitig (bereits erledigt, als Nachweis von Verständnis)

- [x] `hmm/forward_backward.py`, `hmm/viterbi.py`, `hmm/baum_welch.py`
      unabhängig von jeder Bibliothek implementiert
- [x] Korrektheit durch Brute-Force-Enumeration auf kleinen Beispielen
      nachgewiesen (nicht nur "läuft ohne Fehler")
- [x] Kreuzvalidierung gegen `hmmlearn` (unabhängige Referenzimplementierung)
- [x] Parameterrückgewinnung auf synthetischen Daten mit bekannter
      Ground Truth getestet
- [x] Filtering und Smoothing architektonisch getrennt (verschiedene Module/
      Funktionen), nicht nur als Kommentar erwähnt
