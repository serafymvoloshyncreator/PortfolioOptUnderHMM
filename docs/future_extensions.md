# Future Extensions (Level 3 — Überblick, keine Herleitung)

Dieses Dokument beschreibt bewusst nur *Text*, keinen Code. Es markiert, wohin
sich das Fachpraktikum natürlich zu einer Bachelorarbeit weiterentwickeln
lässt — ohne diese Richtungen jetzt schon zu bearbeiten.

## Von πₜ zum stetigen Zeitproblem

Der Kern dieses Projekts ist πₜ = P(Xₜ = k | Y₁:ₜ), die gefilterte
Regime-Wahrscheinlichkeit zum diskreten Zeitpunkt t. In stetiger Zeit ist das
Analogon eine bedingte Verteilung π_t, die einer eigenen stochastischen
Differentialgleichung genügt (Zakai-/Kushner-Stratonovich-Gleichung), erzeugt
durch den Innovationsprozess — das kontinuierliche Gegenstück zum
Forward-Algorithmus. Der Kalman-Bucy-Filter ist der Spezialfall bei linear-
Gaußscher Dynamik; bei einer verborgenen Markov-Kette als Drift-Prozess (wie
in Sass & Haussmann, 2004) bleibt π_t endlichdimensional, was die Analyse
handhabbar macht.

## Risk-Sensitive Portfolio Optimization

Statt E[U(Wealth)] zu maximieren, maximiert man einen risikosensitiven
Exponential-Kriterium der Form

    (1/θ) log E[exp(θ · U(Wealth_T))]

für einen Risikoaversionsparameter θ. Für θ → 0 erhält man den klassischen
Erwartungsnutzen zurück; für θ < 0 wird zusätzliche Vorsicht gegenüber
Modellunsicherheit eingepreist. Natürliche Fortsetzung, da πₜ bereits die
Unsicherheit über das aktuelle Regime explizit trägt (siehe den
Between-Regime-Term in `portfolio/regime_aware.py::moment_mixing_weights`).

## Stochastic Control & Dynamic Programming

Das Portfolioproblem unter partieller Information wird zu einem
stochastischen Kontrollproblem, bei dem der Zustand nicht mehr der
Vermögenswert allein ist, sondern das Paar (Vermögen, gefilterte Verteilung
π_t) — ein sogenanntes "separiertes Problem" (separation principle). Die
Wertfunktion V(t, Wealth, π) erfüllt dann eine Bellman-Gleichung in diesem
erweiterten Zustandsraum.

## Hamilton-Jacobi-Bellman-Gleichungen unter partieller Information

Im Grenzübergang zu stetiger Zeit wird aus der Bellman-Gleichung eine
partielle Differentialgleichung (die HJB-Gleichung) für V(t, Wealth, π), in
der π selbst eine unendlich- oder endlichdimensionale Zustandsvariable ist.
Für Merton-artige Portfolioprobleme unter HMM-Drift lässt sich diese PDE oft
noch explizit lösen (siehe Sass & Haussmann, 2004) — genau der Punkt, an dem
sich eine Bachelorarbeit anschließen könnte: das in diesem Fachpraktikum
gebaute diskrete Filterungs-Framework als numerische/empirische Grundlage,
die kontinuierliche HJB-Lösung als theoretisches Gegenstück.

## Distributionally Robust Optimization (DRO)

Statt einem einzigen geschätzten Modell (Â, μ̂ₖ, Σ̂ₖ aus Baum-Welch) zu
vertrauen, optimiert man gegen das schlechteste Modell in einer
Unsicherheitsmenge um die Schätzung herum (z.B. eine Wasserstein-Kugel um die
empirische Verteilung). Direkt motiviert durch eine Schwäche des aktuellen
Projekts: Baum-Welch liefert Punktschätzer ohne Aussage über deren
Zuverlässigkeit, und DRO ist ein Standardweg, robust gegenüber genau dieser
Schätzunsicherheit zu werden.

## Zusammenfassung: der rote Faden zur Bachelorarbeit

    diskrete Filterung (πₜ, dieses Projekt)
            |
            v
    stetige Filterung (Zakai-Gleichung, Kalman-Bucy für HMM-Drift)
            |
            v
    stochastische Kontrolle mit π als Zustand (separation principle)
            |
            v
    HJB-Gleichung, ggf. explizit lösbar für Merton-artige Probleme
            |
            v
    Erweiterung: risikosensitiv und/oder distributionally robust
