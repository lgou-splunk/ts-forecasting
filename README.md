# ts-forecasting — forecastability: verification & RSI loop

Working repository for rigorously verifying the document
`docs/Forecastability_Full_Derivation_and_AI_Review_ZH.md` (finite Gaussian-mechanism
prior → closed-form Bayes forecaster → minimal gated model) and for running a
recursive-self-improvement (RSI) research loop on its open problems (R01–R15).

Layout
- `docs/` — the document under review (v1.0, 2026-12-04).
- `original/` — the prototype source extracted verbatim from Appendix C1, the reported
  C3 results, and an independent re-run (`original/artifacts/`).
- `verification/` — independent derivations, numerical checks and audit reports.
- `rsi/` — the RSI loop: ledger, experiments and results per round.

Environment: Python 3.13, numpy 2.3.5, scipy 1.17.0, matplotlib 3.10.8 (CPU only).
