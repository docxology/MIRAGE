# Reproducibility and provenance

## How to trace a result

Start with the independent *Cognitive maps on the sphere* audit. Sections 19–27 document displacement and crossings, 28–36 describe shared checkpoints and 37–48 examine replay. Its claim ledger distinguishes claims in the paper from proposed challenges. The original study's web text, linked manuscript and experiment archive are distinct versions; the audit treats the web version as authoritative for the claims it assesses [@lazaro2026].

The manuscript generator hashes five archived tables before reading them. The experiment tree binds the historical cells to those hashes and records the supplied inventory separately. The local design commitment remains frozen, with no outcome entered into it. No independent preregistration timestamp is claimed. Historical measurements, one-room development reruns and the prospective 65-world benchmark have separate denominators and are never pooled into a single sample size.

The following command recomputes historical tables from saved data without retraining the models.

```sh
python scripts/z_generate_manuscript_variables.py --inspect E001
```

# References {.unnumbered}

::: {#refs}
:::
