# Versioning and releases

MIRAGE uses calendar versions (`YYYY.MM.DD[.N]`) for new development.
Keep `pyproject.toml`, the package `__version__`, `CITATION.cff`,
`codemeta.json`, `.zenodo.json`, the documentation manuscript configuration
and a planned `CHANGELOG.md` heading aligned. The current development
version is `2026.12.30`.

The [1.0.0 release](../releases/v1.0.0.md) remains the published edition.
The paper sources in `manuscript/` keep their publication configuration.
The summary in `docs/manuscript/` describes those publications from the
current checkout. Keep publication dates and version DOIs with the issued
work. Cite an exact revision for unreleased changes.

Before release: regenerate derived docs, run tests, add release notes under
`docs/releases/`, and tag only with maintainer authorization. Never move or
delete tags or minted DOIs.
