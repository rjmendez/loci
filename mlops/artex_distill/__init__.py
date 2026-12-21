"""ARTEX operator-model dataset export, ``artex-distill/v1``.

Zero-LLM and local-only. Extracts ARTEX Postgres tables (column allowlists, read-only) and local
Loci exports, attributes every text-bearing field to a producer class, drops what a provider model
or an unknown producer wrote, splits by ARTEX task, builds the mutation eval through the real slate
gate and writes a run directory whose ``manifest.json`` holds aggregates only.

Run: ``python -m mlops.artex_distill export --data-dir D:/artex_distill --run-id <id>``;
``python -m mlops.artex_distill check`` runs the same pipeline on synthetic fixtures.
"""
