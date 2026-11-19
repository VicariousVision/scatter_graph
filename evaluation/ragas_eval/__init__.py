"""Ragas evaluation for Legal GraphRAG.

A separate tool with its own virtualenv. It talks to the app only through its REST API and
to Ollama for the judge model, so the app's pinned dependencies are not affected.
"""

import os

# Ragas sends anonymous usage events by default. Everything here must stay local, so opt
# out before any module imports ragas (the setting is read once and cached).
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
