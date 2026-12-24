"""PersonSim memory-system integration layer."""

import os

# Keep LiteLLM's pricing/context metadata reproducible and avoid its default
# remote fetch during package import. Users can explicitly opt into a refresh.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "true")
