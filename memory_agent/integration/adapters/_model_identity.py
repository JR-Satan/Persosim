"""Public revisions that bind native local-model identities across resumes."""
from __future__ import annotations

def model_revision(model_name: str) -> str | None:
    from personsim_eval.model_resources import model_spec
    try:
        return model_spec(model_name)["revision"]
    except ValueError:
        # Injected unit backends may use artificial names; actual native model
        # construction still requires a supported fixed local snapshot.
        return None


def local_model_path(model_name: str) -> str:
    from personsim_eval.model_resources import pinned_model_path
    return str(pinned_model_path(model_name))
