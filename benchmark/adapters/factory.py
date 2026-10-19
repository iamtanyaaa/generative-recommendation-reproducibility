"""Explicit construction of SID model bindings."""


def create_sid_adapter(profile, data, device, codes, *, codebooks=None):
    """Dispatch model-specific bindings; a shared tensor layout is not an API."""
    if profile["model"] == "rpg":
        from .rpg import RPGAdapter

        return RPGAdapter(profile, data, device, codes, codebooks=codebooks)
    if profile["model"] == "diffgrm":
        from .diffgrm import DiffGRMAdapter

        return DiffGRMAdapter(profile, data, device, codes, codebooks=codebooks)
    if profile["model"] == "llada_rec":
        from .llada_rec import LLaDAAdapter

        return LLaDAAdapter(profile, data, device, codes, codebooks=codebooks)
    if profile["model"] == "tiger":
        from .tiger import TIGERAdapter

        return TIGERAdapter(profile, data, device, codes, codebooks=codebooks)
    raise ValueError(f"No SID adapter for model: {profile['model']}")
