"""Validate a single checked editor response before persisting it."""


def rejection_reason(result):
    flags = getattr(result, "nsfw_content_detected", None)
    if (
        len(result.images) != 1
        or not isinstance(flags, (list, tuple))
        or len(flags) != 1
        or not isinstance(flags[0], bool)
    ):
        return "unverified_safety"
    return "safety_rejected" if flags[0] else None
