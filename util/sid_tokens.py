import re


SID_ATOM_RE = re.compile(r"<([a-z]+)_(\d+)>")


def position_tag(position: int) -> str:
    """Convert a zero-based SID position into a, ..., z, aa, ab, ..."""
    if position < 0:
        raise ValueError(f"SID position must be nonnegative: {position}")
    letters = []
    while position >= 0:
        position, digit = divmod(position, 26)
        letters.append(chr(ord("a") + digit))
        position -= 1
    return "".join(reversed(letters))


def position_index(tag: str) -> int:
    """Convert a validated position tag back into its zero-based index."""
    position = 0
    for letter in tag:
        position = position * 26 + ord(letter) - ord("a") + 1
    return position - 1
