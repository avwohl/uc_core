"""Select a type for an ordinary integer literal on the current target."""

from uc_core._const import int_flags, int_value


# The optimizer stores integer ranks as indices into this table.
NAMES = ("int", "long", "long long", "int128")


def promote(config, name, unsigned):
    """Promote an ordinary integer before an arithmetic operation."""
    # Some C extensions put the sign in the type name.
    if name == "unsigned" or name.startswith("unsigned "):
        name, unsigned = name.removeprefix("unsigned").strip() or "int", True
    elif name == "signed" or name.startswith("signed "):
        name, unsigned = name.removeprefix("signed").strip() or "int", False
    name = name.removesuffix(" int")
    if name in NAMES:
        return name, unsigned
    if name in ("bool", "_Bool"):
        return "int", False
    if name not in ("char", "short"):
        raise ValueError(name)
    return "int", unsigned and config.sizeof_basic(name) == config.int_size


def common_type(config, a, b):
    """Apply C 6.3.1.8 to two promoted (name, unsigned) pairs."""
    name, unsigned = a
    other, other_unsigned = b
    if NAMES.index(name) < NAMES.index(other):
        name, other = other, name
        unsigned, other_unsigned = other_unsigned, unsigned
    if not unsigned and other_unsigned:
        width = 16 if name == "int128" else config.sizeof_basic(name)
        smaller = 16 if other == "int128" else config.sizeof_basic(other)
        unsigned = width <= smaller
    return name, unsigned


def classify(node, config) -> tuple[int, str, bool] | None:
    """Return the value, type name and signedness, or None if no type fits."""
    try:
        value = int_value(node)
    except ValueError:
        return None
    # C23 6.4.4.1. A suffix can exclude smaller types. Without U, only
    # a nondecimal literal can use an unsigned type.
    has_l, has_ll, unsigned, _ = int_flags(node)
    nondecimal = node.value.text.startswith("0")
    names = NAMES[:3]
    first = 2 if has_ll else 1 if has_l else 0
    for name in names[first:]:
        bound = 1 << (8 * config.sizeof_basic(name) - 1)
        if not unsigned and -bound <= value < bound:
            return value, name, True
        # A folded unsigned expression can contain a negative value.
        if (unsigned or nondecimal) and -bound <= value < 2 * bound:
            return value, name, False
    return None
