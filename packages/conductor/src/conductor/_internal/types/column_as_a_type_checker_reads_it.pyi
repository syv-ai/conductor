# What a type checker sees for ``Column[R]``: the ``str`` a node gets, whatever ``R`` is.
# It is a stub because the default ``= Any``, which lets a bare ``Column`` stand, is syntax of a newer Python than
# conductor's oldest.
from typing import Any

type Column[R = Any] = str
