"""Widgets: the control a graph editor shows a person for an input.

A widget tells an editor how to draw an input, such as "show this as a dropdown". A node author gives an input a
widget on its ``Param``, inside ``Annotated``::

    @registry.node("shout", title="Shout", description="Capitals, and a mark.")
    def shout(line: str, mark: Annotated[str, Param(widget=Dropdown(), choices=["!", "?"])] = "!") -> str: ...

An editor then shows ``mark`` as a dropdown with the choices ``!`` and ``?``. The input's description, which an
editor reads, has the widget as JSON: ``{"type": "dropdown"}``.

Conductor itself never reads a widget, not when it compiles a graph and not when it runs one. A widget only says how
the control looks. Everything else about the input is on its ``Param``: its title, its description, its choices and
its limits, such as ``ge`` and ``le``. A value outside the limits is refused, whatever the widget.

An input with no widget is shown with the control the host's editor picks for its type, such as a line of text for a
``str``. So give an input a widget only when the editor should show something its type doesn't say: a ``Textarea``
for a long text, a ``Slider`` for a number in a range, or a ``DatePicker`` that starts at today. Conductor gives no
type a widget of its own, so an input without one has ``"widget": null`` in its description.

A widget is a frozen pydantic model. Each class writes out its ``type`` by hand: its name in lower case, with a
hyphen between words, so ``TextInput`` is ``"text-input"``.

Conductor has the common controls. A host adds its own by subclassing ``Widget``, and draws it with a component of
its own::

    class EntityDropdown(Widget):
        type: Literal["entity-dropdown"] = "entity-dropdown"
        entity_kind: str = ""
"""

from conductor._internal.widget import (
    DatePicker,
    Dropdown,
    FileUpload,
    ListInput,
    NumberInput,
    Slider,
    Switch,
    Textarea,
    TextInput,
    Widget,
)

# The reference (``python -m conductor.about``) lists the widgets in this order.
__all__ = [
    "Widget",
    "TextInput",
    "Textarea",
    "Dropdown",
    "NumberInput",
    "Slider",
    "Switch",
    "DatePicker",
    "FileUpload",
    "ListInput",
]
