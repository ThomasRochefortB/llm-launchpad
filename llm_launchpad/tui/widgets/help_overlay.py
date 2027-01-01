"""Keybinding help overlay for the active screen."""

from __future__ import annotations

from rich.markup import escape
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static

from .fitted_footer import FittedFooter

# Wide enough for a key and its shifted chord (`ctrl+v, ctrl+shift+v`), so
# the two-key rows do not wrap; longer key lists still do.
_MAX_KEY_WIDTH = 20
_MAX_KEYS_PER_ROW = 2

# Textual names some keys after the character rather than the key cap.
_KEY_NAMES = {"question_mark": "?", "slash": "/", "escape": "esc", "space": "space"}


def _key_label(key: str) -> str:
    """Spell a binding key the way the key cap reads, keeping full chords."""
    return "+".join(_KEY_NAMES.get(part, part) for part in key.split("+"))


def _class_bindings(obj: object) -> list[Binding]:
    """Every ``Binding`` declared across a widget's MRO, base classes first."""
    found: list[Binding] = []
    for base in reversed(type(obj).__mro__):
        for entry in base.__dict__.get("BINDINGS") or ():
            if isinstance(entry, Binding):
                found.append(entry)
    return found


def _iter_screen_bindings(
    obj: object,
    *,
    shadowed_keys: frozenset[str] = frozenset(),
) -> list[tuple[str, str]]:
    """Collect (keys, label) rows from a widget's class BINDINGS across the MRO.

    A binding with no description is internal plumbing -- arrow keys that hop
    between option lists, the focus shuffle inside a confirm dialog -- and is
    skipped. Falling back to the action name printed ``navigate_option_list_up``
    and ``close_details`` at the reader, which names nothing they can use.

    Keys that do the same named thing are listed together rather than once each,
    because three separate rows reading "Copy" describe one capability, not
    three. ``shadowed_keys`` drops rows the app overrides with a priority
    binding: Textual's own ``ctrl+c`` claims to copy the selection, but this app
    binds the same key at priority and quits with it.
    """
    by_label: dict[str, list[str]] = {}
    order: list[str] = []
    for entry in _class_bindings(obj):
        label = (entry.description or "").strip()
        if not label:
            continue
        key_token = entry.key.split(",", 1)[0].strip()
        if not key_token or key_token in shadowed_keys:
            continue
        if label not in by_label:
            by_label[label] = []
            order.append(label)
        if key_token not in by_label[label]:
            by_label[label].append(key_token)
    return [(", ".join(by_label[label]), label) for label in order]


def _priority_keys(app: object) -> frozenset[str]:
    """Keys the app claims at priority, which outrank any screen binding."""
    return frozenset(entry.key.split(",", 1)[0].strip() for entry in _class_bindings(app) if entry.priority)


def _declared_key_order(*objects: object | None) -> dict[str, int]:
    """Rank keys by how their owners declare them, most-derived class first.

    Textual 8 merges base ``Screen.BINDINGS`` keys ahead of subclass keys, so
    ``super+c`` (from Screen's copy binding) can appear before the screen's own
    ``y`` and ``ctrl+shift+c`` bindings in ``active_bindings``. Ranking by the
    declaration order restores the order the screen author intended while
    keeping active-only keys in their observed order.
    """
    rank: dict[str, int] = {}
    for obj in objects:
        if obj is None:
            continue
        for base in type(obj).__mro__:
            for entry in base.__dict__.get("BINDINGS") or ():
                try:
                    bindings = Binding.make_bindings([entry])
                except Exception:
                    continue
                for binding in bindings:
                    key = binding.key.strip()
                    if key and key not in rank:
                        rank[key] = len(rank)
    return rank


def _iter_effective_bindings(
    screen: object,
) -> list[tuple[str, str]] | None:
    """Collect (keys, label) rows from the screen's *effective* bindings.

    Unlike :func:`_iter_screen_bindings` (class-level ``BINDINGS``), this reads
    ``screen.active_bindings``, which already applies ``check_action`` phase /
    tab filtering and priority shadowing. Returns ``None`` when the screen is
    not mounted (no app) so callers can fall back to class bindings.
    """
    active: object = getattr(screen, "active_bindings", None)
    app = getattr(screen, "app", None)
    if not isinstance(active, dict):
        return None
    # Scroll and focus plumbing is always active, but it is not screen help:
    # listing every arrow/scroll binding buries the screen's own actions and
    # breaks the measured key column. Keep copy/paste (real actions here)
    # and drop pure navigation chrome.
    _NAVIGATION_LABELS = frozenset(
        {
            "Scroll Up",
            "Scroll Down",
            "Scroll Left",
            "Scroll Right",
            "Scroll Home",
            "Scroll End",
            "Scroll To Top",
            "Scroll To Bottom",
            "Page Up",
            "Page Down",
            "Page Left",
            "Page Right",
            "Half Page Up",
            "Half Page Down",
            "Focus Next",
            "Focus Previous",
            # A focused list's own movement keys: the "Focused control"
            # section already sums these up as one row.
            "Up",
            "Down",
            "First",
            "Last",
            "Select",
        }
    )
    get_key_display = getattr(app, "get_key_display", None) if app is not None else None
    key_rank = _declared_key_order(screen, app)
    by_label: dict[str, list[str]] = {}
    order: list[str] = []
    for _key, entry in active.items():
        try:
            _namespace, binding, _enabled, _tooltip = entry
        except Exception:
            continue
        label = (getattr(binding, "description", "") or "").strip()
        if not label or label in _NAVIGATION_LABELS:
            continue
        try:
            raw_key = str(binding.key or "").strip()
        except Exception:
            raw_key = ""
        # The footer and the tests name the full key chord ("ctrl+shift+c");
        # the display form ("shift+^c") abbreviates it. Help must use the
        # full chord so readers can match it to documentation and tests.
        key_token = raw_key.split(",", 1)[0].strip() if raw_key else ""
        if not key_token:
            if callable(get_key_display):
                try:
                    key_token = str(get_key_display(binding))
                except Exception:
                    key_token = str(_key)
            else:
                key_token = str(_key)
            key_token = key_token.strip()
        if not key_token:
            continue
        if label not in by_label:
            by_label[label] = []
            order.append(label)
        if key_token not in by_label[label]:
            by_label[label].append(key_token)
    for label in order:
        by_label[label].sort(key=lambda key: key_rank.get(key, len(key_rank)))
    return [(", ".join(by_label[label]), label) for label in order]


def _focused_control_hints(screen: object) -> list[tuple[str, str]]:
    """Describe keys for the currently focused control, if any."""
    from textual.widgets import DataTable, Input, OptionList, Select

    try:
        focused = getattr(screen, "focused", None)
    except Exception:
        return []
    if isinstance(focused, Input):
        return [
            ("type", "Filter; Enter confirms"),
            ("esc", "Leave search"),
        ]
    if isinstance(focused, Select):
        expanded = bool(getattr(focused, "expanded", False))
        if expanded:
            return [("↑/↓, enter", "Choose option")]
        return [("enter/space", "Open choices"), ("↑/↓", "Move between controls")]
    if isinstance(focused, (OptionList, DataTable)):
        return [("↑/↓, enter", "Highlight and choose")]
    # LogViewer and generic focusables fall back to the global hint in compose.
    return []


class HelpOverlayScreen(ModalScreen):
    """List this screen's keybindings without leaving the flow."""

    BINDINGS = [
        Binding("escape,q,?", "dismiss_help", "Close", show=True, priority=True),
    ]

    DEFAULT_CSS = """
    HelpOverlayScreen {
        align: center middle;
    }
    #help-overlay-card {
        width: 72;
        max-width: 92%;
        height: auto;
        max-height: 80%;
        background: $surface;
        border: round $primary;
        border-title-color: $primary;
        border-title-style: bold;
        padding: 0 2;
    }
    #help-overlay-body {
        height: auto;
    }
    .help-section {
        color: $text-muted;
        text-style: bold;
        margin: 1 0 0 0;
    }
    .help-row {
        height: auto;
    }
    .help-key {
        color: $accent;
        text-style: bold;
        height: auto;
        /* The gutter lives inside the key cell, so a key list that wraps to
           the full column still stops two cells short of its description. */
        padding: 0 2 0 0;
    }
    .help-label {
        width: 1fr;
        height: auto;
    }
    #help-overlay-hint {
        color: $text-muted;
        margin: 1 0;
    }
    """

    def __init__(self, sections: list[tuple[str, list[tuple[str, str]]]]) -> None:
        super().__init__()
        self._sections = sections

    @classmethod
    def from_screen(cls, screen: object) -> HelpOverlayScreen:
        sections: list[tuple[str, list[tuple[str, str]]]] = []
        try:
            effective = _iter_effective_bindings(screen)
        except Exception:
            effective = None
        if effective is not None:
            # Separate screen-specific actions from universal app plumbing so
            # screen shortcuts are immediately scannable at the top.
            _global_labels = frozenset({"help", "copy", "paste", "palette", "quit", "copy selection, or quit"})
            screen_rows = [row for row in effective if row[1].casefold() not in _global_labels]
            global_rows = [row for row in effective if row[1].casefold() in _global_labels]
            if screen_rows:
                sections.append(("Screen", screen_rows))
            focused_hints = _focused_control_hints(screen)
            if focused_hints:
                sections.append(("Focused control", focused_hints))
            if global_rows:
                sections.append(("Global", global_rows))
            if not sections:
                # Mounted but no described bindings (e.g. minimum-size gate):
                # fall back to class bindings so help is never empty.
                fallback = _iter_screen_bindings(screen)
                if fallback:
                    sections.append(("This screen", fallback))
            return cls(sections)
        app = getattr(screen, "app", None)
        shadowed = _priority_keys(app) if app is not None else frozenset()
        screen_bindings = _iter_screen_bindings(screen, shadowed_keys=shadowed)
        if screen_bindings:
            sections.append(("This screen", screen_bindings))
        if app is not None:
            app_bindings = _iter_screen_bindings(app)
            if app_bindings:
                sections.append(("Global", app_bindings))
        return cls(sections)

    def compose(self) -> ComposeResult:
        # One key column for every section, measured rather than guessed (a
        # fixed 12 left `ctrl+shift+c` touching its description) but capped:
        # Copy lists six chords, and sizing the column to that pushed every
        # description in the overlay onto a line of its own. A longer key list
        # wraps inside its own column instead.
        # Copy and Paste each carry six platform aliases (super+c, meta+c,
        # cmd+c, ...). The first two work in every terminal; the rest turned
        # one row into four.
        sections = [
            (
                name,
                [
                    (", ".join(map(_key_label, key.split(", ")[:_MAX_KEYS_PER_ROW])), label)
                    for key, label in bindings
                ],
            )
            for name, bindings in self._sections
        ]
        keys = [key for _section, bindings in sections for key, _label in bindings]
        key_width = min(max((len(key) for key in keys), default=0), _MAX_KEY_WIDTH) + 2

        card = Vertical(id="help-overlay-card")
        card.border_title = "Keyboard shortcuts"
        with card:
            with VerticalScroll(id="help-overlay-body"):
                for section_name, bindings in sections:
                    yield Static(section_name, classes="help-section")
                    for key, label in bindings:
                        with Horizontal(classes="help-row"):
                            key_cell = Static(escape(key), classes="help-key")
                            key_cell.styles.width = key_width
                            yield key_cell
                            yield Static(escape(label[:1].upper() + label[1:]), classes="help-label")
                yield Static(
                    "Tab moves between controls · select and copy text with "
                    "your terminal (in tmux, usually Shift+drag)",
                    id="help-overlay-hint",
                )
        yield FittedFooter()

    def action_dismiss_help(self) -> None:
        app = self.app
        # Restore focus to the control that opened help, preserving row and
        # search state that would otherwise be lost to a default focus target.
        previous_screen = None
        try:
            stack = list(app.screen_stack)
            if len(stack) >= 2:
                previous_screen = stack[-2]
        except Exception:
            previous_screen = None
        restore = getattr(previous_screen, "_focus_before_help", None) if previous_screen is not None else None
        app.pop_screen()
        if restore is not None:
            try:
                if restore.is_mounted and restore.can_focus:
                    app.set_timer(0.05, restore.focus)
            except Exception:
                pass
