"""Shared layout, focus and button routing for confirmation dialogs."""

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button

from ..navigation import move_focus_across_widgets
from ..widgets.fitted_footer import FittedFooter
from .copy_enabled import CopyEnabledScreen


class ConfirmationScreen(CopyEnabledScreen):
    """Focus the safe choice and leave the confirmed action to the caller."""

    ARROW_BINDINGS = (
        Binding("left,up", "previous_action", show=False, priority=True),
        Binding("right,down", "next_action", show=False, priority=True),
        Binding("escape", "cancel", "Cancel", show=True),
    )
    DIALOG_ID: str
    ACTIONS_ID: str
    ACTION_IDS: tuple[str, str]
    CANCEL_LABEL = "Cancel"
    CONFIRM_LABEL: str

    def compose(self) -> ComposeResult:
        cancel_id, confirm_id = self.ACTION_IDS
        with VerticalScroll(classes="screen-scroll dialog-scroll"):
            with Vertical(id=self.DIALOG_ID, classes="dialog-panel"):
                yield from self._compose_prompt()
                with Horizontal(id=self.ACTIONS_ID, classes="dialog-actions"):
                    yield Button(self.CANCEL_LABEL, id=cancel_id)
                    yield Button(self._confirm_label(), id=confirm_id, variant="error")
        yield FittedFooter()

    def _compose_prompt(self) -> ComposeResult:
        raise NotImplementedError

    def _confirm_label(self) -> str:
        return self.CONFIRM_LABEL

    def on_mount(self) -> None:
        self.query_one(f"#{self.ACTION_IDS[0]}", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == self.ACTION_IDS[0]:
            self.action_cancel()
        elif event.button.id == self.ACTION_IDS[1]:
            self.action_confirm()

    def action_cancel(self) -> None:
        self.app.pop_screen()

    def action_confirm(self) -> None:
        raise NotImplementedError

    def action_previous_action(self) -> None:
        move_focus_across_widgets(self, self.ACTION_IDS, -1)

    def action_next_action(self) -> None:
        move_focus_across_widgets(self, self.ACTION_IDS, 1)
