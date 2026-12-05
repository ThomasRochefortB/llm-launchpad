"""Refresh spinner shared by the endpoint and storage inventories."""

from textual.timer import Timer

from ...core.deploy_log_summary import SUMMARY_SPINNER_FRAMES
from .copy_enabled import CopyEnabledScreen


class RefreshingScreen(CopyEnabledScreen):
    """Animate a refresh while its inventory screen is visible."""

    REFRESH_SPINNER_NAME: str
    _refresh_inflight = False
    _refresh_spinner_index = 0
    _refresh_spinner_timer: Timer | None = None

    def _set_refreshing(self, active: bool) -> None:
        self._refresh_inflight = active
        if not active:
            if self._refresh_spinner_timer is not None:
                self._refresh_spinner_timer.stop()
                self._refresh_spinner_timer = None
        elif self._refresh_spinner_timer is None:
            self._refresh_spinner_timer = self.set_interval(
                0.15, self._tick_refresh_spinner, name=self.REFRESH_SPINNER_NAME,
            )
        else:
            self._resume_refresh_spinner()

    def _pause_refresh_spinner(self) -> None:
        if self._refresh_spinner_timer is not None:
            self._refresh_spinner_timer.pause()

    def _resume_refresh_spinner(self) -> None:
        if self._refresh_spinner_timer is not None and self._refresh_inflight:
            self._refresh_spinner_timer.resume()

    def _refresh_spinner_frame(self) -> str:
        return SUMMARY_SPINNER_FRAMES[self._refresh_spinner_index]

    def _tick_refresh_spinner(self) -> None:
        if not self._refresh_inflight:
            self._set_refreshing(False)
        elif self.is_current:
            self._refresh_spinner_index = (self._refresh_spinner_index + 1) % len(SUMMARY_SPINNER_FRAMES)
            self._render_refresh_status()

    def _render_refresh_status(self) -> None:
        raise NotImplementedError
