from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

from rich.cells import cell_len
from textual.content import Content
from textual.app import App
from textual.widgets import Input, OptionList, Select, Static

from llm_launchpad.core import quick_deploy
from llm_launchpad.core.compute_availability import aggregate_compute_availability
from llm_launchpad.core.modal_gpu import ModalGpuSpec
from llm_launchpad.core.quick_deploy import (
    QuickDeployCatalogInfo,
    QuickDeployModel,
    QuickDeployProfile,
    list_quick_deploy_recipes,
)
from llm_launchpad.core.inference_options import COST_SCENARIO_WORKDAY
from llm_launchpad.core.prime_backend import preferred_prime_offer_image
from llm_launchpad.core.serving_tiers import BALANCED, ECONOMY, SAVER, ServingTier
from llm_launchpad.protocol.enums import BackendType, BillingModel, ComputeProvider
from llm_launchpad.protocol.models import (
    CatalogExclusion,
    ComputeAvailabilitySnapshot,
    ComputeOffer,
    InferencePlan,
    InferenceRecipe,
    ProviderQuote,
)
from llm_launchpad.tui.responsive import WidthMode
from llm_launchpad.tui.app import TuiApp
from llm_launchpad.tui.screens.fast_deploy import (
    FastDeployAvailabilityFailed,
    FastDeployAvailabilityLoaded,
    FastDeployScreen,
    CatalogExclusionsScreen,
    _gpu_filter_options,
    _quant_markup,
    _tier_option,
    _tier_quality_width,
    infra_rows_for_model,
    representative_profiles_for_model,
)
from llm_launchpad.tui.screens.main_menu import MainMenuScreen


def _profile(
    profile_id: str,
    *,
    required_vram_gb: float,
    quant: str = "Q4_K_M",
    gpu_type: str = "H100",
    display_name: str | None = None,
    repo_id: str | None = None,
) -> QuickDeployProfile:
    return QuickDeployProfile(
        id=profile_id,
        display_name=display_name or profile_id.replace("-", " ").title(),
        repo_id=repo_id or f"acme/{profile_id}-GGUF",
        quant=quant,
        gpu_type=gpu_type,
        gpu_count=1,
        profile_label="Test",
        approx_cost_per_hour_usd=4.0,
        max_context_tokens=32768,
        instance_slug_hint=profile_id,
        summary=f"Summary for {profile_id}.",
        server_args=(),
        required_vram_gb=required_vram_gb,
        backend=BackendType.LLAMACPP,
    )


def _model(profiles: tuple[QuickDeployProfile, ...]) -> QuickDeployModel:
    return QuickDeployModel(
        id=profiles[0].id,
        display_name=profiles[0].display_name,
        recipes=list_quick_deploy_recipes(profiles),
        profiles=profiles,
        max_context_tokens=max(row.max_context_tokens for row in profiles),
        quality_score=12.5,
    )


def _shared_recipe_model() -> QuickDeployModel:
    profiles = tuple(
        _profile(
            profile_id,
            required_vram_gb=100.0,
            display_name="Mega Model",
            repo_id="acme/Mega-GGUF",
            gpu_type=gpu_type,
            quant=quant,
        )
        for profile_id, gpu_type, quant in (
            ("mega-q4-l4", "L4", "Q4_K_M"),
            ("mega-q4-rtx", "RTX-PRO-6000", "Q4_K_M"),
            ("mega-q4-b200", "B200", "Q4_K_M"),
            ("mega-q2-l4", "L4", "Q2_K_M"),
        )
    )
    return QuickDeployModel(
        id="mega-model",
        display_name="Mega Model",
        recipes=list_quick_deploy_recipes(profiles),
        profiles=profiles,
        max_context_tokens=32768,
        quality_score=12.5,
    )


class _TestApp(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.fast_deploy_calls = 0
        self.quick_deploy_calls: list[tuple[InferencePlan, tuple[InferencePlan, ...]]] = []
        self.catalog_profiles: list[QuickDeployProfile | None] = []

    def action_push_deploy(self) -> None:
        self.fast_deploy_calls += 1
        self.push_screen(FastDeployScreen())

    def action_push_custom_deploy(self) -> None:
        pass

    def action_push_manage(self) -> None:
        pass

    def action_push_settings(self) -> None:
        pass

    def action_push_storage(self) -> None:
        pass

    def push_quick_deploy(
        self,
        profile: str | QuickDeployProfile | InferencePlan,
        *,
        alternative_plans: tuple[InferencePlan, ...] | None = None,
        catalog_profile: QuickDeployProfile | None = None,
    ) -> None:
        if not isinstance(profile, InferencePlan):
            return
        self.catalog_profiles.append(catalog_profile)
        self.quick_deploy_calls.append((profile, alternative_plans or ()))


class _StyledApp(_TestApp):
    CSS_PATH = TuiApp.CSS_PATH


class UnpricedPlacementTests(unittest.TestCase):
    """Fast Deploy ranks by price and promises a priced fallback ceiling.

    Modal publishes no hourly price for H100 or H200, and those placements were
    offered anyway: they sorted last, showed "price n/a", and could still be
    chosen or selected as a fallback whose ceiling nothing could check.
    """

    def test_a_placement_without_a_price_is_not_offered(self) -> None:
        from llm_launchpad.core.compute_availability import aggregate_compute_availability
        from llm_launchpad.core.modal_gpu import ModalGpuSpec
        from llm_launchpad.tui.screens.fast_deploy import (
            NO_PRICE_EXCLUSION,
            infra_rows_for_model,
        )
        from tests.test_vast_fast_deploy import comparison_model

        snapshot = aggregate_compute_availability(
            modal_catalog=[
                ModalGpuSpec("L4", price_per_hour_usd=0.8),
                ModalGpuSpec("H200", price_per_hour_usd=None),
            ]
        )
        excluded: list[str] = []
        rows = infra_rows_for_model(comparison_model(), snapshot, rejected=excluded)

        self.assertTrue(all(row.plan.quote.price_per_hour_usd is not None for row in rows))
        self.assertFalse([row for row in rows if "H200" in row.plan.quote.gpu_type])
        # Dropped silently, a short list reads as missing hardware.
        self.assertTrue([reason for reason in excluded if NO_PRICE_EXCLUSION in reason])


class FastDeployScreenTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        from llm_launchpad.core import quick_deploy as _qd

        _qd._reset_quick_deploy_catalog_cache()
        self._availability_patch = patch(
            "llm_launchpad.tui.screens.fast_deploy.load_compute_availability",
            return_value=aggregate_compute_availability(modal_catalog=[ModalGpuSpec("H100", 4.0)]),
        )
        self._availability_patch.start()

    def tearDown(self) -> None:
        from llm_launchpad.core import quick_deploy as _qd

        self._availability_patch.stop()
        _qd._reset_quick_deploy_catalog_cache()

    async def test_compare_resize_and_refresh_keep_the_quote_or_require_a_new_choice(self) -> None:
        model = _model((_profile("small", required_vram_gb=8),))
        specs = [ModalGpuSpec("L4", 0.8), ModalGpuSpec("H100", 3.0), ModalGpuSpec("B200", 5.0)]
        snapshot = aggregate_compute_availability(modal_catalog=specs)
        with (
            patch("llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models", return_value=(model,)),
            patch("llm_launchpad.tui.screens.fast_deploy.load_compute_availability", return_value=snapshot) as load,
            patch.object(FastDeployScreen, "_tiers_for", side_effect=lambda rows: (
                ServingTier(ECONOMY, "Economy", rows[0].plan),
                ServingTier(BALANCED, "Balanced", rows[-1].plan, is_recommended=True),
            ) if len(rows) > 1 else ()),
        ):
            app = _StyledApp()
            async with app.run_test(size=(80, 24)) as pilot:
                screen = FastDeployScreen()
                await app.push_screen(screen)
                await pilot.pause()
                await pilot.press("enter")
                choices = screen.query_one("#fast-deploy-list", OptionList)
                recommended = choices.highlighted_option.id
                await pilot.press("a", "enter")
                self.assertEqual(app.quick_deploy_calls[-1][0].quote.id, recommended)
                await pilot.press("home", "down")
                selected = choices.highlighted_option.id
                self.assertNotEqual(recommended, selected)
                await pilot.press("a")
                self.assertEqual(choices.highlighted_option.id, selected)
                await pilot.resize_terminal(140, 45)
                await pilot.press("r")
                await pilot.pause()
                self.assertEqual(choices.highlighted_option.id, selected)
                load.return_value = aggregate_compute_availability(modal_catalog=specs[:1])
                await pilot.press("r")
                await pilot.pause()
                self.assertIsNone(choices.highlighted)
                self.assertIn("no longer listed", str(screen.query_one("#fast-deploy-detail", Static).content))
                await pilot.resize_terminal(80, 24)
                await pilot.press("enter")
                self.assertEqual(len(app.quick_deploy_calls), 1)
                await pilot.press("down", "enter")
                self.assertEqual(len(app.quick_deploy_calls), 2)
                self.assertNotEqual(app.quick_deploy_calls[-1][0].quote.id, selected)

    async def test_partial_placement_is_selectable_and_stays_highlighted(self) -> None:
        from llm_launchpad.core.deploy_log_summary import SUMMARY_SPINNER_FRAMES

        model = _model((_profile("fits", required_vram_gb=8.0),))
        modal_catalog = [ModalGpuSpec("L4", price_per_hour_usd=0.8)]
        initial = aggregate_compute_availability(modal_catalog=modal_catalog)
        final = aggregate_compute_availability(
            modal_catalog=modal_catalog + [ModalGpuSpec("B200", price_per_hour_usd=0.5)],
        )
        release_first = threading.Event()
        release_last = threading.Event()

        def load(
            *, force_refresh: bool,
            on_partial: Callable[[ComputeAvailabilitySnapshot, tuple[ComputeProvider, ...]], None],
        ) -> ComputeAvailabilitySnapshot:
            release_first.wait(5)
            on_partial(initial, (ComputeProvider.PRIME,))
            release_last.wait(5)
            return final

        app = _StyledApp()
        with (
            patch("llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models", return_value=(model,)),
            patch("llm_launchpad.tui.screens.fast_deploy.load_compute_availability", side_effect=load),
        ):
            async with app.run_test(size=(80, 24)) as pilot:
                try:
                    screen = FastDeployScreen()
                    await app.push_screen(screen)
                    await pilot.press("enter")
                    self.assertFalse(screen.check_action("choose_selected", ()))

                    release_first.set()
                    for _ in range(80):
                        await pilot.pause()
                        if screen._phase == "infra":
                            break
                    self.assertTrue(screen._fetch_pending)
                    self.assertTrue(screen.check_action("choose_selected", ()))
                    status = screen.query_one("#fast-deploy-status", Static)
                    self.assertIn("Checking offers: Prime Intellect", str(status.content))
                    # Tick while the partial placements are visible and Prime is still pending.
                    next_index = (screen._catalog_spinner_index + 1) % len(SUMMARY_SPINNER_FRAMES)
                    screen._tick_catalog_spinner()
                    self.assertIn(SUMMARY_SPINNER_FRAMES[next_index], str(status.content))
                    options = screen.query_one("#fast-deploy-list", OptionList)
                    selected = options.highlighted_option.id
                    await pilot.press("enter")
                    self.assertEqual(app.quick_deploy_calls[-1][0].quote.id, selected)

                    release_last.set()
                    await screen.workers.wait_for_complete()
                    await pilot.pause()
                    self.assertFalse(screen._fetch_pending)
                    self.assertEqual(options.highlighted_option.id, selected)
                    self.assertNotIn("Checking offers", str(status.content))
                finally:
                    release_first.set()
                    release_last.set()

    async def test_no_price_is_quoted_until_live_placements_answer(self) -> None:
        """The catalog estimate is Modal's list rate, priced at build time.

        Live placements routinely come in several times cheaper, so painting
        the estimate on first open moved every row's number under the reader
        a second later. A number that is about to be replaced is worth less
        than saying it is not known yet.
        """
        model = _model((_profile("available", required_vram_gb=8.0),))
        info = QuickDeployCatalogInfo(source_label="test")
        released = threading.Event()

        def _slow_availability(**_kwargs: object) -> ComputeAvailabilitySnapshot:
            released.wait(5)
            return aggregate_compute_availability()

        def rows() -> list[str]:
            option_list = screen.query_one("#fast-deploy-list", OptionList)
            return [
                Content.from_markup(str(option_list.get_option_at_index(index).prompt)).plain
                for index in range(option_list.option_count)
            ]

        app = _StyledApp()
        with (
            patch("llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models", return_value=(model,)),
            patch("llm_launchpad.tui.screens.fast_deploy.get_quick_deploy_catalog_info", return_value=info),
            patch("llm_launchpad.tui.screens.fast_deploy.load_compute_availability", _slow_availability),
        ):
            async with app.run_test(size=(120, 30)) as pilot:
                screen = FastDeployScreen()
                app.push_screen(screen)
                await pilot.pause()

                pending_rows = rows()
                self.assertTrue(any("pricing" in row for row in pending_rows))
                for row in pending_rows:
                    with self.subTest(row=row):
                        self.assertNotIn("$", row)
                self.assertIn(
                    "Pricing live placements",
                    str(screen.query_one("#fast-deploy-status", Static).content),
                )

                released.set()
                for _ in range(80):
                    await pilot.pause()
                    if not screen._pricing_pending:
                        break

                settled = str(screen.query_one("#fast-deploy-status", Static).content)
                self.assertNotIn("Pricing live placements", settled)
                for row in rows():
                    with self.subTest(row=row):
                        self.assertNotIn("pricing", row)

    async def test_a_failed_pricing_load_leaves_price_unknown(self) -> None:
        model = _model((_profile("available", required_vram_gb=8.0),))
        info = QuickDeployCatalogInfo(source_label="test")

        def _broken_availability(**_kwargs: object) -> ComputeAvailabilitySnapshot:
            raise RuntimeError("no providers reachable")

        app = _StyledApp()
        with (
            patch("llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models", return_value=(model,)),
            patch("llm_launchpad.tui.screens.fast_deploy.get_quick_deploy_catalog_info", return_value=info),
            patch("llm_launchpad.tui.screens.fast_deploy.load_compute_availability", _broken_availability),
        ):
            async with app.run_test(size=(120, 30)) as pilot:
                screen = FastDeployScreen()
                app.push_screen(screen)
                for _ in range(80):
                    await pilot.pause()
                    if not screen._pricing_pending:
                        break

                option_list = screen.query_one("#fast-deploy-list", OptionList)
                rendered = [
                    Content.from_markup(str(option_list.get_option_at_index(index).prompt)).plain
                    for index in range(option_list.option_count)
                ]
                self.assertFalse(any("$" in row for row in rendered))
                for row in rendered:
                    with self.subTest(row=row):
                        self.assertNotIn("pricing", row)

    async def test_excluded_models_explain_missing_entries_and_return_to_selection(self) -> None:
        model = _model((_profile("available", required_vram_gb=8.0),))
        info = QuickDeployCatalogInfo(source_label="test", exclusions=(
            CatalogExclusion("new", "New [model]", "org/new", "Hybrid layout is incomplete; GPU fit cannot be verified."),
        ))
        app = _StyledApp()
        with (
            patch("llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models", return_value=(model,)),
            patch("llm_launchpad.tui.screens.fast_deploy.get_quick_deploy_catalog_info", return_value=info),
        ):
            async with app.run_test(size=(80, 24)) as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()
                original = app.screen
                await pilot.press("x")
                await pilot.pause()
                self.assertIsInstance(app.screen, CatalogExclusionsScreen)
                detail = str(app.screen.query_one("#fast-deploy-detail", Static).content)
                self.assertIn("GPU fit cannot be verified", detail)
                self.assertIn("org/new", detail)
                await pilot.press("enter")
                self.assertFalse(app.quick_deploy_calls)
                await pilot.press("escape")
                self.assertIs(app.screen, original)
                self.assertEqual(original._highlighted_model_id(), model.id)

    async def test_catalog_preserves_rank_and_keyboard_selection_across_resize(self) -> None:
        # Catalog rank order deliberately interleaves sizes and differs from name order.
        models = tuple(
            _model((replace(_profile(name, required_vram_gb=8.0), model_size_label=size),))
            for name, size in (
                ("large", "Large >150B"),
                ("z-small", "Compact ≤40B"),
                ("medium", "Medium 40–150B"),
                ("a-small", "Compact ≤40B"),
                ("unknown", None),
            )
        )
        app = _StyledApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=models,
        ):
            async with app.run_test(size=(140, 42)) as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                options = screen.query_one("#fast-deploy-list", OptionList)
                self.assertEqual(
                    [options.get_option_at_index(i).id for i in range(options.option_count)],
                    ["large", "z-small", "medium", "a-small", "unknown"],
                )
                self.assertEqual(screen._highlighted_model_id(), "large")
                await pilot.press("down", "down")
                self.assertEqual(screen._highlighted_model_id(), "medium")
                self.assertIn("Medium", str(screen.query_one("#fast-deploy-detail", Static).content))

                for size in ((80, 24), (60, 20), (40, 12), (140, 42)):
                    with self.subTest(size=size):
                        await pilot.resize_terminal(*size)
                        await pilot.pause()
                        self.assertEqual(screen._highlighted_model_id(), "medium")
                        if size == (40, 12):
                            self.assertGreaterEqual(options.scroll_y, 0)
                with patch.object(screen, "_choose") as choose:
                    await pilot.press("enter")
                    choose.assert_called_once_with("medium")

    async def test_top_ten_view_ranks_across_sizes_and_preserves_selection(self) -> None:
        models = tuple(
            replace(
                _model((replace(
                    _profile(f"model-{index}", required_vram_gb=8.0),
                    model_size_label="Large >150B" if index < 10 else "Compact ≤40B",
                ),)),
                quality_score=100.0 - index,
            )
            for index in range(12)
        )
        unranked = replace(models[-1], id="unranked", quality_score=None)
        app = _StyledApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(unranked, *reversed(models)),
        ):
            async with app.run_test(size=(140, 42)) as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                options = screen.query_one("#fast-deploy-list", OptionList)
                self.assertEqual(
                    [options.get_option_at_index(i).id for i in range(options.option_count)],
                    [model.id for model in models[:10]],
                )
                status = screen.query_one("#fast-deploy-status", Static)
                self.assertIn("Top 10 by AA score", str(status.content))
                await pilot.press("down")
                selected = screen._highlighted_model_id()
                await pilot.resize_terminal(80, 24)
                await pilot.pause()
                self.assertEqual(screen._highlighted_model_id(), selected)
                with patch.object(screen, "_open_model") as open_model:
                    await pilot.press("enter")
                    open_model.assert_called_once_with(selected)
                await pilot.press("v")
                self.assertIn("All catalog models", str(status.content))
                self.assertEqual(options.option_count, len(models) + 1)
                self.assertEqual(screen._highlighted_model_id(), selected)
                await pilot.press("v")
                self.assertIn("Top 10 by AA score", str(status.content))
                self.assertEqual(screen._highlighted_model_id(), selected)

    async def test_top_view_excludes_unranked_and_respects_search(self) -> None:
        models = tuple(
            replace(
                _model((replace(_profile(name, required_vram_gb=8.0), source_label=source),)),
                quality_score=score,
            )
            for name, score, source in (
                ("unranked", None, "Hugging Face trending"),
                ("low", 2.0, "Hugging Face trending"),
                ("high", 90.0, "OpenRouter benchmarks"),
            )
        )
        app = _StyledApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=models,
        ):
            async with app.run_test(size=(140, 42)) as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                self.assertEqual([model.id for model in screen._visible_models()], ["high", "low"])
                await pilot.press("b")
                self.assertEqual([model.id for model in screen._visible_models()], ["unranked", "low"])
                self.assertIn("Trending", str(screen.query_one("#fast-deploy-status", Static).content))
                await pilot.press("b")
                self.assertEqual([model.id for model in screen._visible_models()], ["high", "low"])
                search = screen.query_one("#fast-deploy-model-search", Input)
                search.value = "unranked"
                await pilot.pause()
                self.assertEqual([model.id for model in screen._visible_models()], ["unranked"])
                search.value = "low"
                await pilot.pause()
                self.assertEqual([model.id for model in screen._visible_models()], ["low"])

    async def test_trending_fallback_switches_to_aa_ranking_when_scores_arrive(self) -> None:
        trending = replace(
            _model((replace(_profile("trending", required_vram_gb=8.0), source_label="Hugging Face trending"),)),
            quality_score=None,
        )
        ranked = _model((_profile("ranked", required_vram_gb=8.0),))
        app = _StyledApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(trending,),
        ) as list_models:
            async with app.run_test(size=(140, 42)) as pilot:
                screen = FastDeployScreen()
                await app.push_screen(screen)
                await pilot.pause()
                status = screen.query_one("#fast-deploy-status", Static)
                self.assertEqual(screen._visible_models(), (trending,))
                self.assertIn("Trending", str(status.content))

                list_models.return_value = (trending, ranked)
                screen.refresh_quick_deploy_catalog()
                await pilot.pause()
                self.assertEqual(screen._visible_models(), (ranked,))
                self.assertIn("Top 10 by AA score", str(status.content))

    async def test_search_removes_empty_sections_and_keeps_typing_focus(self) -> None:
        models = tuple(
            _model((replace(_profile(name, required_vram_gb=8.0), model_size_label=size),))
            for name, size in (("small", "Compact ≤40B"), ("medium", "Medium 40–150B"))
        )
        app = _StyledApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=models,
        ):
            async with app.run_test(size=(140, 42)) as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                search = screen.query_one("#fast-deploy-model-search", Input)
                search.focus()
                await pilot.press("m", "e", "d")
                await pilot.pause()
                self.assertEqual(search.value, "med")
                self.assertIs(screen.focused, search)
                options = screen.query_one("#fast-deploy-list", OptionList)
                self.assertEqual(options.option_count, 1)
                self.assertIn("Medium", str(options.get_option_at_index(0).prompt))
                self.assertEqual(screen._highlighted_model_id(), "medium")

                search.value = ""
                await pilot.pause()
                self.assertEqual(options.option_count, 2)
                self.assertEqual(screen._highlighted_model_id(), "medium")
                search.value = "no-match"
                await pilot.pause()
                self.assertEqual(options.option_count, 1)
                self.assertTrue(options.get_option_at_index(0).disabled)

    async def test_search_browses_every_match_and_returns_to_the_chosen_model(self) -> None:
        models = tuple(
            _model((replace(
                _profile(f"model-{i}", required_vram_gb=8, display_name=f"Reasoning {i}"),
                model_size_label="Small",
            ),))
            for i in range(5)
        )
        with patch("llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models", return_value=models):
            app = _StyledApp()
            async with app.run_test(size=(80, 24)) as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                self.assertEqual(len(screen._visible_models()), 5)
                search = screen.query_one(Input)
                await pilot.press("/", *"acme", "slash", *"model", "space", *"reason")
                self.assertEqual(search.value, "acme/model reason")
                self.assertEqual(screen._visible_models(), models)
                await pilot.press("down")
                self.assertIs(screen.focused, screen.query_one(OptionList))
                await pilot.press("end")
                self.assertEqual(screen._highlighted_model_id(), "model-4")
                await pilot.press("/", "enter")
                self.assertEqual(screen._selected_model, models[-1])
                await pilot.press("escape")
                self.assertEqual(screen._phase, "models")
                self.assertEqual(screen._highlighted_model_id(), "model-4")
                self.assertEqual(search.value, "acme/model reason")

                search.focus()
                await pilot.press("z", "enter")
                self.assertEqual(screen._phase, "models")
                self.assertIs(screen.focused, search)
                await pilot.press("escape")
                self.assertEqual(search.value, "")
                self.assertEqual(len(screen._visible_models()), 5)
                self.assertIs(screen.focused, screen.query_one(OptionList))

    async def test_model_list_renders_catalog_models(self) -> None:
        model = _model((_profile("test-model", required_vram_gb=100.0),))
        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                option_list = screen.query_one("#fast-deploy-list", OptionList)
                self.assertEqual(option_list.option_count, 1)
                prompt = Content.from_markup(
                    str(option_list.get_option_at_index(0).prompt)
                ).plain
                self.assertIn("Test Model", prompt)
                self.assertIn("score 12.5", prompt)
                self.assertIn("from ~$8.00/hr", prompt)

    async def test_infra_rows_sorted_cheapest_first_and_routes_selection(self) -> None:
        model = _model((_profile("fits", required_vram_gb=100.0),))
        snapshot = aggregate_compute_availability(
            modal_catalog=[
                ModalGpuSpec("H100", price_per_hour_usd=4.0),
                ModalGpuSpec("L40S", price_per_hour_usd=1.5),
            ]
        )
        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                screen._selected_model = model
                screen.on_fast_deploy_availability_loaded(
                    FastDeployAvailabilityLoaded(snapshot)
                )
                await screen.workers.wait_for_complete()
                await pilot.pause()

                option_list = screen.query_one("#fast-deploy-list", OptionList)
                self.assertEqual(option_list.option_count, 2)
                first = str(option_list.get_option_at_index(0).prompt)
                second = str(option_list.get_option_at_index(1).prompt)
                self.assertIn("L40S", first)
                self.assertIn("~$6.00/hr", first)
                self.assertIn("H100", second)
                self.assertIn("~$8.00/hr", second)

                await pilot.press("enter")
                await pilot.pause()

        self.assertEqual(len(app.quick_deploy_calls), 1)
        selected, alternatives = app.quick_deploy_calls[0]
        self.assertEqual(selected.quote.gpu_count, 4)
        self.assertEqual(selected.quote.gpu_type, "L40S")
        # Equivalent placements travel to confirmation as a bounded retry
        # ladder; Fast Deploy never retries above the user's selected price.
        self.assertEqual(len(alternatives), 2)
        self.assertEqual(alternatives[0].quote.id, selected.quote.id)

    async def test_selected_placement_explains_its_monthly_estimate(self) -> None:
        model = _model((_profile("fits", required_vram_gb=100.0),))
        snapshot = aggregate_compute_availability(
            modal_catalog=[ModalGpuSpec("H100", price_per_hour_usd=4.0)]
        )
        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                screen._selected_model = model
                screen.on_fast_deploy_availability_loaded(
                    FastDeployAvailabilityLoaded(snapshot)
                )
                await screen.workers.wait_for_complete()
                await pilot.pause()

                detail = str(screen.query_one("#fast-deploy-detail", Static).content)
                choices = screen.query_one("#fast-deploy-list", OptionList)
                self.assertIn("/mo", detail)
                self.assertIn(f"'{COST_SCENARIO_WORKDAY.display_name}'", detail)
                self.assertIn("idle timeout", detail)
                self.assertNotIn("/mo", str(choices.highlighted_option.prompt))

    async def test_step_one_and_step_two_advertise_only_their_own_keys(self) -> None:
        """Search and the exclusions list belong to step one, compare-all to step two.

        Leaving them all live told the reader step two had a model search --
        and that "/" there was blocked by their terminal size.
        """
        model = _model((_profile("fits", required_vram_gb=100.0),))
        snapshot = aggregate_compute_availability(
            modal_catalog=[ModalGpuSpec("H100", price_per_hour_usd=4.0)]
        )
        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, FastDeployScreen)

                self.assertTrue(screen.check_action("focus_model_search", ()))
                self.assertTrue(screen.check_action("show_excluded_models", ()))
                self.assertFalse(screen.check_action("toggle_all_placements", ()))

                screen._selected_model = model
                screen.on_fast_deploy_availability_loaded(
                    FastDeployAvailabilityLoaded(snapshot)
                )
                await screen.workers.wait_for_complete()
                await pilot.pause()

                self.assertEqual(screen._phase, "infra")
                self.assertFalse(screen.check_action("focus_model_search", ()))
                self.assertFalse(screen.check_action("show_excluded_models", ()))
                # Hidden when all placements are already shown (no tiers to toggle).
                self.assertFalse(screen.check_action("toggle_all_placements", ()))
                screen._has_tiers = True
                self.assertTrue(screen.check_action("toggle_all_placements", ()))

    async def test_availability_failure_cannot_authorize_a_cached_placement(self) -> None:
        model = _model((_profile("too-large", required_vram_gb=200.0),))
        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                screen._selected_model = model
                screen.on_fast_deploy_availability_failed(
                    FastDeployAvailabilityFailed("provider down")
                )
                await pilot.pause()

                option_list = screen.query_one("#fast-deploy-list", OptionList)
                self.assertEqual(option_list.option_count, 1)
                prompt = str(option_list.get_option_at_index(0).prompt)
                self.assertIn("No current placement", prompt)
                self.assertTrue(option_list.get_option_at_index(0).disabled)
                self.assertIn("provider down", str(screen.query_one("#fast-deploy-detail", Static).content))
                await pilot.press("enter")
                await pilot.pause()
        self.assertEqual(app.quick_deploy_calls, [])

    async def test_prime_only_no_fit_does_not_route_catalog_fallback_to_modal(self) -> None:
        model = _model((_profile("too-large", required_vram_gb=200.0),))
        snapshot = ComputeAvailabilitySnapshot(
            configurations=(),
            errors=(),
            providers=(ComputeProvider.PRIME,),
        )
        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                screen._selected_model = model
                screen.on_fast_deploy_availability_loaded(
                    FastDeployAvailabilityLoaded(snapshot)
                )
                await screen.workers.wait_for_complete()
                await pilot.pause()

                await pilot.press("enter")
                await pilot.pause()

        self.assertEqual(app.quick_deploy_calls, [])

    async def test_no_fit_snapshot_shows_the_placement_blocker(self) -> None:
        model = _model((_profile("too-large", required_vram_gb=200.0),))
        snapshot = aggregate_compute_availability(
            modal_catalog=[ModalGpuSpec("T4", price_per_hour_usd=0.5)]
        )
        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                screen._selected_model = model
                screen.on_fast_deploy_availability_loaded(
                    FastDeployAvailabilityLoaded(snapshot)
                )
                await screen.workers.wait_for_complete()
                await pilot.pause()

                option_list = screen.query_one("#fast-deploy-list", OptionList)
                self.assertEqual(option_list.option_count, 1)
                status = str(screen.query_one("#fast-deploy-status", Static).renderable)
                self.assertIn("refresh offers", status)
                self.assertIn("No priced placement fits", str(screen.query_one("#fast-deploy-detail", Static).content))

    async def test_shared_recipe_profiles_do_not_duplicate_option_ids(self) -> None:
        model = _shared_recipe_model()
        snapshot = aggregate_compute_availability(
            modal_catalog=[
                ModalGpuSpec("H100", price_per_hour_usd=4.0),
                ModalGpuSpec("L40S", price_per_hour_usd=2.0),
            ]
        )
        rows = infra_rows_for_model(model, snapshot)
        quote_ids = [row.plan.quote.id for row in rows]
        self.assertEqual(len(representative_profiles_for_model(model)), 2)
        self.assertEqual(len(quote_ids), len(set(quote_ids)))
        self.assertEqual(len(quote_ids), 4)
        self.assertLess(len(quote_ids), len(model.profiles) * 2)

        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                detail = str(screen.query_one("#fast-deploy-detail", Static).renderable)
                self.assertIn("2 quant options", detail)
                self.assertNotIn("ctx context", detail)
                self.assertNotIn("4 quant", detail)

                screen._selected_model = model
                screen.on_fast_deploy_availability_loaded(
                    FastDeployAvailabilityLoaded(snapshot)
                )
                await screen.workers.wait_for_complete()
                await pilot.pause()

                option_list = screen.query_one("#fast-deploy-list", OptionList)
                # The two floor placements cost and run the same, so the
                # default view is the single recommended tier, not the
                # duplicated full list; "Compare all" restores it.
                self.assertEqual(option_list.option_count, 1)
                first = str(option_list.get_option_at_index(0).prompt)
                self.assertIn("Modal", first)
                await pilot.press("a")
                await pilot.pause()
                self.assertEqual(option_list.option_count, len(rows))
                rendered_ids = [
                    option_list.get_option_at_index(index).id
                    for index in range(option_list.option_count)
                ]
                self.assertEqual(len(rendered_ids), len(set(rendered_ids)))

    async def test_same_gpu_provider_regions_collapse_to_one_row(self) -> None:
        model = _model((_profile("fits", required_vram_gb=20.0),))
        snapshot = aggregate_compute_availability(
            prime_offers=(
                ComputeOffer(
                    id="offer-us",
                    cloud_id="cloud-1",
                    provider_name="provider-1",
                    gpu_type="H100_80GB",
                    gpu_count=1,
                    gpu_memory_gb=80.0,
                    country="US",
                    security="secure_cloud",
                    price_per_hour=3.29,
                    stock_status="Available",
                    images=(preferred_prime_offer_image(BackendType.LLAMACPP),),
                ),
                ComputeOffer(
                    id="offer-in",
                    cloud_id="cloud-1",
                    provider_name="provider-1",
                    gpu_type="H100_80GB",
                    gpu_count=1,
                    gpu_memory_gb=80.0,
                    country="IN",
                    security="secure_cloud",
                    price_per_hour=3.49,
                    stock_status="Available",
                    images=(preferred_prime_offer_image(BackendType.LLAMACPP),),
                ),
            )
        )
        rows = infra_rows_for_model(model, snapshot)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].plan.quote.region, "US")
        self.assertEqual(len(rows[0].alternative_plans), 2)
        self.assertEqual(
            {plan.quote.region for plan in rows[0].alternative_plans},
            {"US", "IN"},
        )

    async def test_search_and_refresh_stay_responsive_during_placement_pricing(self) -> None:
        model = _model((_profile("fits", required_vram_gb=20),))
        old = aggregate_compute_availability(modal_catalog=[ModalGpuSpec("L4", 9.0)])
        new = aggregate_compute_availability(modal_catalog=[ModalGpuSpec("L4", 1.0)])
        started, release, finished = threading.Event(), threading.Event(), threading.Event()

        def price(model, snapshot, **kwargs):
            if snapshot is old:
                started.set()
                try:
                    if not release.wait(5):
                        raise TimeoutError("Search never responded while pricing was in progress")
                    return infra_rows_for_model(model, snapshot, **kwargs)
                finally:
                    finished.set()
            return infra_rows_for_model(model, snapshot, **kwargs)

        path = "llm_launchpad.tui.screens.fast_deploy"
        app = _StyledApp()
        with (
            patch(f"{path}.list_quick_deploy_models", return_value=(model,)),
            patch(f"{path}.load_compute_availability", side_effect=(old, new)),
            patch(f"{path}.infra_rows_for_model", side_effect=price),
        ):
            async with app.run_test(size=(80, 24)) as pilot:
                screen = FastDeployScreen()
                await app.push_screen(screen)
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 2))
                    await pilot.press("/", "f", "i", "t")
                    self.assertEqual(screen.query_one(Input).value, "fit")
                    self.assertFalse(finished.is_set())
                    await pilot.press("down", "r")
                    await screen.workers.wait_for_complete()
                    await pilot.pause()
                    options = screen.query_one(OptionList)
                    self.assertIn("$1.00/hr", str(options.get_option_at_index(0).prompt))
                finally:
                    release.set()
                self.assertTrue(await asyncio.to_thread(finished.wait, 2))
                await pilot.pause()
                self.assertIn("$1.00/hr", str(options.get_option_at_index(0).prompt))
                self.assertEqual(screen.query_one(Input).value, "fit")

    async def test_back_still_works_while_pricing_shorter_contexts(self) -> None:
        from llm_launchpad.tui.screens.fast_deploy import _price_shorter_contexts

        model = _model((_profile("fits", required_vram_gb=20),))
        started, release, finished = threading.Event(), threading.Event(), threading.Event()

        def shorter(model, snapshot):
            started.set()
            try:
                if not release.wait(5):
                    raise TimeoutError("Back never responded while pricing shorter contexts")
                return _price_shorter_contexts(model, snapshot)
            finally:
                finished.set()

        path = "llm_launchpad.tui.screens.fast_deploy"
        app = _StyledApp()
        with (
            patch(f"{path}.list_quick_deploy_models", return_value=(model,)),
            patch(f"{path}._price_shorter_contexts", side_effect=shorter),
        ):
            async with app.run_test(size=(80, 24)) as pilot:
                screen = FastDeployScreen(initial_model_id=model.id)
                await app.push_screen(screen)
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 2))
                    await pilot.press("escape", "/")
                    self.assertEqual(screen._phase, "models")
                    self.assertIs(screen.focused, screen.query_one(Input))
                    self.assertFalse(finished.is_set())
                finally:
                    release.set()
                self.assertTrue(await asyncio.to_thread(finished.wait, 2))
                await pilot.pause()
                self.assertEqual(screen._phase, "models")

    async def test_escape_during_load_returns_to_models_and_ignores_stale_result(
        self,
    ) -> None:
        model = _model((_profile("fits", required_vram_gb=100.0),))
        snapshot = aggregate_compute_availability(
            modal_catalog=[ModalGpuSpec("H100", price_per_hour_usd=4.0)]
        )
        started = threading.Event()
        release = threading.Event()

        def fake_load(**_kwargs: object) -> object:
            started.set()
            release.wait(timeout=5)
            return snapshot

        app = _TestApp()
        try:
            with patch(
                "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
                return_value=(model,),
            ), patch(
                "llm_launchpad.tui.screens.fast_deploy.load_compute_availability",
                side_effect=fake_load,
            ):
                async with app.run_test() as pilot:
                    app.push_screen(FastDeployScreen())
                    await pilot.pause()

                    screen = app.screen
                    assert isinstance(screen, FastDeployScreen)
                    await pilot.press("enter")
                    self.assertTrue(started.wait(2))
                    self.assertEqual(screen._phase, "loading")
                    request_id = screen._availability_request_id

                    await pilot.press("escape")
                    await pilot.pause()

                    self.assertIsInstance(app.screen, FastDeployScreen)
                    self.assertEqual(screen._phase, "models")
                    status = str(screen.query_one("#fast-deploy-status", Static).renderable)
                    self.assertIn("1 model", status)

                    screen.on_fast_deploy_availability_loaded(
                        FastDeployAvailabilityLoaded(snapshot, request_id=request_id)
                    )
                    await pilot.pause()
                    self.assertEqual(screen._phase, "models")
                    self.assertEqual(
                        screen.query_one("#fast-deploy-list", OptionList).option_count,
                        1,
                    )
        finally:
            release.set()

    async def test_live_catalog_activation_refreshes_model_list(self) -> None:
        first = _model((_profile("first-model", required_vram_gb=20.0),))
        second = _model((_profile("second-model", required_vram_gb=20.0),))
        catalog_models: list[tuple[QuickDeployModel, ...]] = [(first,)]
        catalog_info: list[QuickDeployCatalogInfo] = [
            QuickDeployCatalogInfo(source_label="Bundled catalog")
        ]

        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            side_effect=lambda: catalog_models[0],
        ), patch(
            "llm_launchpad.tui.screens.fast_deploy.get_quick_deploy_catalog_info",
            side_effect=lambda: catalog_info[0],
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                option_list = screen.query_one("#fast-deploy-list", OptionList)
                self.assertEqual(option_list.option_count, 1)
                # A non-live catalog names its provenance in the subtitle; the
                # status line counts what is currently listed.
                self.assertIn(
                    "Bundled catalog",
                    str(screen.query_one("#fast-deploy-subtitle", Static).renderable),
                )

                catalog_models[0] = (first, second)
                catalog_info[0] = QuickDeployCatalogInfo(
                    source_label="Live AAI rankings",
                    is_live=True,
                )
                screen._apply_model_catalog()
                await pilot.pause()

                option_list = screen.query_one("#fast-deploy-list", OptionList)
                self.assertEqual(option_list.option_count, 2)
                # The live catalog is the normal case and needs no provenance
                # line; the subtitle hides rather than restating it.
                subtitle = screen.query_one("#fast-deploy-subtitle", Static)
                self.assertNotIn("Live AAI rankings", str(subtitle.renderable))
                self.assertTrue(subtitle.has_class("hidden"))

    async def test_layout_css_gives_the_model_list_flexible_height(self) -> None:
        model = _model((_profile("fits", required_vram_gb=100.0),))
        app = _StyledApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test(size=(140, 42)) as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                option_list = screen.query_one("#fast-deploy-list", OptionList)
                detail = screen.query_one("#fast-deploy-detail", Static)
                # Every option shows, and the list stops there: a one-model
                # list used to fill twenty rows and push its detail panel to
                # the bottom of the screen.
                self.assertGreaterEqual(option_list.size.height, option_list.option_count)
                self.assertLessEqual(option_list.size.height, option_list.option_count + 1)
                self.assertLessEqual(detail.region.y - option_list.region.bottom, 1)
                self.assertGreaterEqual(detail.size.height, 3)

    async def test_gpu_filter_limits_model_list_to_compatible_shapes(self) -> None:
        small = _model(
            (replace(
                _profile("small-fit", required_vram_gb=20.0, gpu_type="T4"),
                model_size_label="Compact ≤40B",
            ),)
        )
        huge = _model(
            (
                replace(
                    _profile(
                        "huge-fit",
                        required_vram_gb=200.0,
                        gpu_type="B200",
                        display_name="Huge Model",
                    ),
                    model_size_label="Large >150B",
                ),
            )
        )
        snapshot = aggregate_compute_availability(
            modal_catalog=[ModalGpuSpec("T4", price_per_hour_usd=0.5)]
        )
        self.assertEqual(len(snapshot.configurations), 1)
        gpu_type = snapshot.configurations[0].gpu_type
        option_values = [value for _label, value in _gpu_filter_options(snapshot)]
        self.assertEqual(option_values[0], "any")
        self.assertIn(gpu_type, option_values)

        app = _TestApp()
        with (
            patch("llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models", return_value=(small, huge)),
            patch("llm_launchpad.tui.screens.fast_deploy.load_compute_availability", return_value=snapshot),
        ):
            async with app.run_test() as pilot:
                screen = FastDeployScreen()
                await app.push_screen(screen)
                for _ in range(80):
                    await pilot.pause()
                    if len(screen._prices) == 2 and not screen._pricing_pending:
                        break
                selector = screen.query_one("#fast-deploy-gpu-filter", Select)
                selector.value = gpu_type
                await pilot.pause()
                self.assertEqual(screen._gpu_filter, gpu_type)

                option_list = screen.query_one("#fast-deploy-list", OptionList)
                ids = [
                    option_list.get_option_at_index(index).id
                    for index in range(option_list.option_count)
                ]
                self.assertEqual(ids, ["small-fit"])
                self.assertIn("Small", str(option_list.get_option_at_index(0).prompt))
                self.assertEqual(screen._highlighted_model_id(), "small-fit")
                status = str(screen.query_one("#fast-deploy-status", Static).renderable)
                self.assertIn(gpu_type, status)

                await pilot.press("/", "h", "u", "g", "e")
                self.assertEqual(screen._gpu_filter, gpu_type)
                self.assertNotIn("huge-fit", [row.id for row in option_list.options])
                self.assertIn("Search all GPUs", str(option_list.highlighted_option.prompt))
                await pilot.press("enter")
                self.assertEqual(selector.value, "any")
                self.assertIn("huge-fit", [row.id for row in option_list.options])

    async def test_model_list_uses_live_cheapest_price_when_snapshot_loaded(self) -> None:
        model = _model((_profile("fits", required_vram_gb=100.0),))
        snapshot = aggregate_compute_availability(
            modal_catalog=[ModalGpuSpec("L40S", price_per_hour_usd=1.5)]
        )
        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                option_list = screen.query_one("#fast-deploy-list", OptionList)
                self.assertIn(
                    "from ~$8.00/hr",
                    Content.from_markup(str(option_list.get_option_at_index(0).prompt)).plain,
                )

                screen.on_fast_deploy_availability_loaded(
                    FastDeployAvailabilityLoaded(snapshot, purpose="filter")
                )
                await screen.workers.wait_for_complete()
                await pilot.pause()

                option_list = screen.query_one("#fast-deploy-list", OptionList)
                self.assertIn(
                    "from ~$6.00/hr",
                    Content.from_markup(str(option_list.get_option_at_index(0).prompt)).plain,
                )

    async def test_infra_rows_use_canonical_gpu_labels(self) -> None:
        model = _model((_profile("fits", required_vram_gb=20.0),))
        snapshot = aggregate_compute_availability(
            modal_catalog=[ModalGpuSpec("H100!", price_per_hour_usd=4.0)],
            prime_offers=(
                ComputeOffer(
                    id="offer-us",
                    cloud_id="cloud-1",
                    provider_name="provider-1",
                    gpu_type="A6000_48GB",
                    gpu_count=1,
                    gpu_memory_gb=48.0,
                    country="US",
                    security="secure_cloud",
                    price_per_hour=0.54,
                    stock_status="Available",
                    images=(preferred_prime_offer_image(BackendType.LLAMACPP),),
                ),
            ),
        )
        labels = {
            row.configuration.gpu_type for row in infra_rows_for_model(model, snapshot)
        }
        self.assertEqual(labels, {"A6000 48GB", "H100 80GB"})

        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                screen._selected_model = model
                screen.on_fast_deploy_availability_loaded(
                    FastDeployAvailabilityLoaded(snapshot)
                )
                await screen.workers.wait_for_complete()
                await pilot.pause()

                option_list = screen.query_one("#fast-deploy-list", OptionList)
                prompts = [
                    str(option_list.get_option_at_index(index).prompt)
                    for index in range(option_list.option_count)
                ]
                joined = "\n".join(prompts)
                self.assertIn("A6000 48GB", joined)
                self.assertIn("H100 80GB", joined)
                self.assertNotIn("H100!", joined)
                self.assertNotIn("A6000_48GB", joined)
                subtitle = str(screen.query_one("#fast-deploy-subtitle", Static).renderable)
                self.assertNotIn("Pick infrastructure", subtitle)

    async def test_gpu_filter_without_matching_infra_does_not_show_other_gpus(
        self,
    ) -> None:
        model = _model((_profile("fits", required_vram_gb=20.0, gpu_type="T4"),))
        snapshot = aggregate_compute_availability(
            modal_catalog=[ModalGpuSpec("T4", price_per_hour_usd=0.5)]
        )
        app = _TestApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test() as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                screen._selected_model = model
                screen._gpu_filter = "B200 180GB"
                screen.on_fast_deploy_availability_loaded(
                    FastDeployAvailabilityLoaded(snapshot)
                )
                await screen.workers.wait_for_complete()
                await pilot.pause()

                option_list = screen.query_one("#fast-deploy-list", OptionList)
                prompt = str(option_list.get_option_at_index(0).prompt)
                self.assertIn("No placements on B200 180GB", prompt)
                self.assertNotIn("T4", prompt)
                status = str(screen.query_one("#fast-deploy-status", Static).renderable)
                self.assertIn("No live placements on B200 180GB", status)

    async def test_compact_viewport_keeps_model_list_usable(self) -> None:
        models = tuple(
            _model((replace(_profile(f"model-{i}", required_vram_gb=8), model_size_label=size),))
            for i, size in enumerate(["Small"] * 3 + ["Medium"] * 3 + ["Large"] * 3)
        )
        app = _StyledApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=models,
        ):
            async with app.run_test(size=(80, 24)) as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                option_list = screen.query_one("#fast-deploy-list", OptionList)
                search = screen.query_one("#fast-deploy-model-search", Input)
                gpu = screen.query_one("#fast-deploy-gpu-filter")
                self.assertEqual(search.region.y, gpu.region.y)
                visible_rows = [
                    option_list.render_line(y).text for y in range(option_list.scrollable_content_region.height)
                ]
                self.assertGreaterEqual(sum("Model " in row for row in visible_rows), 6)

                await pilot.press("/")
                self.assertTrue(search.display)
                self.assertIs(screen.focused, search)

                await pilot.resize_terminal(51, 35)
                await pilot.pause()
                self.assertLessEqual(search.region.bottom, gpu.region.y)
                await pilot.resize_terminal(40, 12)
                await pilot.pause()
                self.assertEqual(search.region.height, 1)
                rows = [option_list.render_line(y).text for y in range(option_list.scrollable_content_region.height)]
                self.assertGreaterEqual(sum("Model " in row for row in rows), 2)


    async def test_a_phone_in_portrait_keeps_the_list_and_its_detail(self) -> None:
        """Width alone used to trigger the 40x12 economies.

        A phone in portrait is under 60 columns but tall: it got a three-row
        list showing one model, no detail, no status and no footer above thirty
        empty rows. Only a terminal that is also short gives those up.
        """
        models = tuple(
            _model((_profile(f"fits-{index}", required_vram_gb=100.0),))
            for index in range(4)
        )
        app = _StyledApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=models,
        ):
            async with app.run_test(size=(51, 45)) as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                option_list = screen.query_one("#fast-deploy-list", OptionList)
                detail = screen.query_one("#fast-deploy-detail", Static)
                self.assertGreaterEqual(option_list.size.height, option_list.option_count)
                self.assertTrue(detail.display)
                self.assertGreater(detail.region.height, 0)

                await pilot.resize_terminal(51, 18)
                await pilot.pause()
                self.assertFalse(detail.display)

    async def test_model_rows_stay_inside_the_list_at_eighty_columns(self) -> None:
        """The row carried the size bucket its own section heading states.

        At 80 columns that pushed the line past the list, wrapping "~$4.00/hr"
        onto a second row and splitting the price across the box border.
        """
        model = _model(
            (
                _profile(
                    "fits",
                    required_vram_gb=100.0,
                    display_name="A Fairly Long Model Name Here",
                ),
            )
        )
        app = _StyledApp()
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models",
            return_value=(model,),
        ):
            async with app.run_test(size=(80, 24)) as pilot:
                app.push_screen(FastDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, FastDeployScreen)
                option_list = screen.query_one("#fast-deploy-list", OptionList)
                width = option_list.content_size.width
                for index in range(option_list.option_count):
                    prompt = str(option_list.get_option_at_index(index).prompt)
                    with self.subTest(row=prompt):
                        plain = Content.from_markup(prompt).plain
                        self.assertLessEqual(cell_len(plain), width)

    async def test_pending_catalog_renders_building_state(self) -> None:
        app = _StyledApp()
        quick_deploy._reset_quick_deploy_catalog_cache()
        async with app.run_test(size=(140, 42)) as pilot:
            app.push_screen(FastDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, FastDeployScreen)
            option_list = screen.query_one("#fast-deploy-list", OptionList)
            prompt = str(option_list.get_option_at_index(0).prompt)
            self.assertIn("Building the live model catalog", prompt)
            status = str(screen.query_one("#fast-deploy-status", Static).renderable)
            self.assertIn("Building the live model catalog", status)

    async def test_failed_catalog_renders_unavailable_with_custom_deploy_option(self) -> None:
        from llm_launchpad.core.quick_deploy import record_quick_deploy_catalog_failure

        quick_deploy._reset_quick_deploy_catalog_cache()
        record_quick_deploy_catalog_failure("catalog build failed")

        app = _StyledApp()
        async with app.run_test(size=(140, 42)) as pilot:
            app.push_screen(FastDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, FastDeployScreen)
            option_list = screen.query_one("#fast-deploy-list", OptionList)
            prompt = str(option_list.get_option_at_index(0).prompt)
            self.assertIn("Open Advanced deploy", prompt)
            status = str(screen.query_one("#fast-deploy-status", Static).renderable)
            self.assertIn("Live model catalog unavailable", status)
            self.assertIn("Advanced deploy", status)
            self.assertIn("catalog build failed", status)

            # Selecting the custom-deploy option triggers the custom deploy flow.
            app.action_push_custom_deploy = lambda: setattr(app, "_custom_called", True)  # type: ignore[attr-defined]
            app._custom_called = False  # type: ignore[attr-defined]
            # Re-define after screen is mounted so _goto_custom_deploy sees it.
            screen._choose("fast-deploy-open-custom-deploy")
            await pilot.pause()
            self.assertTrue(getattr(app, "_custom_called", False))

        quick_deploy._reset_quick_deploy_catalog_cache()

    async def test_building_catalog_shows_in_progress_spinner(self) -> None:
        from llm_launchpad.core.deploy_log_summary import SUMMARY_SPINNER_FRAMES

        quick_deploy._reset_quick_deploy_catalog_cache()
        self.addCleanup(quick_deploy._reset_quick_deploy_catalog_cache)

        app = _StyledApp()
        async with app.run_test(size=(140, 42)) as pilot:
            app.push_screen(FastDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, FastDeployScreen)
            self.assertTrue(screen._catalog_building)
            option_list = screen.query_one("#fast-deploy-list", OptionList)
            # The 0.25s spinner interval may tick between mount and the first
            # assertion on slower/contended runners, so assert against the
            # frame actually on screen instead of assuming index 0.
            initial_index = screen._catalog_spinner_index
            status = str(screen.query_one("#fast-deploy-status", Static).renderable)
            self.assertIn("Building the live model catalog", status)
            self.assertIn(SUMMARY_SPINNER_FRAMES[initial_index], status)
            self.assertIn(
                SUMMARY_SPINNER_FRAMES[initial_index],
                str(option_list.get_option_at_index(0).prompt),
            )

            screen._tick_catalog_spinner()
            expected_index = (initial_index + 1) % len(SUMMARY_SPINNER_FRAMES)
            self.assertEqual(screen._catalog_spinner_index, expected_index)
            status = str(screen.query_one("#fast-deploy-status", Static).renderable)
            self.assertIn(SUMMARY_SPINNER_FRAMES[expected_index], status)
            self.assertIn(
                SUMMARY_SPINNER_FRAMES[expected_index],
                str(option_list.get_option_at_index(0).prompt),
            )

            # Activating a live catalog stops the spinner and renders models.
            profile = _profile("Spinner-Model", required_vram_gb=8.0)
            quick_deploy.activate_quick_deploy_catalog(
                QuickDeployCatalogInfo(source_label="Test catalog", ready=True),
                (profile,),
            )
            screen._apply_model_catalog(force=True)
            await pilot.pause()

            self.assertFalse(screen._catalog_building)
            status = str(screen.query_one("#fast-deploy-status", Static).renderable)
            self.assertNotIn("Building the live model catalog", status)
            self.assertGreaterEqual(option_list.option_count, 1)
            self.assertNotIn(
                "Building the live model catalog",
                str(option_list.get_option_at_index(0).prompt),
            )

    async def test_incremental_catalog_refresh_updates_list_immediately_and_keeps_prices(self) -> None:
        from dataclasses import replace as dc_replace
        from llm_launchpad.core.deploy_log_summary import SUMMARY_SPINNER_FRAMES
        from tests.catalog_fixtures import STATIC_LIKE_PROFILES

        first = STATIC_LIKE_PROFILES[0]
        second = dc_replace(
            STATIC_LIKE_PROFILES[1],
            id="fresh-model-q4-cheap",
            display_name="Fresh Streamed Model",
            repo_id="unsloth/Fresh-Streamed-Model-GGUF",
            benchmark_model_id="aa-fresh-streamed",
            benchmark_score=99.0,
            benchmark_rank=1,
        )
        quick_deploy.activate_quick_deploy_catalog(
            QuickDeployCatalogInfo(source_label="Live", is_live=True, ready=True, refreshing=True),
            (first,),
        )

        refresh_calls: list[bool] = []

        class _RefreshApp(_TestApp):
            def begin_quick_deploy_catalog_refresh(self, *, force: bool = False) -> bool:
                refresh_calls.append(force)
                return True

        app = _RefreshApp()
        async with app.run_test(size=(120, 32)) as pilot:
            app.push_screen(FastDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, FastDeployScreen)
            await screen.workers.wait_for_complete()
            await pilot.pause()

            status_before = str(screen.query_one("#fast-deploy-status", Static).render())
            self.assertIn("Refreshing model catalog…", status_before)
            self.assertTrue(any(frame in status_before for frame in SUMMARY_SPINNER_FRAMES))
            self.assertIsNotNone(screen._catalog_spinner_timer)
            before_index = screen._catalog_spinner_index
            screen._tick_catalog_spinner()
            status_ticked = str(screen.query_one("#fast-deploy-status", Static).render())
            self.assertEqual(
                screen._catalog_spinner_index,
                (before_index + 1) % len(SUMMARY_SPINNER_FRAMES),
            )
            self.assertIn(SUMMARY_SPINNER_FRAMES[screen._catalog_spinner_index], status_ticked)
            first_model_id = screen._models[0].id
            first_price = screen._prices.get(first_model_id)
            self.assertIsNotNone(first_price)

            # A partial catalog update arrives with a new model: list updates
            # immediately without discarding unchanged models' cached prices.
            quick_deploy.activate_quick_deploy_catalog(
                QuickDeployCatalogInfo(source_label="Live", is_live=True, ready=True, refreshing=False),
                (first, second),
            )
            screen.refresh_quick_deploy_catalog()
            await screen.workers.wait_for_complete()
            await pilot.pause()

            self.assertIn("fresh streamed model", screen._model_by_id)
            self.assertIs(screen._prices.get(first_model_id), first_price)
            status_after = str(screen.query_one("#fast-deploy-status", Static).render())
            self.assertNotIn("Refreshing model catalog…", status_after)
            self.assertIsNone(screen._catalog_spinner_timer)
            # A timer tick already queued when the refresh finished must do nothing.
            final_index = screen._catalog_spinner_index
            screen._tick_catalog_spinner()
            self.assertEqual(screen._catalog_spinner_index, final_index)
            self.assertIsNone(screen._catalog_spinner_timer)

            screen.action_refresh_availability()
            await pilot.pause()
            self.assertEqual(refresh_calls, [True])
            self.assertIsNotNone(screen._catalog_spinner_timer)


class FastDeployMainMenuTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._prime_refresh_patch = patch.object(
            MainMenuScreen,
            "_refresh_prime_auth_status",
            lambda self: None,
        )
        self._prime_refresh_patch.start()
        self._catalog_refresh_patch = patch.object(
            MainMenuScreen,
            "_refresh_quick_deploy_catalog",
            lambda self: None,
        )
        self._catalog_refresh_patch.start()
        self._availability_patch = patch(
            "llm_launchpad.tui.screens.fast_deploy.load_compute_availability",
            return_value=aggregate_compute_availability(),
        )
        self._availability_patch.start()
        quick_deploy._reset_quick_deploy_catalog_cache()

    def tearDown(self) -> None:
        self._prime_refresh_patch.stop()
        self._catalog_refresh_patch.stop()
        self._availability_patch.stop()
        quick_deploy._reset_quick_deploy_catalog_cache()

    async def test_main_menu_entry_routes_to_fast_deploy(self) -> None:
        app = _TestApp()
        with patch.object(MainMenuScreen, "_refresh_modal_auth_status", lambda self: None), patch.object(
            MainMenuScreen, "_refresh_hf_auth_status", lambda self: None
        ), patch.object(MainMenuScreen, "_refresh_panels", lambda self: None), patch.object(
            MainMenuScreen, "_refresh_storage_estimate", lambda self: None
        ):
            async with app.run_test() as pilot:
                app.push_screen(MainMenuScreen(username="alice", version="1.0.0"))
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, MainMenuScreen)
                action_list = screen.query_one("#action-list", OptionList)
                fast_option = next(
                    action_list.get_option_at_index(index)
                    for index in range(action_list.option_count)
                    if action_list.get_option_at_index(index).id == "deploy"
                )
                screen.on_option_list_option_selected(
                    SimpleNamespace(option=fast_option, option_list=action_list)
                )
                await pilot.pause()

                self.assertEqual(app.fast_deploy_calls, 1)
                self.assertIsInstance(app.screen, FastDeployScreen)


if __name__ == "__main__":
    unittest.main()


class QuantDisclosureRenderTests(unittest.TestCase):
    """A bit width the user did not choose has to be legible at any width."""

    def _tier(self, key: str, quant: str | None, price: float) -> ServingTier:
        recipe = InferenceRecipe(
            id=key,
            model_key="model",
            display_name="Model",
            quant=quant,
            backend=BackendType.LLAMACPP,
            model_id="org/model",
        )
        quote = ProviderQuote(
            id=key,
            recipe_id=key,
            provider=ComputeProvider.PRIME,
            provider_reference=key,
            gpu_type="B200",
            gpu_count=1,
            price_per_hour_usd=price,
            billing_model=BillingModel.PROVISIONED,
            gpu_memory_gb=180.0,
        )
        return ServingTier(
            key=key,
            label=key.title(),
            plan=InferencePlan(recipe=recipe, quote=quote, assessment=None),
            is_recommended=key == BALANCED,
        )

    def test_the_default_tier_view_omits_the_saver(self) -> None:
        # The saver stays in "Compare all"; the default view leads with
        # floor-or-better placements only.
        tiers = [
            self._tier(ECONOMY, "UD-Q4_K_XL", 4.95),
            self._tier(BALANCED, "UD-Q4_K_XL", 6.25),
            self._tier(SAVER, "UD-Q2_K_XL", 2.50),
        ]
        with patch(
            "llm_launchpad.tui.screens.fast_deploy.serving_tiers", return_value=tuple(tiers)
        ):
            result = FastDeployScreen()._tiers_for(
                [SimpleNamespace(plan=tier.plan) for tier in tiers]
            )
        self.assertEqual([tier.key for tier in result], [ECONOMY, BALANCED])

    def test_prices_stay_aligned_when_only_one_tier_is_reduced(self) -> None:
        tiers = [
            self._tier(ECONOMY, "UD-Q4_K_XL", 4.95),
            self._tier(BALANCED, "UD-Q4_K_XL", 6.25),
            self._tier(SAVER, "UD-Q2_K_XL", 2.50),
        ]
        width = _tier_quality_width(tiers)

        for mode in (WidthMode.MINIMAL, WidthMode.COMPACT, WidthMode.WIDE):
            with self.subTest(width_mode=mode):
                columns = {
                    Content.from_markup(_tier_option(tier, mode, width)).plain.index("$")
                    for tier in tiers
                }
                # One shared column, whether or not the row fills it.
                self.assertEqual(len(columns), 1)

    def test_no_column_is_reserved_when_every_tier_meets_the_floor(self) -> None:
        tiers = [
            self._tier(ECONOMY, "UD-Q4_K_XL", 3.03),
            self._tier(BALANCED, "Q4_K_M", 6.25),
        ]

        # Otherwise every row of every model is indented to make room for a
        # disclosure none of them carries.
        self.assertEqual(_tier_quality_width(tiers), 0)
        rendered = Content.from_markup(_tier_option(tiers[0], WidthMode.WIDE, 0)).plain
        self.assertNotIn("-bit", rendered)

    def test_the_bit_width_survives_the_narrowest_terminal(self) -> None:
        saver = self._tier(SAVER, "UD-Q2_K_XL", 2.50)
        width = _tier_quality_width([saver])

        # MINIMAL drops the tradeoff clause, which is the other place the
        # disclosure lives. It must not be the only place.
        rendered = Content.from_markup(_tier_option(saver, WidthMode.MINIMAL, width)).plain
        self.assertIn("2-bit", rendered)

    def test_tier_rows_and_detail_name_the_compute_provider(self) -> None:
        from llm_launchpad.protocol.models import ComputeConfiguration
        from llm_launchpad.tui.screens.fast_deploy import _InfraRow, _infra_detail

        for provider, expected_wide, expected_short in (
            (ComputeProvider.MODAL, "Modal", "Modal"),
            (ComputeProvider.PRIME, "Prime Intellect", "Prime"),
            (ComputeProvider.VAST, "Vast.ai", "Vast.ai"),
        ):
            tier = self._tier(ECONOMY, "UD-Q4_K_XL", 3.03)
            plan = replace(tier.plan, quote=replace(tier.plan.quote, provider=provider))
            tier = replace(tier, plan=plan)
            with self.subTest(provider=provider):
                wide = Content.from_markup(_tier_option(tier, WidthMode.WIDE, 0)).plain
                compact = Content.from_markup(_tier_option(tier, WidthMode.COMPACT, 0)).plain
                minimal = Content.from_markup(_tier_option(tier, WidthMode.MINIMAL, 0)).plain
                self.assertIn(expected_wide, wide)
                self.assertIn(expected_short, compact)
                self.assertIn(expected_short, minimal)

                row = _InfraRow(
                    profile=_profile("model", required_vram_gb=40.0),
                    plan=plan,
                    configuration=ComputeConfiguration(
                        id="cfg", gpu_type="B200", gpu_memory_gb=180.0, placements=()
                    ),
                    alternative_plans=(plan,),
                )
                detail = Content.from_markup(_infra_detail(row)).plain
                self.assertIn(expected_wide, detail)
                self.assertIn("1x B200", detail)

    def test_a_reduced_quant_is_flagged_rather_than_highlighted(self) -> None:
        reduced = _quant_markup(
            _profile("small", required_vram_gb=40.0, quant="UD-Q2_K_XL")
        )
        full = _quant_markup(
            _profile("full", required_vram_gb=70.0, quant="UD-Q4_K_XL")
        )

        # Green read as a recommendation for the row costing the most quality.
        self.assertIn("$warning", reduced)
        self.assertNotIn("#7bf168", reduced)
        self.assertIn("dim", full)


class DeployKeyHintTests(unittest.TestCase):
    """Narrow viewports restate the deploy shortcuts when the footer is hidden."""

    def test_the_keyboard_route_is_stated_beside_the_button(self) -> None:
        from llm_launchpad.tui.screens.quick_deploy import deploy_key_hint

        narrow = Content.from_markup(deploy_key_hint(narrow=True)).plain
        self.assertIn("enter", narrow)
        self.assertIn("ctrl+d", narrow)
        self.assertIn("Deploy", narrow)
        # A wide terminal shows the same key in its footer.
        self.assertEqual(deploy_key_hint(narrow=False), "")

    def test_the_hint_fits_a_phone_viewport(self) -> None:
        from llm_launchpad.tui.screens.quick_deploy import deploy_key_hint

        # The hint is one row high, so anything that does not fit is cut. The
        # full sentence lost its final word on a real phone terminal.
        narrow = Content.from_markup(deploy_key_hint(narrow=True)).plain
        self.assertLessEqual(cell_len(narrow), 46)
        self.assertIn("ctrl+d", narrow)

    def test_it_describes_keyboard_navigation_without_a_mouse_toggle(self) -> None:
        from llm_launchpad.tui.screens.quick_deploy import deploy_key_hint

        text = Content.from_markup(deploy_key_hint(narrow=True)).plain
        self.assertNotIn("ctrl+t", text)
        self.assertIn("enter to Deploy", text)

    def test_enter_is_not_bound_to_deploy(self) -> None:
        from llm_launchpad.tui.screens.quick_deploy import QuickDeployScreen

        bound = {
            binding.key
            for binding in QuickDeployScreen.BINDINGS
            if getattr(binding, "action", "") == "deploy"
        }

        self.assertIn("ctrl+d", bound)
        self.assertNotIn("enter", bound)
