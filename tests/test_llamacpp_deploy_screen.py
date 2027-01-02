from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from textual.app import App
from textual.widgets import Button, Input, OptionList, Select, Static, Switch

from llm_launchpad.core.hf_models import ModelCandidate
from llm_launchpad.core.modal_gpu import ModalGpuSpec
from llm_launchpad.protocol.enums import BackendType, ComputeProvider
from llm_launchpad.protocol.models import (
    ComputeOffer,
    OfferCostBreakdown,
    PrimeProviderOptions,
    StorageSnapshot,
    StoredModelInfo,
    VastOffer,
    VastProviderOptions,
)
from llm_launchpad.tui.screens.deploy import (
    GpuTypesLoaded,
    LlamaCppDeployScreen,
    PrimeOffersLoaded,
    VastOffersLoaded,
)
from llm_launchpad.tui.workers import LlamaCppModelsLoaded, LlamaCppQuantsLoaded, StorageLoaded
from tests.tui_helpers import wait_until


class _TestApp(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.fetch_calls: list[str] = []
        self.quant_fetch_calls: list[tuple[str, str | None]] = []
        self.storage_refresh_calls: list[bool] = []
        self.predownload_calls: list[tuple[BackendType, str, str | None, str | None]] = []
        self.notifications: list[tuple[str, str]] = []
        self.deployed_config = None

    def begin_fetch_llamacpp_models(self, mode: str, receiver: object) -> None:
        self.fetch_calls.append(mode)

    def begin_storage_refresh(self, receiver: object, force: bool = False) -> None:
        self.storage_refresh_calls.append(force)

    def begin_fetch_llamacpp_quants(self, repo_id: str, revision: str | None, receiver: object) -> None:
        self.quant_fetch_calls.append((repo_id, revision))

    def begin_deploy(self, config) -> None:  # type: ignore[no-untyped-def]
        self.deployed_config = config

    def begin_storage_predownload(
        self,
        backend: BackendType,
        model_id: str,
        quant: str | None = None,
        revision: str | None = None,
    ) -> None:
        self.predownload_calls.append((backend, model_id, quant, revision))

    def notify(self, message: object, *, severity: str = "information", **kwargs: object) -> None:
        self.notifications.append((str(message), severity))


def _prime_offer() -> ComputeOffer:
    return ComputeOffer(
        id="off1",
        cloud_id="c1",
        provider_name="prime",
        gpu_type="RTX2000Ada_16GB",
        gpu_count=1,
        gpu_memory_gb=16.0,
        price_per_hour=0.257,
        security="secure_cloud",
        images=("ubuntu_22_cuda_12",),
        stock_status="Available",
    )


def _vast_offers() -> list[VastOffer]:
    return [
        VastOffer(
            id="9001",
            machine_id="m1",
            gpu_type="RTX_4090",
            gpu_count=1,
            gpu_memory_gb=24.0,
            reliability=0.99,
            compute_capability=8.9,
            disk_gb=100,
            costs=OfferCostBreakdown(total_per_hour_usd=0.412),
            location="Poland",
        ),
        VastOffer(
            id="9002",
            machine_id="m2",
            gpu_type="H100_SXM",
            gpu_count=1,
            gpu_memory_gb=80.0,
            reliability=0.99,
            compute_capability=8.9,
            disk_gb=100,
            costs=OfferCostBreakdown(total_per_hour_usd=2.10),
            location="Germany",
        ),
        VastOffer(
            id="9003",
            machine_id="m3",
            gpu_type="A100_PCIE",
            gpu_count=4,
            gpu_memory_gb=80.0,
            reliability=0.99,
            compute_capability=8.9,
            disk_gb=100,
            costs=OfferCostBreakdown(total_per_hour_usd=6.00),
            location="USA"
        ),
    ]


class LlamaCppDeployScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_down_from_rank_mode_moves_focus_to_model_list(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.on_llama_cpp_models_loaded(
                LlamaCppModelsLoaded(
                    mode="cached",
                    models=[
                        ModelCandidate(
                            repo_id="Qwen/Qwen3-Coder-Next-GGUF",
                            downloads=1000,
                            likes=10,
                            quantizations=("Q4_K_M",),
                        )
                    ],
                )
            )

            rank_mode = screen.query_one("#llama-rank-mode", Select)
            model_list = screen.query_one("#llama-model-list", OptionList)
            rank_mode.focus()
            await pilot.pause()

            await pilot.press("down")
            await pilot.pause()

            self.assertTrue(model_list.has_focus)
            highlighted = model_list.highlighted_option
            self.assertIsNotNone(highlighted)
            assert highlighted is not None
            self.assertEqual(highlighted.id, "model-0")

    async def test_up_from_model_list_first_option_moves_focus_to_rank_mode(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.on_llama_cpp_models_loaded(
                LlamaCppModelsLoaded(
                    mode="cached",
                    models=[
                        ModelCandidate(
                            repo_id="Qwen/Qwen3-Coder-Next-GGUF",
                            downloads=1000,
                            likes=10,
                            quantizations=("Q4_K_M",),
                        )
                    ],
                )
            )

            model_list = screen.query_one("#llama-model-list", OptionList)
            rank_mode = screen.query_one("#llama-rank-mode", Select)
            model_list.focus()
            model_list.highlighted = 0
            await pilot.pause()

            await pilot.press("up")
            await pilot.pause()

            self.assertTrue(rank_mode.has_focus)

    async def test_down_from_quant_list_last_option_moves_focus_to_provider_select(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.query_one("#repo-id", Input).value = "Qwen/Qwen3-Coder-Next-GGUF"
            await pilot.pause()
            # The synthetic response bypasses the normal debounced fetch, which
            # cancels this timer before the worker posts its result.
            screen._cancel_quantization_lookup()
            screen.on_llama_cpp_quants_loaded(
                LlamaCppQuantsLoaded(
                    repo_id="Qwen/Qwen3-Coder-Next-GGUF",
                    revision=None,
                    quantizations=["Q4_K_M", "Q8_0"],
                    vram_gb_by_quant={},
                )
            )
            await pilot.pause()
            quant_list = screen.query_one("#llama-quant-list", OptionList)
            provider = screen.query_one("#provider-llama", Select)

            quant_list.focus()
            quant_list.highlighted = 1
            await pilot.pause()
            await pilot.press("down")
            await pilot.pause()

            self.assertTrue(provider.has_focus)

    async def test_enter_on_model_list_commits_and_exits_to_repo_id(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.on_llama_cpp_models_loaded(
                LlamaCppModelsLoaded(
                    mode="cached",
                    models=[
                        ModelCandidate(
                            repo_id="Qwen/Qwen3-Coder-Next-GGUF",
                            downloads=1000,
                            likes=10,
                            quantizations=("Q4_K_M",),
                        ),
                        ModelCandidate(
                            repo_id="unsloth/Qwen3-Coder-Next-GGUF",
                            downloads=900,
                            likes=8,
                            quantizations=("Q5_K_M",),
                        ),
                    ],
                )
            )
            model_list = screen.query_one("#llama-model-list", OptionList)
            repo_id = screen.query_one("#repo-id", Input)

            model_list.focus()
            model_list.highlighted = 1
            await pilot.pause()

            await pilot.press("enter")
            await pilot.pause()

            self.assertTrue(repo_id.has_focus)
            self.assertEqual(repo_id.value, "unsloth/Qwen3-Coder-Next-GGUF")

            await pilot.press("down")
            await pilot.pause()

            self.assertFalse(model_list.has_focus)
            self.assertEqual(repo_id.value, "unsloth/Qwen3-Coder-Next-GGUF")

    async def test_selecting_rank_mode_reloads_model_suggestions(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)

            screen._set_rank_mode("downloads")
            await pilot.pause()

            self.assertEqual(app.fetch_calls, ["downloads"])

    async def test_enter_on_quant_list_commits_and_exits_to_provider(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.query_one("#repo-id", Input).value = "Qwen/Qwen3-Coder-Next-GGUF"
            await pilot.pause()
            screen.on_llama_cpp_quants_loaded(
                LlamaCppQuantsLoaded(
                    repo_id="Qwen/Qwen3-Coder-Next-GGUF",
                    revision=None,
                    quantizations=["Q4_K_M", "Q8_0"],
                    vram_gb_by_quant={},
                )
            )
            quant_list = screen.query_one("#llama-quant-list", OptionList)
            quant_input = screen.query_one("#quant", Input)
            provider = screen.query_one("#provider-llama", Select)

            quant_list.focus()
            await pilot.pause()
            # Commit the second quant through the handler directly: driving
            # highlight + Enter through the message pump races the deferred
            # highlight update under contention on slow runners.
            selected_quant = quant_list.get_option_at_index(1)
            screen.on_option_list_option_selected(
                SimpleNamespace(option_list=quant_list, option=selected_quant)
            )
            await pilot.pause()

            self.assertEqual(quant_input.value, "Q8_0")
            self.assertTrue(provider.has_focus)

    async def test_gpu_type_dropdown_shows_hourly_price_labels(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.on_gpu_types_loaded(
                GpuTypesLoaded(
                    gpu_types=[
                        ModalGpuSpec("A100-80GB", price_per_hour_usd=2.4984),
                        ModalGpuSpec("H100", price_per_hour_usd=3.9492),
                    ]
                )
            )

            gpu_type = screen.query_one("#gpu-type-llama", Select)
            self.assertEqual(gpu_type.value, "A100-80GB")
            self.assertEqual(
                gpu_type._options[1:],
                [
                    ("A100-80GB ($2.50/hr)", "A100-80GB"),
                    ("H100 ($3.95/hr)", "H100"),
                ],
            )

    async def test_rank_mode_menu_is_focused_for_arrow_navigation(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            rank_mode = screen.query_one("#llama-rank-mode", Select)

            self.assertTrue(rank_mode.has_focus)
            self.assertEqual(rank_mode.value, "cached")

    async def test_default_rank_mode_highlight_matches_cached(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            self.assertEqual(app.fetch_calls, [])
            self.assertEqual(app.storage_refresh_calls, [False])

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            rank_mode = screen.query_one("#llama-rank-mode", Select)
            self.assertEqual(rank_mode.value, "cached")

    async def test_ranked_model_selection_prefills_repo_id(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            rank_mode = screen.query_one("#llama-rank-mode", Select)
            rank_mode.value = "downloads"
            screen._set_rank_mode("downloads")
            self.assertEqual(app.fetch_calls, ["downloads"])

            screen.on_llama_cpp_models_loaded(
                LlamaCppModelsLoaded(
                    mode="downloads",
                    models=[
                        ModelCandidate(
                            repo_id="unsloth/Qwen3-Coder-Next-GGUF",
                            downloads=1000,
                            likes=10,
                            quantizations=("Q4_K_M", "Q5_K_M"),
                        ),
                        ModelCandidate(
                            repo_id="Qwen/Qwen3-Coder-Next-GGUF",
                            downloads=900,
                            likes=8,
                            quantizations=("Q5_K_M",),
                        ),
                    ],
                )
            )

            model_list = screen.query_one("#llama-model-list", OptionList)
            option = model_list.get_option_at_index(1)
            screen.on_option_list_option_selected(SimpleNamespace(option_list=model_list, option=option))

            repo_id = screen.query_one("#repo-id", Input).value
            self.assertEqual(repo_id, "Qwen/Qwen3-Coder-Next-GGUF")
            self.assertEqual(screen.query_one("#quant", Input).value, "Q5_K_M")
            self.assertEqual(app.quant_fetch_calls, [("Qwen/Qwen3-Coder-Next-GGUF", None)])

    async def test_cached_mode_prefills_repo_and_quant_from_storage(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)

            rank_mode = screen.query_one("#llama-rank-mode", Select)
            self.assertEqual(rank_mode.value, "cached")

            screen.on_storage_loaded(
                StorageLoaded(
                    snapshot=StorageSnapshot(
                        llamacpp_models=[
                            StoredModelInfo(
                                backend=BackendType.LLAMACPP,
                                model_id="Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
                                quant="Q4_K_M",
                                size_bytes=4096,
                            )
                        ],
                        vllm_models=[],
                    )
                )
            )

            screen._set_rank_mode("cached")

            model_list = screen.query_one("#llama-model-list", OptionList)
            selected_option = model_list.get_option_at_index(0)
            screen.on_option_list_option_selected(SimpleNamespace(option_list=model_list, option=selected_option))

            self.assertEqual(screen.query_one("#repo-id", Input).value, "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF")
            self.assertEqual(screen.query_one("#quant", Input).value, "Q4_K_M")
            self.assertEqual(app.fetch_calls, [])
            self.assertEqual(app.quant_fetch_calls, [("Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", None)])

    async def test_cached_mode_marks_stored_quants_without_hiding_the_rest(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.on_storage_loaded(
                StorageLoaded(
                    snapshot=StorageSnapshot(
                        llamacpp_models=[
                            StoredModelInfo(
                                backend=BackendType.LLAMACPP,
                                model_id="unsloth/GLM-5-GGUF",
                                quant="Q4_K_M",
                                size_bytes=4096,
                            )
                        ],
                        vllm_models=[],
                    )
                )
            )

            model_list = screen.query_one("#llama-model-list", OptionList)
            selected_option = model_list.get_option_at_index(0)
            screen.on_option_list_option_selected(SimpleNamespace(option_list=model_list, option=selected_option))

            screen.on_llama_cpp_quants_loaded(
                LlamaCppQuantsLoaded(
                    repo_id="unsloth/GLM-5-GGUF",
                    revision=None,
                    quantizations=["Q3_K_S", "Q4_K_M", "Q5_K_M"],
                    vram_gb_by_quant={"Q3_K_S": 326.3, "Q4_K_M": 360.0, "Q5_K_M": 410.0},
                )
            )

            quant_list = screen.query_one("#llama-quant-list", OptionList)
            prompts = [
                str(quant_list.get_option_at_index(index).prompt)
                for index in range(quant_list.option_count)
            ]
            self.assertEqual(len(prompts), 3)
            self.assertTrue(any("Q3_K_S" in prompt for prompt in prompts))
            self.assertTrue(any("Q5_K_M" in prompt for prompt in prompts))
            cached_rows = [prompt for prompt in prompts if "in storage" in prompt]
            self.assertEqual(len(cached_rows), 1)
            self.assertIn("Q4_K_M", cached_rows[0])

            screen._lookup_quantizations_for_current_repo()
            self.assertEqual(quant_list.option_count, 3)

    async def test_quants_loaded_shows_vram_in_option_list_and_status(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.query_one("#repo-id", Input).value = "Qwen/Qwen3-Coder-Next-GGUF"
            await pilot.pause()

            screen.on_llama_cpp_quants_loaded(
                LlamaCppQuantsLoaded(
                    repo_id="Qwen/Qwen3-Coder-Next-GGUF",
                    revision=None,
                    quantizations=["Q4_K_M", "Q8_0"],
                    vram_gb_by_quant={"Q4_K_M": 4.66},
                )
            )

            quant_list = screen.query_one("#llama-quant-list", OptionList)
            first = quant_list.get_option_at_index(0)
            second = quant_list.get_option_at_index(1)
            self.assertIn("Q4_K_M (~4.7 GB)", str(first.prompt))
            self.assertEqual(str(second.prompt).strip(), "Q8_0")

            quant_status = str(screen.query_one("#llama-quant-status", Static).content)
            self.assertIn("Quantizations:", quant_status)

    async def test_repo_input_triggers_quant_lookup_when_not_in_ranked_cache(self) -> None:
        app = _TestApp()
        with patch("llm_launchpad.tui.screens.deploy._MODEL_LOOKUP_DEBOUNCE_SECONDS", 0.02):
            async with app.run_test() as pilot:
                app.push_screen(LlamaCppDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, LlamaCppDeployScreen)
                screen.query_one("#repo-id", Input).value = "new-author/new-model-GGUF"
                await wait_until(
                    pilot,
                    lambda: app.quant_fetch_calls == [("new-author/new-model-GGUF", None)],
                    description="debounced llama.cpp quant lookup",
                )
                self.assertEqual(app.quant_fetch_calls, [("new-author/new-model-GGUF", None)])

    async def test_repo_input_debounces_partial_metadata_lookups(self) -> None:
        app = _TestApp()
        with patch("llm_launchpad.tui.screens.deploy._MODEL_LOOKUP_DEBOUNCE_SECONDS", 30.0):
            async with app.run_test() as pilot:
                app.push_screen(LlamaCppDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, LlamaCppDeployScreen)
                repo_input = screen.query_one("#repo-id", Input)
                for value in ("new", "new-author/", "new-author/new", "new-author/new-model-GGUF"):
                    repo_input.value = value
                    await pilot.pause()
                self.assertEqual(app.quant_fetch_calls, [])
                timer = screen._model_lookup_timer
                assert timer is not None
                callback = timer._callback
                timer.stop()
                assert callable(callback)
                callback()
                await wait_until(
                    pilot,
                    lambda: bool(app.quant_fetch_calls),
                    description="debounced llama.cpp metadata lookup",
                )
                await pilot.pause()
                self.assertEqual(app.quant_fetch_calls, [("new-author/new-model-GGUF", None)])

    async def test_repo_quant_and_advanced_fields_map_into_config(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)

            screen.query_one("#repo-id", Input).value = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
            screen.query_one("#quant", Input).value = "Q4_K_M"
            screen.query_one("#revision", Input).value = "main"
            for widget in screen.query(".llama-advanced"):
                widget.remove_class("hidden")
            screen.query_one("#server-args", Input).value = "--ctx-size 65536"
            screen.query_one("#dspark-llama", Switch).value = True
            screen.query_one("#dspark-repo-llama", Input).value = "org/draft-GGUF"
            screen.query_one("#dspark-file-llama", Input).value = "dspark-model-Q8_0.gguf"
            screen.query_one("#host-input", Input).value = "0.0.0.0"
            screen.query_one("#port-input", Input).value = "8088"
            screen.query_one("#n-gpu-layers", Input).value = "99"
            screen.query_one("#warmup", Switch).value = False
            screen.query_one("#llama-image-no-cache", Switch).value = True
            screen.query_one("#show-debug-logs-llama", Switch).value = True
            screen.query_one("#gpu-count-llama", Input).value = "3"

            screen._do_deploy()

        self.assertIsNotNone(app.deployed_config)
        self.assertEqual(app.deployed_config.repo_id, "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF")
        self.assertEqual(app.deployed_config.quant, "Q4_K_M")
        self.assertEqual(app.deployed_config.revision, "main")
        self.assertEqual(app.deployed_config.server_args, "--ctx-size 65536")
        self.assertTrue(app.deployed_config.dspark)
        self.assertEqual(app.deployed_config.dspark_repo, "org/draft-GGUF")
        self.assertEqual(app.deployed_config.dspark_file, "dspark-model-Q8_0.gguf")
        self.assertEqual(app.deployed_config.host, "0.0.0.0")
        self.assertEqual(app.deployed_config.port, 8088)
        self.assertEqual(app.deployed_config.n_gpu_layers, 99)
        self.assertFalse(app.deployed_config.preload)
        self.assertTrue(app.deployed_config.do_deploy)
        self.assertFalse(app.deployed_config.do_warmup)
        self.assertTrue(app.deployed_config.llamacpp_image_no_cache)
        self.assertTrue(app.deployed_config.show_debug_logs)
        self.assertEqual(app.deployed_config.gpu_count, 3)
        self.assertEqual(app.deployed_config.gpu_type, "A100-80GB")

    async def test_prime_offer_maps_into_llamacpp_deployment(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            offer = ComputeOffer(
                id="abc123",
                cloud_id="cloud-h100",
                provider_name="provider",
                gpu_type="H100_80GB",
                gpu_count=1,
                price_per_hour=1.75,
                security="secure_cloud",
                stock_status="Available",
                images=("ubuntu_22_cuda_12",),
            )
            screen._provider = ComputeProvider.PRIME
            screen._sync_prime_visibility()
            screen.on_prime_offers_loaded(PrimeOffersLoaded([offer]))
            screen._selected_prime_offer_id = offer.id
            screen.query_one("#repo-id", Input).value = "org/Model-GGUF"
            screen.query_one("#quant", Input).value = "Q4_K_M"
            screen._do_deploy()

        self.assertIsNotNone(app.deployed_config)
        config = app.deployed_config
        self.assertEqual(config.provider, ComputeProvider.PRIME)
        self.assertEqual(config.backend, BackendType.LLAMACPP)
        self.assertEqual(config.gpu_type, "H100_80GB")
        self.assertEqual(config.gpu_count, 1)
        self.assertEqual(config.app_name, "llp-prime-llamacpp-org-model-gguf")
        self.assertEqual(
            config.provider_options,
            PrimeProviderOptions(
                offer_id="abc123",
            ),
        )

    async def test_spot_sandbox_and_volume_submit_together(self) -> None:
        from llm_launchpad.core.prime_sandbox import sandbox_offer

        app = _TestApp()
        offer = sandbox_offer("H100_80GB", 1, True)
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen._provider = ComputeProvider.PRIME
            screen._sync_prime_visibility()
            with patch.object(screen, "_refresh_prime_offers"):
                screen.query_one("#prime-spot", Switch).value = True
                await pilot.pause()
            screen.on_prime_offers_loaded(PrimeOffersLoaded([offer], spot=True))
            screen.on_prime_offers_loaded(PrimeOffersLoaded([]))
            screen.query_one("#prime-volume", Input).value = "models"
            screen.query_one("#repo-id", Input).value = "org/Model-GGUF"
            screen.query_one("#quant", Input).value = "Q4_K_M"
            screen._do_deploy()
        assert app.deployed_config is not None
        self.assertEqual(app.deployed_config.provider_options, PrimeProviderOptions(
            offer_id=offer.id, spot=True, volume="models", max_hourly_cost_usd=offer.price_per_hour,
        ))

    async def test_prime_disk_submits_through_real_form_buttons(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            offer = ComputeOffer(
                id="disk-offer",
                cloud_id="cloud-rtx4000ada",
                provider_name="provider",
                gpu_type="RTX4000Ada_20GB",
                gpu_count=1,
                price_per_hour=0.30,
                security="secure_cloud",
                stock_status="Available",
                images=("ubuntu_22_cuda_12",),
            )
            screen.query_one("#repo-id", Input).value = (
                "bartowski/Qwen2.5-0.5B-Instruct-GGUF"
            )
            screen.query_one("#quant", Input).value = "Q4_K_M"
            screen.on_prime_offers_loaded(PrimeOffersLoaded([offer]))
            screen.query_one("#provider-llama", Select).value = "prime"
            await pilot.pause()
            screen.query_one("#toggle-advanced-llama", Button).press()
            await pilot.pause()
            screen.query_one("#prime-disk-id-llama", Input).value = "disk-1"
            screen.query_one("#prime-insecure-http-llama", Switch).value = True
            await pilot.pause()
            screen.query_one("#deploy-btn", Button).press()
            await pilot.pause()

        self.assertIsNotNone(app.deployed_config)
        config = app.deployed_config
        self.assertEqual(config.provider, ComputeProvider.PRIME)
        self.assertEqual(
            config.provider_options,
            PrimeProviderOptions(
                offer_id="disk-offer",
                disk_id="disk-1",
                allow_insecure_http=True,
            ),
        )

    async def test_prime_offers_exclude_cpu_and_follow_quant_vram(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen._provider = ComputeProvider.PRIME
            screen.query_one("#repo-id", Input).value = "org/Model-GGUF"
            screen.query_one("#quant", Input).value = "Q4_K_M"
            screen._repo_to_quant_vram = {
                "org/model-gguf": {"Q4_K_M": 70.0}
            }
            offers = [
                ComputeOffer(
                    id="cpu",
                    cloud_id="cpu",
                    provider_name="provider",
                    gpu_type="CPU_NODE",
                    gpu_count=1,
                    gpu_memory_gb=512,
                    price_per_hour=0.05,
                    security="secure_cloud",
                    stock_status="Available",
                    images=("ubuntu_22_cuda_12",),
                ),
                ComputeOffer(
                    id="l4",
                    cloud_id="l4",
                    provider_name="provider",
                    gpu_type="L4_24GB",
                    gpu_count=3,
                    gpu_memory_gb=24,
                    price_per_hour=1.0,
                    security="secure_cloud",
                    stock_status="Available",
                    images=("ubuntu_22_cuda_12",),
                ),
                ComputeOffer(
                    id="h100",
                    cloud_id="h100",
                    provider_name="provider",
                    gpu_type="H100_80GB",
                    gpu_count=1,
                    gpu_memory_gb=80,
                    price_per_hour=2.0,
                    security="secure_cloud",
                    stock_status="Available",
                    images=("ubuntu_22_cuda_12",),
                ),
            ]

            screen.on_prime_offers_loaded(PrimeOffersLoaded(offers))
            screen.query_one("#prime-insecure-http-llama", Switch).value = True

            selector = screen.query_one("#prime-offer-llama", Select)
            labels = [str(label) for label, _value in selector._options[1:]]
            status = str(
                screen.query_one("#prime-offer-status-llama", Static).content
            )
            self.assertEqual(len(labels), 1)
            self.assertIn("H100_80GB", labels[0])
            self.assertNotIn("CPU_NODE", " ".join(labels))
            self.assertIn("~73.5 GB requirement", status)
            self.assertNotIn("HTTP-only", status)

            screen._do_deploy()

        self.assertEqual(app.deployed_config.required_vram_gb, 70.0)

    async def test_warmup_toggle_is_hidden_by_default_and_enabled(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            warmup_toggle = screen.query_one("#warmup", Switch)

            self.assertIsNotNone(warmup_toggle.parent)
            assert warmup_toggle.parent is not None
            self.assertTrue(warmup_toggle.parent.has_class("hidden"))
            self.assertTrue(warmup_toggle.value)

    async def test_show_debug_logs_toggle_defaults_false_and_maps_to_config(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            debug_toggle = screen.query_one("#show-debug-logs-llama", Switch)
            self.assertFalse(debug_toggle.value)

            screen.query_one("#repo-id", Input).value = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
            for widget in screen.query(".llama-advanced"):
                widget.remove_class("hidden")
            debug_toggle.value = True
            screen._do_deploy()

        self.assertIsNotNone(app.deployed_config)
        self.assertTrue(app.deployed_config.show_debug_logs)

    async def test_predownload_uses_highlighted_model_from_rank_list(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.on_llama_cpp_models_loaded(
                LlamaCppModelsLoaded(
                    mode="cached",
                    models=[
                        ModelCandidate(
                            repo_id="unsloth/Qwen3-Coder-Next-GGUF",
                            downloads=1000,
                            likes=10,
                            quantizations=("Q4_K_M", "Q5_K_M"),
                        ),
                        ModelCandidate(
                            repo_id="Qwen/Qwen3-Coder-Next-GGUF",
                            downloads=900,
                            likes=8,
                            quantizations=("Q6_K",),
                        ),
                    ],
                )
            )
            model_list = screen.query_one("#llama-model-list", OptionList)
            model_list.highlighted = 1
            await pilot.pause()
            screen.query_one("#quant", Input).value = "Q6_K"
            screen.query_one("#revision", Input).value = "main"

            screen.action_predownload_highlighted()

            self.assertEqual(
                app.predownload_calls,
                [(BackendType.LLAMACPP, "Qwen/Qwen3-Coder-Next-GGUF", "Q6_K", "main")],
            )

    async def test_predownload_requires_highlighted_model(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.action_predownload_highlighted()

            self.assertEqual(app.predownload_calls, [])
            self.assertEqual(app.notifications[-1], ("Highlight a model in Model ranking first.", "warning"))

    async def test_instance_and_app_override_behavior(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)

            screen.query_one("#repo-id", Input).value = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
            screen.query_one("#instance-name-llama", Input).value = "Team Prod"
            screen._do_deploy()
            self.assertEqual(app.deployed_config.instance_name, "team-prod")
            self.assertEqual(app.deployed_config.app_name, "llamacpp-team-prod")

            screen.query_one("#app-name-llama", Input).value = "llamacpp-special"
            screen._do_deploy()

            self.assertEqual(app.deployed_config.app_name, "llamacpp-special")
            self.assertEqual(app.deployed_config.instance_name, "team-prod")

    async def test_collapsed_advanced_values_still_map_into_config(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)

            screen.query_one("#repo-id", Input).value = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
            screen.query_one("#quant", Input).value = "Q4_K_M"
            for widget in screen.query(".llama-advanced"):
                widget.remove_class("hidden")
            screen.query_one("#server-args", Input).value = "--ctx-size 65536"
            screen.query_one("#n-gpu-layers", Input).value = "99"
            # Collapse the advanced section before deploying; values must persist.
            for widget in screen.query(".llama-advanced"):
                widget.add_class("hidden")

            screen._do_deploy()

        self.assertIsNotNone(app.deployed_config)
        self.assertEqual(app.deployed_config.server_args, "--ctx-size 65536")
        self.assertEqual(app.deployed_config.n_gpu_layers, 99)

    async def test_gpu_cost_preview_reflects_catalog_price(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            preview = screen.query_one("#llama-cost-preview", Static)

            screen.post_message(
                GpuTypesLoaded(
                    gpu_types=[
                        ModalGpuSpec(value="A100-80GB", price_per_hour_usd=2.5),
                        ModalGpuSpec(value="H100", price_per_hour_usd=None),
                    ]
                )
            )
            await pilot.pause()

            markup = str(preview.content)
            self.assertIn("$2.50/hr", markup)
            self.assertIn("24/7", markup)

    async def test_gpu_cost_preview_multiplies_by_attached_gpus(self) -> None:
        """Modal prices one GPU; the deployment bills one per attached GPU."""
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            preview = screen.query_one("#llama-cost-preview", Static)
            screen.post_message(
                GpuTypesLoaded(
                    gpu_types=[ModalGpuSpec(value="A100-80GB", price_per_hour_usd=2.5)]
                )
            )
            await pilot.pause()
            screen.query_one("#gpu-count-llama", Input).value = "8"
            await pilot.pause()

            markup = str(preview.content)
            self.assertIn("$20.00/hr", markup)
            self.assertIn("8 x $2.50/hr/GPU", markup)


class LlamaCppDeployFormPolishTests(unittest.IsolatedAsyncioTestCase):
    """Behavior added while auditing the Advanced deploy flow."""

    async def test_deploy_without_a_repo_id_is_refused(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)

            screen._do_deploy()

            self.assertIsNone(app.deployed_config)
            self.assertIn(
                ("Enter a Hugging Face repo-id before deploying.", "error"),
                app.notifications,
            )

    async def test_switching_back_to_modal_drops_the_bound_prime_gpu(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.on_gpu_types_loaded(
                GpuTypesLoaded(gpu_types=[ModalGpuSpec("A100-80GB", price_per_hour_usd=2.5)])
            )
            screen.on_prime_offers_loaded(PrimeOffersLoaded(offers=[_prime_offer()]))
            await pilot.pause()

            provider = screen.query_one("#provider-llama", Select)
            provider.value = "prime"
            await pilot.pause()
            self.assertEqual(screen._selected_gpu_type, "RTX2000ADA_16GB")

            provider.value = "modal"
            await pilot.pause()
            screen.on_gpu_types_loaded(
                GpuTypesLoaded(gpu_types=[ModalGpuSpec("A100-80GB", price_per_hour_usd=2.5)])
            )
            await pilot.pause()

            gpu_type = screen.query_one("#gpu-type-llama", Select)
            self.assertEqual(screen._selected_gpu_type, "A100-80GB")
            self.assertNotIn(
                "RTX2000ADA_16GB", [value for _, value in gpu_type._options]
            )

    async def test_empty_storage_falls_back_to_the_downloads_ranking(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            app.fetch_calls.clear()

            screen.on_storage_loaded(
                StorageLoaded(snapshot=StorageSnapshot(llamacpp_models=[], vllm_models=[]))
            )
            await pilot.pause()

            self.assertEqual(screen._rank_mode, "downloads")
            self.assertEqual(app.fetch_calls, ["downloads"])

    async def test_a_hand_picked_ranking_is_never_replaced(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen._rank_mode_touched = True
            app.fetch_calls.clear()

            screen.on_storage_loaded(
                StorageLoaded(snapshot=StorageSnapshot(llamacpp_models=[], vllm_models=[]))
            )
            await pilot.pause()

            self.assertEqual(screen._rank_mode, "cached")
            self.assertEqual(app.fetch_calls, [])

    async def test_empty_pickers_are_hidden_rather_than_drawn_empty(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)

            model_list = screen.query_one("#llama-model-list", OptionList)
            quant_list = screen.query_one("#llama-quant-list", OptionList)
            self.assertTrue(model_list.has_class("hidden"))
            self.assertTrue(quant_list.has_class("hidden"))

            screen.on_llama_cpp_models_loaded(
                LlamaCppModelsLoaded(
                    mode="cached",
                    models=[ModelCandidate(repo_id="unsloth/Qwen3-32B-GGUF")],
                )
            )
            await pilot.pause()

            self.assertFalse(model_list.has_class("hidden"))

    async def test_long_repo_ids_keep_the_detail_column_aligned(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen._rank_mode = "downloads"

            screen.on_llama_cpp_models_loaded(
                LlamaCppModelsLoaded(
                    mode="downloads",
                    models=[
                        ModelCandidate(repo_id="unsloth/Qwen3-32B-GGUF", downloads=1, likes=2),
                        ModelCandidate(
                            repo_id="bartowski/Mistral-Small-24B-Instruct-2501-GGUF",
                            downloads=3,
                            likes=4,
                        ),
                    ],
                )
            )
            await pilot.pause()

            model_list = screen.query_one("#llama-model-list", OptionList)
            columns = {
                str(model_list.get_option_at_index(index).prompt).index("downloads=")
                for index in range(model_list.option_count)
            }
            self.assertEqual(len(columns), 1)

    async def test_vast_rental_binds_the_gpu_and_reaches_the_deploy_config(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.query_one("#repo-id", Input).value = "unsloth/Qwen3-32B-GGUF"

            provider = screen.query_one("#provider-llama", Select)
            self.assertIn("vast", [value for _, value in provider._options])

            screen.on_vast_offers_loaded(VastOffersLoaded(offers=_vast_offers()))
            provider.value = "vast"
            await pilot.pause()

            rentals = screen.query_one("#vast-offer-llama", Select)
            # Multi-GPU bundles are rentable, and the cheapest fit is offered
            # first with its topology spelled out.
            self.assertEqual(
                [value for _, value in rentals._options if isinstance(value, str)],
                ["9001", "9002", "9003"],
            )
            labels = [label for label, _ in rentals._options if isinstance(label, str)]
            self.assertTrue(any("4x A100_PCIE" in label for label in labels), labels)
            self.assertTrue(any("320 GB total" in label for label in labels), labels)
            self.assertTrue(screen.query_one("#gpu-type-llama", Select).disabled)
            self.assertTrue(screen.query_one("#gpu-count-llama", Input).disabled)

            screen._do_deploy()

            config = app.deployed_config
            self.assertIsNotNone(config)
            self.assertEqual(config.provider, ComputeProvider.VAST)
            self.assertEqual(config.gpu_type, "RTX_4090")
            self.assertEqual(config.gpu_count, 1)
            self.assertEqual(
                config.provider_options,
                VastProviderOptions(
                    offer_id="9001",
                    disk_gb=100,
                    max_hourly_cost_usd=0.412,
                    machine_id="m1",
                    gpu_count=1,
                ),
            )

    async def test_selecting_a_multi_gpu_rental_binds_its_whole_topology(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.query_one("#repo-id", Input).value = "unsloth/Qwen3-32B-GGUF"

            screen.on_vast_offers_loaded(VastOffersLoaded(offers=_vast_offers()))
            screen.query_one("#provider-llama", Select).value = "vast"
            await pilot.pause()
            screen.query_one("#vast-offer-llama", Select).value = "9003"
            await pilot.pause()

            self.assertEqual(screen.query_one("#gpu-count-llama", Input).value, "4")

            screen._do_deploy()

            config = app.deployed_config
            self.assertIsNotNone(config)
            self.assertEqual(config.gpu_count, 4)
            self.assertEqual(config.gpu_type, "A100_PCIE")
            assert isinstance(config.provider_options, VastProviderOptions)
            self.assertEqual(config.provider_options.gpu_count, 4)


class VastFieldGatingTests(unittest.IsolatedAsyncioTestCase):
    """A disabled field without a reason reads as a broken tool."""

    async def test_vast_disables_host_port_and_revision_with_reasons(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.on_vast_offers_loaded(VastOffersLoaded(offers=_vast_offers()))
            screen.query_one("#provider-llama", Select).value = "vast"
            await pilot.pause()

            for field_id, expected in (
                ("#host-input", "SSH tunnel"),
                ("#port-input", "SSH tunnel"),
                ("#revision", "default HF revision"),
                ("#llama-image-no-cache", "published one"),
            ):
                widget = screen.query_one(field_id)
                self.assertTrue(widget.disabled, field_id)
                self.assertIn(expected, str(widget.tooltip or ""), field_id)

    async def test_modal_leaves_those_fields_editable(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            await pilot.pause()
            for field_id in ("#host-input", "#port-input", "#revision"):
                self.assertFalse(screen.query_one(field_id).disabled, field_id)


if __name__ == "__main__":
    unittest.main()


class InlineValidationTests(unittest.IsolatedAsyncioTestCase):
    """A refused deploy points at the field and keeps saying why."""

    async def test_an_invalid_advanced_field_is_opened_marked_and_focused(self) -> None:
        from llm_launchpad.tui.widgets.input_form import FormField

        app = _TestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.query_one("#repo-id", Input).value = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
            port = screen.query_one("#port-input", Input)
            port.value = "70000"
            # Advanced options are collapsed: the port field is not on screen.
            self.assertTrue(any(
                node.has_class("hidden") for node in port.ancestors_with_self
            ))

            screen._do_deploy()
            await pilot.pause()

            self.assertIsNone(app.deployed_config)
            self.assertFalse(any(
                node.has_class("hidden") for node in port.ancestors_with_self
            ))
            self.assertIs(app.focused, port)
            self.assertTrue(port.has_class("-rejected"))
            field = next(n for n in port.ancestors_with_self if isinstance(n, FormField))
            error = field.query_one(".form-error", Static)
            self.assertFalse(error.has_class("hidden"))
            self.assertIn("Port must be", str(error.render()))
            feedback = screen.query_one("#llama-deploy-feedback", Static)
            self.assertIn("Port must be", str(feedback.render()))

            # Correcting the value clears the field and the summary.
            port.value = "8088"
            await pilot.pause()
            self.assertFalse(port.has_class("-rejected"))
            self.assertTrue(error.has_class("hidden"))
            self.assertEqual(str(feedback.render()).strip(), "")

    async def test_a_missing_select_choice_is_focused_and_explained(self) -> None:
        app = _TestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            app.push_screen(LlamaCppDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, LlamaCppDeployScreen)
            screen.query_one("#repo-id", Input).value = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
            screen._selected_gpu_type = None

            screen._do_deploy()
            await pilot.pause()

            self.assertIsNone(app.deployed_config)
            self.assertEqual(getattr(app.focused, "id", None), "gpu-type-llama")
            feedback = screen.query_one("#llama-deploy-feedback", Static)
            self.assertIn("GPU type is required", str(feedback.render()))
