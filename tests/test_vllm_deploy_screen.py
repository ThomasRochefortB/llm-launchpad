from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from textual.app import App
from textual.widgets import Input, OptionList, Select, Static, Switch

from llm_launchpad.core.hf_models import ModelCandidate, VllmMemoryBreakdown
from llm_launchpad.core.modal_gpu import ModalGpuSpec
from llm_launchpad.protocol.enums import BackendType, ComputeProvider, VisionMode
from llm_launchpad.protocol.models import (
    ComputeOffer,
    OfferCostBreakdown,
    StorageSnapshot,
    StoredModelInfo,
    VastOffer,
)
from llm_launchpad.tui.screens.deploy import (
    GpuTypesLoaded,
    PrimeOffersLoaded,
    VastOffersLoaded,
    VllmDeployScreen,
    VllmMemoryFailed,
    VllmMemoryLoaded,
)
from llm_launchpad.tui.workers import StorageLoaded, VllmModelsLoaded
from tests.tui_helpers import wait_until


class _TestApp(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.fetch_calls: list[str] = []
        self.storage_refresh_calls: list[bool] = []
        self.predownload_calls: list[tuple[BackendType, str, str | None, str | None]] = []
        self.deployed_config = None
        self.notifications: list[tuple[str, str]] = []

    def begin_fetch_vllm_models(self, mode: str, receiver: object) -> None:
        self.fetch_calls.append(mode)

    def begin_storage_refresh(self, receiver: object, force: bool = False) -> None:
        self.storage_refresh_calls.append(force)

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
            id="9003",
            machine_id="m3",
            gpu_type="A100_PCIE",
            gpu_count=4,
            gpu_memory_gb=80.0,
            reliability=0.99,
            compute_capability=8.9,
            disk_gb=100,
            costs=OfferCostBreakdown(total_per_hour_usd=6.00),
            location="USA",
        ),
    ]


class VllmDeployScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_qwen_model_prefills_tool_parser_and_deploys_while_advanced_hidden(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            await pilot.pause()

            parser_input = screen.query_one("#tool-call-parser", Input)
            self.assertEqual(parser_input.value, "hermes")
            self.assertIsNotNone(parser_input.parent)
            assert parser_input.parent is not None
            self.assertTrue(parser_input.parent.has_class("hidden"))
            screen._do_deploy()

            self.assertIsNotNone(app.deployed_config)
            self.assertEqual(app.deployed_config.tool_call_parser, "hermes")

    async def test_explicit_tool_parser_clear_is_preserved_across_qwen_model_change(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            model_input = screen.query_one("#model-name", Input)
            parser_input = screen.query_one("#tool-call-parser", Input)
            model_input.value = "Qwen/Qwen3-0.6B"
            await pilot.pause()
            self.assertEqual(parser_input.value, "hermes")

            parser_input.value = ""
            await pilot.pause()
            model_input.value = "Qwen/Qwen3-1.7B"
            await pilot.pause()

            self.assertEqual(parser_input.value, "")

    async def test_qwen3_coder_prefills_xml_tool_parser(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#model-name", Input).value = (
                "Qwen/Qwen3-Coder-30B-A3B-Instruct"
            )
            await pilot.pause()

            self.assertEqual(
                screen.query_one("#tool-call-parser", Input).value,
                "qwen3_xml",
            )

    async def test_down_from_rank_mode_last_option_moves_focus_to_model_list(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.on_vllm_models_loaded(
                VllmModelsLoaded(
                    mode="cached",
                    models=[ModelCandidate(repo_id="Qwen/Qwen3-0.6B", downloads=10, likes=1)],
                )
            )

            rank_mode = screen.query_one("#vllm-rank-mode", Select)
            model_list = screen.query_one("#vllm-model-list", OptionList)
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
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.on_vllm_models_loaded(
                VllmModelsLoaded(
                    mode="cached",
                    models=[ModelCandidate(repo_id="Qwen/Qwen3-0.6B", downloads=10, likes=1)],
                )
            )

            rank_mode = screen.query_one("#vllm-rank-mode", Select)
            model_list = screen.query_one("#vllm-model-list", OptionList)
            model_list.focus()
            model_list.highlighted = 0
            await pilot.pause()

            await pilot.press("up")
            await pilot.pause()

            self.assertTrue(rank_mode.has_focus)

    async def test_down_from_model_list_last_option_moves_focus_to_model_name(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.on_vllm_models_loaded(
                VllmModelsLoaded(
                    mode="cached",
                    models=[
                        ModelCandidate(repo_id="Qwen/Qwen3-0.6B", downloads=10, likes=1),
                        ModelCandidate(repo_id="Qwen/Qwen3-4B", downloads=8, likes=1),
                    ],
                )
            )
            model_list = screen.query_one("#vllm-model-list", OptionList)
            model_name = screen.query_one("#model-name", Input)

            model_list.focus()
            model_list.highlighted = 1
            await pilot.pause()
            await pilot.press("down")
            await pilot.pause()

            self.assertTrue(model_name.has_focus)

    async def test_enter_on_model_list_commits_and_exits_to_model_name(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.on_vllm_models_loaded(
                VllmModelsLoaded(
                    mode="cached",
                    models=[
                        ModelCandidate(repo_id="Qwen/Qwen3-0.6B", downloads=10, likes=1),
                        ModelCandidate(repo_id="Qwen/Qwen3-4B", downloads=8, likes=1),
                    ],
                )
            )
            model_list = screen.query_one("#vllm-model-list", OptionList)
            model_name = screen.query_one("#model-name", Input)

            model_list.focus()
            model_list.highlighted = 1
            await pilot.pause()

            await pilot.press("enter")
            await pilot.pause()

            self.assertTrue(model_name.has_focus)
            self.assertEqual(model_name.value, "Qwen/Qwen3-4B")

            await pilot.press("down")
            await pilot.pause()

            self.assertFalse(model_list.has_focus)
            self.assertEqual(model_name.value, "Qwen/Qwen3-4B")

    async def test_selecting_rank_mode_reloads_model_suggestions(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)

            screen._set_vllm_rank_mode("downloads")
            await pilot.pause()

            self.assertEqual(app.fetch_calls, ["downloads"])

    async def test_down_from_model_name_follows_the_visual_form_order(self) -> None:
        """Arrow navigation must not jump past the compute provider select.

        The provider select sits between the model name and the GPU shape on
        screen, and choosing it changes what the GPU fields even mean.
        """
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)

            model_name = screen.query_one("#model-name", Input)
            provider = screen.query_one("#provider-vllm", Select)
            gpu_type = screen.query_one("#gpu-type-vllm", Select)
            model_name.focus()
            await pilot.pause()
            await pilot.press("down")
            await pilot.pause()

            self.assertTrue(provider.has_focus)

            await pilot.press("down")
            await pilot.pause()

            self.assertTrue(gpu_type.has_focus)

    async def test_down_from_gpu_type_moves_focus_to_gpu_count_input(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)

            gpu_type = screen.query_one("#gpu-type-vllm", Select)
            gpu_count = screen.query_one("#gpu-count-vllm", Input)
            gpu_type.focus()
            await pilot.pause()
            await pilot.press("down")
            await pilot.pause()

            self.assertTrue(gpu_count.has_focus)

    async def test_gpu_type_dropdown_shows_hourly_price_labels(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.on_gpu_types_loaded(
                GpuTypesLoaded(
                    gpu_types=[
                        ModalGpuSpec("A100-80GB", price_per_hour_usd=2.4984),
                        ModalGpuSpec("H100", price_per_hour_usd=3.9492),
                    ]
                )
            )

            gpu_type = screen.query_one("#gpu-type-vllm", Select)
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
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            rank_mode = screen.query_one("#vllm-rank-mode", Select)

            self.assertTrue(rank_mode.has_focus)
            self.assertEqual(rank_mode.value, "cached")

    async def test_default_rank_mode_highlight_matches_cached(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            self.assertEqual(app.fetch_calls, [])
            self.assertEqual(app.storage_refresh_calls, [False])

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            rank_mode = screen.query_one("#vllm-rank-mode", Select)
            self.assertEqual(rank_mode.value, "cached")

    async def test_served_model_alias_defaults_to_model_suffix(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            self.assertEqual(screen.query_one("#model-name", Input).value, "")
            alias = screen.query_one("#served-model-name", Input).value
            self.assertEqual(alias, "llm")

            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            await pilot.pause()
            alias = screen.query_one("#served-model-name", Input).value
            self.assertEqual(alias, "Qwen3-0.6B")

    async def test_served_model_alias_respects_manual_override(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#served-model-name", Input).value = "my-alias"
            await pilot.pause()
            screen.query_one("#model-name", Input).value = "meta-llama/Llama-3.1-8B-Instruct"
            await pilot.pause()
            alias = screen.query_one("#served-model-name", Input).value
            self.assertEqual(alias, "my-alias")

    async def test_deploy_uses_default_alias_when_blank(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen.query_one("#served-model-name", Input).value = ""

            screen._do_deploy()
            self.assertIsNotNone(app.deployed_config)
            self.assertEqual(app.deployed_config.served_model_name, "Qwen3-0.6B")
            self.assertEqual(app.deployed_config.gpu_type, "A100-80GB")
            self.assertEqual(app.deployed_config.gpu_count, 1)

    async def test_enforce_eager_defaults_to_false(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            self.assertFalse(screen.query_one("#fast-boot", Switch).value)
            self.assertFalse(screen.query_one("#trust-remote-code", Switch).value)
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen._do_deploy()
            self.assertIsNotNone(app.deployed_config)
            self.assertFalse(app.deployed_config.fast_boot)
            self.assertFalse(app.deployed_config.trust_remote_code)

    async def test_smoke_only_defaults_to_deploy(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen._do_deploy()
            self.assertIsNotNone(app.deployed_config)
            self.assertTrue(app.deployed_config.do_deploy)
            self.assertFalse(app.deployed_config.run_smoke)

    async def test_smoke_only_toggle_disables_deploy_and_warmup(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            for w in screen.query(".vllm-advanced"):
                w.remove_class("hidden")
            screen.query_one("#smoke-only-vllm", Switch).value = True
            screen.query_one("#warmup-vllm", Switch).value = True
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen._do_deploy()
            self.assertIsNotNone(app.deployed_config)
            self.assertFalse(app.deployed_config.do_deploy)
            self.assertTrue(app.deployed_config.run_smoke)
            self.assertFalse(app.deployed_config.do_warmup)

    async def test_model_selection_prefills_model_input(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen._set_vllm_rank_mode("downloads")
            self.assertEqual(app.fetch_calls, ["downloads"])

            screen.on_vllm_models_loaded(
                VllmModelsLoaded(
                    mode="downloads",
                    models=[
                        ModelCandidate(repo_id="Qwen/Qwen2.5-7B-Instruct", downloads=1000, likes=10),
                        ModelCandidate(repo_id="meta-llama/Llama-3.1-8B-Instruct", downloads=900, likes=8),
                    ],
                )
            )
            model_list = screen.query_one("#vllm-model-list", OptionList)
            option = model_list.get_option_at_index(1)
            screen.on_option_list_option_selected(
                SimpleNamespace(
                    option_list=model_list,
                    option=option,
                )
            )
            model_name = screen.query_one("#model-name", Input).value
            self.assertEqual(model_name, "meta-llama/Llama-3.1-8B-Instruct")

    async def test_cached_mode_prefills_model_name_from_storage(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)

            rank_mode = screen.query_one("#vllm-rank-mode", Select)
            self.assertEqual(rank_mode.value, "cached")

            screen.on_storage_loaded(
                StorageLoaded(
                    snapshot=StorageSnapshot(
                        llamacpp_models=[],
                        vllm_models=[
                            StoredModelInfo(
                                backend=BackendType.VLLM,
                                model_id="Qwen/Qwen3-4B-Thinking-2507-FP8",
                                size_bytes=8192,
                            )
                        ],
                    )
                )
            )

            screen._set_vllm_rank_mode("cached")

            model_list = screen.query_one("#vllm-model-list", OptionList)
            selected_option = model_list.get_option_at_index(0)
            screen.on_option_list_option_selected(SimpleNamespace(option_list=model_list, option=selected_option))

            model_name = screen.query_one("#model-name", Input).value
            self.assertEqual(model_name, "Qwen/Qwen3-4B-Thinking-2507-FP8")
            self.assertEqual(app.fetch_calls, [])

    async def test_model_highlight_prefills_model_input(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen._set_vllm_rank_mode("downloads")
            screen.on_vllm_models_loaded(
                VllmModelsLoaded(
                    mode="downloads",
                    models=[
                        ModelCandidate(repo_id="Qwen/Qwen2.5-7B-Instruct", downloads=1000, likes=10),
                        ModelCandidate(repo_id="meta-llama/Llama-3.1-8B-Instruct", downloads=900, likes=8),
                    ],
                )
            )
            model_list = screen.query_one("#vllm-model-list", OptionList)
            option = model_list.get_option_at_index(1)
            screen.on_option_list_option_highlighted(
                SimpleNamespace(
                    option_list=model_list,
                    option=option,
                )
            )
            model_name = screen.query_one("#model-name", Input).value
            self.assertEqual(model_name, "meta-llama/Llama-3.1-8B-Instruct")

    async def test_advanced_fields_are_mapped_into_deploy_config(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-8B"
            screen.query_one("#reasoning-parser", Input).value = "qwen3"
            screen.query_one("#tool-call-parser", Input).value = "qwen3_xml"
            screen.query_one("#chat-template-kwargs", Input).value = '{"enable_thinking": false}'
            screen.query_one("#fast-boot", Switch).value = True
            screen.query_one("#trust-remote-code", Switch).value = True
            screen.query_one("#show-debug-logs-vllm", Switch).value = True
            # Expand advanced fields
            for w in screen.query(".vllm-advanced"):
                w.remove_class("hidden")

            screen._do_deploy()
            self.assertIsNotNone(app.deployed_config)
            self.assertTrue(app.deployed_config.fast_boot)
            self.assertTrue(app.deployed_config.trust_remote_code)
            self.assertTrue(app.deployed_config.show_debug_logs)
            self.assertEqual(app.deployed_config.reasoning_parser, "qwen3")
            self.assertEqual(app.deployed_config.tool_call_parser, "qwen3_xml")
            self.assertEqual(
                app.deployed_config.default_chat_template_kwargs,
                '{"enable_thinking": false}',
            )

    async def test_show_debug_logs_toggle_defaults_false_and_maps_to_config(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            debug_toggle = screen.query_one("#show-debug-logs-vllm", Switch)
            self.assertFalse(debug_toggle.value)

            for widget in screen.query(".vllm-advanced"):
                widget.remove_class("hidden")
            debug_toggle.value = True
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen._do_deploy()

            self.assertIsNotNone(app.deployed_config)
            self.assertTrue(app.deployed_config.show_debug_logs)

    async def test_model_revision_is_hidden_with_advanced_fields_and_maps_to_config(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            revision_input = screen.query_one("#model-revision", Input)
            parent = revision_input.parent
            self.assertIsNotNone(parent)
            assert parent is not None
            self.assertTrue(parent.has_class("vllm-advanced"))
            self.assertTrue(parent.has_class("hidden"))

            for w in screen.query(".vllm-advanced"):
                w.remove_class("hidden")

            revision_input.value = "main"
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen._do_deploy()

            self.assertIsNotNone(app.deployed_config)
            self.assertEqual(app.deployed_config.model_revision, "main")

    async def test_deployment_gpu_shape_is_independent_from_tensor_parallel(self) -> None:
        """The two fields stay separate; only impossible pairs are refused.

        How many allocated GPUs a plan may leave idle is the provider's policy,
        so a smaller tensor-parallel size still reaches the config unchanged.
        """
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#gpu-count-vllm", Input).value = "4"
            screen.query_one("#n-gpu", Input).value = "2"
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen._do_deploy()

            self.assertIsNotNone(app.deployed_config)
            self.assertEqual(app.deployed_config.gpu_count, 4)
            self.assertEqual(app.deployed_config.n_gpu, 2)

    async def test_blank_tensor_parallel_shards_across_every_attached_gpu(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#gpu-count-vllm", Input).value = "4"
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen._do_deploy()

            self.assertIsNotNone(app.deployed_config)
            self.assertEqual(app.deployed_config.n_gpu, 4)

    async def test_sharding_across_more_gpus_than_allocated_is_refused(self) -> None:
        """GPU_CONFIG sizes the container and N_GPU becomes the shard count.

        Asking for more shards than allocated GPUs fails every time, after the
        GPU has been allocated and billed. Only Vast used to refuse it.
        """
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#gpu-count-vllm", Input).value = "2"
            screen.query_one("#n-gpu", Input).value = "4"
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen._do_deploy()

            self.assertIsNone(app.deployed_config)

    async def test_predownload_uses_highlighted_model_from_rank_list(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.on_storage_loaded(
                StorageLoaded(
                    snapshot=StorageSnapshot(
                        llamacpp_models=[],
                        vllm_models=[
                            StoredModelInfo(
                                backend=BackendType.VLLM,
                                model_id="Qwen/Qwen3-4B-Thinking-2507-FP8",
                                size_bytes=8192,
                            )
                        ],
                    )
                )
            )
            model_list = screen.query_one("#vllm-model-list", OptionList)
            model_list.highlighted = 0
            await pilot.pause()
            screen.query_one("#model-revision", Input).value = "main"

            screen.action_predownload_highlighted()

            self.assertEqual(
                app.predownload_calls,
                [(BackendType.VLLM, "Qwen/Qwen3-4B-Thinking-2507-FP8", None, "main")],
            )

    async def test_predownload_requires_highlighted_model(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.action_predownload_highlighted()

            self.assertEqual(app.predownload_calls, [])
            self.assertEqual(app.notifications[-1], ("Highlight a model in Model ranking first.", "warning"))

    async def test_invalid_chat_template_kwargs_json_blocks_deploy(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#chat-template-kwargs", Input).value = '{"thinking": true'
            for w in screen.query(".vllm-advanced"):
                w.remove_class("hidden")

            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen._do_deploy()
            self.assertIsNone(app.deployed_config)
            self.assertTrue(app.notifications)
            self.assertEqual(app.notifications[-1][1], "error")

    async def test_vllm_memory_status_updates_from_estimate(self) -> None:
        app = _TestApp()
        estimate = VllmMemoryBreakdown(
            total_gb=120.0,
            weights_gb=90.0,
            kv_cache_gb=20.0,
            overhead_gb=10.0,
            context_tokens=8192,
        )
        with (
            patch(
                "llm_launchpad.tui.screens.deploy._MODEL_LOOKUP_DEBOUNCE_SECONDS",
                0.02,
            ),
            patch(
                "llm_launchpad.tui.screens.deploy.fetch_vllm_memory_breakdown",
                return_value=estimate,
            ),
            patch(
                "llm_launchpad.tui.screens.deploy.discover_reasoning_capabilities",
                return_value=None,
            ) as discover_reasoning,
        ):
            async with app.run_test() as pilot:
                app.push_screen(VllmDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, VllmDeployScreen)
                screen.query_one("#model-name", Input).value = "Qwen/Qwen3-8B"
                screen.query_one("#n-gpu", Input).value = "2"
                status = screen.query_one("#vllm-vram-status", Static)
                await wait_until(
                    pilot,
                    lambda: (
                        "~60.0 GB/GPU @ TP=2" in str(status.content)
                        and bool(discover_reasoning.call_args_list)
                    ),
                    description="vLLM memory estimate and reasoning discovery",
                )

                text = str(status.content)
                self.assertIn("Estimated VRAM", text)
                self.assertIn("~60.0 GB/GPU @ TP=2", text)
                discover_reasoning.assert_any_call(
                    BackendType.VLLM,
                    "Qwen/Qwen3-8B",
                    None,
                )

    async def test_context_cap_restates_the_estimate_and_reaches_the_deployment(self) -> None:
        """A capped context is what vLLM serves, so it is what the estimate sizes."""
        app = _TestApp()
        estimate = VllmMemoryBreakdown(
            total_gb=132.0,
            weights_gb=90.0,
            kv_cache_gb=20.0,
            overhead_gb=22.0,
            context_tokens=8192,
        )
        with (
            patch(
                "llm_launchpad.tui.screens.deploy._MODEL_LOOKUP_DEBOUNCE_SECONDS",
                0.02,
            ),
            patch(
                "llm_launchpad.tui.screens.deploy.fetch_vllm_memory_breakdown",
                return_value=estimate,
            ),
            patch(
                "llm_launchpad.tui.screens.deploy.discover_reasoning_capabilities",
                return_value=None,
            ),
        ):
            async with app.run_test() as pilot:
                app.push_screen(VllmDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, VllmDeployScreen)
                status = screen.query_one("#vllm-vram-status", Static)
                screen.query_one("#model-name", Input).value = "Qwen/Qwen3.8-27B"
                await wait_until(
                    pilot,
                    lambda: "~132.0 GB total" in str(status.content),
                    description="vLLM memory estimate",
                )

                screen.query_one("#max-model-len", Input).value = "4096"
                await wait_until(
                    pilot,
                    lambda: (
                        "ctx=4096" in str(status.content)
                        and "~120.0 GB total" in str(status.content)
                    ),
                    description="capped-context vLLM estimate",
                )

                text = str(status.content)
                # Half the context halves the cache: 90 + 10, plus 20% overhead.
                self.assertIn("ctx=4096", text)
                self.assertIn("~120.0 GB total", text)

                screen._do_deploy()

        assert app.deployed_config is not None
        self.assertEqual(app.deployed_config.max_context_tokens, 4096)

    async def test_vllm_memory_status_handles_unavailable_estimate(self) -> None:
        app = _TestApp()
        with (
            patch(
                "llm_launchpad.tui.screens.deploy._MODEL_LOOKUP_DEBOUNCE_SECONDS",
                0.02,
            ),
            patch("llm_launchpad.tui.screens.deploy.fetch_vllm_memory_breakdown", return_value=None),
        ):
            async with app.run_test() as pilot:
                app.push_screen(VllmDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, VllmDeployScreen)
                screen.query_one("#model-name", Input).value = "custom/model-no-metadata"
                status = screen.query_one("#vllm-vram-status", Static)
                await wait_until(
                    pilot,
                    lambda: "N/A" in str(status.content),
                    description="unavailable vLLM memory estimate",
                )

                text = str(status.content)
                self.assertIn("N/A", text)

    async def test_vllm_model_input_debounces_partial_memory_lookups(self) -> None:
        app = _TestApp()
        estimate = VllmMemoryBreakdown(
            total_gb=24.0,
            weights_gb=20.0,
            kv_cache_gb=2.0,
            overhead_gb=2.0,
            context_tokens=8192,
        )
        with (
            patch(
                "llm_launchpad.tui.screens.deploy._MODEL_LOOKUP_DEBOUNCE_SECONDS",
                30.0,
            ),
            patch(
                "llm_launchpad.tui.screens.deploy.fetch_vllm_memory_breakdown",
                return_value=estimate,
            ) as fetch_memory,
        ):
            async with app.run_test() as pilot:
                app.push_screen(VllmDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, VllmDeployScreen)
                model_input = screen.query_one("#model-name", Input)
                for value in ("Qwe", "Qwen/", "Qwen/Qwen3", "Qwen/Qwen3-8B"):
                    model_input.value = value
                    await pilot.pause()
                # Nothing fires while the debounce window is open; the last
                # edit replaced and stopped every earlier timer.
                fetch_memory.assert_not_called()
                timer = screen._model_lookup_timer
                assert timer is not None
                callback = timer._callback
                timer.stop()
                assert callable(callback)
                callback()
                await wait_until(
                    pilot,
                    lambda: fetch_memory.call_count >= 1,
                    description="debounced vLLM memory lookup",
                )
                await pilot.pause()
                fetch_memory.assert_called_once_with(
                    repo_id="Qwen/Qwen3-8B",
                    revision=None,
                )

    async def test_stale_memory_failure_does_not_replace_current_model_status(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#model-name", Input).value = "Qwen/current-model"
            screen._model_to_memory_estimate = {}

            screen.on_vllm_memory_failed(
                VllmMemoryFailed(
                    repo_id="Qwen/previous-model",
                    revision=None,
                    error="not found",
                )
            )

            self.assertEqual(screen._model_to_memory_estimate, {})

    async def test_prime_offers_exclude_cpu_and_follow_model_memory(self) -> None:
        app = _TestApp()
        estimate = VllmMemoryBreakdown(
            total_gb=70.0,
            weights_gb=60.0,
            kv_cache_gb=5.0,
            overhead_gb=5.0,
            context_tokens=8192,
        )
        with patch(
            "llm_launchpad.tui.screens.deploy.fetch_vllm_memory_breakdown",
            return_value=estimate,
        ):
            async with app.run_test() as pilot:
                app.push_screen(VllmDeployScreen())
                await pilot.pause()

                screen = app.screen
                assert isinstance(screen, VllmDeployScreen)
                screen._provider = ComputeProvider.PRIME
                screen.query_one("#model-name", Input).value = "Qwen/Qwen3-8B"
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
                screen.on_vllm_memory_loaded(
                    VllmMemoryLoaded(
                        repo_id="Qwen/Qwen3-8B",
                        revision=None,
                        estimate=estimate,
                    )
                )
                screen.query_one("#prime-insecure-http", Switch).value = True

                selector = screen.query_one("#prime-offer-vllm", Select)
                labels = [str(label) for label, _value in selector._options[1:]]
                status = str(screen.query_one("#prime-offer-status", Static).content)
                self.assertEqual(len(labels), 1)
                self.assertIn("H100_80GB", labels[0])
                self.assertNotIn("CPU_NODE", " ".join(labels))
                self.assertIn("~73.5 GB requirement", status)
                self.assertNotIn("HTTP-only", status)
                # Blank tensor parallelism shards across every attached GPU.
                self.assertEqual(screen.query_one("#n-gpu", Input).value, "")

                screen._do_deploy()

        self.assertEqual(app.deployed_config.required_vram_gb, 70.0)
        self.assertEqual(app.deployed_config.n_gpu, 1)


if __name__ == "__main__":
    unittest.main()


class VllmDeployFormPolishTests(unittest.IsolatedAsyncioTestCase):
    """Behavior added while auditing the Advanced deploy flow."""

    async def test_deploy_without_a_model_name_is_refused(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)

            screen._do_deploy()

            self.assertIsNone(app.deployed_config)
            self.assertIn(
                ("Enter a model name before deploying.", "error"), app.notifications
            )

    async def test_parsers_prefill_from_the_model_and_respect_a_choice(self) -> None:
        """OpenCode sends tools on every request; a server with no parser refuses."""
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)

            screen.query_one("#model-name", Input).value = "Qwen/Qwen3.8-27B"
            await pilot.pause()
            self.assertEqual(screen.query_one("#tool-call-parser", Input).value, "qwen3_xml")
            self.assertEqual(screen.query_one("#reasoning-parser", Input).value, "qwen3")

            screen.query_one("#reasoning-parser", Input).value = "deepseek_r1"
            await pilot.pause()
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-8B"
            await pilot.pause()
            self.assertEqual(screen.query_one("#reasoning-parser", Input).value, "deepseek_r1")

    async def test_vast_disk_defaults_to_the_size_the_model_needs(self) -> None:
        """The model-aware default never applied while the field was pre-filled."""
        app = _TestApp()
        estimate = VllmMemoryBreakdown(
            total_gb=240.0, weights_gb=200.0, kv_cache_gb=0.0,
            overhead_gb=40.0, context_tokens=8192,
        )
        with (
            patch(
                "llm_launchpad.tui.screens.deploy._MODEL_LOOKUP_DEBOUNCE_SECONDS",
                0.02,
            ),
            patch(
                "llm_launchpad.tui.screens.deploy.fetch_vllm_memory_breakdown",
                return_value=estimate,
            ),
            patch(
                "llm_launchpad.tui.screens.deploy.discover_reasoning_capabilities",
                return_value=None,
            ),
        ):
            async with app.run_test() as pilot:
                app.push_screen(VllmDeployScreen())
                await pilot.pause()
                screen = app.screen
                assert isinstance(screen, VllmDeployScreen)
                screen.query_one("#model-name", Input).value = "acme/very-large"
                status = screen.query_one("#vllm-vram-status", Static)
                await wait_until(
                    pilot,
                    lambda: "~240.0 GB total" in str(status.content),
                    description="vLLM disk-sizing memory estimate",
                )

                self.assertEqual(screen.query_one("#vast-disk-vllm", Input).value, "")
                # 240 GB of weights does not fit the flat 100 GB default.
                self.assertEqual(screen._default_vast_disk_gb(), 284)

    async def test_cost_preview_prices_every_attached_gpu(self) -> None:
        """A Modal rate is per GPU; a marketplace offer already covers them all."""
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.on_gpu_types_loaded(
                GpuTypesLoaded(gpu_types=[ModalGpuSpec("A100-80GB", price_per_hour_usd=2.5)])
            )
            await pilot.pause()
            screen.query_one("#gpu-count-vllm", Input).value = "4"
            await pilot.pause()

            markup = str(screen.query_one("#vllm-cost-preview", Static).content)
            self.assertIn("$10.00/hr", markup)
            self.assertIn("4 x $2.50/hr/GPU", markup)

    async def test_switching_back_to_modal_drops_the_bound_prime_gpu(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            catalog = GpuTypesLoaded(gpu_types=[ModalGpuSpec("A100-80GB", price_per_hour_usd=2.5)])
            screen.on_gpu_types_loaded(catalog)
            screen.on_prime_offers_loaded(
                PrimeOffersLoaded(
                    offers=[
                        ComputeOffer(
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
                    ]
                )
            )
            await pilot.pause()

            provider = screen.query_one("#provider-vllm", Select)
            provider.value = "prime"
            await pilot.pause()
            self.assertEqual(screen._selected_gpu_type, "RTX2000ADA_16GB")

            provider.value = "modal"
            await pilot.pause()
            screen.on_gpu_types_loaded(catalog)
            await pilot.pause()

            self.assertEqual(screen._selected_gpu_type, "A100-80GB")
            self.assertNotIn(
                "RTX2000ADA_16GB",
                [value for _, value in screen.query_one("#gpu-type-vllm", Select)._options],
            )

    async def test_empty_storage_falls_back_to_the_downloads_ranking(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            app.fetch_calls.clear()

            screen.on_storage_loaded(
                StorageLoaded(snapshot=StorageSnapshot(llamacpp_models=[], vllm_models=[]))
            )
            await pilot.pause()

            self.assertEqual(screen._rank_mode, "downloads")
            self.assertEqual(app.fetch_calls, ["downloads"])

    async def test_vast_vllm_rental_binds_its_topology_and_reaches_the_config(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-32B"

            provider = screen.query_one("#provider-vllm", Select)
            self.assertIn("vast", [value for _, value in provider._options])

            screen.on_vast_offers_loaded(VastOffersLoaded(offers=_vast_offers()))
            provider.value = "vast"
            await pilot.pause()

            rentals = screen.query_one("#vast-offer-vllm", Select)
            self.assertEqual(
                [value for _, value in rentals._options if isinstance(value, str)],
                ["9001", "9003"],
            )
            self.assertTrue(screen.query_one("#n-gpu", Input).disabled)

            screen._do_deploy()

            config = app.deployed_config
            self.assertIsNotNone(config)
            self.assertEqual(config.provider, ComputeProvider.VAST)
            self.assertEqual(config.gpu_type, "RTX_4090")
            self.assertEqual(config.gpu_count, 1)
            # A rental bills every GPU it bundles, so sharding uses all of them.
            self.assertEqual(config.n_gpu, config.gpu_count)

    async def test_vast_vllm_image_input_deploys_without_an_opt_in(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen.on_vast_offers_loaded(VastOffersLoaded(offers=_vast_offers()))
            screen.query_one("#provider-vllm", Select).value = "vast"
            screen.query_one("#vision-mode", Select).value = "on"
            await pilot.pause()
            screen._do_deploy()
            # Vast asks for no environment opt-in that Modal and Prime skip.
            config = app.deployed_config
            self.assertIsNotNone(config)
            assert config is not None
            self.assertEqual(config.vision_mode, VisionMode.ON)
            self.assertFalse([message for message, severity in app.notifications if severity == "error"])

    async def test_vast_vllm_text_deploys_normally(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-0.6B"
            screen.on_vast_offers_loaded(VastOffersLoaded(offers=_vast_offers()))
            screen.query_one("#provider-vllm", Select).value = "vast"
            await pilot.pause()
            screen._do_deploy()
            self.assertIsNotNone(app.deployed_config)

    async def test_smoke_test_only_is_refused_for_vast(self) -> None:
        app = _TestApp()
        async with app.run_test() as pilot:
            app.push_screen(VllmDeployScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, VllmDeployScreen)
            screen.query_one("#model-name", Input).value = "Qwen/Qwen3-32B"
            screen.on_vast_offers_loaded(VastOffersLoaded(offers=_vast_offers()))
            screen.query_one("#provider-vllm", Select).value = "vast"
            await pilot.pause()
            for widget in screen.query(".vllm-advanced"):
                widget.remove_class("hidden")
            screen.query_one("#smoke-only-vllm", Switch).value = True

            screen._do_deploy()

            self.assertIsNone(app.deployed_config)
            self.assertIn(
                ("Vast.ai does not support smoke-test-only mode.", "error"),
                app.notifications,
            )
