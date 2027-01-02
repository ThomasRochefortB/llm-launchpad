from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from textual.widgets import OptionList

from llm_launchpad.core.compute_availability import aggregate_compute_availability, load_compute_availability
from llm_launchpad.core.modal_gpu import ModalGpuSpec
from llm_launchpad.core.prime_auth import PrimeConfig
from llm_launchpad.core.quick_deploy import QuickDeployModel
from llm_launchpad.core.vast_auth import VastCredentials
from llm_launchpad.core.vast_backend import VastApiError, parse_vast_offer, vast_offer_search_payload
from llm_launchpad.core.quick_deploy import quick_deploy_profile_for_plan
from llm_launchpad.core.vast_comparison import (
    vast_offers_for_model,
    vast_plan_for_offer,
)
from llm_launchpad.core.vast_startup_history import (
    machine_startup_stats,
    record_vast_startup,
)


from llm_launchpad.core.serving_tiers import serving_tiers
from llm_launchpad.protocol.enums import ComputeProvider, ServingObjective
from llm_launchpad.protocol.models import MemoryEstimate, RuntimeTuning, ServingRequirements, VastOffer, VastOfferQuery
from llm_launchpad.tui.screens.fast_deploy import (
    FastDeployAvailabilityLoaded, FastDeployScreen, _gpu_filter_options,
    _infra_detail, _model_cost_label, _model_fits_gpu_type, _tier_option, infra_rows_for_model,
)
from tests.test_fast_deploy_screen import _model, _profile, _StyledApp
from tests.test_vast_backend import offer_payload


def comparison_model(*, weights: float = 8, total: float = 14) -> QuickDeployModel:
    profile = replace(
        _profile("small-model", required_vram_gb=total),
        memory_estimate=MemoryEstimate(
            weights_gb=weights, kv_cache_gb=total - weights - 3,
            compute_gb=1, speculative_gb=0, reserve_gb=2, total_gb=total,
        ),
        serving_requirements=ServingRequirements(context_tokens=32768),
        runtime_tuning=RuntimeTuning(),
    )
    return _model((profile,))


def vast_offer(**changes: object) -> VastOffer:
    offer = parse_vast_offer(offer_payload(**changes), VastOfferQuery(gpu_count=None))
    assert offer is not None
    return offer


class VastModelComparisonTests(unittest.TestCase):
    def test_cheaper_supported_vast_offer_wins_economy_serving_tier(self) -> None:
        snapshot = replace(
            aggregate_compute_availability(modal_catalog=[ModalGpuSpec("L4", price_per_hour_usd=0.8)]),
            vast_offers=(vast_offer(), vast_offer(id=1002, num_gpus=2, dph_total=0.2)),
        )
        rows = infra_rows_for_model(comparison_model(), snapshot)
        tiers = serving_tiers([row.plan for row in rows], ServingObjective.GENERAL_PURPOSE)
        economy = next(tier for tier in tiers if tier.key == "economy")
        # A cheaper multi-GPU bundle is deployable and wins on price. These
        # rows used to be shown but not rentable, which is what made the
        # cheapest offers on the screen unreachable.
        self.assertEqual(economy.plan.quote.provider, ComputeProvider.VAST)
        self.assertEqual(economy.price_per_hour_usd, 0.2)
        self.assertEqual(economy.plan.quote.gpu_count, 2)
        self.assertEqual(
            {row.plan.quote.gpu_count for row in rows if row.plan.quote.provider == ComputeProvider.VAST},
            {1, 2},
        )

    def test_vast_transfer_counts_when_choosing_economy_across_providers(self) -> None:
        # $0.20/hr beats Modal's $0.80/hr on rent, but 8 GB at $0.10/GB makes
        # its first hour $1.00: on the same GPU (L4), Modal is strictly cheaper
        # and dominates Vast across every serving tier.
        snapshot = replace(
            aggregate_compute_availability(modal_catalog=[ModalGpuSpec("L4", price_per_hour_usd=0.8)]),
            vast_offers=(vast_offer(gpu_name="L4", dph_total=0.2, inet_down_cost=0.1),),
        )
        rows = infra_rows_for_model(comparison_model(), snapshot)
        vast = next(row.plan for row in rows if row.plan.quote.provider == ComputeProvider.VAST)
        self.assertAlmostEqual(vast.quote.one_time_cost_usd or 0.0, 0.8)
        tiers = serving_tiers([row.plan for row in rows], ServingObjective.GENERAL_PURPOSE)
        economy = next(tier for tier in tiers if tier.key == "economy")
        self.assertEqual(economy.plan.quote.provider, ComputeProvider.MODAL)
        self.assertNotIn(ComputeProvider.VAST, {tier.plan.quote.provider for tier in tiers})
        (vast_tier,) = serving_tiers([vast], ServingObjective.GENERAL_PURPOSE)
        self.assertIn("+$0.80 download", _tier_option(vast_tier))

    def test_vast_without_a_transfer_price_is_not_called_cheapest(self) -> None:
        snapshot = replace(
            aggregate_compute_availability(modal_catalog=[ModalGpuSpec("L4", price_per_hour_usd=0.8)]),
            vast_offers=(vast_offer(dph_total=0.2, inet_down_cost=None),),
        )
        rows = infra_rows_for_model(comparison_model(), snapshot)
        vast = next(row for row in rows if row.plan.quote.provider == ComputeProvider.VAST)
        self.assertIsNone(vast.plan.quote.one_time_cost_usd)
        self.assertIn("download price n/a", _infra_detail(vast))
        tiers = serving_tiers([row.plan for row in rows], ServingObjective.GENERAL_PURPOSE)
        economy = next(tier for tier in tiers if tier.key == "economy")
        self.assertEqual(economy.plan.quote.provider, ComputeProvider.MODAL)

    def test_search_includes_single_and_multi_gpu_topologies(self) -> None:
        query = VastOfferQuery(gpu_count=None, limit=500)
        payload = vast_offer_search_payload(query)
        self.assertEqual(payload["num_gpus"], {"gte": 1, "lte": 8})
        self.assertIsNotNone(parse_vast_offer(offer_payload(num_gpus=4), query))
        self.assertIsNone(parse_vast_offer(offer_payload(num_gpus=16), query))
        self.assertIsNone(parse_vast_offer(offer_payload(num_gpus=None), query))

    def test_cheaper_vast_fit_changes_model_price_and_gpu_filter(self) -> None:
        model = comparison_model()
        snapshot = replace(
            aggregate_compute_availability(modal_catalog=[ModalGpuSpec("L4", price_per_hour_usd=0.8)]),
            vast_offers=(vast_offer(),), vast_configured=True,
        )
        self.assertEqual(_model_cost_label(model, snapshot), "~$0.42/hr · $0.44 first hour")
        options = _gpu_filter_options(snapshot)
        self.assertIn(("RTX 4090 24GB", "RTX 4090 24GB"), options)
        self.assertFalse(any("$" in label for label, _ in options))
        self.assertTrue(_model_fits_gpu_type(model, snapshot, "RTX 4090 24GB"))
        self.assertFalse(_model_fits_gpu_type(comparison_model(total=50), snapshot, "RTX 4090 24GB"))
        self.assertEqual(_model_cost_label(model, snapshot, "L4 24GB"), "~$0.80/hr")

    def test_unknown_and_more_expensive_vast_prices_do_not_lower_model_price(self) -> None:
        model = comparison_model()
        snapshot = aggregate_compute_availability(modal_catalog=[ModalGpuSpec("L4", price_per_hour_usd=0.3)])
        for offer in (vast_offer(), vast_offer(dph_base=None, dph_total=None)):
            self.assertEqual(_model_cost_label(model, replace(snapshot, vast_offers=(offer,))), "~$0.30/hr")

    def test_vast_only_model_price_does_not_fall_back_to_unconnected_modal(self) -> None:
        snapshot = replace(aggregate_compute_availability(), providers=(), vast_offers=(vast_offer(dph_base=5, dph_total=5.02),))
        self.assertEqual(_model_cost_label(comparison_model(), snapshot), "~$5.02/hr · $5.04 first hour")

    def test_full_context_reserve_uses_actual_memory_not_cli_display_gb(self) -> None:
        # 24576 MiB is 24 GiB, not the CLI's display value of 24.576.
        self.assertEqual(vast_offer().gpu_memory_gib, 24)
        self.assertEqual(vast_offers_for_model(comparison_model(total=24.2), (vast_offer(),)), ())

    def test_cheaper_incompatible_host_does_not_shadow_eligible_host(self) -> None:
        # An incompatible host must be filtered before cheapest-per-topology
        # selection, not after: otherwise the cheap host wins the grouping
        # and the model loses a topology it could actually rent.
        rows = vast_offers_for_model(comparison_model(), (
            vast_offer(id=1001, dph_base=0.1, dph_total=0.12, cuda_max_good=11.4),
            vast_offer(id=1002, dph_base=0.4, dph_total=0.42),
        ))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].offer.id, "1002")
        self.assertEqual(rows[0].costs.total_per_hour_usd, 0.42)
        self.assertTrue(rows[0].assessment.fits)

    def test_multi_gpu_offer_keeps_whole_machine_price(self) -> None:
        rows = vast_offers_for_model(comparison_model(total=40), (
            vast_offer(), vast_offer(id=1002, num_gpus=2, dph_base=0.7, dph_total=0.72),
        ))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].offer.gpu_count, 2)
        self.assertEqual(rows[0].costs.total_per_hour_usd, 0.72)
        self.assertTrue(rows[0].assessment.fits)

    def test_incomplete_context_or_memory_metadata_cannot_claim_fit(self) -> None:
        model = comparison_model()
        for changes in (
            {"memory_estimate": None}, {"runtime_tuning": None},
            {"serving_requirements": ServingRequirements(context_tokens=8192)},
        ):
            with self.subTest(changes=changes):
                candidate = replace(model, profiles=(replace(model.profiles[0], **changes),))
                self.assertEqual(vast_offers_for_model(candidate, (vast_offer(),)), ())

    def test_disk_capacity_excludes_hosts_and_resizes_price_for_large_models(self) -> None:
        model = comparison_model(weights=110, total=130)
        rows = vast_offers_for_model(model, (
            vast_offer(num_gpus=8, disk_space=120),
            vast_offer(id=1002, num_gpus=8, disk_space=500),
        ))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.offer.id, "1002")
        self.assertEqual(row.disk_gb, 131)
        total_rate = row.costs.total_per_hour_usd
        assert total_rate is not None
        self.assertAlmostEqual(total_rate, 0.4262)
        self.assertEqual(row.costs.download_per_gb_usd, 0.002)

    def test_unknown_disk_price_stays_unknown_when_allocation_grows(self) -> None:
        rows = vast_offers_for_model(comparison_model(weights=110, total=130), (
            vast_offer(num_gpus=8, dph_base=None, disk_space=500),
        ))
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0].costs.total_per_hour_usd)

    def test_duplicate_topologies_use_cheapest_offer_and_preserve_different_quants(self) -> None:
        model = comparison_model()
        model = replace(model, profiles=(model.profiles[0], replace(model.profiles[0], quant="Q8_0")))
        rows = vast_offers_for_model(model, (
            vast_offer(id=1002, dph_base=None, dph_total=None), vast_offer(),
            vast_offer(id=1003, dph_base=0.2, dph_total=0.22),
        ))
        self.assertEqual(len(rows), 2)
        self.assertEqual({row.offer.id for row in rows}, {"1003"})
        self.assertEqual(len({row.id for row in rows}), 2)

    def test_cheaper_transfer_beats_cheaper_rent_within_a_gpu_shape(self) -> None:
        # 8 GB of weights: $0.40 + 8 x $0.002 = $0.416 beats $0.38 + 8 x $0.039 = $0.692.
        cheap_rent = vast_offer(id=1001, machine_id=42, dph_total=0.38, inet_down_cost=0.039)
        cheap_transfer = vast_offer(id=1002, machine_id=43, dph_total=0.40, inet_down_cost=0.002)
        rows = vast_offers_for_model(comparison_model(), (cheap_rent, cheap_transfer))
        self.assertEqual([row.offer.id for row in rows], ["1002"])
        self.assertEqual(rows[0].download_gb, 8)

    def test_rows_rank_by_first_hour_cost_across_gpu_shapes(self) -> None:
        cheap_rent = vast_offer(id=1001, machine_id=42, num_gpus=2, dph_total=0.30, inet_down_cost=0.05)
        cheap_transfer = vast_offer(id=1002, machine_id=43, dph_total=0.42, inet_down_cost=0.002)
        rows = vast_offers_for_model(comparison_model(), (cheap_rent, cheap_transfer))
        self.assertEqual([row.offer.id for row in rows], ["1002", "1001"])

    def test_unknown_transfer_price_ranks_after_known_costs(self) -> None:
        unknown = vast_offer(id=1001, machine_id=42, num_gpus=2, dph_total=0.10, inet_down_cost=None)
        known = vast_offer(id=1002, machine_id=43, dph_total=0.42)
        rows = vast_offers_for_model(comparison_model(), (unknown, known))
        self.assertEqual([row.offer.id for row in rows], ["1002", "1001"])

    def test_measured_startup_evidence_reorders_equal_price_rows(self) -> None:
        import time

        from llm_launchpad.core.vast_comparison import _vast_row_sort_key as sort_key

        costly = vast_offer(id=1001, machine_id=42, dph_total=0.99, num_gpus=2)
        cheap = vast_offer(id=1002, machine_id=43, dph_total=0.99, num_gpus=1)
        rows = vast_offers_for_model(comparison_model(), (costly, cheap))
        self.assertEqual({row.offer.id for row in rows}, {"1001", "1002"})
        history = {
            "43": [
                {
                    "observed_at_epoch": time.time(),
                    "offer_id": "1002",
                    "ssh_seconds": 120.0,
                    "healthy_seconds": 300.0,
                    "failed": False,
                }
            ]
        }
        # Same effective price, evidence first: the sort key is where
        # measured startup enters the ranking.
        keyed = sorted(rows, key=lambda row: sort_key(row, history))
        self.assertEqual([row.offer.id for row in keyed], ["1002", "1001"])

    def test_failed_machine_loses_its_evidence(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            history_path = Path(tmp) / "history.json"
            record_vast_startup(
                machine_id="m-1",
                offer_id="1",
                ssh_seconds=60.0,
                healthy_seconds=200.0,
                path=history_path,
            )
            record_vast_startup(
                machine_id="m-1",
                offer_id="1",
                ssh_seconds=None,
                healthy_seconds=None,
                failed=True,
                path=history_path,
            )
            history = json.loads(history_path.read_text())
        self.assertIsNone(machine_startup_stats(history, "m-1"))


class VastAvailabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            patch("llm_launchpad.core.compute_availability.resolve_modal_cli_path", return_value="modal"),
            patch("llm_launchpad.core.compute_availability.check_modal_readiness", return_value=SimpleNamespace(verified=True)),
            patch("llm_launchpad.core.compute_availability.load_prime_config", return_value=PrimeConfig()),
            patch("llm_launchpad.core.compute_availability.fetch_modal_gpu_catalog", return_value=[ModalGpuSpec("L4", price_per_hour_usd=0.8)]),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_loads_both_connected_providers_with_all_vast_bundle_sizes(self) -> None:
        offer = vast_offer()
        with patch("llm_launchpad.core.compute_availability.resolve_vast_credentials", return_value=VastCredentials("key", "stored")), patch(
            "llm_launchpad.core.compute_availability.VastBackend.list_offers", return_value=[offer]
        ) as search:
            snapshot = load_compute_availability()
        self.assertEqual(snapshot.vast_offers, (offer,))
        self.assertTrue(snapshot.vast_configured)
        self.assertEqual(snapshot.providers, (ComputeProvider.MODAL, ComputeProvider.VAST))
        self.assertIsNone(search.call_args.args[0].gpu_count)

    def test_vast_failure_keeps_modal_results_and_reports_partial_availability(self) -> None:
        with patch("llm_launchpad.core.compute_availability.resolve_vast_credentials", return_value=VastCredentials("key", "stored")), patch(
            "llm_launchpad.core.compute_availability.VastBackend.list_offers", side_effect=VastApiError("Rate limit")
        ):
            snapshot = load_compute_availability()
        self.assertEqual(len(snapshot.configurations), 1)
        self.assertEqual(snapshot.vast_offers, ())
        self.assertIn("Vast availability unavailable: Rate limit", snapshot.errors)

    def test_missing_key_does_not_contact_vast(self) -> None:
        with patch("llm_launchpad.core.compute_availability.resolve_vast_credentials", return_value=VastCredentials()), patch(
            "llm_launchpad.core.compute_availability.VastBackend"
        ) as backend:
            snapshot = load_compute_availability()
        backend.assert_not_called()
        self.assertFalse(snapshot.vast_configured)


class VastPlanIdentityTests(unittest.TestCase):
    """A Vast plan must say which catalog configuration it realizes.

    The deploy screen resolves a plan's profile through `configuration_id`, the
    way Modal and Prime plans already did. Without it a Vast plan fell back to
    matching recipe ids against a separately cached catalog; when those two came
    from different refreshes the lookup raised KeyError and took the TUI down
    between picking a GPU and confirming.
    """

    def test_a_vast_plan_names_its_catalog_configuration(self) -> None:
        model = comparison_model()
        profile = model.profiles[0]
        rows = vast_offers_for_model(model, (vast_offer(),))
        self.assertTrue(rows)
        plan = vast_plan_for_offer(rows[0], profile)
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.quote.configuration_id, profile.id)
        self.assertIs(quick_deploy_profile_for_plan(plan, (profile,)), profile)
        self.assertGreater(plan.quote.estimated_output_tokens_per_second or 0.0, 0.0)
        self.assertGreater(plan.estimated_cost_per_million_output_tokens_usd or 0.0, 0.0)

    def test_balanced_tier_prefers_high_bandwidth_single_gpu_over_layer_split_pair(self) -> None:
        model = comparison_model(weights=22, total=38)
        slow_pair = vast_offer(
            id=2001, gpu_name="RTX A6000", num_gpus=2, gpu_ram=49152,
            compute_cap=860, dph_base=0.60, dph_total=0.62,
        )
        fast_single = vast_offer(
            id=2002, gpu_name="RTX PRO 6000 WS", num_gpus=1, gpu_ram=98304,
            compute_cap=1200, dph_base=0.78, dph_total=0.80,
        )
        snapshot = replace(aggregate_compute_availability(), providers=(), vast_offers=(slow_pair, fast_single))
        rows = infra_rows_for_model(model, snapshot)
        tiers = {tier.key: tier for tier in serving_tiers([row.plan for row in rows], ServingObjective.GENERAL_PURPOSE)}
        self.assertEqual(tiers["economy"].plan.quote.gpu_type, "RTX A6000")
        self.assertEqual(tiers["balanced"].plan.quote.gpu_type, "RTX PRO 6000 WS")
        self.assertGreater(
            tiers["balanced"].output_tokens_per_second,
            tiers["economy"].output_tokens_per_second * 1.8,
        )

    def test_excludes_mining_skus_pre_turing_and_mainland_china_unless_opted_in(self) -> None:
        import os

        model = comparison_model()
        mining = vast_offer(id=3001, gpu_name="CMP 170HX", gpu_ram=65536, compute_cap=800, dph_total=0.20)
        volta = vast_offer(id=3002, gpu_name="Tesla V100", gpu_ram=32768, compute_cap=700, dph_total=0.25)
        mainland_cn = vast_offer(id=3003, gpu_name="RTX 4090", geolocation="Sichuan, CN", dph_total=0.30)
        hong_kong = vast_offer(id=3004, gpu_name="RTX 4090", geolocation="Hong Kong, HK", dph_total=0.45)
        sweden = vast_offer(id=3005, gpu_name="RTX 5090", gpu_ram=32768, compute_cap=1200, geolocation="SE", dph_total=0.50)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLM_LAUNCHPAD_VAST_ALLOW_CN", None)
            rows = vast_offers_for_model(model, (mining, volta, mainland_cn, hong_kong, sweden))
        self.assertEqual({row.offer.id for row in rows}, {"3004", "3005"})

        with patch.dict(os.environ, {"LLM_LAUNCHPAD_VAST_ALLOW_CN": "1"}):
            rows_cn = vast_offers_for_model(model, (mining, volta, mainland_cn, hong_kong, sweden))
        # Cheaper CN RTX 4090 replaces HK RTX 4090 for the same shape when explicitly opted in;
        # mining CMP and pre-Turing Volta remain excluded.
        self.assertEqual({row.offer.id for row in rows_cn}, {"3003", "3005"})

    def test_the_profile_resolves_without_a_matching_recipe_in_the_catalog(self) -> None:
        # The catalog offered here carries a different recipe, which is exactly
        # the situation that used to raise.
        model = comparison_model()
        profile = model.profiles[0]
        rows = vast_offers_for_model(model, (vast_offer(),))
        plan = vast_plan_for_offer(rows[0], profile)
        assert plan is not None
        decoy = replace(comparison_model(weights=4, total=9).profiles[0], id="unrelated-config")
        self.assertIs(quick_deploy_profile_for_plan(plan, (decoy, profile)), profile)


class VastFastDeployScreenTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_rentable_offers_reach_the_placement_list(self) -> None:
        """An offer nobody can rent is absent, not labelled.

        Fast Deploy used to list unrentable hosts as priced comparisons, which
        advertised a placement the user could never select.
        """
        model = comparison_model()
        snapshot = replace(
            aggregate_compute_availability(modal_catalog=[ModalGpuSpec("L4", price_per_hour_usd=0.8)]),
            # The second host's driver predates every supported runtime, so it
            # can be priced but never rented.
            vast_offers=(vast_offer(), vast_offer(id=1002, num_gpus=2, cuda_max_good=11.4)),
            vast_configured=True, providers=(ComputeProvider.MODAL,),
        )
        with patch("llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models", return_value=(model,)), patch(
            "llm_launchpad.tui.screens.fast_deploy.load_compute_availability", return_value=snapshot
        ):
            app = _StyledApp()
            async with app.run_test(size=(100, 35)) as pilot:
                screen = FastDeployScreen()
                await app.push_screen(screen)
                await pilot.pause()
                screen._open_model(model.id)
                await pilot.pause()
                options = screen.query_one(OptionList)
                prompts = [str(options.get_option_at_index(i).prompt) for i in range(options.option_count)]
                self.assertFalse([text for text in prompts if "comparison" in text.casefold()])
                self.assertFalse([text for text in prompts if "1002" in text])
                # The rentable host is still offered, and still deploys.
                vast_ids = [key for key, row in screen._infra_rows.items() if row.plan.quote.provider == ComputeProvider.VAST]
                self.assertEqual(len(vast_ids), 1)
                self.assertNotIn("1002", str(screen._infra_rows[vast_ids[0]].plan.quote.provider_reference))
                screen._choose(vast_ids[0])
                self.assertEqual(len(app.quick_deploy_calls), 1)
                self.assertEqual(app.quick_deploy_calls[0][0].quote.provider, ComputeProvider.VAST)

    async def test_vast_only_fit_survives_filter_and_refresh_discards_old_prices(self) -> None:
        model = comparison_model()
        snapshot = replace(aggregate_compute_availability(), providers=(), vast_offers=(vast_offer(),), vast_configured=True)
        with patch("llm_launchpad.tui.screens.fast_deploy.list_quick_deploy_models", return_value=(model,)), patch(
            "llm_launchpad.tui.screens.fast_deploy.load_compute_availability", return_value=snapshot
        ) as load:
            app = _StyledApp()
            async with app.run_test(size=(80, 30)) as pilot:
                screen = FastDeployScreen()
                await app.push_screen(screen)
                await pilot.pause()
                screen._gpu_filter = "RTX 4090 24GB"
                screen._open_model(model.id)
                await pilot.pause()
                self.assertEqual(screen._phase, "infra")
                self.assertEqual(len(screen._infra_rows), 1)
                old_request = screen._availability_request_id
                load.return_value = replace(snapshot, vast_offers=(), errors=("Vast unavailable",))
                screen.action_refresh_availability()
                await pilot.pause()
                self.assertFalse(screen._snapshot.vast_offers)
                screen.on_fast_deploy_availability_loaded(FastDeployAvailabilityLoaded(snapshot, request_id=old_request, purpose="filter"))
                self.assertFalse(screen._snapshot.vast_offers)
                self.assertEqual(app.quick_deploy_calls, [])
