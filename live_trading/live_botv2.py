# -*- coding: utf-8 -*-
"""
TradeBOTU runtime entry point.
=============================
The current supported observation path is the registry-backed, no-trade
four-sleeve shadow runtime. Live execution remains behind explicit gates.

Entry point only — all logic lives in core/ package.

Usage:
    python live_botv2.py --shadow-paper --timeframe 1h
    python live_botv2.py --shadow-paper --timeframe 5m
    python live_botv2.py --live --environment testnet  # explicit live boundary
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_trading.core import LiveTradingBot, BotConfig
from live_trading.core.config import logger
from live_trading.core.shadow_bundle import (
    ShadowBundleError,
    assert_shadow_unfrozen,
    load_shadow_bundle,
    validate_shadow_registry,
)
from live_trading.core.durable_storage import atomic_json_write, load_json_recover
from analysis.strategy_factory.risk_contract import risk_profile_config


def configure_shadow_paper(config: BotConfig) -> BotConfig:
    """Apply the immutable local shadow contract to a bot config.

    This deliberately overrides any machine-wide ``LIVE_MODE`` environment
    variable.  Shadow paper must never inherit live execution semantics.
    """

    config.dry_run = True
    config.strategy_mode = "no_trade"
    config.ml_shadow_mode = True
    config.ml_shadow_strategy = "regime_shadow_candidates"
    config.research_paper_enabled = True
    # Both timeframe workers may publish notifications, but only the 1H
    # owner polls Telegram updates.  A single getUpdates consumer prevents
    # duplicate/conflicting command handling when 1H and 5M run together.
    config.telegram_polling_enabled = str(config.timeframe).lower().strip() == "1h"
    config.research_paper_candidate_id = "SHADOW_PAPER_REGISTRY"
    config.research_paper_registry_path = "analysis/reports/shadow_paper_candidate_registry.json"
    # The registry, not this entrypoint, is the source of truth for the
    # active sleeves.  Bundle/profile validation is performed immediately
    # before startup; this prevents the historical hardcoded list from
    # silently running a different strategy than the dashboard shows.
    registry = Path(config.research_paper_registry_path)
    if not registry.is_absolute():
        registry = ROOT / registry
    try:
        payload = json.loads(registry.read_text(encoding="utf-8"))
        active = [
            item for item in (payload.get("candidates", []) if isinstance(payload, dict) else [])
            if isinstance(item, dict) and item.get("status") in {"SHADOW_OBSERVATION_ALLOWED", "SHADOW_RUNNING"}
        ]
        config.research_paper_components = sorted({str(item.get("paper_component")) for item in active if item.get("paper_component")})
        from live_trading.strategies.three_reference import ADAPTERS
        reference_ids = {item.get("candidate_id") for item in active} & set(ADAPTERS)
        if reference_ids:
            if {item.get("candidate_id") for item in active} != set(ADAPTERS) or len(active) != 3:
                raise ShadowBundleError("exact three-reference roster required; legacy mixing forbidden")
            config.ml_shadow_strategy = "three_reference_shadow"
            config.reference_bundle_paths = []
        symbols: set[str] = set()
        for item in active:
            ref = item.get("shadow_bundle") or item.get("bundle_path")
            if isinstance(item.get("evidence_bundle"), dict):
                ref = ref or item["evidence_bundle"].get("path")
            if not ref:
                continue
            bundle_path = Path(str(ref))
            if not bundle_path.is_absolute():
                bundle_path = ROOT / bundle_path
            if reference_ids:
                config.reference_bundle_paths.append(str(bundle_path))
            try:
                bundle_payload = json.loads(bundle_path.read_text(encoding="utf-8"))
                symbols.update(str(value) for value in (bundle_payload.get("symbols") or []))
            except Exception:
                # Full bundle validation below is authoritative; keep config
                # construction deterministic even when an artifact is broken.
                continue
        if symbols:
            config.symbols = sorted(symbols)
    except Exception as exc:
        raise ShadowBundleError(f"active shadow registry unreadable: {registry}") from exc
    config.research_paper_risk_sizing_enabled = False
    config.auto_strategy_discovery = False
    config.exchange_environment = "paper"
    return config


def telegram_enabled_for_runtime(config: BotConfig, token: str | None, chat_id: str | None) -> bool:
    """Allow Telegram observation for shadow while keeping ordinary dry-run quiet.

    ``dry_run`` is also used by the local paper engine, so using it as a
    blanket Telegram disable would silently remove shadow monitoring.  Shadow
    remains no-trade; this only enables notifications/commands for the
    explicitly opted-in research-paper runtime.
    """

    if not token or not chat_id:
        return False
    return (not config.dry_run) or bool(getattr(config, "research_paper_enabled", False))


async def main():
    import os
    from dotenv import load_dotenv

    # Load .env from script dir or parent
    script_dir = Path(__file__).parent
    env_path = script_dir / ".env"
    if not env_path.exists():
        env_path = script_dir.parent / ".env"
    load_dotenv(env_path)

    # Parse CLI args
    import argparse

    parser = argparse.ArgumentParser(description="Live Trading Bot v5")
    parser.add_argument(
        "--live", action="store_true", help="Enable LIVE trading (real money)"
    )
    parser.add_argument(
        "--environment",
        choices=("paper", "testnet", "mainnet"),
        default=None,
        help="Execution environment; live orders still require --live and approval gates.",
    )
    parser.add_argument(
        "--risk", type=float, default=None, help="Risk per trade (e.g. 0.001 = 0.1%%)"
    )
    parser.add_argument("--leverage", type=int, default=None, help="Leverage (e.g. 5)")
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        help="Strategy mode (indicator_combo, ml_rules)",
    )
    parser.add_argument(
        "--ml-shadow",
        action="store_true",
        help="Enable ML shadow-mode observation",
    )
    parser.add_argument(
        "--no-ml-shadow",
        action="store_true",
        help="Disable ML shadow-mode observation",
    )
    parser.add_argument(
        "--ml-min-confidence",
        type=float,
        default=None,
        help="Minimum ML confidence threshold (0.0-1.0)",
    )
    parser.add_argument(
        "--shadow-paper",
        action="store_true",
        help="Opt into the frozen four-sleeve shadow/paper registry (no live orders).",
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        default=None,
        help="Override candle timeframe; use 1h for high-vol SHORT/sideways SHORT or 5m for sideways LONG/high-vol LONG.",
    )
    parser.add_argument(
        "--shadow-bundle",
        type=str,
        default=None,
        help="Run an immutable research shadow bundle (new signals remain blocked while pipeline freeze is active).",
    )

    # Unknown flags must fail closed.  Silently accepting a typo such as
    # ``--enviroment testnet`` alongside ``--live`` would otherwise discard
    # the intended testnet boundary and fall back to mainnet.
    args = parser.parse_args()

    live_mode = args.live or os.getenv("LIVE_MODE", "").lower() in ("true", "1", "yes")
    config = BotConfig.from_project_config(dry_run_override=not live_mode)
    requested_environment = args.environment or os.getenv("TRADING_ENVIRONMENT", "")
    if requested_environment:
        config.exchange_environment = requested_environment.strip().lower()
    elif live_mode:
        # Never infer mainnet from a bare ``--live`` flag.  The deployer and
        # direct operators must state testnet/mainnet explicitly so an
        # argument omission cannot silently select the real exchange.
        raise RuntimeError(
            "LIVE START BLOCKED: --environment testnet|mainnet is required with --live"
        )
    else:
        config.exchange_environment = "paper"
    config.live_approval_token = os.getenv("LIVE_APPROVAL_TOKEN", "")
    config.live_operator_token = os.getenv("LIVE_OPERATOR_TOKEN", "")
    config.live_mainnet_approved = os.getenv("LIVE_MAINNET_APPROVED", "").lower() in (
        "true", "1", "yes"
    )

    # CLI overrides
    if args.risk is not None:
        config.risk_per_trade = args.risk
    if args.leverage is not None:
        config.leverage = args.leverage
    if args.strategy is not None:
        config.strategy_mode = args.strategy
    if args.ml_shadow:
        config.ml_shadow_mode = True
    if args.no_ml_shadow:
        config.ml_shadow_mode = False
    if args.ml_min_confidence is not None:
        config.ml_min_confidence = max(0.0, min(1.0, float(args.ml_min_confidence)))
    if args.timeframe is not None:
        config.timeframe = str(args.timeframe).strip().lower()
    if args.shadow_paper or args.shadow_bundle:
        from live_trading.core.shadow_activation import check as check_shadow_activation
        project_root = Path(__file__).resolve().parents[1]
        check_shadow_activation(
            project_root / "config/three_reference_activation.json",
            project_root / "config/three_reference_deployment/manifest.json",
        )
        # Explicit opt-in only.  The default settings file remains backward
        # compatible; this switch cannot enable a primary/live strategy.
        # Shadow is always a local paper process, even if a machine-wide
        # LIVE_MODE environment variable is present for another invocation.
        configure_shadow_paper(config)
        assert_shadow_unfrozen()
        if args.shadow_bundle:
            bundle = load_shadow_bundle(args.shadow_bundle, require_unfrozen=True, verify_manifest=True)
            config.research_paper_bundle_path = str(bundle["_source_path"])
            config.research_paper_candidate_id = str(bundle["candidate_id"])
            config.research_paper_components = [
                str(bundle.get("component") or bundle.get("paper_component") or bundle.get("sleeve"))
            ]
            config.symbols = [str(symbol) for symbol in bundle.get("symbols", [])]
            config.timeframe = str(bundle.get("timeframe") or config.timeframe)
            config.execution_profile_id = str((bundle.get("execution_profile") or {}).get("profile_id"))
            # A leveraged paper bundle must opt into its explicit risk
            # contract.  The registry path intentionally remains fixed-
            # notional by default; only a bundle whose validated risk policy
            # declares sizing can enable the 10x/%5 profile here.
            risk_policy = (bundle.get("strategy_parameters") or {}).get("risk_policy") or {}
            if bool(risk_policy.get("risk_sizing")):
                profile_path = Path(config.research_paper_risk_profile_path)
                if not profile_path.is_absolute():
                    profile_path = ROOT / profile_path
                try:
                    profile_payload = json.loads(profile_path.read_text(encoding="utf-8"))
                    overrides = risk_profile_config(profile_payload)
                except Exception as exc:
                    raise ShadowBundleError(
                        f"shadow_bundle_risk_profile_unreadable: {profile_path}"
                    ) from exc
                declared_profile_id = str(risk_policy.get("profile_id") or "")
                loaded_profile_id = str(profile_payload.get("id") or "")
                if declared_profile_id != loaded_profile_id:
                    raise ShadowBundleError(
                        "shadow_bundle_risk_profile_id_mismatch:"
                        f" bundle={declared_profile_id or '<missing>'}"
                        f" configured={loaded_profile_id or '<missing>'}"
                    )
                declared = {
                    "leverage": float((bundle.get("execution_profile") or {}).get("leverage", 0.0)),
                    "risk_budget_pct": float(risk_policy.get("risk_budget_pct", 0.0)),
                }
                if declared["leverage"] != float(overrides["leverage"]) or abs(
                    declared["risk_budget_pct"] - float(overrides["research_paper_risk_budget_pct"])
                ) > 1e-12:
                    raise ShadowBundleError(
                        "bundle risk policy does not match configured risk profile"
                    )
                for key, value in overrides.items():
                    setattr(config, key, value)
                config.execution_profile_id = str(
                    (bundle.get("execution_profile") or {}).get("profile_id")
                )
        else:
            # Validate every active registry entry before constructing the
            # bot.  A four-sleeve preflight based only on constants is a
            # false positive when the registry or bundle lineage changes.
            registry_payload = json.loads(
                Path(config.research_paper_registry_path).read_text(encoding="utf-8")
            )
            candidates = registry_payload.get("candidates", []) if isinstance(registry_payload, dict) else []
            empty_reset = (
                isinstance(registry_payload, dict)
                and registry_payload.get("registry_status") == "RESEARCH_RESTART_EMPTY"
                and int(registry_payload.get("active_candidate_count", 0) or 0) == 0
                and not candidates
            )
            if empty_reset:
                logger.warning("Shadow registry is intentionally empty; starting paused no-op runtime")
            else:
                validate_shadow_registry(config.research_paper_registry_path)


    mode_str = "LIVE" if not config.dry_run else "DRY-RUN"
    logger.info(f"")
    logger.info(f"{'=' * 50}")
    logger.info(
        f"  BOT v5 | {mode_str} | Leverage: {config.leverage}x | Risk: {config.risk_per_trade * 100:.2f}%"
    )
    logger.info(
        f"  Strategy: {config.strategy_mode}"
    )
    logger.info(f"{'=' * 50}")
    logger.info(f"")

    if not config.dry_run:
        logger.warning("LIVE TRADING — REAL MONEY AT RISK")

    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")
    telegram_enabled = telegram_enabled_for_runtime(
        config, telegram_token, telegram_chat_id
    )

    bot = LiveTradingBot(
        api_key=os.getenv("BINANCE_API_KEY"),
        api_secret=os.getenv("BINANCE_API_SECRET"),
        telegram_token=telegram_token if telegram_enabled else None,
        telegram_chat_id=telegram_chat_id if telegram_enabled else None,
        config=config,
    )

    # Graceful shutdown. Keep a handle to the cleanup task so asyncio.run()
    # cannot cancel it silently when the main bot task exits after SIGINT/SIGTERM.
    loop = asyncio.get_event_loop()
    main_task = asyncio.current_task()
    shutdown_task: asyncio.Task | None = None
    _shutdown_triggered = False
    shutdown_timeout = float(
        getattr(config, "shutdown_timeout_seconds", 45.0) or 45.0
    )

    def signal_handler(signum, frame):
        nonlocal _shutdown_triggered, shutdown_task
        if _shutdown_triggered:
            return  # Avoid double-shutdown
        _shutdown_triggered = True
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        # Signal handlers run on the event-loop thread. Mark the loop stopped
        # and request cancellation immediately; queuing both actions can leave
        # a CPU-heavy candle/feature cycle running for an unbounded time before
        # the cleanup callback gets a chance to execute.
        bot.running = False
        if main_task is not None and not main_task.done():
            main_task.cancel()

        def schedule_shutdown() -> None:
            nonlocal shutdown_task
            # Wake the main loop immediately even if it is waiting for a
            # candle event or a slow REST call. Cleanup itself is awaited in
            # the finally block below.
            shutdown_task = asyncio.create_task(bot.stop(), name="bot-shutdown")

        # The handler runs on this same event-loop thread. Creating the task
        # directly avoids leaving the only cleanup task behind a callback that
        # cannot run until a CPU-heavy candle cycle yields.
        schedule_shutdown()

    signal.signal(signal.SIGINT, signal_handler)
    try:
        signal.signal(signal.SIGTERM, signal_handler)
    except (OSError, AttributeError):
        pass  # SIGTERM not available on Windows

    startup_error: str | None = None
    try:
        await bot.start()
    except asyncio.CancelledError:
        # SIGINT/SIGTERM cancels the main task to interrupt a pending candle
        # wait or REST call. The shutdown task is awaited in finally; once it
        # completes, this cancellation is an expected clean exit.
        if not _shutdown_triggered:
            raise
        logger.info("Main task cancelled after shutdown signal")
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
        startup_error = str(e)
        try:
            if getattr(bot, "telegram", None) is not None:
                bot._notify(
                    "<b>SHADOW STARTUP FAILED</b>\n"
                    f"{startup_error}\n"
                    "No paper signals are being processed.",
                    critical=True,
                )
        except Exception as notify_error:
            logger.error("Could not send startup-failure notification: %s", notify_error)
        raise
    finally:
        if shutdown_task is not None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(shutdown_task), timeout=shutdown_timeout
                )
            except asyncio.TimeoutError:
                logger.error(
                    "Bot shutdown exceeded %.1fs; process will exit fail-closed",
                    shutdown_timeout,
                )
            except asyncio.CancelledError:
                raise
            except Exception as stop_error:
                logger.error("Bot cleanup failed after signal: %s", stop_error)
        else:
            try:
                await asyncio.wait_for(bot.stop(), timeout=shutdown_timeout)
            except Exception as stop_error:
                # Startup failures must still leave a fresh, truthful
                # heartbeat.  A cleanup exception (for example an exchange
                # close/ledger issue) must not skip the startup-error write and
                # leave the dashboard reading an hours-old worker state.
                logger.error("Bot cleanup failed after startup error: %s", stop_error)
                if not startup_error:
                    startup_error = f"cleanup_failed: {stop_error}"
        if startup_error:
            try:
                # Do not leave the previous heartbeat claiming that a worker
                # is running after a startup/network failure (for example
                # Binance exchangeInfo being unavailable).
                heartbeat_file = getattr(bot, "heartbeat_file", None)
                if heartbeat_file is not None:
                    heartbeat = load_json_recover(heartbeat_file, {}) or {}
                    heartbeat.update(
                    {
                        "status": "startup_error",
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                        "pid": os.getpid(),
                        "error": startup_error,
                    }
                )
                heartbeat.pop("stop_reason", None)
                atomic_json_write(heartbeat_file, heartbeat)
            except Exception as heartbeat_error:
                logger.error("Could not persist startup-error heartbeat: %s", heartbeat_error)


if __name__ == "__main__":
    asyncio.run(main())
