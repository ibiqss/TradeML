# -*- coding: utf-8 -*-
"""Strategy factory primitives for 1h research-only strategy design."""

from analysis.strategy_factory.blueprint import (  # noqa: F401
    REQUIRED_BLUEPRINT_FIELDS,
    STANDARD_VALIDATION_GATES,
    BlueprintValidation,
    evaluate_validation_gates,
    load_blueprint,
    load_blueprints,
    validate_blueprint,
)
from analysis.strategy_factory.mechanism import (  # noqa: F401
    BLOCKED_NO_MECHANISM_REVIEW,
    REQUIRED_MECHANISM_FIELDS,
    MechanismDiagnosticsResult,
    MechanismReviewResult,
    MechanismSpec,
    NextAction,
    load_mechanisms,
    validate_mechanism,
)
from analysis.strategy_factory.alpha_contracts import (  # noqa: F401
    Action,
    Side,
    SignalDecision,
    StrategyContext,
)
from analysis.strategy_factory.alpha_allocator import (  # noqa: F401
    AllocationResult,
    AllocatorConfig,
    allocate_decisions,
    validate_leverage_plan,
)
from analysis.strategy_factory.alpha_families import (  # noqa: F401
    DEFAULT_ALPHA_FAMILIES,
    evaluate_all_families,
)
from analysis.strategy_factory.context_contracts import (  # noqa: F401
    CONTEXT_CONTRACTS,
    ContextBlock,
    MechanismContextContract,
    get_context_contract,
)
from analysis.strategy_factory.research_window import (  # noqa: F401
    PRIMARY_LOOKBACK_DAYS,
    resolve_research_window,
)
from analysis.strategy_factory.discovery_contracts import (  # noqa: F401
    DISCOVERY_SCHEMA_VERSION,
    DiscoveryState,
    DiscoveryValidation,
    build_discovery_manifest,
    proposal_content_hash,
    proposal_signature,
    transition_proposal,
    validate_discovery_proposal,
    validate_quarantine_path,
    validate_state_transition,
    verify_evidence_reference,
    write_discovery_manifest,
)
from analysis.strategy_factory.discovery_controller import (  # noqa: F401
    CampaignSpec,
    ProposalIntakeResult,
    intake_proposal,
    run_proposal_only_campaign,
)
from analysis.strategy_factory.discovery.proposal_builder import (  # noqa: F401
    MechanismIdea,
    build_discovery_proposal,
    write_discovery_proposal,
)
from analysis.strategy_factory.risk_contract import (  # noqa: F401
    DEFAULT_RISK_PROFILE_ID,
    DEFAULT_RISK_PROFILE_PATH,
    load_risk_profile,
    risk_profile_config,
    validate_risk_profile,
)
