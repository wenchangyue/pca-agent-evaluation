"""Command-line entry point for the development runtime."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pca_research_agent.analysis.lifelines_verifier import (
    LifelinesCoxVerifierWorkflow,
)
from pca_research_agent.analysis.lifelines_verifier_v1_1 import (
    LifelinesCoxVerifierWorkflowV1_1,
)
from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.analysis.reporting import AnalysisReportService
from pca_research_agent.analysis.review import AnalysisReviewService
from pca_research_agent.coordinator import (
    ActionOwner,
    ControlAction,
    ResearchTaskControlStoreError,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.coordinator.task_completion_actions import (
    HISTORICAL_COORDINATOR_CONTRACT_VERSION,
    M5_F2_MODEL_ACTIONS,
    M5_F4_MODEL_ACTIONS,
    M5_TASK_COMPLETION_ACTIONS,
    SUPPORTED_COORDINATOR_CONTRACT_VERSIONS,
    task_completion_action_owner,
)
from pca_research_agent.decomposition.intent import StructuredResearchIntentExtractor
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.dispatcher.models import (
    ConversationContext,
    DispatchRequest,
    DispatchStatus,
    InputMode,
)
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.host_bridge import (
    CodexHostBridge,
    E2nHostBridgeError,
    E2oHostBridgeError,
    E2pHostBridgeError,
    FocusedPlanHostBridgeError,
    TaskCompletionStateHostBridgeError,
)
from pca_research_agent.host_setup import DEFAULT_RUNS_ROOT, doctor, setup
from pca_research_agent.planning.executor import (
    AnalysisPlanExecutionError,
    AnalysisPlanExecutor,
)
from pca_research_agent.planning.models import ReplanTrigger, ResearchPlanGraph
from pca_research_agent.planning.replanner import (
    ReplanRequest,
    ResearchPlanReplanner,
)
from pca_research_agent.providers import (
    OpenAIProviderCallError,
    OpenAIProviderConfig,
    OpenAIProviderConfigurationError,
    OpenAIResearchIntentClient,
)
from pca_research_agent.task_completion.terminal import (
    ResearchTaskTerminalDecisionError,
    ResearchTaskTerminalDecisionWorkflow,
)
from pca_research_agent.updates.lifelines_profile import (
    LifelinesCoxCrosscheckProfile,
    LifelinesCoxCrosscheckProfileV2,
)
from pca_research_agent.updates.models import (
    ArtifactReference,
    HumanDecision,
    UpdateKind,
)
from pca_research_agent.updates.promotion_v1_1 import (
    CapabilityPromotionAuditServiceV1_1,
)
from pca_research_agent.updates.service import (
    CandidateBuilder,
    CandidateReviewService,
    ControlledUpdateEvaluator,
    PromotionDecisionService,
)
from pca_research_agent.updates.store import CandidateUpdateStore


class CliInputError(ValueError):
    """Raised when a CLI JSON file cannot supply the required input object."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pca-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    setup_parser = subparsers.add_parser("setup", help="Register the MCP server with Claude Code or Codex.")
    setup_parser.add_argument("--host", choices=("auto", "claude", "codex", "json"), default="auto",
                              help="auto: every host found; json: print a configuration block for other MCP clients.")
    setup_parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT,
                              help="Folder for analysis reports (default: %(default)s).")
    setup_parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
    subparsers.add_parser("doctor", help="Check the server, bundled datasets, R packages and host registration.")

    research_parser = subparsers.add_parser("research", help="Prepare an offline research boundary.")
    research_parser.add_argument("text")
    research_parser.add_argument("--answers-file", type=Path)
    research_parser.add_argument("--hgnc-snapshot", type=Path)
    research_parser.add_argument("--hgnc-sha256")
    research_parser.add_argument("--cost-ceiling-usd", type=float, default=0.0)
    research_parser.add_argument("--max-attempts", type=int, default=2)
    research_parser.add_argument("--output-dir", type=Path)
    research_parser.add_argument("--model-envelope-file", type=Path)
    research_parser.add_argument("--production-profile", action="store_true",
                                 help="Prepare the pinned production envelope offline; not permission to execute.")
    research_parser.add_argument("--subscription-profile", action="store_true",
                                 help="Prepare a Codex ChatGPT subscription-only envelope; never API fallback.")
    research_parser.add_argument("--execute-confirmed", action="store_true",
                                 help="Execute only after this command records the exact boundary confirmation.")
    research_parser.add_argument("--confirmation-packet", type=Path)
    research_parser.add_argument("--recorded-preparation", type=Path,
                                 help="Replay settled semantic preparation; requires --runs-root.")
    research_parser.add_argument("--scoped-review", action="store_true",
                                 help="Opt into v1.4 authority-aware review with recorded preparation and subscription.")
    research_parser.add_argument("--qualitative-sources", action="store_true",
                                 help="Draft v1.6 qualitative source-classification policy; requires --scoped-review. Never upgrades a saved boundary.")
    research_parser.add_argument("--confirm-sha256")
    research_parser.add_argument("--researcher-id")
    research_parser.add_argument("--runs-root", type=Path)

    semantic = subparsers.add_parser("prepare-semantic-research",
                                    help="Prepare a bounded subscription request; execution is opt-in.")
    semantic.add_argument("text")
    semantic.add_argument("--answers-file", type=Path)
    semantic.add_argument("--action-aware", action="store_true",
                          help="Prepare an explicit three-stage action/intent/graph envelope")
    semantic.add_argument("--preparation-profile", choices=["clinical_abstract_context_v1",
                                                          "clinical_abstract_applicability_v2",
                                                          "clinical_abstract_applicability_v3",
                                                          "clinical_abstract_neutral_v4"])
    semantic.add_argument("--hgnc-snapshot", type=Path, required=True)
    semantic.add_argument("--hgnc-sha256", required=True)
    semantic.add_argument("--cost-ceiling-usd", type=float, default=0.0)
    semantic.add_argument("--output-dir", type=Path)
    semantic.add_argument("--request-packet", type=Path)
    semantic.add_argument("--confirm-sha256")
    semantic.add_argument("--operator-id")
    semantic.add_argument("--runs-root", type=Path)
    semantic.add_argument("--execute", action="store_true")

    resume_research = subparsers.add_parser("resume-confirmed-research",
                                           help="Check or resume an already confirmed native task.")
    resume_research.add_argument("--task-id", required=True)
    resume_research.add_argument("--runs-root", type=Path, required=True)
    resume_research.add_argument("--execute", action="store_true",
                                 help="Allow execution within the already confirmed task boundary.")

    review_inspection = subparsers.add_parser(
        "inspect-question-review",
        help="Read the recorded question review without model calls, recovery or approval.",
    )
    review_inspection.add_argument("--task-id", required=True)
    review_inspection.add_argument("--runs-root", type=Path, default=Path("runs"))

    abstract_preview = subparsers.add_parser(
        "preview-abstract-report",
        help="Read a source-verified abstract report preview; no approval or completion is recorded.",
    )
    abstract_preview.add_argument("--task-id", required=True)
    abstract_preview.add_argument("--plan-id", required=True)
    abstract_preview.add_argument("--runs-root", type=Path, default=Path("runs"))
    abstract_preview.add_argument("--format", choices=("markdown", "json"), default="markdown")

    abstract_final = subparsers.add_parser(
        "prepare-abstract-final-review",
        help="Prepare the exact source-bound packet for the final researcher decision; no decision is made.",
    )
    abstract_final.add_argument("--task-id", required=True)
    abstract_final.add_argument("--report-workflow-id", required=True)
    abstract_final.add_argument("--runs-root", type=Path, default=Path("runs"))
    abstract_decide = subparsers.add_parser(
        "decide-abstract-report",
        help="Record an explicit researcher partial/cancel/replan decision; never mark full completion.",
    )
    abstract_decide.add_argument("--task-id", required=True)
    abstract_decide.add_argument("--workflow-id", required=True)
    abstract_decide.add_argument("--decision-file", required=True, type=Path)
    abstract_decide.add_argument("--runs-root", type=Path, default=Path("runs"))

    dispatch_parser = subparsers.add_parser(
        "dispatch",
        help="Classify one input and return the next runtime route.",
    )
    dispatch_parser.add_argument("text", help="Raw user input.")
    dispatch_parser.add_argument(
        "--input-mode",
        choices=[item.value for item in InputMode],
        default=InputMode.TEXT.value,
    )
    dispatch_parser.add_argument(
        "--context",
        choices=[item.value for item in ConversationContext],
        default=ConversationContext.RESEARCH_SESSION.value,
    )
    dispatch_parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact JSON instead of indented JSON.",
    )

    start_task_parser = subparsers.add_parser(
        "start-research-task",
        help="Start one immutable task-level research session.",
    )
    start_task_parser.add_argument("--task-id", required=True)
    start_task_parser.add_argument("--text", required=True)
    start_task_parser.add_argument(
        "--input-mode",
        choices=[item.value for item in InputMode],
        default=InputMode.TEXT.value,
    )
    start_task_parser.add_argument(
        "--context",
        choices=[item.value for item in ConversationContext],
        default=ConversationContext.RESEARCH_SESSION.value,
    )
    start_task_parser.add_argument(
        "--coordinator-contract-version",
        choices=tuple(sorted(SUPPORTED_COORDINATOR_CONTRACT_VERSIONS)),
        default=HISTORICAL_COORDINATOR_CONTRACT_VERSION,
        help="Opt into the versioned coordinator contract for this immutable task.",
    )
    start_task_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    start_task_parser.add_argument("--registry-path", type=Path, default=None)
    start_task_parser.add_argument("--compact", action="store_true")

    task_state_parser = subparsers.add_parser(
        "research-task-state",
        help="Inspect one verified task route without mutation.",
    )
    task_state_parser.add_argument("--task-id", required=True)
    task_state_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    task_state_parser.add_argument("--registry-path", type=Path, default=None)
    task_state_parser.add_argument("--compact", action="store_true")

    advance_task_parser = subparsers.add_parser(
        "advance-research-task",
        help="Perform or recover exactly one authorized coordinator action.",
    )
    advance_task_parser.add_argument("--task-id", required=True)
    advance_task_parser.add_argument(
        "--expected-control-revision",
        type=int,
        required=True,
    )
    advance_task_parser.add_argument(
        "--action",
        choices=tuple(item.value for item in ControlAction),
        required=True,
    )
    advance_task_parser.add_argument("--researcher-decision-file", type=Path)
    advance_task_parser.add_argument("--operator-reason")
    advance_task_parser.add_argument("--retry-decision-file", type=Path)
    advance_task_parser.add_argument("--review-payload-file", type=Path)
    advance_task_parser.add_argument("--expected-action-key-sha256")
    advance_task_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    advance_task_parser.add_argument("--registry-path", type=Path, default=None)
    advance_task_parser.add_argument("--openai-model", default="gpt-5.6-sol")
    advance_task_parser.add_argument(
        "--openai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="medium",
    )
    advance_task_parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=120.0,
    )
    advance_task_parser.add_argument("--openai-max-retries", type=int, default=2)
    advance_task_parser.add_argument(
        "--openai-max-output-tokens",
        type=int,
        default=8192,
    )
    advance_task_parser.add_argument("--compact", action="store_true")

    decompose_parser = subparsers.add_parser(
        "decompose",
        help="Convert one research input into a candidate ResearchQuestionGraph.",
    )
    decompose_parser.add_argument("text", help="Raw user input.")
    decompose_parser.add_argument(
        "--input-mode",
        choices=[item.value for item in InputMode],
        default=InputMode.TEXT.value,
    )
    decompose_parser.add_argument(
        "--context",
        choices=[item.value for item in ConversationContext],
        default=ConversationContext.RESEARCH_SESSION.value,
    )
    decompose_parser.add_argument(
        "--registry-path",
        type=Path,
        default=None,
        help="Optional path to the research-playbook registry.",
    )
    decompose_parser.add_argument(
        "--provider",
        choices=("heuristic", "openai"),
        default="heuristic",
        help="Intent interpreter. OpenAI is explicit opt-in and persists a provider receipt.",
    )
    decompose_parser.add_argument(
        "--task-id",
        help="Required with --provider openai; used only for provider-call provenance.",
    )
    decompose_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Local root for immutable provider-call artifacts.",
    )
    decompose_parser.add_argument(
        "--openai-model",
        default="gpt-5.6-sol",
        help="Explicit OpenAI model ID for provider mode.",
    )
    decompose_parser.add_argument(
        "--openai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="medium",
    )
    decompose_parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=120.0,
    )
    decompose_parser.add_argument(
        "--openai-max-retries",
        type=int,
        default=2,
    )
    decompose_parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact JSON instead of indented JSON.",
    )

    orchestration_parser = subparsers.add_parser(
        "run-openai-decomposition",
        help=(
            "Run or resume the bounded OpenAI Intent, QuestionGraph, and ScientificReview chain."
        ),
    )
    orchestration_parser.add_argument("--task-id", required=True)
    orchestration_parser.add_argument("--text", required=True)
    orchestration_parser.add_argument(
        "--attempt-label",
        default="attempt-1",
        help=(
            "Stable idempotency label. Resume also requires identical text, mode, "
            "context, model, reasoning, and Registry; any change starts a new paid "
            "attempt identity."
        ),
    )
    orchestration_parser.add_argument(
        "--input-mode",
        choices=[item.value for item in InputMode],
        default=InputMode.TEXT.value,
    )
    orchestration_parser.add_argument(
        "--context",
        choices=[item.value for item in ConversationContext],
        default=ConversationContext.RESEARCH_SESSION.value,
    )
    orchestration_parser.add_argument("--registry-path", type=Path, default=None)
    orchestration_parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    orchestration_parser.add_argument("--openai-model", default="gpt-5.6-sol")
    orchestration_parser.add_argument(
        "--openai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="medium",
    )
    orchestration_parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=120.0,
    )
    orchestration_parser.add_argument("--openai-max-retries", type=int, default=2)
    orchestration_parser.add_argument("--compact", action="store_true")

    planning_orchestration_parser = subparsers.add_parser(
        "run-openai-research-planning",
        help=(
            "Run or resume bounded OpenAI decomposition, focused selection, and "
            "independent focused review; stop before researcher decision."
        ),
    )
    planning_orchestration_parser.add_argument("--task-id", required=True)
    planning_orchestration_parser.add_argument("--text", required=True)
    planning_orchestration_parser.add_argument(
        "--attempt-label",
        default="attempt-1",
        help=(
            "Stable attempt label for the three decomposition calls. Keep this "
            "unchanged for same-configuration resume."
        ),
    )
    planning_orchestration_parser.add_argument(
        "--focused-plan-attempt-label",
        default=None,
        help=(
            "Optional separate label for focused selection and review; defaults to "
            "--attempt-label. For a focused-only retry that changes Provider "
            "configuration, also pass --decomposition-bundle-id."
        ),
    )
    planning_orchestration_parser.add_argument(
        "--decomposition-bundle-id",
        default=None,
        help=(
            "Optional verified decomposition bundle to reuse. Supplying it skips "
            "all three decomposition Provider calls and permits a focused-only "
            "retry with a different model or reasoning effort."
        ),
    )
    planning_orchestration_parser.add_argument(
        "--input-mode",
        choices=[item.value for item in InputMode],
        default=InputMode.TEXT.value,
    )
    planning_orchestration_parser.add_argument(
        "--context",
        choices=[item.value for item in ConversationContext],
        default=ConversationContext.RESEARCH_SESSION.value,
    )
    planning_orchestration_parser.add_argument(
        "--registry-path",
        type=Path,
        default=None,
    )
    planning_orchestration_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    planning_orchestration_parser.add_argument(
        "--openai-model",
        default="gpt-5.6-sol",
    )
    planning_orchestration_parser.add_argument(
        "--openai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="medium",
    )
    planning_orchestration_parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=120.0,
    )
    planning_orchestration_parser.add_argument(
        "--openai-max-retries",
        type=int,
        default=2,
    )
    planning_orchestration_parser.add_argument("--compact", action="store_true")

    question_graph_parser = subparsers.add_parser(
        "compose-question-graph",
        help="Run one explicit OpenAI selection over legal playbook question nodes.",
    )
    question_graph_parser.add_argument("--task-id", required=True)
    question_graph_parser.add_argument("--text", required=True)
    question_graph_parser.add_argument("--intent-file", type=Path, required=True)
    question_graph_parser.add_argument(
        "--input-mode",
        choices=[item.value for item in InputMode],
        default=InputMode.TEXT.value,
    )
    question_graph_parser.add_argument(
        "--context",
        choices=[item.value for item in ConversationContext],
        default=ConversationContext.RESEARCH_SESSION.value,
    )
    question_graph_parser.add_argument("--registry-path", type=Path, default=None)
    question_graph_parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    question_graph_parser.add_argument("--openai-model", default="gpt-5.6-sol")
    question_graph_parser.add_argument(
        "--openai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="medium",
    )
    question_graph_parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=120.0,
    )
    question_graph_parser.add_argument("--openai-max-retries", type=int, default=2)
    question_graph_parser.add_argument("--compact", action="store_true")

    review_parser = subparsers.add_parser(
        "review-scientific",
        help="Run one explicit OpenAI review of an exact candidate question graph.",
    )
    review_parser.add_argument("--task-id", required=True)
    review_parser.add_argument("--text", required=True)
    review_parser.add_argument("--intent-file", type=Path, required=True)
    review_parser.add_argument(
        "--selected-nodes-file",
        type=Path,
        required=True,
    )
    review_parser.add_argument(
        "--input-mode",
        choices=[item.value for item in InputMode],
        default=InputMode.TEXT.value,
    )
    review_parser.add_argument(
        "--context",
        choices=[item.value for item in ConversationContext],
        default=ConversationContext.RESEARCH_SESSION.value,
    )
    review_parser.add_argument("--registry-path", type=Path, default=None)
    review_parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    review_parser.add_argument("--openai-model", default="gpt-5.6-sol")
    review_parser.add_argument(
        "--openai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="medium",
    )
    review_parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=120.0,
    )
    review_parser.add_argument("--openai-max-retries", type=int, default=2)
    review_parser.add_argument("--compact", action="store_true")

    analysis_parser = subparsers.add_parser(
        "run-analysis",
        help="Run one registered, deterministic analysis workflow.",
    )
    workflow_names = AnalysisWorkflowRegistry().cli_names()
    analysis_parser.add_argument(
        "workflow",
        choices=workflow_names,
        help="Registered workflow name.",
    )
    analysis_parser.add_argument("--task-id", required=True)
    analysis_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Local root for immutable task artifacts.",
    )
    analysis_parser.add_argument(
        "--engineering-only",
        action="store_true",
        help=(
            "Acknowledge that this low-level command is not a product entry, "
            "has no DatasetPassport verification, and cannot support a "
            "scientific claim."
        ),
    )
    analysis_parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact JSON instead of indented JSON.",
    )

    optional_verifier_parser = subparsers.add_parser(
        "run-optional-cox-verifier",
        help=(
            "Cross-check one approved TP53-PFS R analysis with the pinned "
            "on-demand lifelines verifier."
        ),
    )
    optional_verifier_parser.add_argument("--task-id", required=True)
    optional_verifier_parser.add_argument("--analysis-id", required=True)
    optional_verifier_parser.add_argument(
        "--capability-version",
        choices=("0.1.0", "0.1.1"),
        default="0.1.1",
        help="Verifier version; defaults to the hardened 0.1.1 runtime.",
    )
    optional_verifier_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Local root containing the approved primary analysis.",
    )
    optional_verifier_parser.add_argument(
        "--engineering-only",
        action="store_true",
        help=(
            "Acknowledge that this low-level verifier command is an "
            "engineering/ops surface, not a supported product entry."
        ),
    )
    optional_verifier_parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact JSON instead of indented JSON.",
    )

    plan_parser = subparsers.add_parser(
        "run-plan",
        help="Run one READY WorkNode from an immutable ResearchPlanGraph.",
    )
    plan_parser.add_argument("--task-id", required=True)
    plan_parser.add_argument("--plan-id", required=True)
    plan_parser.add_argument("--work-node-id", required=True)
    plan_parser.add_argument(
        "--delivery-scope-contract-id",
        help=(
            "Bind a root-plan execution to one exact approved delivery-scope "
            "contract; plan v3 derives this automatically."
        ),
    )
    plan_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Local root containing the immutable ResearchPlanGraph.",
    )
    plan_parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact JSON instead of indented JSON.",
    )

    plan_state_parser = subparsers.add_parser(
        "plan-state",
        help="Derive dependency-aware WorkNode state from the plan event chain.",
    )
    plan_state_parser.add_argument("--task-id", required=True)
    plan_state_parser.add_argument("--plan-id", required=True)
    plan_state_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Local root containing the immutable ResearchPlanGraph.",
    )
    plan_state_parser.add_argument("--compact", action="store_true")

    plan_sync_parser = subparsers.add_parser(
        "sync-plan-review",
        help="Attach one finalized analysis review to its originating WorkNode.",
    )
    plan_sync_parser.add_argument("--task-id", required=True)
    plan_sync_parser.add_argument("--analysis-id", required=True)
    plan_sync_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Local root containing the plan and finalized analysis.",
    )
    plan_sync_parser.add_argument("--compact", action="store_true")

    plan_recovery_parser = subparsers.add_parser(
        "recover-plan-attempt",
        help="Mark one abandoned RUNNING attempt failed so the WorkNode can retry.",
    )
    plan_recovery_parser.add_argument("--task-id", required=True)
    plan_recovery_parser.add_argument("--plan-id", required=True)
    plan_recovery_parser.add_argument("--work-node-id", required=True)
    plan_recovery_parser.add_argument("--reason", required=True)
    plan_recovery_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Local root containing the plan execution event chain.",
    )
    plan_recovery_parser.add_argument("--compact", action="store_true")

    replan_parser = subparsers.add_parser(
        "revise-plan",
        help="Create one immutable child version from a candidate ResearchPlanGraph.",
    )
    replan_parser.add_argument("--task-id", required=True)
    replan_parser.add_argument("--source-plan-id", required=True)
    replan_parser.add_argument("--candidate-plan", type=Path, required=True)
    replan_parser.add_argument(
        "--trigger",
        choices=[item.value for item in ReplanTrigger],
        required=True,
    )
    replan_parser.add_argument("--reason", required=True)
    replan_parser.add_argument("--requested-by", required=True)
    replan_parser.add_argument("--source-work-node-id")
    replan_parser.add_argument(
        "--delivery-scope-contract-id",
        help=(
            "Create plan v3 under this exact approved delivery-scope contract "
            "and inherit only eligible completions."
        ),
    )
    replan_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Local root containing the source ResearchPlanGraph.",
    )
    replan_parser.add_argument("--compact", action="store_true")

    review_parser = subparsers.add_parser(
        "finalize-analysis-review",
        help="Validate and persist a separate scientific analysis review.",
    )
    review_parser.add_argument("--task-id", required=True)
    review_parser.add_argument("--analysis-id", required=True)
    review_parser.add_argument("--review-file", type=Path, required=True)
    review_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Local root containing the analysis bundle.",
    )
    review_parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact JSON instead of indented JSON.",
    )

    report_parser = subparsers.add_parser(
        "build-analysis-report",
        help="Build a deterministic report from an approved analysis.",
    )
    report_parser.add_argument("--task-id", required=True)
    report_parser.add_argument("--analysis-id", required=True)
    report_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="Local root containing the approved analysis bundle.",
    )
    report_parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact JSON instead of indented JSON.",
    )

    propose_update_parser = subparsers.add_parser(
        "propose-capability-update",
        help="Persist one human-triggered candidate without changing the Registry.",
    )
    propose_update_parser.add_argument("--task-id", required=True)
    propose_update_parser.add_argument("--request-file", type=Path, required=True)
    propose_update_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    propose_update_parser.add_argument("--compact", action="store_true")

    evaluate_update_parser = subparsers.add_parser(
        "evaluate-capability-update",
        help="Evaluate one candidate with an allow-listed isolated verifier profile.",
    )
    evaluate_update_parser.add_argument("--task-id", required=True)
    evaluate_update_parser.add_argument("--candidate-id", required=True)
    evaluate_update_parser.add_argument("--hidden-input", type=Path, required=True)
    evaluate_update_parser.add_argument("--hidden-reference", type=Path, required=True)
    evaluate_update_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    evaluate_update_parser.add_argument("--compact", action="store_true")

    review_update_parser = subparsers.add_parser(
        "prepare-capability-update-review",
        help="Build a read-only candidate-versus-production review packet.",
    )
    review_update_parser.add_argument("--task-id", required=True)
    review_update_parser.add_argument("--candidate-id", required=True)
    review_update_parser.add_argument("--attempt-id", required=True)
    review_update_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    review_update_parser.add_argument("--compact", action="store_true")

    decide_update_parser = subparsers.add_parser(
        "record-capability-update-decision",
        help="Record a human approval or rejection without modifying the Registry.",
    )
    decide_update_parser.add_argument("--task-id", required=True)
    decide_update_parser.add_argument("--candidate-id", required=True)
    decide_update_parser.add_argument("--attempt-id", required=True)
    decide_update_parser.add_argument("--review-id", required=True)
    decide_update_parser.add_argument("--decision-file", type=Path, required=True)
    decide_update_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    decide_update_parser.add_argument("--compact", action="store_true")

    promote_update_parser = subparsers.add_parser(
        "finalize-capability-promotion",
        help=(
            "Audit an approved optional Capability Registry change and persist "
            "a completion manifest."
        ),
    )
    promote_update_parser.add_argument("--task-id", required=True)
    promote_update_parser.add_argument("--candidate-id", required=True)
    promote_update_parser.add_argument("--attempt-id", required=True)
    promote_update_parser.add_argument("--review-id", required=True)
    promote_update_parser.add_argument("--verification-task-id", required=True)
    promote_update_parser.add_argument("--analysis-id", required=True)
    promote_update_parser.add_argument("--verification-id", required=True)
    promote_update_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    promote_update_parser.add_argument("--compact", action="store_true")

    persist_decomposition_parser = subparsers.add_parser(
        "persist-task-decomposition",
        help="Freeze one approved Intent, QuestionGraph and review bundle for E2n.",
    )
    persist_decomposition_parser.add_argument("--task-id", required=True)
    persist_decomposition_parser.add_argument("--text", required=True)
    persist_decomposition_parser.add_argument("--intent-file", type=Path, required=True)
    persist_decomposition_parser.add_argument(
        "--selected-nodes-file",
        type=Path,
        required=True,
    )
    persist_decomposition_parser.add_argument(
        "--scientific-review-file",
        type=Path,
        required=True,
    )
    persist_decomposition_parser.add_argument(
        "--research-intent-provider-call-id",
        help=(
            "Optional exact provider call ID to bind to the ResearchIntent; "
            "the persisted receipt and its request/outcome are deeply verified."
        ),
    )
    persist_decomposition_parser.add_argument(
        "--scientific-review-provider-call-id",
        help=(
            "Optional exact provider call ID to bind to the ScientificReview; "
            "the persisted request, output and receipt are deeply verified."
        ),
    )
    persist_decomposition_parser.add_argument(
        "--question-graph-provider-call-id",
        help=(
            "Optional exact provider call ID to bind to the QuestionGraph; "
            "the candidate set, selection, dependency closure and receipt are verified."
        ),
    )
    persist_decomposition_parser.add_argument(
        "--input-mode",
        choices=[item.value for item in InputMode],
        default=InputMode.TEXT.value,
    )
    persist_decomposition_parser.add_argument(
        "--context",
        choices=[item.value for item in ConversationContext],
        default=ConversationContext.RESEARCH_SESSION.value,
    )
    persist_decomposition_parser.add_argument(
        "--registry-path",
        type=Path,
        default=None,
        help="Optional path to the exact research-playbook registry used for review.",
    )
    persist_decomposition_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help=(
            "Optional E2n runs root; it must contain the matching persisted root plan. "
            "Defaults to PCA_RUNS_ROOT or ./runs."
        ),
    )
    persist_decomposition_parser.add_argument("--compact", action="store_true")

    propose_focus_parser = subparsers.add_parser(
        "propose-focused-plan",
        help="Build one exact focused candidate and independent review packet.",
    )
    propose_focus_parser.add_argument("--task-id", required=True)
    propose_focus_parser.add_argument("--decomposition-bundle-id", required=True)
    propose_focus_parser.add_argument("--selections-file", type=Path, required=True)
    propose_focus_parser.add_argument("--proposed-by", required=True)
    propose_focus_parser.add_argument("--proposal-reason", required=True)
    propose_focus_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional focused/E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    propose_focus_parser.add_argument("--compact", action="store_true")

    propose_openai_focus_parser = subparsers.add_parser(
        "propose-openai-focused-plan",
        help=(
            "Select and persist one limited focus with a tool-free OpenAI call; "
            "independent scientific review remains required."
        ),
    )
    propose_openai_focus_parser.add_argument("--task-id", required=True)
    propose_openai_focus_parser.add_argument(
        "--decomposition-bundle-id",
        required=True,
    )
    propose_openai_focus_parser.add_argument(
        "--openai-model",
        default="gpt-5.6-sol",
    )
    propose_openai_focus_parser.add_argument(
        "--openai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="medium",
    )
    propose_openai_focus_parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=120.0,
    )
    propose_openai_focus_parser.add_argument(
        "--openai-max-retries",
        type=int,
        default=2,
    )
    propose_openai_focus_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional focused/E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    propose_openai_focus_parser.add_argument("--compact", action="store_true")

    review_openai_focus_parser = subparsers.add_parser(
        "review-openai-focused-plan",
        help=(
            "Run one non-recoverable OpenAI review over a persisted focused "
            "candidate; prefer run-openai-focused-plan when retry safety matters."
        ),
    )
    review_openai_focus_parser.add_argument("--task-id", required=True)
    review_openai_focus_parser.add_argument(
        "--focused-plan-candidate-id",
        required=True,
    )
    review_openai_focus_parser.add_argument(
        "--openai-model",
        default="gpt-5.6-sol",
    )
    review_openai_focus_parser.add_argument(
        "--openai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="medium",
    )
    review_openai_focus_parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=120.0,
    )
    review_openai_focus_parser.add_argument(
        "--openai-max-retries",
        type=int,
        default=2,
    )
    review_openai_focus_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional focused/E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    review_openai_focus_parser.add_argument("--compact", action="store_true")

    focused_orchestration_parser = subparsers.add_parser(
        "run-openai-focused-plan",
        help=("Run or resume the bounded OpenAI focused selection and independent review chain."),
    )
    focused_orchestration_parser.add_argument("--task-id", required=True)
    focused_orchestration_parser.add_argument(
        "--decomposition-bundle-id",
        required=True,
    )
    focused_orchestration_parser.add_argument(
        "--attempt-label",
        default="attempt-1",
    )
    focused_orchestration_parser.add_argument(
        "--openai-model",
        default="gpt-5.6-sol",
    )
    focused_orchestration_parser.add_argument(
        "--openai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="medium",
    )
    focused_orchestration_parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=120.0,
    )
    focused_orchestration_parser.add_argument(
        "--openai-max-retries",
        type=int,
        default=2,
    )
    focused_orchestration_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional focused/E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    focused_orchestration_parser.add_argument("--compact", action="store_true")

    replan_recommendation_parser = subparsers.add_parser(
        "recommend-openai-replan",
        help=(
            "Run or resume one read-only OpenAI routing recommendation for an "
            "existing ResearchPlanGraph; never mutate or execute the plan."
        ),
    )
    replan_recommendation_parser.add_argument("--task-id", required=True)
    replan_recommendation_parser.add_argument("--source-plan-id", required=True)
    replan_recommendation_parser.add_argument(
        "--trigger",
        choices=[item.value for item in ReplanTrigger],
        required=True,
    )
    replan_recommendation_parser.add_argument("--reason", required=True)
    replan_recommendation_parser.add_argument("--source-work-node-id")
    replan_recommendation_parser.add_argument(
        "--attempt-label",
        default="attempt-1",
    )
    replan_recommendation_parser.add_argument(
        "--openai-model",
        default="gpt-5.6-sol",
    )
    replan_recommendation_parser.add_argument(
        "--openai-reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="medium",
    )
    replan_recommendation_parser.add_argument(
        "--openai-timeout-seconds",
        type=float,
        default=120.0,
    )
    replan_recommendation_parser.add_argument(
        "--openai-max-retries",
        type=int,
        default=2,
    )
    replan_recommendation_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    replan_recommendation_parser.add_argument("--compact", action="store_true")

    replan_authoring_parser = subparsers.add_parser(
        "prepare-replan-authoring",
        help=(
            "Persist one read-only bounded-authoring readiness packet from an "
            "exact recommendation and root focused compilation."
        ),
    )
    replan_authoring_parser.add_argument("--task-id", required=True)
    replan_authoring_parser.add_argument(
        "--recommendation-call-id",
        required=True,
    )
    replan_authoring_parser.add_argument(
        "--source-focused-plan-compilation-id",
        required=True,
    )
    replan_authoring_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    replan_authoring_parser.add_argument("--compact", action="store_true")

    replan_candidate_parser = subparsers.add_parser(
        "propose-replan-candidate",
        help=(
            "Compile and persist one bounded Capability-reselection candidate; "
            "do not create a successor or execute it."
        ),
    )
    replan_candidate_parser.add_argument("--task-id", required=True)
    replan_candidate_parser.add_argument(
        "--replan-authoring-readiness-id",
        required=True,
    )
    replan_candidate_parser.add_argument(
        "--selections-file",
        type=Path,
        required=True,
    )
    replan_candidate_parser.add_argument("--authored-by", required=True)
    replan_candidate_parser.add_argument("--proposal-reason", required=True)
    replan_candidate_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    replan_candidate_parser.add_argument("--compact", action="store_true")

    prepare_replan_review_parser = subparsers.add_parser(
        "prepare-replan-review",
        help="Prepare the exact source-to-candidate packet for independent review.",
    )
    prepare_replan_review_parser.add_argument("--task-id", required=True)
    prepare_replan_review_parser.add_argument("--replan-candidate-id", required=True)
    prepare_replan_review_parser.add_argument("--runs-root", type=Path, default=None)
    prepare_replan_review_parser.add_argument("--compact", action="store_true")

    submit_replan_review_parser = subparsers.add_parser(
        "submit-replan-review",
        help="Validate and persist one independent bounded-replan review.",
    )
    submit_replan_review_parser.add_argument("--task-id", required=True)
    submit_replan_review_parser.add_argument("--replan-candidate-id", required=True)
    submit_replan_review_parser.add_argument("--review-file", type=Path, required=True)
    submit_replan_review_parser.add_argument("--runs-root", type=Path, default=None)
    submit_replan_review_parser.add_argument("--compact", action="store_true")

    decide_replan_parser = subparsers.add_parser(
        "decide-replan-candidate",
        help=("Record one final researcher decision; do not create or execute a successor plan."),
    )
    decide_replan_parser.add_argument("--task-id", required=True)
    decide_replan_parser.add_argument("--replan-review-id", required=True)
    decide_replan_parser.add_argument("--decision-file", type=Path, required=True)
    decide_replan_parser.add_argument("--runs-root", type=Path, default=None)
    decide_replan_parser.add_argument("--compact", action="store_true")

    authorize_replan_parser = subparsers.add_parser(
        "authorize-replan-successor",
        help=(
            "Revalidate one exact approved replan gate and persist or recover its unique successor."
        ),
    )
    authorize_replan_parser.add_argument("--task-id", required=True)
    authorize_replan_parser.add_argument("--replan-candidate-id", required=True)
    authorize_replan_parser.add_argument("--replan-researcher-decision-id", required=True)
    authorize_replan_parser.add_argument("--runs-root", type=Path, default=None)
    authorize_replan_parser.add_argument("--compact", action="store_true")

    review_focus_parser = subparsers.add_parser(
        "review-focused-plan",
        help="Bind one independent scientific review to an exact focused candidate.",
    )
    review_focus_parser.add_argument("--task-id", required=True)
    review_focus_parser.add_argument("--focused-plan-candidate-id", required=True)
    review_focus_parser.add_argument("--review-file", type=Path, required=True)
    review_focus_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional focused/E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    review_focus_parser.add_argument("--compact", action="store_true")

    decide_focus_parser = subparsers.add_parser(
        "decide-focused-plan",
        help="Persist one researcher-approved focused compilation.",
    )
    decide_focus_parser.add_argument("--task-id", required=True)
    decide_focus_parser.add_argument("--focused-plan-candidate-id", required=True)
    decide_focus_parser.add_argument(
        "--focused-plan-review-receipt-id",
        required=True,
    )
    decide_focus_parser.add_argument("--decision-file", type=Path, required=True)
    decide_focus_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional focused/E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    decide_focus_parser.add_argument("--compact", action="store_true")

    get_focus_parser = subparsers.add_parser(
        "get-focused-plan-compilation",
        help="Recover a focused compilation after a lost decision response.",
    )
    get_focus_parser.add_argument("--task-id", required=True)
    get_focus_parser.add_argument("--focused-plan-candidate-id", required=True)
    get_focus_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional focused/E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    get_focus_parser.add_argument("--compact", action="store_true")

    prepare_focused_scope_parser = subparsers.add_parser(
        "prepare-focused-delivery-scope",
        help="Prepare restricted E2n authoring from a focused compilation.",
    )
    prepare_focused_scope_parser.add_argument("--task-id", required=True)
    prepare_focused_scope_parser.add_argument(
        "--focused-plan-compilation-id",
        required=True,
    )
    prepare_focused_scope_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional focused/E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    prepare_focused_scope_parser.add_argument("--compact", action="store_true")

    propose_focused_scope_parser = subparsers.add_parser(
        "propose-focused-delivery-scope",
        help="Persist a full-scope E2n proposal bound to a focused root plan.",
    )
    propose_focused_scope_parser.add_argument("--task-id", required=True)
    propose_focused_scope_parser.add_argument(
        "--focused-plan-compilation-id",
        required=True,
    )
    propose_focused_scope_parser.add_argument(
        "--authoring-file",
        type=Path,
        required=True,
    )
    propose_focused_scope_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional focused/E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    propose_focused_scope_parser.add_argument("--compact", action="store_true")

    propose_scope_parser = subparsers.add_parser(
        "propose-initial-delivery-scope",
        help="Compile and persist one immutable PROPOSED initial E2n contract.",
    )
    propose_scope_parser.add_argument("--task-id", required=True)
    propose_scope_parser.add_argument("--decomposition-bundle-id", required=True)
    propose_scope_parser.add_argument("--proposal-file", type=Path, required=True)
    propose_scope_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    propose_scope_parser.add_argument("--compact", action="store_true")

    propose_successor_scope_parser = subparsers.add_parser(
        "propose-delivery-scope-successor",
        help="Compile and persist one immutable N+1 E2n contract proposal.",
    )
    propose_successor_scope_parser.add_argument("--task-id", required=True)
    propose_successor_scope_parser.add_argument(
        "--parent-delivery-scope-contract-id",
        required=True,
    )
    propose_successor_scope_parser.add_argument(
        "--proposal-file",
        type=Path,
        required=True,
    )
    propose_successor_scope_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    propose_successor_scope_parser.add_argument("--compact", action="store_true")

    get_successor_scope_parser = subparsers.add_parser(
        "get-delivery-scope-successor",
        help="Recover the unique persisted successor for one exact E2n parent.",
    )
    get_successor_scope_parser.add_argument("--task-id", required=True)
    get_successor_scope_parser.add_argument(
        "--parent-delivery-scope-contract-id",
        required=True,
    )
    get_successor_scope_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    get_successor_scope_parser.add_argument("--compact", action="store_true")

    prepare_scope_parser = subparsers.add_parser(
        "prepare-delivery-scope-approval",
        help="Prepare deterministic checks and independent review for E2n.",
    )
    prepare_scope_parser.add_argument("--task-id", required=True)
    prepare_scope_parser.add_argument("--delivery-scope-contract-id", required=True)
    prepare_scope_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    prepare_scope_parser.add_argument("--compact", action="store_true")

    review_scope_parser = subparsers.add_parser(
        "review-delivery-scope",
        help="Record one independent E2n delivery-scope review.",
    )
    review_scope_parser.add_argument("--task-id", required=True)
    review_scope_parser.add_argument("--workflow-id", required=True)
    review_scope_parser.add_argument("--review-file", type=Path, required=True)
    review_scope_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    review_scope_parser.add_argument("--compact", action="store_true")

    decide_scope_parser = subparsers.add_parser(
        "decide-delivery-scope",
        help="Record one researcher decision for an independently reviewed E2n scope.",
    )
    decide_scope_parser.add_argument("--task-id", required=True)
    decide_scope_parser.add_argument("--workflow-id", required=True)
    decide_scope_parser.add_argument("--decision-file", type=Path, required=True)
    decide_scope_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional E2n runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    decide_scope_parser.add_argument("--compact", action="store_true")

    capture_epoch_parser = subparsers.add_parser(
        "capture-execution-coverage-epoch",
        help="Freeze and reverify one immutable E2o source epoch.",
    )
    capture_epoch_parser.add_argument("--task-id", required=True)
    capture_epoch_parser.add_argument("--delivery-scope-contract-id", required=True)
    capture_epoch_parser.add_argument("--e2m-workflow-id")
    capture_epoch_parser.add_argument("--e2m-assembly-id")
    capture_epoch_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional task-completion runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    capture_epoch_parser.add_argument("--compact", action="store_true")

    adjudicate_coverage_parser = subparsers.add_parser(
        "adjudicate-execution-coverage",
        help="Build and reverify one immutable E2o execution coverage matrix.",
    )
    adjudicate_coverage_parser.add_argument("--task-id", required=True)
    adjudicate_coverage_parser.add_argument("--coverage-epoch-id", required=True)
    adjudicate_coverage_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional task-completion runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    adjudicate_coverage_parser.add_argument("--compact", action="store_true")

    capture_report_inputs_parser = subparsers.add_parser(
        "capture-report-writing-inputs",
        help="Freeze one current, scope-filtered E2p ResearchTask writing packet.",
    )
    capture_report_inputs_parser.add_argument("--task-id", required=True)
    capture_report_inputs_parser.add_argument("--coverage-matrix-id", required=True)
    capture_report_inputs_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional task-completion runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    capture_report_inputs_parser.add_argument("--compact", action="store_true")

    submit_task_report_parser = subparsers.add_parser(
        "submit-research-task-report",
        help="Submit one source-bound E2p report proposal for independent review.",
    )
    submit_task_report_parser.add_argument("--task-id", required=True)
    submit_task_report_parser.add_argument("--report-writing-packet-id", required=True)
    submit_task_report_parser.add_argument("--proposer-id", required=True)
    submit_task_report_parser.add_argument("--report-file", type=Path, required=True)
    submit_task_report_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional task-completion runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    submit_task_report_parser.add_argument("--compact", action="store_true")

    review_task_report_parser = subparsers.add_parser(
        "review-research-task-report",
        help="Record one independent E2p ResearchTask report review.",
    )
    review_task_report_parser.add_argument("--task-id", required=True)
    review_task_report_parser.add_argument("--workflow-id", required=True)
    review_task_report_parser.add_argument("--review-file", type=Path, required=True)
    review_task_report_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional task-completion runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    review_task_report_parser.add_argument("--compact", action="store_true")

    decide_task_report_parser = subparsers.add_parser(
        "decide-research-task-report",
        help="Record one researcher decision for an independently reviewed E2p report.",
    )
    decide_task_report_parser.add_argument("--task-id", required=True)
    decide_task_report_parser.add_argument("--workflow-id", required=True)
    decide_task_report_parser.add_argument("--decision-file", type=Path, required=True)
    decide_task_report_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional task-completion runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    decide_task_report_parser.add_argument("--compact", action="store_true")

    current_state_parser = subparsers.add_parser(
        "task-completion-state",
        help="Read the exact current E2n-E2q frontier without changing state.",
    )
    current_state_parser.add_argument("--task-id", required=True)
    current_state_parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional task-completion runs root; defaults to PCA_RUNS_ROOT or ./runs.",
    )
    current_state_parser.add_argument("--compact", action="store_true")

    prepare_terminal_parser = subparsers.add_parser(
        "prepare-task-terminal",
        help="Freeze current E2n/E2o/E2p sources for one E2q decision.",
    )
    prepare_terminal_parser.add_argument("--task-id", required=True)
    prepare_terminal_parser.add_argument("--coverage-matrix-id", required=True)
    prepare_terminal_parser.add_argument("--report-workflow-id")
    prepare_terminal_parser.add_argument("--report-result-id")
    prepare_terminal_parser.add_argument(
        "--confirm-no-approved-e2p-report",
        action="store_true",
        help=(
            "Use only when the current coverage is BLOCKED and no approved E2p "
            "report is bound. Otherwise supply both report identity arguments."
        ),
    )
    prepare_terminal_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    prepare_terminal_parser.add_argument("--compact", action="store_true")

    decide_terminal_parser = subparsers.add_parser(
        "decide-task-terminal",
        help="Record one exact E2q researcher action.",
    )
    decide_terminal_parser.add_argument("--task-id", required=True)
    decide_terminal_parser.add_argument("--workflow-id", required=True)
    decide_terminal_parser.add_argument("--decision-file", type=Path, required=True)
    decide_terminal_parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )
    decide_terminal_parser.add_argument("--compact", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "setup":
        return setup(args.host, args.runs_root, args.dry_run)
    if args.command == "doctor":
        return doctor()

    if args.command in {"prepare-abstract-final-review", "decide-abstract-report"}:
        try:
            owner = ResearchTaskTerminalDecisionWorkflow(args.runs_root)
            if args.command == "prepare-abstract-final-review":
                result = owner.prepare_abstract(task_id=args.task_id, report_workflow_id=args.report_workflow_id)
            else:
                researcher_input = json.loads(args.decision_file.read_text(encoding="utf-8"))
                if not isinstance(researcher_input, dict):
                    raise ValueError("Researcher decision must be a JSON object")
                result = owner.decide_abstract(task_id=args.task_id, workflow_id=args.workflow_id,
                                               researcher_input=researcher_input)
        except (ValueError, RuntimeError, OSError, TypeError, KeyError) as error:
            print(f"Abstract final review failed: {error}", file=sys.stderr)
            return 1
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "inspect-question-review":
        from pca_research_agent.coordinator.task_graph_review import inspect_recorded_graph_review

        try:
            result = inspect_recorded_graph_review(runs_root=args.runs_root, task_id=args.task_id)
        except (ValueError, RuntimeError, OSError, TypeError, KeyError) as error:
            print(f"Question review inspection failed: {error}", file=sys.stderr)
            return 1
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "preview-abstract-report":
        from pca_research_agent.task_completion.report_workflow import ResearchTaskReportWorkflow

        try:
            result = ResearchTaskReportWorkflow(args.runs_root).preview_abstract_report(
                task_id=args.task_id, plan_id=args.plan_id,
            )
        except (ValueError, RuntimeError, OSError, TypeError, KeyError) as error:
            print(f"Abstract report preview failed: {error}", file=sys.stderr)
            return 1
        if args.format == "json":
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(result["markdown"], end="")
        return 0

    if args.command == "resume-confirmed-research":
        from pca_research_agent.coordinator.subscription_research import selected_entry

        try:
            result = selected_entry(runs_root=args.runs_root, task_id=args.task_id, execute=args.execute)
        except Exception as error:  # noqa: BLE001 - never expose credential-bearing transport text
            print(json.dumps({"status": "RESEARCH_EXECUTION_BLOCKED", "error_type": type(error).__name__,
                              "task_id": args.task_id, "detail": "Inspect the native task journal; do not blindly retry."}))
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if result["status"].startswith("BLOCKED") else 0

    if args.command == "prepare-semantic-research":
        from pca_research_agent.coordinator.semantic_preparation_entry import (
            execute_semantic_request,
            prepare_semantic_request,
        )
        from pca_research_agent.coordinator.task_boundary_confirmation import packet_sha256
        from pca_research_agent.decomposition.entity_symbols import HGNCApprovedSymbols
        from pca_research_agent.decomposition.front_door import save_draft

        try:
            symbols = HGNCApprovedSymbols(args.hgnc_snapshot, expected_sha256=args.hgnc_sha256)
            if args.execute:
                if (not args.request_packet or not args.confirm_sha256 or not args.operator_id
                        or not args.runs_root or args.answers_file or args.preparation_profile or args.action_aware):
                    raise ValueError("Execution needs exact request/hash/operator/runs root; no new answers")
                packet = json.loads(args.request_packet.read_text())
                if packet["scope"]["raw_text"] != args.text:
                    raise ValueError("Text differs from the pinned preparation request")
                result = execute_semantic_request(packet=packet, expected_sha256=args.confirm_sha256,
                    operator_id=args.operator_id, runs_root=args.runs_root, symbols=symbols)
            else:
                if args.request_packet or args.confirm_sha256 or args.operator_id or args.runs_root:
                    raise ValueError("Execution options require --execute")
                packet = prepare_semantic_request(args.text, symbols=symbols,
                    answer_rounds=json.loads(args.answers_file.read_text()) if args.answers_file else None,
                    cost_ceiling_usd=args.cost_ceiling_usd,
                    preparation_profile=args.preparation_profile, action_aware=args.action_aware)
                result = {"status": "PREPARATION_REQUEST_NOT_EXECUTED", "request_packet": packet,
                          "request_packet_sha256": packet_sha256(packet)}
                if args.output_dir:
                    result["request_packet_artifact_path"] = str(save_draft(args.output_dir, packet))
        except Exception as error:  # noqa: BLE001 - transport exceptions may contain credentials
            print(json.dumps({"status": "SEMANTIC_PREPARATION_BLOCKED", "error_type": type(error).__name__,
                "detail": "Inspect the request and native journal; do not blindly retry."}))
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] in {
            "PREPARATION_REQUEST_NOT_EXECUTED", "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING"
        } else 2

    if args.command == "research":
        from pca_research_agent.coordinator.task_boundary_confirmation import (
            envelope_from_packet,
            packet_sha256,
            prepare_confirmation_packet,
        )
        from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
        from pca_research_agent.decomposition.entity_symbols import HGNCApprovedSymbols
        from pca_research_agent.decomposition.front_door import prepare_research, save_draft

        try:
            if args.qualitative_sources and not args.scoped_review:
                raise ValueError("Qualitative sources require a new scoped-review boundary")
            if args.scoped_review and (not args.recorded_preparation or not args.subscription_profile
                                       or args.confirmation_packet):
                raise ValueError("Scoped review needs recorded preparation and subscription; not a confirmation override")
            if sum(bool(value) for value in (args.production_profile, args.subscription_profile, args.model_envelope_file)) > 1:
                raise ValueError("Choose exactly one profile or supplied envelope")
            if args.execute_confirmed and not args.confirmation_packet:
                raise ValueError("Execution requires an exact confirmation packet")
            if bool(args.hgnc_snapshot) != bool(args.hgnc_sha256):
                raise ValueError("Provide both --hgnc-snapshot and --hgnc-sha256")
            symbols = (HGNCApprovedSymbols(args.hgnc_snapshot, expected_sha256=args.hgnc_sha256)
                       if args.hgnc_snapshot else None)
            if args.confirmation_packet:
                if (not args.confirm_sha256 or not args.researcher_id or not args.runs_root
                        or symbols is None or args.model_envelope_file or args.answers_file or args.production_profile
                        or args.subscription_profile or args.recorded_preparation):
                    raise ValueError("Confirmation requires packet hash, researcher, runs root and HGNC reference; no new answers/envelope")
                packet = json.loads(args.confirmation_packet.read_text())
                task_id = packet["task_id"]
                store = TaskBudgetControlStore(args.runs_root)
                store.start_session(task_id=task_id, raw_request=args.text)
                confirmation = store.confirm_task_boundary(
                    task_id, packet, expected_sha256=args.confirm_sha256,
                    researcher_id=args.researcher_id, symbols=symbols,
                )
                store.bind_envelope(task_id, envelope_from_packet(packet))
                result = {
                    "status": "TASK_BOUNDARY_CONFIRMED_EXECUTOR_NOT_READY", "task_id": task_id,
                    "confirmation_packet_sha256": confirmation["packet_sha256"],
                    "scientific_review_required": True, "live_execution_started": False,
                    "report_authorized": False, "research_task_completed": False,
                }
                if args.execute_confirmed:
                    from pca_research_agent.coordinator.subscription_research import selected_entry

                    try:
                        result = selected_entry(runs_root=args.runs_root, task_id=task_id, execute=True)
                    except Exception as error:  # noqa: BLE001 - preserve evidence without exposing secrets
                        result = {"status": "RESEARCH_EXECUTION_BLOCKED", "task_id": task_id,
                                  "error_type": type(error).__name__,
                                  "detail": "Inspect the native task journal; do not blindly retry."}
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 2 if "BLOCKED" in result["status"] else 0
            if args.confirm_sha256 or args.researcher_id or (args.runs_root and not args.recorded_preparation):
                raise ValueError("Confirmation options require --confirmation-packet")
            rounds = json.loads(args.answers_file.read_text()) if args.answers_file else None
            if args.recorded_preparation:
                from pca_research_agent.coordinator.semantic_confirmation import (
                    recorded_semantic_draft,
                )

                if not args.runs_root or symbols is None or args.answers_file or args.production_profile:
                    raise ValueError("Recorded preparation needs runs root/HGNC; no new answers or API profile")
                preparation = json.loads(args.recorded_preparation.read_text())
                if preparation["scope"]["raw_text"] != args.text:
                    raise ValueError("Research text differs from recorded preparation")
                result = recorded_semantic_draft(runs_root=args.runs_root, preparation=preparation,
                    symbols=symbols, cost_ceiling_usd=args.cost_ceiling_usd, max_attempts=args.max_attempts)
            else:
                result = prepare_research(
                    args.text, answer_rounds=rounds, symbols=symbols,
                    cost_ceiling_usd=args.cost_ceiling_usd, max_attempts=args.max_attempts,
                )
            if args.output_dir:
                result["draft_artifact_path"] = str(save_draft(args.output_dir, result))
            if ((args.production_profile or args.subscription_profile)
                    and result["status"] != "AWAITING_TASK_BOUNDARY_CONFIRMATION"):
                # Selecting transport does not resolve an unanswered scientific
                # question, nor should it hide the clarification form.
                result["requested_model_transport"] = (
                    "CODEX_SUBSCRIPTION" if args.subscription_profile else "OPENAI_API")
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0 if result["status"] == "NEEDS_CLARIFICATION" else 2
            if args.model_envelope_file or args.production_profile or args.subscription_profile:
                if symbols is None:
                    raise ValueError("A verified HGNC reference is required for a confirmation packet")
                draft = {key: value for key, value in result.items() if key != "draft_artifact_path"}
                if args.subscription_profile:
                    from pca_research_agent.coordinator.subscription_research import (
                        subscription_envelope,
                        subscription_profile,
                    )

                    envelope = subscription_envelope(draft)
                    result["provider_profile"] = subscription_profile()
                elif args.production_profile:
                    from pca_research_agent.providers.production_profile import (
                        ProductionProviderConfig,
                        load_production_profile,
                        production_envelope,
                        profile_summary,
                    )

                    envelope = production_envelope(draft)
                    result["provider_profile"] = profile_summary(
                        load_production_profile(), ProductionProviderConfig(max_retries=0),
                    )
                else:
                    envelope = envelope_from_packet({"model_envelope": json.loads(args.model_envelope_file.read_text())})
                packet = prepare_confirmation_packet(draft, envelope, symbols=symbols,
                    schema_version=("1.6.0" if args.qualitative_sources else "1.4.0" if args.scoped_review else
                                    "1.2.0" if args.recorded_preparation else "1.1.0"),
                    runs_root=args.runs_root)
                result["confirmation_packet"] = packet
                result["confirmation_packet_sha256"] = packet_sha256(packet)
                if args.output_dir:
                    result["confirmation_packet_artifact_path"] = str(save_draft(args.output_dir, packet))
        except (ValueError, TypeError, OSError, KeyError, ResearchTaskControlStoreError) as error:
            print(json.dumps({"status": "INVALID_RESEARCH_INPUT", "error": str(error)}))
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] in {
            "NEEDS_CLARIFICATION", "AWAITING_TASK_BOUNDARY_CONFIRMATION",
            "RESEARCHER_ABANDONED_DRAFT",
        } else 2

    if args.command == "dispatch":
        request = DispatchRequest(
            raw_text=args.text,
            input_mode=InputMode(args.input_mode),
            context=ConversationContext(args.context),
        )
        decision = Dispatcher().dispatch(request)
        indent = None if args.compact else 2
        print(json.dumps(decision.to_dict(), ensure_ascii=False, indent=indent))
        return 0

    if args.command == "start-research-task":
        try:
            result = CodexHostBridge(
                registry_path=args.registry_path, e2n_runs_root=args.runs_root
            ).start_research_task(
                args.task_id,
                args.text,
                input_mode=args.input_mode,
                context=args.context,
                coordinator_contract_version=args.coordinator_contract_version,
            )
        except (
            ResearchTaskControlStoreError,
            ResearchTaskCoordinatorActionError,
            ValueError,
        ) as error:
            print(f"Research task start failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "research-task-state":
        try:
            result = CodexHostBridge(
                registry_path=args.registry_path, e2n_runs_root=args.runs_root
            ).research_task_state(args.task_id)
        except (
            ResearchTaskControlStoreError,
            ResearchTaskCoordinatorActionError,
            ValueError,
        ) as error:
            print(f"Research task state failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "advance-research-task":
        decision: dict[str, object] | None = None
        if args.researcher_decision_file is not None:
            try:
                decision = _load_json_object(
                    args.researcher_decision_file,
                    "Researcher decision",
                )
            except CliInputError as error:
                print(f"Research task advance failed: {error}", file=sys.stderr)
                return 2
        retry_decision: dict[str, object] | None = None
        if args.retry_decision_file is not None:
            try:
                retry_decision = _load_json_object(
                    args.retry_decision_file,
                    "WorkNode retry decision",
                )
            except CliInputError as error:
                print(f"Research task advance failed: {error}", file=sys.stderr)
                return 2
        review_payload: dict[str, object] | None = None
        if args.review_payload_file is not None:
            try:
                review_payload = _load_json_object(
                    args.review_payload_file,
                    "WorkNode scientific review",
                )
            except CliInputError as error:
                print(f"Research task advance failed: {error}", file=sys.stderr)
                return 2
        action = ControlAction(args.action)
        m5_researcher_actions = {
            item
            for item in M5_TASK_COMPLETION_ACTIONS
            if task_completion_action_owner(item) is ActionOwner.RESEARCHER
        }
        decision_actions = {ControlAction.COMPILE_FOCUSED_PLAN, *m5_researcher_actions}
        if action in decision_actions:
            if decision is None:
                print(
                    "Research task advance failed: --researcher-decision-file is required",
                    file=sys.stderr,
                )
                return 2
            provider_config = None
        elif action in {ControlAction.DECOMPOSE, ControlAction.FOCUS_SELECT}:
            if decision is not None:
                print(
                    "Research task advance failed: decision file does not match this action",
                    file=sys.stderr,
                )
                return 2
            try:
                provider_config = OpenAIProviderConfig(
                    model=args.openai_model,
                    reasoning_effort=args.openai_reasoning_effort,
                    timeout_seconds=args.openai_timeout_seconds,
                    max_retries=args.openai_max_retries,
                    max_output_tokens=args.openai_max_output_tokens,
                )
            except OpenAIProviderConfigurationError as error:
                print(f"Research task advance failed: {error}", file=sys.stderr)
                return 2
        else:
            provider_config = None
            if decision is not None:
                print(
                    "Research task advance failed: decision file does not match this action",
                    file=sys.stderr,
                )
                return 2
        if action in M5_F2_MODEL_ACTIONS | M5_F4_MODEL_ACTIONS:
            print(
                "Research task advance failed: M5 model actions require the Host "
                "prepare/adopt lifecycle",
                file=sys.stderr,
            )
            return 2
        invalid_m4b_inputs = (
            (
                args.operator_reason is not None
                and action
                not in {
                    ControlAction.EXECUTE_NEXT_WORK_NODE,
                    ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
                }
            )
            or (retry_decision is not None and action is not ControlAction.DECIDE_WORK_NODE_RETRY)
            or (
                review_payload is not None and action is not ControlAction.FINALIZE_WORK_NODE_REVIEW
            )
        )
        if invalid_m4b_inputs:
            print(
                "Research task advance failed: action-specific input does not match this action",
                file=sys.stderr,
            )
            return 2
        if (
            action is ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT
            and args.operator_reason is None
        ):
            print(
                "Research task advance failed: --operator-reason is required",
                file=sys.stderr,
            )
            return 2
        if action is ControlAction.DECIDE_WORK_NODE_RETRY and retry_decision is None:
            print(
                "Research task advance failed: --retry-decision-file is required",
                file=sys.stderr,
            )
            return 2
        if action is ControlAction.FINALIZE_WORK_NODE_REVIEW and review_payload is None:
            print(
                "Research task advance failed: --review-payload-file is required",
                file=sys.stderr,
            )
            return 2
        try:
            result = CodexHostBridge(
                registry_path=args.registry_path,
                e2n_runs_root=args.runs_root,
            ).advance_research_task(
                args.task_id,
                args.expected_control_revision,
                args.action,
                provider_config=provider_config,
                researcher_decision=decision,
                operator_reason=args.operator_reason,
                retry_decision=retry_decision,
                review_payload=review_payload,
                expected_action_key_sha256=args.expected_action_key_sha256,
            )
        except (
            ResearchTaskControlStoreError,
            ResearchTaskCoordinatorActionError,
            ValueError,
        ) as error:
            print(f"Research task advance failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 1 if result.get("status") == "BLOCKED" else 0

    if args.command == "decompose":
        request = DispatchRequest(
            raw_text=args.text,
            input_mode=InputMode(args.input_mode),
            context=ConversationContext(args.context),
        )
        decision = Dispatcher().dispatch(request)
        indent = None if args.compact else 2
        if decision.status in {
            DispatchStatus.OUT_OF_SCOPE,
            DispatchStatus.NEEDS_CLARIFICATION,
        }:
            print(
                json.dumps(
                    {
                        "status": "DECOMPOSITION_BLOCKED",
                        "dispatch": decision.to_dict(),
                    },
                    ensure_ascii=False,
                    indent=indent,
                )
            )
            return 2

        provider_client: OpenAIResearchIntentClient | None = None
        if args.provider == "openai":
            if not args.task_id:
                print(
                    json.dumps(
                        {
                            "status": "PROVIDER_CONFIGURATION_ERROR",
                            "error": "--task-id is required with --provider openai",
                        },
                        ensure_ascii=False,
                        indent=indent,
                    )
                )
                return 2
            try:
                provider_client = OpenAIResearchIntentClient(
                    task_id=args.task_id,
                    runs_root=args.runs_root,
                    config=OpenAIProviderConfig(
                        model=args.openai_model,
                        reasoning_effort=args.openai_reasoning_effort,
                        timeout_seconds=args.openai_timeout_seconds,
                        max_retries=args.openai_max_retries,
                    ),
                )
            except OpenAIProviderConfigurationError as error:
                print(
                    json.dumps(
                        {
                            "status": "PROVIDER_CONFIGURATION_ERROR",
                            "error": str(error),
                        },
                        ensure_ascii=False,
                        indent=indent,
                    )
                )
                return 2

        try:
            graph = ScientificDecomposer(
                intent_extractor=(
                    StructuredResearchIntentExtractor(provider_client)
                    if provider_client is not None
                    else None
                ),
                registry_path=args.registry_path,
            ).decompose(request, decision)
        except OpenAIProviderConfigurationError as error:
            print(
                json.dumps(
                    {
                        "status": "PROVIDER_CONFIGURATION_ERROR",
                        "error": str(error),
                    },
                    ensure_ascii=False,
                    indent=indent,
                )
            )
            return 2
        except OpenAIProviderCallError as error:
            print(
                json.dumps(
                    {
                        "status": "PROVIDER_CALL_FAILED",
                        "runs_root": str(args.runs_root.resolve()),
                        "call_id": error.call_id,
                        "receipt_path": error.receipt_path,
                        "error": str(error),
                    },
                    ensure_ascii=False,
                    indent=indent,
                )
            )
            return 1

        if provider_client is None:
            output = graph.to_dict()
        else:
            receipt = provider_client.last_receipt
            if receipt is None:
                raise RuntimeError("OpenAI provider returned without a call receipt")
            output = {
                "schema_version": "1.0.0",
                "status": "INTENT_EXTRACTED_QUESTION_GRAPH_CANDIDATE",
                "runs_root": str(args.runs_root.resolve()),
                "provider_call": receipt.to_dict(),
                "research_question_graph": graph.to_dict(),
            }
        print(json.dumps(output, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "run-openai-decomposition":
        indent = None if args.compact else 2
        result = CodexHostBridge(
            registry_path=args.registry_path,
            e2n_runs_root=args.runs_root,
        ).run_openai_decomposition_orchestration(
            args.text,
            args.task_id,
            attempt_label=args.attempt_label,
            input_mode=args.input_mode,
            context=args.context,
            model=args.openai_model,
            reasoning_effort=args.openai_reasoning_effort,
            timeout_seconds=args.openai_timeout_seconds,
            max_retries=args.openai_max_retries,
        )
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        status = result.get("status")
        if status == "OPENAI_DECOMPOSITION_COMPLETED":
            return 0
        if status in {
            "OPENAI_DECOMPOSITION_PROVIDER_CALL_FAILED",
            "OPENAI_DECOMPOSITION_INFLIGHT_UNKNOWN",
            "OPENAI_DECOMPOSITION_CANDIDATE_REJECTED",
            "OPENAI_DECOMPOSITION_REVIEW_REQUIRES_ACTION",
            "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
        }:
            return 1
        return 2

    if args.command == "run-openai-research-planning":
        indent = None if args.compact else 2
        result = CodexHostBridge(
            registry_path=args.registry_path,
            e2n_runs_root=args.runs_root,
        ).run_openai_research_planning(
            args.text,
            args.task_id,
            attempt_label=args.attempt_label,
            focused_plan_attempt_label=args.focused_plan_attempt_label,
            decomposition_bundle_id=args.decomposition_bundle_id,
            input_mode=args.input_mode,
            context=args.context,
            model=args.openai_model,
            reasoning_effort=args.openai_reasoning_effort,
            timeout_seconds=args.openai_timeout_seconds,
            max_retries=args.openai_max_retries,
        )
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        status = result.get("status")
        if status == "OPENAI_RESEARCH_PLANNING_COMPLETED":
            return 0
        if status in {
            "OPENAI_RESEARCH_PLANNING_DECOMPOSITION_STOPPED",
            "OPENAI_RESEARCH_PLANNING_FOCUSED_PLAN_STOPPED",
        }:
            if result.get("child_status") in {
                "OPENAI_DECOMPOSITION_PROVIDER_CONFIGURATION_ERROR",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_CONFIGURATION_ERROR",
                "OPENAI_DECOMPOSITION_NOT_READY",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_NOT_READY",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_BLOCKED_BY_EXECUTION_CONSTRAINTS",
            }:
                return 2
            return 1
        if status == "OPENAI_RESEARCH_PLANNING_ARTIFACT_REJECTED":
            return 1
        return 2

    if args.command == "compose-question-graph":
        indent = None if args.compact else 2
        try:
            research_intent = _load_json_object(
                args.intent_file,
                "ResearchIntent",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(
                registry_path=args.registry_path,
                e2n_runs_root=args.runs_root,
            ).run_openai_question_graph_composition(
                args.text,
                args.task_id,
                research_intent,
                input_mode=args.input_mode,
                context=args.context,
                model=args.openai_model,
                reasoning_effort=args.openai_reasoning_effort,
                timeout_seconds=args.openai_timeout_seconds,
                max_retries=args.openai_max_retries,
            )
        except E2nHostBridgeError as error:
            print(
                json.dumps(
                    {
                        "status": "QUESTION_GRAPH_CANDIDATE_REJECTED",
                        "error": str(error),
                    },
                    ensure_ascii=False,
                    indent=indent,
                )
            )
            return 1
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        status = result.get("status")
        if status == "QUESTION_GRAPH_COMPLETED":
            return 0
        if status in {
            "QUESTION_GRAPH_PROVIDER_CALL_FAILED",
            "QUESTION_GRAPH_CANDIDATE_REJECTED",
        }:
            return 1
        return 2

    if args.command == "review-scientific":
        indent = None if args.compact else 2
        try:
            research_intent = _load_json_object(
                args.intent_file,
                "ResearchIntent",
            )
            selected_nodes = _load_json_object_array(
                args.selected_nodes_file,
                "Selected nodes",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(
                registry_path=args.registry_path,
                e2n_runs_root=args.runs_root,
            ).run_openai_scientific_review(
                args.text,
                args.task_id,
                research_intent,
                selected_nodes,
                input_mode=args.input_mode,
                context=args.context,
                model=args.openai_model,
                reasoning_effort=args.openai_reasoning_effort,
                timeout_seconds=args.openai_timeout_seconds,
                max_retries=args.openai_max_retries,
            )
        except OpenAIProviderConfigurationError as error:
            print(
                json.dumps(
                    {
                        "status": "PROVIDER_CONFIGURATION_ERROR",
                        "error": str(error),
                    },
                    ensure_ascii=False,
                    indent=indent,
                )
            )
            return 2
        except OpenAIProviderCallError as error:
            print(
                json.dumps(
                    {
                        "status": "PROVIDER_CALL_FAILED",
                        "runs_root": str(args.runs_root.resolve()),
                        "call_id": error.call_id,
                        "receipt_path": error.receipt_path,
                        "error": str(error),
                    },
                    ensure_ascii=False,
                    indent=indent,
                )
            )
            return 1
        except E2nHostBridgeError as error:
            print(
                json.dumps(
                    {
                        "status": "SCIENTIFIC_REVIEW_REJECTED",
                        "error": str(error),
                    },
                    ensure_ascii=False,
                    indent=indent,
                )
            )
            return 1
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        if result.get("status") == "HOST_BRIDGE_BLOCKED":
            return 2
        if result.get("status") == "SCIENTIFIC_REVIEW_PROVIDER_CONFIGURATION_ERROR":
            return 2
        return (
            1
            if result.get("status")
            in {
                "SCIENTIFIC_REVIEW_REJECTED",
                "SCIENTIFIC_REVIEW_PROVIDER_CALL_FAILED",
            }
            else 0
        )

    if args.command == "run-analysis":
        if not args.engineering_only:
            parser.error(
                "run-analysis is a low-level ENGINEERING_ONLY command; "
                "pass --engineering-only to acknowledge that public-dataset "
                "audit verification is NOT_IMPLEMENTED and this run is not a "
                "supported product entry"
            )
        registration = AnalysisWorkflowRegistry().by_cli_name(args.workflow)
        manifest = registration.factory().run(
            task_id=args.task_id,
            runs_root=args.runs_root,
            execution_context={
                "execution_mode": "ENGINEERING_ONLY",
                "product_entry": False,
                "dataset_audit_verification_status": "NOT_IMPLEMENTED",
            },
        )
        indent = None if args.compact else 2
        print(json.dumps(manifest, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "run-optional-cox-verifier":
        if not args.engineering_only:
            parser.error(
                "run-optional-cox-verifier is a low-level ENGINEERING_ONLY "
                "command; pass --engineering-only to acknowledge that it is "
                "not a supported product entry"
            )
        workflow = (
            LifelinesCoxVerifierWorkflow()
            if args.capability_version == "0.1.0"
            else LifelinesCoxVerifierWorkflowV1_1()
        )
        manifest = workflow.run(
            task_id=args.task_id,
            analysis_id=args.analysis_id,
            runs_root=args.runs_root,
        )
        indent = None if args.compact else 2
        print(json.dumps(manifest, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "persist-task-decomposition":
        try:
            research_intent = _load_json_object(
                args.intent_file,
                "ResearchIntent",
            )
            selected_nodes = _load_json_object_array(
                args.selected_nodes_file,
                "Selected nodes",
            )
            scientific_review = _load_json_object(
                args.scientific_review_file,
                "Scientific review",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(
                registry_path=args.registry_path,
                e2n_runs_root=args.runs_root,
            ).persist_task_decomposition_bundle(
                args.text,
                args.task_id,
                research_intent,
                selected_nodes,
                scientific_review,
                input_mode=args.input_mode,
                context=args.context,
                research_intent_provider_call_id=(args.research_intent_provider_call_id),
                question_graph_provider_call_id=(args.question_graph_provider_call_id),
                scientific_review_provider_call_id=(args.scientific_review_provider_call_id),
            )
        except E2nHostBridgeError as error:
            print(f"E2n decomposition persistence failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 2 if result.get("status") == "HOST_BRIDGE_BLOCKED" else 0

    if args.command == "propose-openai-focused-plan":
        result = CodexHostBridge(e2n_runs_root=args.runs_root).run_openai_focused_plan_proposal(
            args.task_id,
            args.decomposition_bundle_id,
            model=args.openai_model,
            reasoning_effort=args.openai_reasoning_effort,
            timeout_seconds=args.openai_timeout_seconds,
            max_retries=args.openai_max_retries,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        status = result.get("status")
        if status == "OPENAI_FOCUSED_PLAN_PROPOSAL_COMPLETED":
            return 0
        if status in {
            "OPENAI_FOCUSED_PLAN_PROPOSAL_PROVIDER_CALL_FAILED",
            "OPENAI_FOCUSED_PLAN_PROPOSAL_CANDIDATE_REJECTED",
            "OPENAI_FOCUSED_PLAN_PROPOSAL_ARTIFACT_REJECTED",
        }:
            return 1
        return 2

    if args.command == "run-openai-focused-plan":
        result = CodexHostBridge(
            e2n_runs_root=args.runs_root
        ).run_openai_focused_plan_orchestration(
            args.task_id,
            args.decomposition_bundle_id,
            attempt_label=args.attempt_label,
            model=args.openai_model,
            reasoning_effort=args.openai_reasoning_effort,
            timeout_seconds=args.openai_timeout_seconds,
            max_retries=args.openai_max_retries,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        status = result.get("status")
        if status == "OPENAI_FOCUSED_PLAN_ORCHESTRATION_COMPLETED":
            return 0
        if status in {
            "OPENAI_FOCUSED_PLAN_ORCHESTRATION_PROVIDER_CALL_FAILED",
            "OPENAI_FOCUSED_PLAN_ORCHESTRATION_INFLIGHT_UNKNOWN",
            "OPENAI_FOCUSED_PLAN_ORCHESTRATION_CANDIDATE_REJECTED",
            "OPENAI_FOCUSED_PLAN_ORCHESTRATION_REVIEW_REQUIRES_ACTION",
            "OPENAI_FOCUSED_PLAN_ORCHESTRATION_ARTIFACT_REJECTED",
        }:
            return 1
        return 2

    if args.command == "recommend-openai-replan":
        result = CodexHostBridge(e2n_runs_root=args.runs_root).run_openai_replan_recommendation(
            args.task_id,
            args.source_plan_id,
            args.trigger,
            args.reason,
            source_work_node_id=args.source_work_node_id,
            attempt_label=args.attempt_label,
            model=args.openai_model,
            reasoning_effort=args.openai_reasoning_effort,
            timeout_seconds=args.openai_timeout_seconds,
            max_retries=args.openai_max_retries,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        status = result.get("status")
        if status == "OPENAI_REPLAN_RECOMMENDATION_COMPLETED":
            return 0
        if status in {
            "OPENAI_REPLAN_RECOMMENDATION_PROVIDER_CALL_FAILED",
            "OPENAI_REPLAN_RECOMMENDATION_INFLIGHT_UNKNOWN",
            "OPENAI_REPLAN_RECOMMENDATION_CANDIDATE_REJECTED",
            "OPENAI_REPLAN_RECOMMENDATION_STALE",
            "OPENAI_REPLAN_RECOMMENDATION_ARTIFACT_REJECTED",
        }:
            return 1
        return 2

    if args.command == "prepare-replan-authoring":
        result = CodexHostBridge(e2n_runs_root=args.runs_root).prepare_replan_candidate_authoring(
            args.task_id,
            args.recommendation_call_id,
            args.source_focused_plan_compilation_id,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0 if result.get("status") == "REPLAN_AUTHORING_READINESS_READY" else 1

    if args.command == "propose-replan-candidate":
        try:
            selections = _load_json_object_array(
                args.selections_file,
                "Replan Capability selections",
            )
        except CliInputError as error:
            parser.error(str(error))
        result = CodexHostBridge(e2n_runs_root=args.runs_root).propose_replan_candidate(
            args.task_id,
            args.replan_authoring_readiness_id,
            selections,
            args.authored_by,
            args.proposal_reason,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0 if result.get("status") == "REPLAN_CANDIDATE_PERSISTED" else 1

    if args.command == "prepare-replan-review":
        result = CodexHostBridge(e2n_runs_root=args.runs_root).prepare_replan_review(
            args.task_id, args.replan_candidate_id
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0 if result.get("status") == "REPLAN_REVIEW_PACKET_READY" else 1

    if args.command == "submit-replan-review":
        try:
            submission = _load_json_object(args.review_file, "Independent replan review")
        except CliInputError as error:
            parser.error(str(error))
        result = CodexHostBridge(e2n_runs_root=args.runs_root).submit_replan_review(
            args.task_id, args.replan_candidate_id, submission
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return (
            0
            if result.get("status")
            in {
                "RESEARCHER_REPLAN_DECISION_REQUIRED",
                "REPLAN_CANDIDATE_REVISION_REQUIRED",
                "REPLAN_CANDIDATE_BLOCKED",
            }
            else 1
        )

    if args.command == "decide-replan-candidate":
        try:
            submission = _load_json_object(args.decision_file, "Replan researcher decision")
        except CliInputError as error:
            parser.error(str(error))
        result = CodexHostBridge(e2n_runs_root=args.runs_root).confirm_replan_researcher_decision(
            args.task_id,
            args.replan_review_id,
            submission,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return (
            0
            if result.get("status")
            in {
                "REPLAN_SUCCESSOR_VALIDATION_REQUIRED",
                "REPLAN_CANDIDATE_REVISION_REQUIRED",
                "REPLAN_CANDIDATE_REJECTED",
            }
            else 1
        )

    if args.command == "authorize-replan-successor":
        result = CodexHostBridge(e2n_runs_root=args.runs_root).authorize_replan_successor(
            args.task_id,
            args.replan_candidate_id,
            args.replan_researcher_decision_id,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0 if result.get("status") == "REPLAN_SUCCESSOR_AUTHORIZED" else 1

    if args.command == "propose-focused-plan":
        try:
            selections = _load_json_object_array(
                args.selections_file,
                "Focused selections",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).propose_focused_plan(
                args.task_id,
                args.decomposition_bundle_id,
                selections,
                args.proposed_by,
                args.proposal_reason,
            )
        except FocusedPlanHostBridgeError as error:
            print(f"Focused plan proposal failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "review-openai-focused-plan":
        result = CodexHostBridge(e2n_runs_root=args.runs_root).run_openai_focused_plan_review(
            args.task_id,
            args.focused_plan_candidate_id,
            model=args.openai_model,
            reasoning_effort=args.openai_reasoning_effort,
            timeout_seconds=args.openai_timeout_seconds,
            max_retries=args.openai_max_retries,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        status = result.get("status")
        if status == "OPENAI_FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED":
            return 0
        if status in {
            "OPENAI_FOCUSED_PLAN_REVIEW_PROVIDER_CALL_FAILED",
            "OPENAI_FOCUSED_PLAN_REVIEW_CANDIDATE_REJECTED",
            "OPENAI_FOCUSED_PLAN_REVIEW_ARTIFACT_REJECTED",
            "OPENAI_FOCUSED_PLAN_REVISION_REQUIRED",
        }:
            return 1
        return 2

    if args.command == "review-focused-plan":
        try:
            scientific_review = _load_json_object(
                args.review_file,
                "Focused scientific review",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).finalize_focused_plan_review(
                args.task_id,
                args.focused_plan_candidate_id,
                scientific_review,
            )
        except FocusedPlanHostBridgeError as error:
            print(f"Focused plan review failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "decide-focused-plan":
        try:
            researcher_decision = _load_json_object(
                args.decision_file,
                "Focused researcher decision",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).confirm_focused_plan_decision(
                args.task_id,
                args.focused_plan_candidate_id,
                args.focused_plan_review_receipt_id,
                researcher_decision,
            )
        except FocusedPlanHostBridgeError as error:
            print(f"Focused plan decision failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "get-focused-plan-compilation":
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).get_focused_plan_compilation(
                args.task_id,
                args.focused_plan_candidate_id,
            )
        except FocusedPlanHostBridgeError as error:
            print(f"Focused plan recovery failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "prepare-focused-delivery-scope":
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).prepare_focused_delivery_scope(
                args.task_id,
                args.focused_plan_compilation_id,
            )
        except E2nHostBridgeError as error:
            print(f"Focused E2n authoring preparation failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "propose-focused-delivery-scope":
        try:
            authoring = _load_json_object(
                args.authoring_file,
                "Focused delivery-scope authoring",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).propose_focused_delivery_scope(
                args.task_id,
                args.focused_plan_compilation_id,
                authoring,
            )
        except E2nHostBridgeError as error:
            print(f"Focused E2n proposal failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "propose-initial-delivery-scope":
        try:
            proposal = _load_json_object(
                args.proposal_file,
                "Initial delivery-scope proposal",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).propose_initial_delivery_scope(
                args.task_id,
                args.decomposition_bundle_id,
                proposal,
            )
        except E2nHostBridgeError as error:
            print(f"E2n initial scope proposal failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "propose-delivery-scope-successor":
        try:
            proposal = _load_json_object(
                args.proposal_file,
                "Delivery-scope successor proposal",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).propose_delivery_scope_successor(
                args.task_id,
                args.parent_delivery_scope_contract_id,
                proposal,
            )
        except E2nHostBridgeError as error:
            print(f"E2n scope successor proposal failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "get-delivery-scope-successor":
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).get_delivery_scope_successor(
                args.task_id,
                args.parent_delivery_scope_contract_id,
            )
        except E2nHostBridgeError as error:
            print(f"E2n successor lookup failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "prepare-delivery-scope-approval":
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).prepare_delivery_scope_approval(
                args.task_id,
                args.delivery_scope_contract_id,
            )
        except E2nHostBridgeError as error:
            print(f"E2n approval preparation failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "review-delivery-scope":
        try:
            scientific_review = _load_json_object(
                args.review_file,
                "E2n independent review",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).finalize_delivery_scope_review(
                args.task_id,
                args.workflow_id,
                scientific_review,
            )
        except E2nHostBridgeError as error:
            print(f"E2n independent review failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "decide-delivery-scope":
        try:
            researcher_decision = _load_json_object(
                args.decision_file,
                "E2n researcher decision",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).confirm_delivery_scope_decision(
                args.task_id,
                args.workflow_id,
                researcher_decision,
            )
        except E2nHostBridgeError as error:
            print(f"E2n researcher decision failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "capture-execution-coverage-epoch":
        has_e2m_workflow = args.e2m_workflow_id is not None
        has_e2m_assembly = args.e2m_assembly_id is not None
        if has_e2m_workflow != has_e2m_assembly:
            parser.error("--e2m-workflow-id and --e2m-assembly-id must be supplied together")
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).capture_execution_coverage_epoch(
                args.task_id,
                args.delivery_scope_contract_id,
                args.e2m_workflow_id,
                args.e2m_assembly_id,
            )
        except E2oHostBridgeError as error:
            print(f"E2o source epoch capture failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "adjudicate-execution-coverage":
        try:
            result = CodexHostBridge(e2n_runs_root=args.runs_root).adjudicate_execution_coverage(
                args.task_id,
                args.coverage_epoch_id,
            )
        except E2oHostBridgeError as error:
            print(f"E2o coverage adjudication failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "capture-report-writing-inputs":
        try:
            result = CodexHostBridge(
                e2n_runs_root=args.runs_root
            ).capture_research_task_report_writing_inputs(
                args.task_id,
                args.coverage_matrix_id,
            )
        except E2pHostBridgeError as error:
            print(f"E2p writing-input capture failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "submit-research-task-report":
        try:
            report = _load_json_object(args.report_file, "E2p report proposal")
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(
                e2n_runs_root=args.runs_root
            ).submit_research_task_report_proposal(
                args.task_id,
                args.report_writing_packet_id,
                args.proposer_id,
                report,
            )
        except E2pHostBridgeError as error:
            print(f"E2p report proposal failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "review-research-task-report":
        try:
            scientific_review = _load_json_object(
                args.review_file,
                "E2p independent review",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(
                e2n_runs_root=args.runs_root
            ).finalize_research_task_report_review(
                args.task_id,
                args.workflow_id,
                scientific_review,
            )
        except E2pHostBridgeError as error:
            print(f"E2p independent review failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "decide-research-task-report":
        try:
            researcher_decision = _load_json_object(
                args.decision_file,
                "E2p researcher decision",
            )
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = CodexHostBridge(
                e2n_runs_root=args.runs_root
            ).confirm_research_task_report_decision(
                args.task_id,
                args.workflow_id,
                researcher_decision,
            )
        except E2pHostBridgeError as error:
            print(f"E2p researcher decision failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "task-completion-state":
        try:
            result = CodexHostBridge(
                e2n_runs_root=args.runs_root
            ).get_research_task_completion_state(args.task_id)
        except TaskCompletionStateHostBridgeError as error:
            print(f"ResearchTask current-state discovery failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "prepare-task-terminal":
        has_report_workflow = args.report_workflow_id is not None
        has_report_result = args.report_result_id is not None
        if has_report_workflow != has_report_result:
            parser.error("--report-workflow-id and --report-result-id must be supplied together")
        if has_report_workflow == args.confirm_no_approved_e2p_report:
            parser.error(
                "choose exactly one E2q report mode: supply both report identity "
                "arguments, or use --confirm-no-approved-e2p-report"
            )
        try:
            result = ResearchTaskTerminalDecisionWorkflow(args.runs_root).prepare(
                task_id=args.task_id,
                coverage_matrix_id=args.coverage_matrix_id,
                report_workflow_id=args.report_workflow_id,
                report_result_id=args.report_result_id,
            )
        except ResearchTaskTerminalDecisionError as error:
            print(f"E2q terminal preparation failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "decide-task-terminal":
        try:
            decision = _load_json_object(args.decision_file, "E2q researcher decision")
        except CliInputError as error:
            parser.error(str(error))
        try:
            result = ResearchTaskTerminalDecisionWorkflow(args.runs_root).decide(
                task_id=args.task_id,
                workflow_id=args.workflow_id,
                researcher_decision=decision,
            )
        except ResearchTaskTerminalDecisionError as error:
            print(f"E2q terminal decision failed: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "run-plan":
        try:
            manifest = AnalysisPlanExecutor().execute(
                runs_root=args.runs_root,
                task_id=args.task_id,
                plan_id=args.plan_id,
                work_node_id=args.work_node_id,
                delivery_scope_contract_id=args.delivery_scope_contract_id,
            )
        except AnalysisPlanExecutionError as error:
            print(f"Plan execution blocked: {error}", file=sys.stderr)
            return 1
        indent = None if args.compact else 2
        print(json.dumps(manifest, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "plan-state":
        state = AnalysisPlanExecutor().state(
            runs_root=args.runs_root,
            task_id=args.task_id,
            plan_id=args.plan_id,
        )
        indent = None if args.compact else 2
        print(json.dumps(state.to_dict(), ensure_ascii=False, indent=indent))
        return 0

    if args.command == "sync-plan-review":
        state = AnalysisPlanExecutor().reconcile_analysis_review(
            runs_root=args.runs_root,
            task_id=args.task_id,
            analysis_id=args.analysis_id,
        )
        indent = None if args.compact else 2
        print(json.dumps(state.to_dict(), ensure_ascii=False, indent=indent))
        return 0

    if args.command == "recover-plan-attempt":
        state = AnalysisPlanExecutor().recover_interrupted_attempt(
            runs_root=args.runs_root,
            task_id=args.task_id,
            plan_id=args.plan_id,
            work_node_id=args.work_node_id,
            reason=args.reason,
        )
        indent = None if args.compact else 2
        print(json.dumps(state.to_dict(), ensure_ascii=False, indent=indent))
        return 0

    if args.command == "revise-plan":
        candidate_payload = _load_json_object(
            args.candidate_plan,
            "Candidate ResearchPlanGraph",
        )
        candidate = ResearchPlanGraph.from_dict(candidate_payload)
        revised = ResearchPlanReplanner(args.runs_root).revise(
            request=ReplanRequest(
                task_id=args.task_id,
                source_plan_id=args.source_plan_id,
                trigger=ReplanTrigger(args.trigger),
                reason=args.reason,
                requested_by=args.requested_by,
                source_work_node_id=args.source_work_node_id,
                delivery_scope_contract_id=args.delivery_scope_contract_id,
            ),
            candidate_plan=candidate,
        )
        indent = None if args.compact else 2
        print(json.dumps(revised.to_dict(), ensure_ascii=False, indent=indent))
        return 0

    if args.command == "finalize-analysis-review":
        try:
            review_payload = json.loads(args.review_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Cannot read review JSON: {args.review_file}") from error
        if not isinstance(review_payload, dict):
            raise ValueError("Review file must contain a JSON object")
        manifest = AnalysisReviewService().finalize(
            runs_root=args.runs_root,
            task_id=args.task_id,
            analysis_id=args.analysis_id,
            review_payload=review_payload,
        )
        stage_path = args.runs_root.expanduser().resolve() / str(
            manifest["stage_manifest_relative_path"]
        )
        stage_payload = _load_json_object(stage_path, "Analysis stage manifest")
        if isinstance(stage_payload.get("plan_context"), dict):
            try:
                AnalysisPlanExecutor().reconcile_analysis_review(
                    runs_root=args.runs_root,
                    task_id=args.task_id,
                    analysis_id=args.analysis_id,
                )
            except AnalysisPlanExecutionError as error:
                print(
                    "WARNING: scientific review was finalized, but WorkNode sync "
                    f"failed: {error}. Recover with `pca-agent sync-plan-review "
                    f"--task-id {args.task_id} --analysis-id {args.analysis_id}`.",
                    file=sys.stderr,
                )
        indent = None if args.compact else 2
        print(json.dumps(manifest, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "build-analysis-report":
        manifest = AnalysisReportService().build(
            runs_root=args.runs_root,
            task_id=args.task_id,
            analysis_id=args.analysis_id,
        )
        indent = None if args.compact else 2
        print(json.dumps(manifest, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "propose-capability-update":
        request = _load_json_object(args.request_file, "Candidate request")
        baseline_payload = request.pop("baseline_artifacts", None)
        if not isinstance(baseline_payload, list):
            raise ValueError("Candidate request baseline_artifacts must be an array")
        baseline_artifacts = tuple(
            ArtifactReference.from_dict(_require_object(item, "baseline Artifact"))
            for item in baseline_payload
        )
        verifier_profile_id = str(request.pop("verifier_profile_id"))
        update_profiles = (
            LifelinesCoxCrosscheckProfile(),
            LifelinesCoxCrosscheckProfileV2(),
        )
        profile = next(
            (item for item in update_profiles if item.profile_id == verifier_profile_id),
            None,
        )
        if profile is None:
            raise ValueError("Candidate verifier profile is not allow-listed")
        project_root = Path(__file__).resolve().parents[2]
        result = CandidateBuilder(store=CandidateUpdateStore(args.runs_root)).propose(
            task_id=args.task_id,
            submitted_by=str(request.pop("submitted_by")),
            update_kind=UpdateKind(str(request.pop("update_kind"))),
            target_capability_id=str(request.pop("target_capability_id")),
            current_capability_version=str(request.pop("current_capability_version")),
            proposed_capability_version=str(request.pop("proposed_capability_version")),
            candidate_name=str(request.pop("candidate_name")),
            package_name=str(request.pop("package_name")),
            package_version=str(request.pop("package_version")),
            package_index_url=str(request.pop("package_index_url")),
            distribution_filename=str(request.pop("distribution_filename")),
            distribution_sha256=str(request.pop("distribution_sha256")),
            declared_license=str(request.pop("declared_license")),
            source_url=str(request.pop("source_url")),
            purpose=str(request.pop("purpose")),
            expected_benefits=tuple(str(item) for item in request.pop("expected_benefits")),
            known_risks=tuple(str(item) for item in request.pop("known_risks")),
            verifier_profile_id=verifier_profile_id,
            verifier_profile_sha256=profile.contract_sha256(project_root=project_root),
            baseline_artifacts=baseline_artifacts,
            max_attempts=int(request.pop("max_attempts", 2)),
        )
        if request:
            raise ValueError(f"Unknown Candidate request fields: {sorted(request)}")
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "evaluate-capability-update":
        result = ControlledUpdateEvaluator(
            store=CandidateUpdateStore(args.runs_root),
            project_root=Path(__file__).resolve().parents[2],
            profiles=(
                LifelinesCoxCrosscheckProfile(),
                LifelinesCoxCrosscheckProfileV2(),
            ),
        ).evaluate(
            task_id=args.task_id,
            candidate_id=args.candidate_id,
            hidden_input=args.hidden_input,
            hidden_reference=args.hidden_reference,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "record-capability-update-decision":
        decision = _load_json_object(args.decision_file, "Promotion decision")
        expected = {"decided_by", "decision", "justification"}
        if set(decision) != expected:
            raise ValueError(f"Promotion decision fields must be exactly: {sorted(expected)}")
        result = PromotionDecisionService(store=CandidateUpdateStore(args.runs_root)).record(
            task_id=args.task_id,
            candidate_id=args.candidate_id,
            attempt_id=args.attempt_id,
            review_id=args.review_id,
            decided_by=str(decision["decided_by"]),
            decision=HumanDecision(str(decision["decision"])),
            justification=str(decision["justification"]),
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "finalize-capability-promotion":
        result = CapabilityPromotionAuditServiceV1_1(
            project_root=Path(__file__).resolve().parents[2],
            runs_root=args.runs_root,
        ).finalize(
            task_id=args.task_id,
            candidate_id=args.candidate_id,
            attempt_id=args.attempt_id,
            review_id=args.review_id,
            verification_task_id=args.verification_task_id,
            analysis_id=args.analysis_id,
            verification_id=args.verification_id,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    if args.command == "prepare-capability-update-review":
        result = CandidateReviewService(
            store=CandidateUpdateStore(args.runs_root),
            project_root=Path(__file__).resolve().parents[2],
        ).prepare(
            task_id=args.task_id,
            candidate_id=args.candidate_id,
            attempt_id=args.attempt_id,
        )
        indent = None if args.compact else 2
        print(json.dumps(result, ensure_ascii=False, indent=indent))
        return 0

    raise RuntimeError(f"Unsupported command: {args.command}")


def _load_json_object(path: Path, label: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CliInputError(f"Cannot read {label} JSON: {path}") from error
    if not isinstance(payload, dict):
        raise CliInputError(f"{label} must be a JSON object")
    return dict(payload)


def _load_json_object_array(path: Path, label: str) -> list[dict[str, object]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CliInputError(f"Cannot read {label} JSON: {path}") from error
    if not isinstance(payload, list):
        raise CliInputError(f"{label} must be a JSON array")
    if any(not isinstance(item, dict) for item in payload):
        raise CliInputError(f"Every {label} item must be a JSON object")
    return [dict(item) for item in payload]


def _require_object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be a JSON object")
    return dict(value)
