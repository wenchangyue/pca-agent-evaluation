"""Task-wide model accounting; no transport, approval or execution-state store.

The Coordinator must persist each reservation before the side effect, then bind
the verified provider receipt before another reservation. This component never
interprets missing receipts as free calls, nor marks claims scientifically valid.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass
from decimal import ROUND_CEILING, Decimal

from pca_research_agent.runtime.store_primitives import canonical_json_bytes


def calculated_token_cost(
    *, input_tokens: int, output_tokens: int, input_price: float, output_price: float,
) -> float:
    """Per-million token pricing, rounded upward to the existing USD precision."""
    for count in (input_tokens, output_tokens):
        if type(count) is not int or count < 0:
            raise ValueError("Token counts must be nonnegative integers")
    for price in (input_price, output_price):
        _money(price)
    value = (Decimal(input_tokens) * Decimal(str(input_price))
             + Decimal(output_tokens) * Decimal(str(output_price))) / Decimal(1_000_000)
    return float(value.quantize(Decimal("0.000001"), rounding=ROUND_CEILING))


def _money(value: float) -> Decimal:
    if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        raise ValueError("Cost must be finite and nonnegative")
    return Decimal(str(value))


def _digest(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected SHA256")


def _sha(value: dict) -> str:
    return hashlib.sha256(canonical_json_bytes(
        value, error_type=ValueError, error_message="Invalid budget record",
    )).hexdigest()


@dataclass(frozen=True)
class TaskModelEnvelope:
    """A budget contract, not a boundary confirmation or transport permission.

    Pricing must be supplied from a verified, version-pinned source. A subscription
    host may report API-equivalent costs, but cannot claim a hard pre-request cap.
    The task ceiling is cumulative; max_attempts applies to each stage/work unit.
    """

    task_id: str
    boundary_sha256: str
    pricing_sha256: str
    model: str
    stages: tuple[str, ...]
    cost_ceiling_usd: float
    input_price_per_million: float
    output_price_per_million: float
    max_attempts: int = 2
    cost_control_semantics: str = "TOKEN_PRICED_PRE_REQUEST_RESERVATION"

    def __post_init__(self) -> None:
        _digest(self.boundary_sha256)
        _digest(self.pricing_sha256)
        for text in (self.task_id, self.model, *self.stages):
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Envelope identities and stages must be nonempty")
        if (not isinstance(self.stages, tuple) or not self.stages
                or len(set(self.stages)) != len(self.stages)):
            raise ValueError("Envelope stages must be a nonempty unique tuple")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 2:
            raise ValueError("Only one or two attempts per stage are permitted")
        for value in (self.cost_ceiling_usd, self.input_price_per_million,
                      self.output_price_per_million):
            _money(value)
        if self.cost_control_semantics not in {
            "TOKEN_PRICED_PRE_REQUEST_RESERVATION", "HOST_REPORTED_API_EQUIVALENT_SOFT_STOP",
            "SUBSCRIPTION_USAGE_SOFT_STOP",
        }:
            raise ValueError("Unknown cost-control semantics")

    @property
    def sha256(self) -> str:
        return _sha(asdict(self))


@dataclass(frozen=True)
class ModelReservation:
    envelope_sha256: str
    stage: str
    attempt_index: int
    request_sha256: str
    input_token_ceiling: int
    max_output_tokens: int
    cost_usd_ceiling: float
    work_unit_id: str = "task"

    @property
    def sha256(self) -> str:
        return _sha(asdict(self))


@dataclass(frozen=True)
class ModelSettlement:
    reservation: ModelReservation
    receipt_sha256: str
    input_tokens: int | None
    output_tokens: int | None
    reported_cost_usd: float | None
    cost_source: str
    priced_cost_usd: float | None
    accounted_cost_usd: float
    outcome: str
    breaches: tuple[str, ...]


class TaskModelBudget:
    """Serial task accounting, reconstructed from verified Coordinator artifacts.

    It is not durable authorization. Callers must hold the native task lock and
    persist the returned records in the native event chain. This component does
    not authenticate a work unit or grant scientific execution authority.
    """

    def __init__(self, envelope: TaskModelEnvelope) -> None:
        self._envelope = envelope
        self._settlements: list[ModelSettlement] = []
        self._pending: ModelReservation | None = None

    @classmethod
    def from_records(
        cls, envelope: TaskModelEnvelope, settlements: tuple[ModelSettlement, ...],
        pending: ModelReservation | None = None,
    ) -> TaskModelBudget:
        """Recompute accounting from an already verified native event history.

        This checks record semantics, not the history's origin/completeness. The
        Coordinator remains responsible for its artifact hashes and event chain.
        A persisted reservation without a receipt remains pending after restart.
        """
        budget = cls(envelope)

        def replay_reservation(record: ModelReservation) -> ModelReservation:
            actual = budget.reserve(
                stage=record.stage, request_sha256=record.request_sha256,
                input_token_ceiling=record.input_token_ceiling,
                max_output_tokens=record.max_output_tokens,
                work_unit_id=record.work_unit_id,
            )
            if actual != record:
                raise ValueError("Stored reservation differs from task envelope/history")
            return actual

        for record in settlements:
            reservation = replay_reservation(record.reservation)
            if record.outcome == "REQUEST_REJECTED":
                actual = budget.settle_rejected_request(
                    reservation_sha256=reservation.sha256, receipt_sha256=record.receipt_sha256)
                if actual != record:
                    raise ValueError("Stored rejection accounting mismatch")
                continue
            actual = budget.settle(
                reservation_sha256=reservation.sha256, receipt_sha256=record.receipt_sha256,
                input_tokens=record.input_tokens, output_tokens=record.output_tokens,
                cost_usd=record.reported_cost_usd, outcome=record.outcome,
            )
            if actual != record:
                raise ValueError("Stored settlement accounting mismatch")
        if pending is not None:
            replay_reservation(pending)
        return budget

    @property
    def envelope(self) -> TaskModelEnvelope:
        return self._envelope

    @property
    def settlements(self) -> tuple[ModelSettlement, ...]:
        return tuple(self._settlements)

    @property
    def pending(self) -> ModelReservation | None:
        return self._pending

    @property
    def spent_usd(self) -> Decimal:
        """Conservative budget debit, not a claim about actual provider billing."""
        return sum((_money(row.accounted_cost_usd) for row in self._settlements), Decimal(0))

    def assert_can_continue(self) -> None:
        """Shared task stop checks for model and downstream scientific work."""
        if self._pending is not None:
            raise ValueError("Prior receipt unresolved; no parallel call or blind retry")
        if any(row.breaches for row in self._settlements):
            raise ValueError("A prior boundary breach blocks further calls")
        units = {(row.reservation.stage, row.reservation.work_unit_id)
                 for row in self._settlements}
        for name, unit in units:
            rejected = [row for row in self._settlements
                        if row.reservation.stage == name and row.reservation.work_unit_id == unit
                        and row.outcome == "REQUEST_REJECTED"]
            if len(rejected) >= 2:
                raise ValueError("Repeated request rejection; repair route must stop")
            failures = [row for row in self._settlements
                        if row.reservation.stage == name
                        and row.reservation.work_unit_id == unit and row.outcome == "FAILED"]
            if len(failures) >= self._attempt_limit(name, unit):
                raise ValueError("Stage attempts exhausted; task must stop")

    def reserve(
        self, *, stage: str, request_sha256: str,
        input_token_ceiling: int, max_output_tokens: int,
        work_unit_id: str = "task",
    ) -> ModelReservation:
        self.assert_can_continue()
        if (not isinstance(work_unit_id, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", work_unit_id)):
            raise ValueError("Invalid logical work unit identity")
        if stage not in self.envelope.stages:
            raise ValueError("Stage outside task envelope")
        prior = [row for row in self._settlements if row.reservation.stage == stage
                 and row.reservation.work_unit_id == work_unit_id]
        if any(row.outcome == "SUCCESS" for row in prior):
            raise ValueError("Successful stage cannot be repeated")
        if len([row for row in prior if row.outcome != "REQUEST_REJECTED"]) >= self._attempt_limit(stage, work_unit_id):
            raise ValueError("Stage attempts exhausted")
        _digest(request_sha256)
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("Output ceiling must be positive")
        ceiling = calculated_token_cost(
            input_tokens=input_token_ceiling, output_tokens=max_output_tokens,
            input_price=self.envelope.input_price_per_million,
            output_price=self.envelope.output_price_per_million,
        )
        if self.spent_usd + _money(ceiling) > _money(self.envelope.cost_ceiling_usd):
            raise ValueError("Cumulative task budget would be exceeded")
        self._pending = ModelReservation(
            self.envelope.sha256, stage, len(prior) + 1, request_sha256,
            input_token_ceiling, max_output_tokens, ceiling, work_unit_id,
        )
        return self._pending

    def _attempt_limit(self, stage, unit):
        return self.envelope.max_attempts + int((stage, unit) in getattr(self, "_retry_units", set()))

    def authorize_one_retry(self, *, failed_receipt_sha256):
        """Journal owner must bind researcher authorization; envelope stays immutable."""
        if self.pending is not None or not self.settlements:
            raise ValueError("Retry requires a settled failure")
        failed = self.settlements[-1]
        unit = (failed.reservation.stage, failed.reservation.work_unit_id)
        units = getattr(self, "_retry_units", set())
        if (failed.outcome != "FAILED" or failed.receipt_sha256 != failed_receipt_sha256
                or unit in units or failed.breaches):
            raise ValueError("Retry must target one unamended failed unit")
        self._retry_units = units | {unit}

    def settle_rejected_request(self, *, reservation_sha256: str, receipt_sha256: str):
        """Account a verified pre-generation rejection; the owner verifies evidence.

        Unknown usage remains None. Debit the full reservation conservatively;
        this is neither an observed token count nor a subscription invoice.
        """
        pending = self._pending
        if (self.envelope.cost_control_semantics != "SUBSCRIPTION_USAGE_SOFT_STOP"
                or pending is None or pending.sha256 != reservation_sha256):
            raise ValueError("No matching subscription rejection reservation")
        _digest(receipt_sha256)
        if any(row.receipt_sha256 == receipt_sha256 for row in self._settlements):
            raise ValueError("Receipt replay")
        result = ModelSettlement(pending, receipt_sha256, None, None, None,
            "UNKNOWN_USAGE_RESERVED_CEILING_NOT_BILL", None, pending.cost_usd_ceiling,
            "REQUEST_REJECTED", ())
        self._settlements.append(result)
        self._pending = None
        return result

    def settle(
        self, *, reservation_sha256: str, receipt_sha256: str,
        input_tokens: int, output_tokens: int, cost_usd: float | None, outcome: str,
    ) -> ModelSettlement:
        pending = self._pending
        if pending is None or pending.sha256 != reservation_sha256:
            raise ValueError("No exact pending reservation for this receipt")
        _digest(receipt_sha256)
        if any(row.receipt_sha256 == receipt_sha256 for row in self._settlements):
            raise ValueError("Receipt replay")
        if cost_usd is None:
            if self.envelope.cost_control_semantics not in {"TOKEN_PRICED_PRE_REQUEST_RESERVATION", "SUBSCRIPTION_USAGE_SOFT_STOP"}:
                raise ValueError("Host soft-stop receipt requires reported API-equivalent cost")
        else:
            _money(cost_usd)
        if outcome not in {"SUCCESS", "FAILED"}:
            raise ValueError("Receipt needs a terminal outcome")
        priced = calculated_token_cost(
            input_tokens=input_tokens, output_tokens=output_tokens,
            input_price=self.envelope.input_price_per_million,
            output_price=self.envelope.output_price_per_million,
        )
        # Charging the larger value is conservative for discounts/cached tokens;
        # provider-reported cost may also include charges beyond the token price.
        charged = priced if cost_usd is None else max(priced, cost_usd)
        cost_source = ("TOKEN_USAGE_AND_PINNED_PRICE_QUOTE" if cost_usd is None
                       else "REPORTED_COST_AND_PINNED_PRICE_QUOTE")
        if self.envelope.cost_control_semantics == "SUBSCRIPTION_USAGE_SOFT_STOP":
            if cost_usd is not None:
                raise ValueError("Subscription receipt must not invent monetary billing")
            cost_source = "SUBSCRIPTION_USAGE_API_EQUIVALENT_ESTIMATE_NOT_BILL"
        breaches = []
        if input_tokens > pending.input_token_ceiling:
            breaches.append("INPUT_TOKEN_CEILING_EXCEEDED")
        if output_tokens > pending.max_output_tokens:
            breaches.append("OUTPUT_TOKEN_CEILING_EXCEEDED")
        if _money(charged) > _money(pending.cost_usd_ceiling):
            breaches.append("COST_CEILING_EXCEEDED")
        if self.spent_usd + _money(charged) > _money(self.envelope.cost_ceiling_usd):
            breaches.append("TASK_COST_CEILING_EXCEEDED")
        result = ModelSettlement(
            pending, receipt_sha256, input_tokens, output_tokens, cost_usd,
            cost_source, priced, charged,
            outcome, tuple(breaches),
        )
        self._settlements.append(result)
        self._pending = None
        return result
