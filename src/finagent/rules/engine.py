"""Apply configured AML indicators using explicit Python checks."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence

import yaml

from ..config import env, load_config, path
from ..schemas import RuleHit

logger = logging.getLogger(__name__)


def _number(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _pkr_amount(txn: Mapping, scale_factor: float) -> float | None:
    amount = _number(txn.get("amount"))
    return amount * scale_factor if amount is not None else None


def _prior_transfers(txn: Mapping, graph_ctx: Mapping, lookback_steps: int) -> list[Mapping]:
    """Return incoming transfers in graph history before the current event."""
    events = None
    for key in ("recent_transactions", "account_history", "history", "transactions"):
        if key in graph_ctx:
            events = graph_ctx.get(key)
            break
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        return []
    current_step = _number(txn.get("step"))
    if current_step is None:
        return []
    transfers = []
    for event in events:
        if not isinstance(event, Mapping) or str(event.get("type", "")).upper() != "TRANSFER":
            continue
        event_step = _number(event.get("step"))
        if event_step is None:
            continue
        elapsed = current_step - event_step
        if 0 < elapsed <= lookback_steps:
            transfers.append(event)
    return transfers


def _rule_r1(
    txn: Mapping, graph_ctx: Mapping, rules_data: Mapping, rule: Mapping,
    scale_factor: float,
) -> bool:
    """Detect a transaction in the configured 90–100% CTR band."""
    threshold = _number(rules_data.get("ctr_threshold_pkr"))
    amount = _pkr_amount(txn, scale_factor)
    if threshold is None or threshold <= 0 or amount is None:
        return False
    return 0.9 * threshold <= amount < threshold


def _rule_r2(
    txn: Mapping, graph_ctx: Mapping, rules_data: Mapping, rule: Mapping,
    _scale_factor: float,
) -> bool:
    """Detect a destination with the configured number of distinct senders."""
    sender_count = _number(graph_ctx.get("unique_senders_to_dest"))
    configured = _number(rule.get("unique_senders_threshold"))
    threshold = configured if configured is not None else 10.0
    return sender_count is not None and sender_count >= threshold


def _rule_r3(
    txn: Mapping, graph_ctx: Mapping, rules_data: Mapping, rule: Mapping,
    _scale_factor: float,
) -> bool:
    """Detect a similar-value cash-out soon after a transfer."""
    if str(txn.get("type", "")).upper() != "CASH_OUT":
        return False
    amount = _number(txn.get("amount"))
    lookback = _number(rule.get("lookback_steps")) or 24.0
    tolerance = _number(rule.get("similar_amount_tolerance"))
    tolerance = tolerance if tolerance is not None else 0.10
    if amount is None or amount <= 0 or lookback <= 0 or tolerance < 0:
        return False
    for transfer in _prior_transfers(txn, graph_ctx, int(lookback)):
        transfer_amount = _number(transfer.get("amount"))
        if transfer_amount is None or transfer_amount <= 0:
            continue
        if abs(amount - transfer_amount) / transfer_amount <= tolerance:
            return True
    return False


def _rule_r4(
    txn: Mapping, graph_ctx: Mapping, rules_data: Mapping, rule: Mapping,
    scale_factor: float,
) -> bool:
    """Detect a cash-out above CTR after an incoming transfer."""
    if str(txn.get("type", "")).upper() != "CASH_OUT":
        return False
    threshold = _number(rules_data.get("ctr_threshold_pkr"))
    amount = _pkr_amount(txn, scale_factor)
    lookback = _number(rule.get("lookback_steps")) or 24.0
    if threshold is None or threshold <= 0 or amount is None or amount <= threshold or lookback <= 0:
        return False
    return bool(_prior_transfers(txn, graph_ctx, int(lookback)))


def _rule_r5(
    txn: Mapping, graph_ctx: Mapping, rules_data: Mapping, rule: Mapping,
    _scale_factor: float,
) -> bool:
    """Flag an account whose graph degree exceeds the configured heuristic."""
    degree = _number(graph_ctx.get("degree"))
    threshold = _number(rule.get("degree_threshold"))
    return degree is not None and threshold is not None and threshold > 0 and degree >= threshold


def _rule_r6(
    txn: Mapping, graph_ctx: Mapping, rules_data: Mapping, rule: Mapping,
    scale_factor: float,
) -> bool:
    """Mark cash deposits/withdrawals at the CTR threshold for reporting review."""
    if str(txn.get("type", "")).upper() not in {"CASH_IN", "CASH_OUT"}:
        return False
    threshold = _number(rules_data.get("ctr_threshold_pkr"))
    amount = _pkr_amount(txn, scale_factor)
    return threshold is not None and threshold > 0 and amount is not None and amount >= threshold


def _rule_r7(
    txn: Mapping, graph_ctx: Mapping, rules_data: Mapping, rule: Mapping,
    _scale_factor: float,
) -> bool:
    """Check party information for cross-border batches from one originator."""
    required = (
        "cross_border_batch_from_single_originator",
        "originator_info_complete",
        "beneficiary_info_complete",
    )
    if any(key not in graph_ctx or not isinstance(graph_ctx[key], bool) for key in required):
        return False
    if not graph_ctx["cross_border_batch_from_single_originator"]:
        return False
    return not (graph_ctx["originator_info_complete"] and graph_ctx["beneficiary_info_complete"])


_RULE_CHECKS = {
    "R1": _rule_r1,
    "R2": _rule_r2,
    "R3": _rule_r3,
    "R4": _rule_r4,
    "R5": _rule_r5,
    "R6": _rule_r6,
    "R7": _rule_r7,
}


def evaluate_rules(txn: dict, graph_ctx: dict) -> list[RuleHit]:
    """Evaluate configured R1-R7 indicators and return source-linked hits.

    Missing values or graph context required by a rule cause that rule to be
    skipped. TODO source references are preserved and logged for review.
    """
    if not isinstance(txn, Mapping):
        return []
    if not isinstance(graph_ctx, Mapping):
        graph_ctx = {}
    scale_factor = _number(env("PKR_SCALE_FACTOR", "1.0"))
    if scale_factor is None or scale_factor <= 0:
        raise ValueError("PKR_SCALE_FACTOR must be a finite number greater than zero")
    config = load_config()
    rules_path = path(config["paths"]["rules"])
    if not rules_path.is_file():
        logger.warning("AML rules file is missing: %s", rules_path)
        return []
    try:
        with rules_path.open(encoding="utf-8") as file:
            rules_data = yaml.safe_load(file) or {}
    except (OSError, yaml.YAMLError):
        logger.exception("Could not read AML rules file: %s", rules_path)
        return []
    if not isinstance(rules_data, Mapping):
        return []

    hits = []
    for rule in rules_data.get("rules", []):
        if not isinstance(rule, Mapping):
            continue
        rule_id = str(rule.get("id", ""))
        check = _RULE_CHECKS.get(rule_id)
        if check is None or rule.get("enabled", True) is False:
            continue
        try:
            matched = check(txn, graph_ctx, rules_data, rule, scale_factor)
        except (KeyError, TypeError, ValueError, OverflowError):
            logger.debug("Skipping %s because required rule data is unavailable", rule_id, exc_info=True)
            continue
        if not matched:
            continue
        source_ref = str(rule.get("source_ref", ""))
        if source_ref.strip().upper().startswith("TODO"):
            logger.warning("Rule %s has an unresolved source reference: %s", rule_id, source_ref)
        name = str(rule.get("name", rule_id))
        hits.append(RuleHit(
            rule_id=rule_id,
            name=name,
            description=str(rule.get("description", name)),
            source_ref=source_ref,
        ))
    return hits
