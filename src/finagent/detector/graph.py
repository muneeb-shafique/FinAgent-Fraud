"""Account history and graph context derived from prior PaySim records."""

from functools import lru_cache

from .data import load_data


@lru_cache(maxsize=1)
def _frame():
    return load_data().sort_values("step")


def get_account_history(account_id: str, limit: int = 20, as_of_step: float | None = None) -> list[dict]:
    """Return latest transactions involving an account identifier."""
    if not account_id or limit <= 0:
        return []
    frame = _frame()
    rows = frame.loc[(frame.nameOrig == account_id) | (frame.nameDest == account_id)]
    if as_of_step is not None:
        rows = rows.loc[rows.step <= as_of_step]
    rows = rows.tail(limit)
    return rows.drop(columns=["isFraud", "isFlaggedFraud"], errors="ignore").to_dict("records")


def get_graph_context(account_id: str, as_of_step: float | None = None) -> dict:
    """Summarize account degree, distinct counterparties, and recent event history."""
    if not account_id:
        return {"account": account_id, "degree": 0, "unique_senders_to_dest": 0, "recent_transactions": []}
    frame = _frame()
    if as_of_step is not None:
        frame = frame.loc[frame.step <= as_of_step]
    incoming = frame.loc[frame.nameDest == account_id]
    outgoing = frame.loc[frame.nameOrig == account_id]
    counterparts = set(incoming.nameOrig.astype(str)) | set(outgoing.nameDest.astype(str))
    recent = get_account_history(account_id, 100, as_of_step)
    return {
        "account": account_id,
        "degree": len(counterparts),
        "unique_senders_to_dest": int(incoming.nameOrig.nunique()),
        "incoming_count": len(incoming),
        "outgoing_count": len(outgoing),
        "recent_transactions": recent,
    }
