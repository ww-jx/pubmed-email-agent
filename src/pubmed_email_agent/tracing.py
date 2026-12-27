from typing import Any

from langsmith import Client, configure


def _remove_user_profile(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != "user_profile"}


def configure_tracing() -> None:
    """remove user profile from all langsmith traces
    langgraph records full agent state for each node, which includes email address and feedback"""

    configure(
        client=Client(
            hide_inputs=_remove_user_profile, hide_outputs=_remove_user_profile
        )
    )
