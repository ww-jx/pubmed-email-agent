from unittest.mock import MagicMock

import pytest
import resend
from resend.exceptions import ResendError

from src.pubmed_email_agent.tools.user.client import UserTools


@pytest.fixture
def user_tools(monkeypatch):
    monkeypatch.setattr(resend.Emails, "send", MagicMock())
    return UserTools(
        db_connection_string="postgresql+asyncpg://localhost/unused",
        user_table="users",
        feedback_table="article_feedback",
        email_api_key="mock_key",
        from_email="sender@example.com",
    )


def test_send_email_sets_one_click_unsubscribe_headers(user_tools):
    url = "https://test.com/unsubscribe?token=abc"

    assert user_tools.send_email("jane@example.com", "Subject", "**Hi**", url)

    # header values required by rfc 8058
    params = resend.Emails.send.call_args.args[0]
    assert params["to"] == "jane@example.com"
    assert params["headers"] == {
        "List-Unsubscribe": f"<{url}>",
        "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
    }


def test_send_failure_does_not_log_email_address(user_tools, caplog):
    resend.Emails.send.side_effect = ResendError(
        code=403,
        error_type="validation_error",
        message="cannot send to jane@example.com",
        suggested_action="",
    )

    assert not user_tools.send_email("jane@example.com", "Subject", "Hi", "https://x")
    assert "validation_error" in caplog.text
    assert "jane@example.com" not in caplog.text
