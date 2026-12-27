from unittest.mock import MagicMock

import pytest

from src.pubmed_email_agent import tracing


@pytest.mark.parametrize("payload_filter", ["hide_inputs", "hide_outputs"])
def test_traces_exclude_user_profile(monkeypatch, payload_filter):
    client_class = MagicMock()
    configure = MagicMock()
    monkeypatch.setattr(tracing, "Client", client_class)
    monkeypatch.setattr(tracing, "configure", configure)

    tracing.configure_tracing()

    remove_personal_data = client_class.call_args.kwargs[payload_filter]
    state = {"user_id": "user-123", "user_profile": "private"}

    assert remove_personal_data(state) == {"user_id": "user-123"}
    configure.assert_called_once_with(client=client_class.return_value)
