"""print signed feedback link to test record-feedback endpoint without sending email

    python make_link.py <user_id> <pmid> <rating>

opening link records rating in database that edge function uses
"""

import sys

from src.pubmed_email_agent.config import FEEDBACK_FUNCTION_URL, LINK_SIGNING_SECRET
from src.pubmed_email_agent.tools.llm.client import LLMTools

if len(sys.argv) != 4:
    sys.exit(__doc__)

user_id, pmid, rating = sys.argv[1:4]

if not FEEDBACK_FUNCTION_URL:
    sys.exit(
        "FEEDBACK_FUNCTION_URL is not set in .env, so the link would have no "
        "host. It is the edge function's own URL:\n"
        "  https://<project-ref>.supabase.co/functions/v1/record-feedback"
    )

# reuse LLMTools signer, so signature matches links in sent emails
# bypass __init__ as signing only needs link_signing_secret
tools = LLMTools.__new__(LLMTools)
tools.link_signing_secret = LINK_SIGNING_SECRET

print(
    tools._signed_link(
        FEEDBACK_FUNCTION_URL,
        {"user_id": user_id, "pmid": pmid, "rating": rating},
    )
)
