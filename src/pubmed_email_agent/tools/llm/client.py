import hashlib
import hmac
import html
import json
import math
import time
from typing import Any
from urllib.parse import urlencode

from fastembed import TextEmbedding
from langsmith import traceable
from openrouter import OpenRouter
from pubmedclient.models import ESearchRequest
from pydantic import BaseModel, Field

from src.pubmed_email_agent.agent.state import Summary
from src.pubmed_email_agent.logger import get_logger
from src.pubmed_email_agent.prompts import (
    EXTRACT_ARTICLE_INTENT,
    FORMAT_EMAIL_SYS,
    FORMAT_EMAIL_USER,
    GENERATE_QUERY_SYS,
    GENERATE_QUERY_USER,
    SUMMARIZE_ARTICLE_SYS,
    SUMMARIZE_ARTICLE_USER,
)
from src.pubmed_email_agent.templates import EMAIL_FOOTER, MEDICAL_DISCLAIMER

logger = get_logger(__name__)

LINK_TTL_SECONDS = 60 * 24 * 60 * 60


class LLMPubMedQuery(BaseModel):
    term: str = Field(
        description=(
            "The exact Entrez text query string to send to PubMed. "
            "You MUST use standard PubMed syntax and Boolean operators (AND, OR, NOT). "
            "Use field tags where appropriate, such as [MeSH Terms] or [Title/Abstract]. "
            'Example: \'("Diabetes Mellitus, Type 2"[MeSH Terms]) AND ("Diet"[Title/Abstract]) NOT ("mice"[Title/Abstract])\''
        )
    )


class LLMTools:
    def __init__(
        self,
        client: OpenRouter,
        model: str,
        feedback_function_url: str,
        unsubscribe_function_url: str,
        link_signing_secret: str,
    ):
        if not link_signing_secret:
            raise ValueError(
                "link_signing_secret is empty; an empty key signs nothing and "
                "leaves the feedback and unsubscribe links forgeable"
            )

        self.client = client
        self.model = model
        self.feedback_function_url = feedback_function_url
        self.unsubscribe_function_url = unsubscribe_function_url
        self.link_signing_secret = link_signing_secret

        self.embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

    @traceable(name="generate_search_query")
    async def generate_search_query(
        self,
        interests: list[str],
        negative_keywords: list[str],
        search_window: tuple[str, str],
        article_count: int = 5,
        previous_searches: list[dict] | None = None,
    ) -> ESearchRequest | None:
        """
        Generates PubMed search parameters
        """
        search_from_date, search_to_date = search_window

        user_content = GENERATE_QUERY_USER.format(
            interests=", ".join(interests),
            negative_keywords=negative_keywords,
            date=search_from_date,
            previous_searches=json.dumps(previous_searches, indent=2)
            if previous_searches
            else "None",
        )
        sys_instr = (
            GENERATE_QUERY_SYS + f"\n\nPUBMED API EXAMPLES:\n{ESearchRequest.__doc__}"
        )

        try:
            response = await self.client.chat.send_async(
                model=self.model,
                messages=[
                    {"role": "system", "content": sys_instr},
                    {"role": "user", "content": user_content},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "ESearchRequest",
                        "strict": False,
                        "schema": LLMPubMedQuery.model_json_schema(),
                    },
                },
            )

            llm_result = LLMPubMedQuery.model_validate_json(
                response.choices[0].message.content
            )

            req_obj = ESearchRequest(
                db="pubmed",
                term=llm_result.term,
                retmax=article_count,
                mindate=search_from_date,
                maxdate=search_to_date,
                datetype="edat",  # date pubmed indexed the entry
                retmode="json",
            )

            return req_obj
        except Exception as e:
            logger.error(f"Error generating PubMed query: {e}")
            return None

    @traceable(name="summarize_article")
    async def summarize_article(self, article_data: dict[str, Any]):
        """Summarizes the given article data."""
        user_content = SUMMARIZE_ARTICLE_USER.format(article_data=article_data)

        try:
            response = await self.client.chat.send_async(
                model=self.model,
                messages=[
                    {"role": "system", "content": SUMMARIZE_ARTICLE_SYS},
                    {"role": "user", "content": user_content},
                ],
            )

            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error summarizing article: {e}")
            return None

    @traceable(name="format_email")
    async def format_email(
        self,
        first_name: str,
        conditions: list[str],
        summaries: list[Summary],
    ) -> str | None:
        """
        Formats the email content based on the summary
        """
        try:
            user_content = FORMAT_EMAIL_USER.format(
                first_name=first_name,
                conditions=", ".join(conditions),
                summaries_json=json.dumps([dict(s) for s in summaries], indent=2),
            )

            response = await self.client.chat.send_async(
                model=self.model,
                messages=[
                    {"role": "system", "content": FORMAT_EMAIL_SYS},
                    {"role": "user", "content": user_content},
                ],
            )

            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"Error formatting email: {e}")
            return None

    @traceable(name="extract_article_intent")
    async def extract_article_intent(
        self, article_title: str, article_summary: str
    ) -> str:
        """get core intent of article as a paragraph"""
        user_content = f"Title: {article_title}\n\nSummary/Abstract: {article_summary}"

        try:
            response = await self.client.chat.send_async(
                model=self.model,
                messages=[
                    {"role": "system", "content": EXTRACT_ARTICLE_INTENT},
                    {"role": "user", "content": user_content},
                ],
            )

            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error extracting article intent: {e}")
            return ""

    def generate_embedding(self, text: str) -> list[float]:
        """384-dimensional embedding with fastembed"""

        embeddings = list(self.embedding_model.embed([text]))

        if embeddings:
            return embeddings[0].tolist()

        return []

    def compute_cosine_similarity(self, vec1, vec2) -> float:
        """cosine similarity between two vectors."""
        if len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2, strict=True))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))

        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def _sign(self, params: dict[str, str]) -> str:
        """
        HMAC-SHA256 over the parameters in lowercase hex
        """
        canonical = "&".join(f"{key}={params[key]}" for key in sorted(params))

        return hmac.new(
            self.link_signing_secret.encode(),
            canonical.encode(),
            hashlib.sha256,
        ).hexdigest()

    def _signed_link(self, base_url: str, params: dict[str, str]) -> str:
        """A link with expiry and signature"""
        params = params | {"exp": str(int(time.time()) + LINK_TTL_SECONDS)}
        query = urlencode(params | {"token": self._sign(params)})

        return f"{base_url}?{query}"

    def create_unsubscribe_url(self, user_id: str) -> str:
        return self._signed_link(self.unsubscribe_function_url, {"user_id": user_id})

    def create_email_footer(
        self, user_id: str, summaries: list[Summary], unsubscribe_url: str
    ) -> str:
        """build rating links, sign-off, disclaimer and unsubscribe link as html"""

        article_ratings = "\n".join(
            f"<p><b>{html.escape(summary['title'])}</b><br>"
            f"{self._create_rating_links(user_id, summary['pmid'])}</p>"
            for summary in summaries
        )

        return EMAIL_FOOTER.format(
            article_ratings=article_ratings,
            disclaimer=MEDICAL_DISCLAIMER,
            unsubscribe_url=unsubscribe_url,
        )

    def _create_rating_links(self, user_id: str, article_id: str) -> str:
        links = [
            f'<a href="{self._signed_link(self.feedback_function_url, {"user_id": user_id, "pmid": article_id, "rating": str(i)})}" '
            f'style="text-decoration: none; margin: 0 5px; font-size: 1.2em; color: #007bff;">{i}</a>'
            for i in range(1, 6)
        ]

        return " ".join(links)
