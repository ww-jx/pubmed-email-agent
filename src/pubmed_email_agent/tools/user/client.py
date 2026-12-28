from dataclasses import dataclass
from datetime import date

import markdown2
import resend
from resend.exceptions import ResendError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from src.pubmed_email_agent.logger import get_logger

logger = get_logger(__name__)


@dataclass
class UserFeedback:
    id: int
    created_at: date
    user_id: str
    pmid: str
    rating: int


@dataclass
class UserProfile:
    id: str
    email: str
    first_name: str
    last_name: str
    country: str
    city: str
    gender: str
    conditions: list[str]
    last_email_date: date | None
    subscribed: bool
    feedback: list[UserFeedback] | None = None


class UserTools:
    def __init__(
        self,
        db_connection_string: str,
        user_table: str,
        feedback_table: str,
        email_api_key: str,
        from_email: str,
    ):
        self.engine = create_async_engine(db_connection_string, poolclass=NullPool)
        self.user_table = user_table
        self.feedback_table = feedback_table

        resend.api_key = email_api_key  # sdk only reads key from module
        self.from_email = from_email

    async def get_all_user_ids(self) -> list[str]:
        """
        Retrieves list of all user IDs.
        """
        try:
            async with AsyncSession(self.engine) as session:
                result = await session.execute(
                    text(f"SELECT id FROM {self.user_table} ORDER BY id")
                )

                user_ids = [str(user_id) for user_id in result.scalars().all()]

                logger.info(f"Found {len(user_ids)} users.")
                return user_ids
        except Exception as e:
            logger.error(f"Error fetching all user IDs: {e}")
            return []

    async def get_user_profile(self, user_id: str) -> UserProfile | None:
        """
        Retrieves the profile of a user by their ID and returns a UserProfile object.
        """
        query = text(f"""
            SELECT 
                id, 
                email, 
                "firstName" AS first_name, 
                "lastName" AS last_name, 
                country, 
                city, 
                gender, 
                conditions,
                last_email_date,
                subscribed
            FROM {self.user_table} 
            WHERE id = :user_id
        """)

        try:
            async with AsyncSession(self.engine) as session:
                result = await session.execute(query, {"user_id": user_id})
                profile_data = result.mappings().first()

            if profile_data:
                return UserProfile(**profile_data)

            return None
        except Exception as e:
            logger.warning(f"DB error or invalid format for ID '{user_id}': {e}")
            return None

    def send_email(
        self, to_email: str, subject: str, body: str, unsubscribe_url: str
    ) -> bool:
        """
        Sends an email to the specified recipient
        """
        try:
            resend.Emails.send(
                {
                    "from": self.from_email,
                    "to": to_email,
                    "subject": subject,
                    "html": markdown2.markdown(body),
                    # show unsubscribe button in mail client (rfc 8058)
                    "headers": {
                        "List-Unsubscribe": f"<{unsubscribe_url}>",
                        "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
                    },
                }
            )
            return True
        except ResendError as e:
            # exclude message, as it can contain email addresses
            logger.error(f"Error sending email: {e.code} {e.error_type}")
            return False

    async def update_last_email_date(self, user_id: str) -> bool:
        """
        Updates the last email date
        """
        query = text(f"""
            UPDATE {self.user_table}
            SET last_email_date = NOW()
            WHERE id = :user_id
        """)

        try:
            async with AsyncSession(self.engine) as session:
                await session.execute(query, {"user_id": user_id})
                await session.commit()
            return True
        except Exception as e:
            logger.error(f"Error updating last_email_date for user {user_id}: {e}")
            return False

    async def get_user_feedback(self, user_id: str) -> list[UserFeedback]:
        """
        Retrieves feedback for a specific user.
        """
        query = text(f"""
            SELECT 
                id, 
                created_at, 
                user_id, 
                pmid, 
                rating
            FROM {self.feedback_table}
            WHERE user_id = :user_id
            ORDER BY created_at DESC
        """)

        try:
            async with AsyncSession(self.engine) as session:
                result = await session.execute(query, {"user_id": user_id})
                feedback_entries = [
                    UserFeedback(**row) for row in result.mappings().all()
                ]

            return feedback_entries
        except Exception as e:
            logger.error(f"Error fetching feedback for user {user_id}: {e}")
            return []

    async def upsert_article_embedding(
        self, pmid: str, title: str, abstract: str, embedding: list[float]
    ):
        query = text("""
            INSERT INTO article_embeddings (pmid, title, abstract, embedding)
            VALUES (:pmid, :title, :abstract, :embedding)
            ON CONFLICT (pmid) DO UPDATE SET
                title = EXCLUDED.title,
                abstract = EXCLUDED.abstract,
                embedding = EXCLUDED.embedding
        """)  # database naturally grows more with more users
        try:
            async with AsyncSession(self.engine) as session:
                await session.execute(
                    query,
                    {
                        "pmid": pmid,
                        "title": title,
                        "abstract": abstract,
                        "embedding": str(embedding),
                    },
                )
                await session.commit()
        except Exception as e:
            logger.error(f"Error upserting article embedding for PMID {pmid}: {e}")

    async def search_similar_pmids(
        self, query_embedding: list[float], limit: int = 3
    ) -> list[str]:
        """
        call match_articles RPC function to get related PMIDs
        in prod, could upload entire pubmed database as embeddings instead of cold start
        """
        query = text("""
            SELECT pmid FROM match_articles(:query_embedding, :match_threshold, :match_count)
        """)
        try:
            async with AsyncSession(self.engine) as session:
                result = await session.execute(
                    query,
                    {
                        "query_embedding": str(query_embedding),
                        "match_threshold": 0.0,
                        "match_count": limit,
                    },
                )
                return [row.pmid for row in result.all()]
        except Exception as e:
            logger.error(f"Error searching similar articles: {e}")
            return []
