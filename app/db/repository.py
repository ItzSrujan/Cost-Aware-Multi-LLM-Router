"""Repository layer encapsulating PostgreSQL read/write queries."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import RequestLog


class RequestLogRepository:
    """Data-access helper for `request_logs` table."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, log: RequestLog) -> RequestLog:
        """Persist a new request log row and return it with generated defaults."""
        self._session.add(log)
        await self._session.commit()
        await self._session.refresh(log)
        return log

    async def list_recent(self, limit: int = 50) -> list[RequestLog]:
        """Return the most recent request logs ordered newest-first."""
        stmt = select(RequestLog).order_by(RequestLog.created_at.desc()).limit(limit)
        result = await self._session.execute(stmt)
        return list(result.scalars().all())
