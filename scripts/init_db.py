"""Standalone script to initialize PostgreSQL tables for local development."""

import asyncio

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db.database import close_db, init_db


async def main() -> None:
    settings = get_settings()
    configure_logging(log_level=settings.log_level, log_json=settings.log_json)
    logger = get_logger(__name__)
    logger.info("initializing_database", url=settings.database_url.split("@")[-1])
    try:
        await init_db()
    finally:
        await close_db()


if __name__ == "__main__":
    asyncio.run(main())
