"""Quick check: can Python reach Postgres with the app's settings?

Run:  uv run python scripts/check_postgres.py
"""

import asyncio

from sqlalchemy import text

from src.helpers.config import get_settings
from src.stores.database.postgres.session import make_engine, make_session_factory


async def main() -> None:
    engine = make_engine(get_settings().POSTGRES_URL)
    try:
        # 1. borrow a raw connection from the pool
        async with engine.connect() as conn:
            version = (await conn.execute(text("SELECT version()"))).scalar_one()
            print("connected:", version.split(",")[0])

        # 2. the way repositories will work: one session = one unit of work
        session_factory = make_session_factory(engine)
        async with session_factory() as session:
            user, db = (
                await session.execute(text("SELECT current_user, current_database()"))
            ).one()
            print(f"session:   user={user} database={db}")

        print("pool:     ", engine.pool.status())
    finally:
        await engine.dispose()  # close every pooled connection


asyncio.run(main())
