import asyncio

from src.helpers.config import get_settings
from src.stores.vectordb.providers.PgVectorProvider import PgVectorProvider
from src.stores.vectordb.VectorDBExceptions import CollectionNotFoundError
from src.stores.vectordb.VectorDBSchemas import CollectionSpec

# TEMPORARY: Python refuses to build a class with missing abstract methods
PgVectorProvider.__abstractmethods__ = frozenset()


async def main():
    store = PgVectorProvider(get_settings().POSTGRES_URL)
    await store.connect()
    spec = CollectionSpec(name="try_box", vector_size=3)

    await store.ensure_collection(spec)
    await store.ensure_collection(spec)  # twice on purpose
    print(await store.get_collection_info("try_box"))

    await store.delete_collection("try_box")
    try:
        await store.get_collection_info("try_box")
    except CollectionNotFoundError as e:
        print("Gone:", e)

    await store.close()


asyncio.run(main())