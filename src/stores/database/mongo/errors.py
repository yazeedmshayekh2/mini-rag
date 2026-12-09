"""Turn 'MongoDB went away' into our DatabaseUnavailableError, for every repository method."""

import functools
import inspect

from pymongo.errors import ConnectionFailure

from src.domain.errors import DatabaseUnavailableError


def _wrap_coroutine(method):
    @functools.wraps(method)
    async def wrapper(*args, **kwargs):
        try:
            return await method(*args, **kwargs)
        except ConnectionFailure as e:
            raise DatabaseUnavailableError(f"MongoDB unavailable: {e}") from e

    return wrapper


def _wrap_async_generator(method):
    @functools.wraps(method)
    async def wrapper(*args, **kwargs):
        try:
            async for item in method(*args, **kwargs):
                yield item
        except ConnectionFailure as e:
            raise DatabaseUnavailableError(f"MongoDB unavailable: {e}") from e

    return wrapper


def translate_connection_errors(cls):
    """Class decorator: wrap every async method defined in the class."""
    for name, attribute in list(vars(cls).items()):
        if inspect.iscoroutinefunction(attribute):
            setattr(cls, name, _wrap_coroutine(attribute))
        elif inspect.isasyncgenfunction(attribute):
            setattr(cls, name, _wrap_async_generator(attribute))
    return cls
