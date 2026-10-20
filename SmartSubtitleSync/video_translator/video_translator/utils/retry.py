import asyncio
from functools import wraps
from typing import Any, Callable


class MaxRetryExceeded(Exception):
    pass


def async_retry(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff: float = 2.0,
    retry_on: tuple[type[Exception], ...] = (Exception,),
):
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_error = None
            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except retry_on as e:
                    last_error = e
                    if attempt == max_retries:
                        break
                    delay = min(base_delay * (backoff ** attempt), max_delay)
                    await asyncio.sleep(delay)
                except Exception:
                    raise
            raise MaxRetryExceeded(
                f"{func.__name__} failed after {max_retries} retries"
            ) from last_error
        return wrapper
    return decorator
