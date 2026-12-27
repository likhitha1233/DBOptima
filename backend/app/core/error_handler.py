"""Error handling decorators and helpers used by the backend modules."""

import functools
import logging
import time
import traceback
from datetime import datetime
from typing import Any, Callable, Optional, Union

logger = logging.getLogger(__name__)


class ErrorHandler:
    """Collects error statistics and logs exceptions."""

    def __init__(self, logger_name: str = None):
        self.logger = logging.getLogger(logger_name or __name__)
        self.error_stats = {"total_errors": 0, "error_types": {}, "last_error": None}

    def handle_exception(
        self,
        exception: Exception,
        context: str = None,
        user_message: str = None,
        fallback_value: Any = None,
        reraise: bool = False,
    ) -> Any:
        self.error_stats["total_errors"] += 1
        error_type = type(exception).__name__
        self.error_stats["error_types"][error_type] = (
            self.error_stats["error_types"].get(error_type, 0) + 1
        )
        self.error_stats["last_error"] = {
            "type": error_type,
            "message": str(exception),
            "context": context,
            "timestamp": datetime.now().isoformat(),
        }
        self.logger.error(
            "Error in %s: %s: %s", context or "unknown", error_type, exception
        )
        if reraise:
            raise exception
        if user_message:
            return {"error": user_message, "context": context}
        return fallback_value


error_handler = ErrorHandler()


def handle_errors(
    func: Optional[Callable] = None,
    *,
    context: str = None,
    user_message: str = None,
    fallback_value: Any = None,
    reraise: bool = False,
    log_level: str = "ERROR",
):
    """Decorator that routes exceptions through ``error_handler``."""

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if reraise:
                    raise
                if log_level.upper() != "ERROR":
                    logger.log(getattr(logging, log_level.upper(), logging.ERROR), "%s", exc)
                return error_handler.handle_exception(
                    exc,
                    context=context or fn.__name__,
                    user_message=user_message,
                    fallback_value=fallback_value,
                    reraise=reraise,
                )

        return wrapper

    if func is not None:
        return decorator(func)
    return decorator


def retry_on_failure(
    max_attempts: int = 3,
    delay: float = 0.5,
    exceptions: Union[type, tuple] = Exception,
):
    """Retry a function on the given exception types."""

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(max_attempts):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:
                    last_error = exc
                    if attempt + 1 < max_attempts:
                        time.sleep(delay)
            raise last_error

        return wrapper

    return decorator


def safe_execute(
    func: Callable, *args, default: Any = None, context: str = None, **kwargs
) -> Any:
    """Call func and return default on error."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        logger.error("safe_execute failed in %s: %s\n%s", context, exc, traceback.format_exc())
        return default


def log_performance(func: Callable) -> Callable:
    """Log the wall-clock time of each call."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            logger.debug("%s took %.4fs", func.__name__, time.perf_counter() - start)

    return wrapper
