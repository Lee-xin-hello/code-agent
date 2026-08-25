"""Provider 错误分类与重试引擎。

设计要点：
  - 分类：RetryableError（429/5xx/超时/网络）vs FatalError（401/403/400/404/422）。
    未知状态保守视为致命，避免无意义重试掩盖问题。
  - retry_call：致命错误立即上抛；可重试错误指数退避 + 抖动后重试。
  - sleep 可注入 → 测试零等待，可断言重试次数与退避序列。
"""
from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")


class ProviderError(RuntimeError):
    """Provider 层统一异常基类。"""


class RetryableError(ProviderError):
    """可重试：限流(429)、服务端错误(5xx)、超时、连接错误等瞬时故障。"""


class FatalError(ProviderError):
    """致命：鉴权(401/403)、请求非法(400/422)、资源不存在(404)等，重试无益。"""


# 明确的致命状态码；其余 429/5xx 视为可重试，未知一律保守视为致命
_FATAL_STATUS = frozenset({400, 401, 403, 404, 422})


def classify_status(status_code: int) -> type[ProviderError]:
    """按 HTTP 状态码判定异常类别。"""
    if status_code in _FATAL_STATUS:
        return FatalError
    if status_code == 429 or status_code >= 500:
        return RetryableError
    return FatalError  # 未知状态保守视为致命


def error_from_status(status_code: int, message: str) -> ProviderError:
    """由状态码构造对应异常实例。"""
    cls = classify_status(status_code)
    return cls(f"HTTP {status_code}: {message}")


def _backoff(attempt: int, base_delay: float, factor: float, jitter: float) -> float:
    """指数退避 + 抖动：base * factor^attempt +- 随机抖动（不小于 0）。"""
    delay = base_delay * (factor ** attempt)
    if jitter:
        delay += random.uniform(-jitter, jitter) * delay
    return max(0.0, delay)


def retry_call(
    fn: Callable[[], T],
    *,
    max_retries: int = 2,
    base_delay: float = 0.5,
    factor: float = 2.0,
    jitter: float = 0.1,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """带分类的重试执行器。

    - fn 抛 FatalError：立即上抛（不重试）。
    - fn 抛 RetryableError：退避等待后重试，直到次数用尽再抛最后一次错误。
    - fn 抛其它异常：视为可重试的网络类故障处理（保守重试一次也无妨），
      但为清晰起见此处不吞未知异常语义——统一按可重试对待，次数用尽后上抛。
    """
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except FatalError:
            raise
        except RetryableError as e:
            last_err = e
        except Exception as e:  # noqa: BLE001  网络/SDK 抛出的未包装异常按可重试处理
            last_err = e
        if attempt < max_retries:
            sleep(_backoff(attempt, base_delay, factor, jitter))
    assert last_err is not None
    raise last_err
