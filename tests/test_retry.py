import pytest
from video_translator.utils.retry import async_retry, MaxRetryExceeded


class TestAsyncRetry:
    async def test_success_first_try(self):
        call_count = 0

        @async_retry(max_retries=3, base_delay=0.01)
        async def succeed():
            nonlocal call_count
            call_count += 1
            return "ok"

        result = await succeed()
        assert result == "ok"
        assert call_count == 1

    async def test_retry_then_succeed(self):
        call_count = 0

        @async_retry(max_retries=3, base_delay=0.01, retry_on=(ValueError,))
        async def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("transient")
            return "recovered"

        result = await flaky()
        assert result == "recovered"
        assert call_count == 3

    async def test_exceed_max_retries(self):
        @async_retry(max_retries=2, base_delay=0.01, retry_on=(ValueError,))
        async def always_fail():
            raise ValueError("persistent")

        with pytest.raises(MaxRetryExceeded):
            await always_fail()

    async def test_non_retryable_error(self):
        @async_retry(max_retries=3, base_delay=0.01, retry_on=(ValueError,))
        async def raise_type_error():
            raise TypeError("not retryable")

        with pytest.raises(TypeError):
            await raise_type_error()
