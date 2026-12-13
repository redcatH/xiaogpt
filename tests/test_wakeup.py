"""A failed wake-up command must not crash the service."""

import asyncio
import contextlib
import unittest
from unittest.mock import AsyncMock, patch

from xiaogpt.config import Config
from xiaogpt.xiaogpt import MiGPT


class WakeupTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bot = MiGPT(
            Config(
                account="test",
                password="test",
                api_key="test",
                model="openai:test-model",
                hardware="S12A",
                mi_did="123",
                mute_xiaoai=True,
            )
        )

    async def asyncTearDown(self):
        await self.bot.close()

    async def test_wakeup_command_is_forwarded(self):
        with patch(
            "xiaogpt.xiaogpt.miio_command", AsyncMock(return_value={"code": 0})
        ) as command:
            self.assertEqual(await self.bot.wakeup_xiaoai(), {"code": 0})
        command.assert_awaited_once_with(self.bot.miio_service, "123", "5-5 小爱同学 0")

    async def test_failed_wakeup_is_not_fatal(self):
        with patch(
            "xiaogpt.xiaogpt.miio_command", AsyncMock(side_effect=Exception("-127"))
        ) as command:
            self.assertIsNone(await self.bot.wakeup_xiaoai())
        command.assert_awaited_once()

    async def test_conversation_mode_survives_failed_wakeup(self):
        async def noop(*args, **kwargs):
            return None

        # no login, no polling, nothing sent to the speaker
        self.bot.init_all_data = noop
        self.bot.poll_latest_ask = noop
        self.bot.stop_if_xiaoai_is_playing = noop
        with patch(
            "xiaogpt.xiaogpt.miio_command", AsyncMock(side_effect=Exception("-127"))
        ):
            task = asyncio.create_task(self.bot.run_forever())
            try:
                for _ in range(100):
                    await asyncio.sleep(0.01)
                    if self.bot.polling_event.is_set():
                        break
                self.bot.last_record.put_nowait(
                    {"query": self.bot.config.start_conversation}
                )
                await asyncio.sleep(0.1)
                self.assertTrue(self.bot.in_conversation)
                self.bot.last_record.put_nowait(
                    {"query": self.bot.config.end_conversation}
                )
                await asyncio.sleep(0.1)
                self.assertFalse(self.bot.in_conversation)
                self.assertFalse(task.done())
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
