"""Optional date injection: prepend today's date to the prompt."""

import json
import unittest
from datetime import datetime
from unittest.mock import patch

import httpx2

from test_bot import completion
from xiaogpt.bot import Chatbot
from xiaogpt.config import Config
from xiaogpt.utils import today_stamp


def make_config(**options) -> Config:
    return Config(
        account="test",
        password="test",
        api_key="test",
        model="openai:test-model",
        **options,
    )


class TodayStampTests(unittest.TestCase):
    def test_stamp_states_date_and_weekday(self):
        cases = {
            datetime(2026, 12, 13): "今天是2026年12月13日，星期日。",
            datetime(2026, 12, 14): "今天是2026年12月14日，星期一。",
            datetime(2027, 1, 1): "今天是2027年1月1日，星期五。",
        }
        for now, expected in cases.items():
            with self.subTest(now=now), patch("xiaogpt.utils.datetime") as clock:
                clock.now.return_value = now
                self.assertEqual(today_stamp(), expected)


class DateInjectionTests(unittest.IsolatedAsyncioTestCase):
    async def make_bot(self, **options) -> Chatbot:
        bot = Chatbot(make_config(**options))
        self.addAsyncCleanup(bot.close)
        return bot

    async def test_date_is_prepended_only_when_enabled(self):
        bot = await self.make_bot()
        self.assertEqual(bot._messages("你好")[0].text, bot.config.prompt)
        bot = await self.make_bot(inject_date=True)
        system = bot._messages("你好")[0].text
        self.assertTrue(system.startswith(today_stamp()))
        self.assertTrue(system.endswith(bot.config.prompt))

    async def test_date_is_sent_even_without_a_prompt(self):
        bot = await self.make_bot(prompt="", inject_date=True)
        self.assertEqual(bot._messages("你好")[0].text, today_stamp())
        bot = await self.make_bot(prompt="")
        self.assertEqual([m.role for m in bot._messages("你好")], ["user"])

    async def test_date_reaches_the_request(self):
        requests = []

        async def respond(transport, request):
            requests.append(json.loads(request.content))
            return completion(requests[-1])

        with patch.object(httpx2.AsyncHTTPTransport, "handle_async_request", respond):
            bot = Chatbot(
                make_config(
                    inject_date=True,
                    api_base="https://llm.example/v1",
                    api_format="chat",
                )
            )
            self.addAsyncCleanup(bot.close)
            await bot.ask("我几岁了")
        system = requests[0]["messages"][0]
        self.assertEqual(system["role"], "system")
        self.assertTrue(system["content"].startswith(today_stamp()))
        self.assertTrue(system["content"].endswith(bot.config.prompt))
