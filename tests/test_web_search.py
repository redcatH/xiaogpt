"""Optional web search mode: trigger words, the notice, the tools payload, the timeout."""

import asyncio
import contextlib
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx2

from test_bot import completion
from xiaogpt.config import Config
from xiaogpt.xiaogpt import MiGPT

ZHIPU_WEB_SEARCH = [{"type": "web_search", "web_search": {"enable": True}}]


async def noop(*args, **kwargs):
    return None


def make_config(**options) -> Config:
    settings = dict(
        account="test",
        password="test",
        api_key="test",
        model="openai:test-model",
        hardware="S12A",
        mi_did="123",
        api_base="https://llm.example/v1",
        api_format="chat",
        stream=False,
        mute_xiaoai=True,
        search_keyword=["帮我查", "查一下"],
    )
    settings.update(options)
    return Config(**settings)


class SearchModeConfigTests(unittest.IsolatedAsyncioTestCase):
    def test_search_is_off_by_default(self):
        self.assertEqual(Config().search_keyword, ())
        self.assertEqual(Config().search_tools, ZHIPU_WEB_SEARCH)

    async def test_trigger_words_are_matched_anywhere_in_the_utterance(self):
        for config, expected in (
            (make_config(), True),
            (make_config(search_keyword=()), False),
        ):
            with self.subTest(enabled=bool(config.search_keyword)):
                bot = MiGPT(config)
                self.addAsyncCleanup(bot.close)
                self.assertEqual(bot.need_search("，帮我查一下明天的天气"), expected)
                self.assertEqual(bot.need_search("妈妈，天气帮我查一下"), expected)
                self.assertFalse(bot.need_search("你是谁"))


class SearchModeFlowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []

        async def respond(transport, request):
            self.requests.append(json.loads(request.content))
            return completion(self.requests[-1])

        patcher = patch.object(
            httpx2.AsyncHTTPTransport, "handle_async_request", respond
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def make_bot(self, **options) -> MiGPT:
        self.bot = MiGPT(make_config(**options))
        self.addAsyncCleanup(self.bot.close)
        # no login, no polling, nothing sent to the speaker; collect what would be spoken
        self.bot.init_all_data = noop
        self.bot.poll_latest_ask = noop
        self.bot.stop_if_xiaoai_is_playing = noop
        self.bot.do_tts = AsyncMock()
        self.spoken = []
        self.answered = asyncio.Event()

        async def speak(text_stream):
            self.spoken.extend([text async for text in text_stream])
            self.answered.set()

        self.bot.speak = speak
        return self.bot

    async def wait_until_listening(self):
        # run_forever sets the event right before it blocks on the record queue
        for _ in range(300):
            await asyncio.sleep(0.01)
            if self.bot.polling_event.is_set():
                return
        self.fail("run_forever did not get back to listening")

    async def utter(self, text: str) -> None:
        task = asyncio.create_task(self.bot.run_forever())
        try:
            await self.wait_until_listening()
            self.bot.last_record.put_nowait({"query": text})
            try:
                await asyncio.wait_for(self.answered.wait(), 5)
            except TimeoutError:
                self.fail("run_forever did not finish answering")
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def test_searched_utterance_sends_tools_and_search_prompt(self):
        bot = await self.make_bot()
        await self.utter("请问帮我查一下明天的天气")
        bot.do_tts.assert_awaited_once_with(bot.config.search_notice)
        body = self.requests[-1]
        self.assertEqual(body["tools"], ZHIPU_WEB_SEARCH)
        system = body["messages"][0]
        self.assertEqual(system["role"], "system")
        self.assertTrue(system["content"].startswith(bot.config.prompt))
        self.assertTrue(system["content"].endswith(bot.config.search_prompt))
        self.assertEqual(self.spoken, ["ok"])

    async def test_plain_utterance_is_unchanged(self):
        bot = await self.make_bot()
        await self.utter("请问你是谁")
        bot.do_tts.assert_awaited_once_with("正在问test-model请耐心等待")
        body = self.requests[-1]
        self.assertNotIn("tools", body)
        self.assertEqual(
            body["messages"][0], {"role": "system", "content": bot.config.prompt}
        )
        self.assertEqual(self.spoken, ["ok"])

    async def test_tools_are_added_next_to_an_existing_extra_body(self):
        await self.make_bot(gpt_options={"extra_body": {"foo": 1}})
        await self.utter("请问帮我查一下天气")
        self.assertEqual(self.requests[-1]["foo"], 1)
        self.assertEqual(self.requests[-1]["tools"], ZHIPU_WEB_SEARCH)

    async def test_slow_search_gets_the_timeout_reply(self):
        async def slow(*args, **kwargs):
            await asyncio.sleep(5)
            return "late"

        bot = await self.make_bot(search_timeout=0.05)
        bot.chatbot.ask = slow
        await self.utter("请问帮我查一下天气")
        bot.do_tts.assert_awaited_once_with(bot.config.search_notice)
        self.assertEqual(self.spoken, [bot.config.search_timeout_reply])

    async def test_streaming_search_times_out_only_before_the_first_sentence(self):
        async def stalled(query, *, instructions="", **options):
            await asyncio.sleep(5)
            yield "late"

        async def slow_tail(query, *, instructions="", **options):
            yield "第一句。"
            await asyncio.sleep(0.3)
            yield "第二句。"

        for stream, expected in (
            (stalled, None),
            (slow_tail, ["第一句。", "第二句。"]),
        ):
            with self.subTest(stream=stream.__name__):
                bot = await self.make_bot(stream=True, search_timeout=0.1)
                bot.chatbot.ask_stream = stream
                await self.utter("请问帮我查一下天气")
                self.assertEqual(
                    self.spoken, expected or [bot.config.search_timeout_reply]
                )
