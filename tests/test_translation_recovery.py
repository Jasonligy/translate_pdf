from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from typing import Any

from preserve_layout import SemanticUnit, TranslationBatch
from translate_pdf import _translate_layout_with_recovery


def _unit(index: int) -> SemanticUnit:
    source = f"Source sentence {index}."
    return SemanticUnit(
        id=f"u{index:05d}",
        frame_ids=[f"p0001-f{index:04d}"],
        pages=[1],
        source_text=source,
        source_sha256=f"source-{index}",
        word_count=3,
        char_count=len(source),
        crosses_page=False,
    )


def _args(response_retries: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        model="deepseek-v4-flash",
        thinking=False,
        temperature=0.2,
        prompt=None,
        response_retries=response_retries,
    )


def _response(translations: dict[str, str], prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {"translations": translations}, ensure_ascii=False
                    )
                }
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }


class SequenceClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = responses
        self.payloads: list[dict[str, Any]] = []

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        return self.responses[len(self.payloads) - 1]


class SingletonOnlyClient:
    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        request = json.loads(payload["messages"][1]["content"])
        ids = [item["id"] for item in request["target_units"]]
        translations = {ids[0]: f"译文-{ids[0]}"} if len(ids) == 1 else {}
        return _response(translations, 1, len(translations))


class TranslationRecoveryTests(unittest.TestCase):
    def test_retries_only_omitted_id_and_keeps_partial_results(self) -> None:
        units = [_unit(1), _unit(2)]
        unit_map = {unit.id: unit for unit in units}
        batch = TranslationBatch(
            index=2,
            unit_ids=[unit.id for unit in units],
            word_count=6,
            char_count=sum(unit.char_count for unit in units),
        )
        client = SequenceClient(
            [
                _response({"u00001": "第一句。"}, 10, 4),
                _response({"u00002": "第二句。"}, 3, 2),
            ]
        )
        cached: dict[str, str] = {}
        callbacks: list[dict[str, str]] = []

        def save_partial(items: dict[str, str]) -> None:
            callbacks.append(dict(items))
            cached.update(items)

        result, usage, cost, request_count = _translate_layout_with_recovery(
            client,
            batch,
            batch.unit_ids,
            unit_map,
            [],
            [],
            "",
            _args(),
            save_partial,
        )

        requested_ids = []
        for payload in client.payloads:
            request = json.loads(payload["messages"][1]["content"])
            requested_ids.append([item["id"] for item in request["target_units"]])
        self.assertEqual(requested_ids, [["u00001", "u00002"], ["u00002"]])
        self.assertEqual(result, {"u00001": "第一句。", "u00002": "第二句。"})
        self.assertEqual(cached, result)
        self.assertEqual(callbacks, [{"u00001": "第一句。"}, {"u00002": "第二句。"}])
        self.assertEqual(usage["prompt_tokens"], 13)
        self.assertEqual(usage["completion_tokens"], 6)
        self.assertGreater(cost, 0)
        self.assertEqual(request_count, 2)

    def test_splits_unresolved_groups_until_singletons_succeed(self) -> None:
        units = [_unit(1), _unit(2), _unit(3)]
        unit_map = {unit.id: unit for unit in units}
        batch = TranslationBatch(
            index=7,
            unit_ids=[unit.id for unit in units],
            word_count=9,
            char_count=sum(unit.char_count for unit in units),
        )
        client = SingletonOnlyClient()
        cached: dict[str, str] = {}

        result, usage, _cost, request_count = _translate_layout_with_recovery(
            client,
            batch,
            batch.unit_ids,
            unit_map,
            [],
            [],
            "",
            _args(response_retries=0),
            cached.update,
        )

        self.assertEqual(set(result), set(batch.unit_ids))
        self.assertEqual(cached, result)
        self.assertEqual(usage["prompt_tokens"], request_count)
        self.assertEqual(request_count, 5)


if __name__ == "__main__":
    unittest.main()
