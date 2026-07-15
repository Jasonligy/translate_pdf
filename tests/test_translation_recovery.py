from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from preserve_layout import CitationGroup, LayoutFrame, LayoutSpan, SemanticUnit, TranslationBatch
from translate_pdf import (
    PreparedCitation,
    _protected_tokens_are_valid,
    _restore_protected_tokens,
    _translate_citations_with_recovery,
    _translate_layout_with_recovery,
    load_layout_translations_for_render,
    prepare_citation_groups,
)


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
    def test_hybrid_citation_protects_metadata_and_restores_exactly(self) -> None:
        source = "- Upton, Anthony F., Finland in Crisis 1940-1941 (London, 1964)."
        frame = LayoutFrame(
            id="p0001-b001",
            page=1,
            bbox=(40, 100, 360, 130),
            text=source,
            lines=[source],
            line_bboxes=[(40, 100, 360, 130)],
            font_name="Times-Roman",
            font_size=9,
            color=0,
            flags=4,
            alignment="left",
            rotation=0,
            role="reference",
            translatable=True,
            image_overlap=0,
            spans=[
                LayoutSpan(
                    text="- Upton, Anthony F., ",
                    bbox=(40, 100, 135, 112),
                    origin=(40, 110),
                    font_name="Times-Roman",
                    font_size=9,
                    color=0,
                    flags=4,
                ),
                LayoutSpan(
                    text="Finland in Crisis 1940-1941",
                    bbox=(135, 100, 280, 112),
                    origin=(135, 110),
                    font_name="Times-Italic",
                    font_size=9,
                    color=0,
                    flags=6,
                ),
                LayoutSpan(
                    text=" (London, 1964).",
                    bbox=(280, 100, 360, 112),
                    origin=(280, 110),
                    font_name="Times-Roman",
                    font_size=9,
                    color=0,
                    flags=4,
                ),
            ],
        )
        group = CitationGroup(
            id="c0001-reference",
            role="reference",
            page=1,
            frame_ids=[frame.id],
            member_unit_ids=["u00001"],
            source_text=source,
            source_sha256="citation-source",
            word_count=8,
            char_count=len(source),
        )
        prepared = prepare_citation_groups([group], {frame.id: frame}, "hybrid")[0]
        self.assertIn("Finland in Crisis", prepared.protected_source)
        self.assertNotIn("Upton, Anthony F.", prepared.protected_source)
        self.assertNotIn("London, 1964", prepared.protected_source)
        translated = prepared.protected_source.replace(
            "Finland in Crisis", "危机中的芬兰"
        )
        self.assertTrue(
            _protected_tokens_are_valid(translated, prepared.protected_tokens)
        )
        restored = _restore_protected_tokens(translated, prepared.protected_tokens)
        self.assertIn("Upton, Anthony F.", restored)
        self.assertIn("(London, 1964)", restored)
        self.assertIn("危机中的芬兰", restored)

    def test_citation_recovery_retries_changed_protected_tokens(self) -> None:
        group = CitationGroup(
            id="c0001-reference",
            role="reference",
            page=1,
            frame_ids=["p0001-b001"],
            member_unit_ids=["u00001"],
            source_text="Author, Title (1964).",
            source_sha256="citation-source",
            word_count=3,
            char_count=21,
        )
        prepared = PreparedCitation(
            group=group,
            protected_source="⟦P0000⟧ Title ⟦P0001⟧",
            protected_tokens={"⟦P0000⟧": "Author,", "⟦P0001⟧": "(1964)."},
            parse_fallbacks=0,
        )
        client = SequenceClient(
            [
                _response({group.id: "作者 标题 (1964)."}, 8, 3),
                _response(
                    {group.id: "⟦P0000⟧ 中文标题 ⟦P0001⟧"}, 5, 2
                ),
            ]
        )
        args = _args()
        args.citation_policy = "hybrid"
        cached: dict[str, str] = {}
        result, usage, _cost, requests = _translate_citations_with_recovery(
            client,
            [group.id],
            {group.id: prepared},
            "",
            args,
            cached.update,
        )
        self.assertEqual(requests, 2)
        self.assertEqual(result, {group.id: "⟦P0000⟧ 中文标题 ⟦P0001⟧"})
        self.assertEqual(cached, result)
        self.assertEqual(usage["prompt_tokens"], 13)

    def test_render_only_body_cache_validates_source_hash(self) -> None:
        unit = _unit(1)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            cache_dir = root / "layout" / "translations"
            cache_dir.mkdir(parents=True)
            (cache_dir / f"{unit.id}.json").write_text(
                json.dumps(
                    {
                        "source_sha256": unit.source_sha256,
                        "model": "deepseek-v4-flash",
                        "translation": "缓存译文",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                load_layout_translations_for_render(
                    [unit], root, "deepseek-v4-flash"
                ),
                {unit.id: "缓存译文"},
            )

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
