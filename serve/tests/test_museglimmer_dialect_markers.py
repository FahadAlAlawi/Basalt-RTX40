"""Muse Glimmer 1.5's dialect, markers written as text: framing-token characters and tool markup inside a reply's
content stay in the body (moved out of test_museglimmer_dialect.py to keep that file under the line gate)."""
import json
import unittest

from serve.models.museglimmer import EOM, EOT, M_EOM, M_EOT, M_MESSAGE, M_START, MESSAGE, ROLE, START
from serve.tests.support import merged
from serve.tests.test_museglimmer_dialect import WEATHER, parse, parse_written


class QuotedMarkers(unittest.TestCase):
    """The parser reads the framing tokens by id (the Detokenizer's marks). A message that writes a marker's characters
    as text, most often reasoning about the reply format, keeps them in its body, whole and in any chunk size."""

    CHUNKS = (None, 1, 2, 5, 11)

    def text_of(self, events):
        return {kind: "".join(e.text for e in events if e.kind == kind) for kind in ("reasoning", "content")}

    def test_private_use_characters_are_not_framing_tokens(self):
        for char in "\U000f2602\U000f2603\U000f2604\U000f2605":
            value = "x" + char + "y"
            reply = (" to=self" + M_MESSAGE + value + M_EOM + M_START + "assistant to=user" + M_MESSAGE
                     + value + M_EOT)
            for chunk in (None, 1, 5):
                with self.subTest(char=ord(char), chunk=chunk):
                    self.assertEqual(merged(parse_written(reply, chunk)), [("reasoning", value), ("content", value)])

    def test_private_use_characters_in_tool_values(self):
        value = "x\U000f2602\U000f2603\U000f2604\U000f2605y"
        reply = (' to=get_weather' + M_MESSAGE + '<atem:invoke name="get_weather">'
                 '<atem:parameter name="city">' + value + '</atem:parameter></atem:invoke>' + M_EOT)
        for chunk in (None, 1, 5):
            for stream in (False, True):
                events = parse_written(reply, chunk, WEATHER, stream_tools=stream)
                self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"city": value}])
                if stream:
                    self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")),
                                     {"city": value})

    def test_quoted_markers_stay_in_the_reasoning(self):
        quoted = "format: `<|eom|><|start|>assistant` suffix"
        reply = " to=self" + M_MESSAGE + quoted + M_EOM + M_START + "assistant to=user" + M_MESSAGE + "OK" + M_EOT
        for chunk in self.CHUNKS:
            self.assertEqual(self.text_of(parse_written(reply, chunk)), {"reasoning": quoted, "content": "OK"}, chunk)

    def test_a_quoted_message_marker_stays_in_the_reasoning(self):
        quoted = "the header ends at `<|message|>`"
        reply = " to=self" + M_MESSAGE + quoted + M_EOM + M_START + "assistant to=user" + M_MESSAGE + "OK" + M_EOT
        for chunk in self.CHUNKS:
            self.assertEqual(self.text_of(parse_written(reply, chunk)), {"reasoning": quoted, "content": "OK"}, chunk)

    def test_reasoning_that_quotes_markers_before_a_call(self):
        quoted = "Key: reasoning_close = EOM + START + ROLE  i.e. `<|eom|><|start|>assistant` . That should work?"
        call = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris'
                '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        reply = (" to=self" + M_MESSAGE + quoted + M_EOM + M_START + "assistant to=get_weather" + M_MESSAGE + call
                 + M_EOT)
        for chunk in self.CHUNKS:
            events = parse_written(reply, chunk, WEATHER)
            self.assertEqual(self.text_of(events), {"reasoning": quoted, "content": ""}, chunk)
            self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}), chunk)

    def test_quoted_markers_stay_in_the_answer_and_in_a_call(self):
        answer = "End the turn with `<|eot|>`, not `<|eom|>`."
        call = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">a<|eom|>'
                '<|start|>b</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        reply = (" to=user" + M_MESSAGE + answer + M_EOM + M_START + "assistant to=get_weather" + M_MESSAGE + call
                 + M_EOT)
        for chunk in self.CHUNKS:
            events = parse_written(reply, chunk, WEATHER)
            self.assertEqual(self.text_of(events), {"reasoning": "", "content": answer}, chunk)
            self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "a<|eom|><|start|>b"}), chunk)


class ToolMarkupInContent(unittest.TestCase):
    """A tool call body written in the answer channel: recovered as a call, never sent as prose (issue #83)."""

    TODO = [{"name": "todo_write", "description": "w", "parameters": {
        "type": "object", "properties": {"todos": {"type": "array", "items": {"type": "object"}}},
        "required": ["todos"]}}]
    TAIL = ('<atem:parameter name="todos">[{"content": "Verify file and present", "status": "in_progress"}]'
            '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n')
    WANT = {"todos": [{"content": "Verify file and present", "status": "in_progress"}]}
    CHUNKS = (None, 1, 3, 7)

    def test_orphaned_tail_in_answer_is_recovered_as_call(self):
        for recipient in ("user", "commentary"):
            for chunk in self.CHUNKS:
                events = parse(" to=" + recipient + MESSAGE + self.TAIL + EOT, chunk, self.TODO)
                self.assertFalse([e for e in events if e.kind == "content" and e.text], (recipient, chunk))
                self.assertEqual(merged(events)[-1], ("call", "todo_write", self.WANT), (recipient, chunk))
                self.assertNotIn("atem:", "".join(e.text or "" for e in events))

    def test_prose_before_orphaned_tail_is_kept(self):
        for chunk in self.CHUNKS:
            events = parse(" to=user" + MESSAGE + "Saved the file.\n" + self.TAIL + EOT, chunk, self.TODO)
            self.assertEqual(merged(events)[0], ("content", "Saved the file.\n"), chunk)
            self.assertEqual(merged(events)[-1], ("call", "todo_write", self.WANT), chunk)
            self.assertNotIn("atem:", "".join(e.text or "" for e in events))

    def test_complete_call_block_in_answer_is_parsed_as_call(self):
        call = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n')
        for chunk in self.CHUNKS:
            events = parse(" to=user" + MESSAGE + "Checking.\n" + call + EOT, chunk, WEATHER)
            self.assertEqual(merged(events)[0], ("content", "Checking.\n"), chunk)
            self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}), chunk)
            self.assertNotIn("atem:", "".join(e.text or "" for e in events))

    def test_a_tail_no_tool_owns_is_dropped(self):
        for chunk in self.CHUNKS:
            events = parse(" to=user" + MESSAGE + "Note.\n" + self.TAIL + EOT, chunk, WEATHER)
            self.assertEqual([x for x in merged(events) if x[0] == "call"], [], chunk)
            self.assertEqual([x for x in merged(events) if x[0] == "content"], [("content", "Note.\n")], chunk)
            self.assertNotIn("atem:", "".join(e.text or "" for e in events))

    def test_an_ambiguous_tail_is_not_recovered(self):
        tools = [self.TODO[0], {"name": "other", "parameters": {"type": "object", "properties": {
            "todos": {"type": "array"}}, "required": ["todos"]}}]
        for chunk in self.CHUNKS:
            events = parse(" to=user" + MESSAGE + self.TAIL + EOT, chunk, tools)
            self.assertFalse([x for x in merged(events) if x[0] == "call"], chunk)
            self.assertFalse([e for e in events if e.kind == "content" and e.text], chunk)

    def test_an_unmatched_tag_is_not_content(self):
        for chunk in self.CHUNKS:
            events = parse(" to=user" + MESSAGE + "Use <atem:function_calls> to start a call." + EOT, chunk, WEATHER)
            text = "".join(e.text or "" for e in events if e.kind == "content")
            self.assertNotIn("atem:", text, chunk)
            self.assertIn("to start a call.", text, chunk)


if __name__ == "__main__":
    unittest.main()
