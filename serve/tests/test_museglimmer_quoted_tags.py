"""Muse Glimmer arguments that hold the call format's own tags: whole where the message shows it, else no finished call."""
import itertools
import json
import random
import unittest

from serve.api.responses import Assembler
from serve.frontend import Event, ToolCall
from serve.models.museglimmer import GlimmerParser
from serve.tests.test_museglimmer_dialect import EOM, EOT, MESSAGE, START, parse, written

HEAD, INVOKE_END, CALLS, CALLS_END, PARAM_END = (
    '<atem:invoke name="edit">', "</atem:invoke>", "<atem:function_calls>", "</atem:function_calls>", "</atem:parameter>")
TEXT = {"type": "string"}
EDIT = [{"name": "edit", "parameters": {"type": "object", "required": ["old", "new"], "properties": {
    "old": TEXT, "new": TEXT, "note": {"type": ["string", "null"]}, "count": {"type": "integer"}, "any": {}}}}]
EXAMPLE = '<atem:parameter name="path">notes/a.txt</atem:parameter>'
QUOTED = f'{CALLS}\n<atem:invoke name="f">\n<atem:parameter name="a">1</atem:parameter>\n{INVOKE_END}\n{CALLS_END}'


def param(key, value):
    return f'<atem:parameter name="{key}">{value}{PARAM_END}'


def call(args, gap="\n"):
    body = gap.join([CALLS, HEAD, *(param(k, v if isinstance(v, str) else json.dumps(v)) for k, v in args), INVOKE_END])
    return " to=edit" + MESSAGE + body + gap + CALLS_END


def read(reply, stream=True, chunk=None):
    """(finished calls, streamed JSON, text)"""
    events = parse(reply, chunk, EDIT, stream_tools=stream)
    calls = [e.call.arguments for e in events if e.kind == "tool_call"]
    streamed = "".join(e.text for e in events if e.kind == "tool_args")
    return calls, streamed, "".join(e.text for e in events if e.kind == "content")


class QuotedTags(unittest.TestCase):
    def check(self, reply, calls, content=""):
        self.assertEqual(read(reply, stream=False)[::2], (calls, content), reply)
        for chunk in (None, *range(1, len(reply) + 1)):
            got, streamed, text = read(reply, chunk=chunk)
            self.assertEqual((got, text), (calls, content), (chunk, reply))
            if len(calls) == 1:
                self.assertEqual(streamed, json.dumps(calls[0], ensure_ascii=False, separators=(",", ":")), chunk)
            elif not calls and streamed:
                self.assertRaises(ValueError, json.loads, streamed)

    def test_a_value_keeps_the_tags_it_holds(self):
        values = (f"ends with {PARAM_END} here", f"alpha = 1\n{EXAMPLE}\nbeta = 2\n", EXAMPLE, f"{EXAMPLE}\n{EXAMPLE}\n",
                  f"close {PARAM_END}{INVOKE_END} and more", f"Example:\n{QUOTED}\nend", QUOTED, f"{QUOTED}\n{QUOTED}",
                  f"only {CALLS} opens", f"a {PARAM_END}\n{INVOKE_END}\n{CALLS_END} b", INVOKE_END, CALLS_END, PARAM_END)
        for value in values:
            for gap in ("\n", ""):
                self.check(call([("old", "x"), ("new", value)], gap) + EOT, [{"old": "x", "new": value}])
        for value in values[:4]:
            self.check(call([("old", value), ("new", "y")]) + EOT, [{"old": value, "new": "y"}])

    def test_a_lone_opening_tag_in_the_last_value_is_text(self):
        value = 'starts with <atem:parameter name="path"> here'
        self.check(call([("old", "x"), ("new", value)]) + EOT, [{"old": "x", "new": value}])

    def test_an_ambiguous_end_never_makes_a_finished_call(self):
        for args in ([("old", 'open <atem:parameter name="path"> tag'), ("new", "y")],
                     [("old", "x"), ("new", f"example:\n{EXAMPLE}\n<atem:parameter name=\"path\">b")],
                     [("old", "x"), ("old", "y"), ("new", "z")]):
            self.check(call(args) + EOT, [])
        # A message that stops right after a call its value quotes.
        self.check(" to=edit" + MESSAGE + f"{CALLS}\n{HEAD}\n<atem:parameter name=\"old\">{QUOTED}" + EOT, [])

    def test_stray_text_after_a_typed_value_breaks_the_call(self):
        self.check(call([("old", "x"), ("count", f"3{PARAM_END}4")]) + EOT, [])
        self.check(call([("old", "x"), ("count", 3), ("new", "y")]) + EOT, [{"old": "x", "count": 3, "new": "y"}])

    def test_nullable_and_untyped_values(self):
        for key in ("note", "any", "undeclared"):
            self.check(call([("old", "x"), (key, f"a {PARAM_END} b")]) + EOT, [{"old": "x", key: f"a {PARAM_END} b"}])
        self.check(call([("old", "x"), ("note", None)]) + EOT, [{"old": "x", "note": None}])

    def test_the_next_message_and_the_next_call_survive(self):
        value = f"a {PARAM_END} b"
        first, answer = call([("old", "x"), ("new", value)]), " to=user" + MESSAGE + "Done."
        for boundary in (EOM + START + "assistant", ""):
            self.check(first + boundary + answer + EOT, [{"old": "x", "new": value}], "Done.")
        cut = " to=edit" + MESSAGE + f'{CALLS}{HEAD}<atem:parameter name="old">never closed'
        for end in ("", PARAM_END, f"{PARAM_END}\n</atem:inv"):
            self.check(cut + end + EOM + START + "assistant" + answer + EOT, [], "Done.")
        both = first + EOM + START + "assistant" + call([("old", "p"), ("new", "q")]) + EOT
        for stream, chunk in itertools.product((True, False), (None, 1, 5)):
            self.assertEqual(read(both, stream, chunk)[0], [{"old": "x", "new": value}, {"old": "p", "new": "q"}])

    def test_a_whole_call_is_delivered_without_the_turns_end(self):
        reply = call([("old", "x"), ("new", "y")])
        for text in (reply, reply[:-len(CALLS_END)]):
            self.check(text, [{"old": "x", "new": "y"}])
        self.check(reply[:reply.rfind(INVOKE_END)], [])

    def test_a_finished_call_is_not_shown_before_the_message_ends(self):
        reply = call([("old", "x"), ("new", "y")])
        events = parse(reply + f" more{PARAM_END}{INVOKE_END}", None, EDIT)
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"],
                         [{"old": "x", "new": f"y{PARAM_END}\n{INVOKE_END}\n{CALLS_END} more"}])

    def test_calls_in_answer_text(self):
        value = f"a {PARAM_END}{INVOKE_END} b {EXAMPLE}"
        block = call([("old", "x"), ("new", value)]).split(MESSAGE, 1)[1]
        self.check(" to=user" + MESSAGE + "See.\n" + block + "\nafter" + EOT, [{"old": "x", "new": value}], "See.\n\nafter")
        cut = param("old", "x") + param("new", "before") + "after"
        self.assertEqual(read(" to=user" + MESSAGE + cut + EOT)[0], [])

    def test_tags_in_a_string_or_object_and_inside_json(self):
        close = PARAM_END + INVOKE_END
        mixed = {"anyOf": [TEXT, {"type": "object", "properties": {"a": {"type": "integer"}}}]}
        nested = {"type": "object", "properties": {"n": TEXT}}
        either = {"anyOf": [TEXT, {"type": "array", "items": TEXT}]}
        for value in (f"a{close} b", [f"a{close}", "b"]):
            self.check_finished(call([("x", json.dumps(value))]).split(MESSAGE, 1)[1], {"x": either}, [{"x": value}])
        for schema, value in ((mixed, f"prefix{close}suffix"), (mixed, {"a": 1}), (nested, {"n": f'p{close}s "q" \\'}),
                              ({"type": "array", "items": TEXT}, [f"a{close}", "b"])):
            tools = [{"name": "edit", "parameters": {"type": "object", "properties": {"x": schema}}}]
            for stream, chunk in itertools.product((True, False), (None, 1, 3, 7)):
                events = parse(call([("x", value)]) + EOT, chunk, tools, stream_tools=stream)
                self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"x": value}], (value, chunk))

    def test_markup_in_answer_text_never_becomes_another_call(self):
        tools = [{"name": "edit", "parameters": {"type": "object", "properties": {"x": TEXT}, "required": ["x"]}}]
        x, quoted = param("x", "a"), f"foo{PARAM_END}{INVOKE_END}post {CALLS} tail"
        block = f"{CALLS}\n{HEAD}\n%s\n{INVOKE_END}\n{CALLS_END}"
        for body, parallel, want in (
                (f'{CALLS}\n<atem:invoke name="other">\n{x}', True, []), (f"{CALLS}\n{HEAD}\n{x}", True, []),
                (f'<atem:invoke name="other">\n{x}\n{CALLS_END}', True, []), (f"{x}{x}{INVOKE_END}", True, []),
                (f"{x}\n{INVOKE_END}\n{CALLS_END}", True, ["a"]), (block % x + block % x, True, ["a", "a"]),
                (block % x + block % x, False, ["a"]), (block % param("x", quoted), True, [quoted])):
            for stream, chunk in itertools.product((True, False), (None, 1, 5)):
                parser = GlimmerParser(tools=tools, stream_tools=stream)
                parser.parallel_tools = parallel
                reply = written(" to=user" + MESSAGE + body + EOT)
                step = chunk or len(reply)
                events = [e for i in range(0, len(reply), step) for e in parser.feed(reply[i:i + step])] + parser.finish()
                self.assertEqual([e.call.arguments["x"] for e in events if e.kind == "tool_call"], want, (body, chunk))

    def finished(self, body, properties, chunk=None, stream=True, to="edit", capped=False, **schema):
        """The arguments of the finished calls of a message that holds `body`."""
        tools = [{"name": "edit", "parameters": {"type": "object", "properties": properties, **schema}}]
        parser = GlimmerParser(tools=tools, stream_tools=stream)
        reply = written(f" to={to}{MESSAGE}{body}" + ("" if capped else EOT))
        step = chunk or len(reply)
        events = [e for i in range(0, len(reply), step) for e in parser.feed(reply[i:i + step])] + parser.finish(capped=capped)
        return [e.call.arguments for e in events if e.kind == "tool_call"]

    def check_finished(self, body, properties, want, **options):
        for stream, chunk in itertools.product((True, False), (None, 1, 3, 7)):
            self.assertEqual(self.finished(body, properties, chunk, stream, **options), want, (body, chunk, stream))

    def test_a_parameter_the_tool_does_not_declare_is_not_folded_into_a_value(self):
        body = call([("x", '<atem:parameter name="inner">'), ("y", f"a{PARAM_END} more")]).split(MESSAGE, 1)[1]
        for schema in ({"additionalProperties": True}, {"additionalProperties": TEXT}):
            self.check_finished(body, {"x": TEXT}, [], **schema)
        two = call([("x", param("a", "1") + param("b", "2"))]).split(MESSAGE, 1)[1]
        self.check_finished(two, {"x": TEXT}, [{"x": param("a", "1") + param("b", "2")}])

    def test_a_repeated_optional_parameter_is_not_folded_into_a_value(self):
        opener = '<atem:parameter name="inner">'
        body = call([("x", opener), ("x", f"a{PARAM_END} more")]).split(MESSAGE, 1)[1]
        self.check_finished(body, {"x": TEXT}, [])
        # The grammar takes a required one once, so this names it as text.
        quoted = param("x", "1") + param("y", "2")
        body = call([("x", "a"), ("y", quoted)]).split(MESSAGE, 1)[1]
        self.check_finished(body, {"x": TEXT, "y": TEXT}, [{"x": "a", "y": quoted}], required=["x", "y"])

    def test_a_broken_next_call_does_not_finish_the_one_before(self):
        value = f"a{PARAM_END}{INVOKE_END}{HEAD}suffix"
        body = call([("x", value)]).split(MESSAGE, 1)[1]
        for to in ("edit", "user"):
            self.check_finished(body, {"x": TEXT}, [{"x": value}], to=to)
            for stream, cut in itertools.product((True, False), range(len(body))):
                self.assertIn(self.finished(body[:cut], {"x": TEXT}, None, stream, to, True), ([], [{"x": value}]), body[:cut])
        for follows in ("<atem:parameter>suffix", "<atem:parameters>", f"{PARAM_END} more"):
            self.check_finished(f"{CALLS}{HEAD}{param('x', 'a')}{INVOKE_END}{HEAD}{follows}", {"x": TEXT}, [])
        self.check_finished(f"{CALLS}{HEAD}{param('x', 'a')}{INVOKE_END}{CALLS_END} b{PARAM_END}", {"x": TEXT}, [])
        two = f"{CALLS}{HEAD}{param('x', 'a')}{INVOKE_END}{HEAD}{param('x', 'b')}{INVOKE_END}{CALLS_END}"
        self.check_finished(two, {"x": TEXT}, [{"x": "a"}, {"x": "b"}])

    def test_a_capped_reply_never_finishes_a_cut_value(self):
        value = f"a{PARAM_END}\n{INVOKE_END} b{PARAM_END}\n{INVOKE_END}\n{CALLS_END} c"
        body = call([("x", value)]).split(MESSAGE, 1)[1]
        for to, stream, cut in itertools.product(("edit", "user"), (True, False), range(len(body) + 1)):
            got = self.finished(body[:cut], {"x": TEXT}, None, stream, to, True)
            self.assertIn(got, ([], [{"x": value}]), (to, stream, body[:cut]))
        self.check_finished(call([("n", 3)]).split(MESSAGE, 1)[1], {"n": {"type": "integer"}}, [{"n": 3}], capped=True)

    def test_text_after_an_invokes_end_breaks_the_call(self):
        self.check_finished(f"{CALLS}\n{HEAD}\n{param('x', 'a')}\n{INVOKE_END}suffix{PARAM_END}", {"x": TEXT}, [])

    def test_a_tail_is_recovered_only_in_a_calls_order(self):
        x, y = param("x", "a"), param("y", "b")
        for body, want in ((f"{x}\n{y}\n{INVOKE_END}", [{"x": "a", "y": "b"}]), (f"{x}\n{INVOKE_END}\n{y}", []),
                           (f"{x}\n{INVOKE_END}\n{y}{CALLS_END}", []), (f"{INVOKE_END}\n{x}", []),
                           (f"{x}{INVOKE_END}{INVOKE_END}", []),
                           (param("x", f"see {CALLS}\n{HEAD}\n{param('x', 'inner')}")[:-len(PARAM_END)] + INVOKE_END + CALLS_END, []),
                           (param("x", "grep '<atem:' a.txt") + INVOKE_END, [{"x": "grep '<atem:' a.txt"}]),
                           (param("x", "<|message|>") + INVOKE_END, [{"x": "<|message|>"}])):
            self.check_finished(body, {"x": TEXT, "y": TEXT}, want, to="user")

    def test_a_string_beside_an_object_and_an_empty_schema_keep_their_text(self):
        mixed = {"anyOf": [TEXT, {"type": "object", "properties": {"a": {"type": "integer"}}}]}
        for value in ('"hi"', '"a\\nb"', "12", "null"):
            self.check_finished(call([("x", value)]).split(MESSAGE, 1)[1], {"x": mixed}, [{"x": value}])
        value = f"a{PARAM_END}{INVOKE_END}suffix"
        for target in ({"$defs": {"any": {}}}, {"$defs": {"any": {"description": "text"}}}, {}):
            body = call([("x", value)]).split(MESSAGE, 1)[1]
            self.check_finished(body, {"x": {"$ref": "#/$defs/any"}}, [{"x": value}], **target)

    def test_streamed_and_buffered_readings_agree(self):
        rng = random.Random(4956)
        parts = [CALLS, CALLS_END, HEAD, INVOKE_END, PARAM_END, '<atem:parameter name="new">', '<atem:parameter name="zz">',
                 "\n", " ", "text", "</atem:", "<", EXAMPLE]
        for _ in range(4000):
            value = "".join(rng.choices(parts, k=rng.randint(1, 7)))
            reply = call([("old", "x"), ("new", value)] if rng.random() < 0.5 else [("old", value), ("new", "y")]) + EOT
            buffered = read(reply, stream=False)[0]
            for chunk in (None, 1, rng.randint(2, 30)):
                calls, streamed, _ = read(reply, chunk=chunk)
                self.assertEqual(calls, buffered, (chunk, reply))
                if len(calls) == 1:
                    self.assertEqual(json.loads(streamed), calls[0], (chunk, reply))
                elif not calls and streamed:
                    self.assertRaises(ValueError, json.loads, streamed)


class CutCallStatus(unittest.TestCase):
    def test_a_cut_call_stays_incomplete_whatever_follows(self):
        cut, whole = ToolCall("edit", {}), ToolCall("edit", {"input": "x"})
        followers = {"reasoning": [Event("reasoning", "hm")], "content": [Event("content", "Done.")],
                     "announced call": [Event("tool_start", call=whole), Event("tool_call", call=whole)],
                     "unannounced call": [Event("tool_call", call=whole)], "nothing": []}
        for names in ({}, {"edit": (None, "edit", "custom")}, {"edit": (None, "edit", "tool_search")}):
            for label, events in followers.items():
                asm = Assembler({}, "m", 1, names, False)
                out = asm.start()
                for event in [Event("tool_start", call=cut), Event("tool_args", '{"old":"x', call=cut), *events]:
                    out += asm.feed(event)
                out += asm.finish({"finish": "stop", "completion_tokens": 1})
                self.assertEqual([i["status"] for i in asm.response["output"]],
                                 ["incomplete", "completed"][:1 + bool(events)], label)
                self.assertEqual((asm.response["status"], out[-1]["type"]), ("incomplete", "response.incomplete"), label)

    def test_a_custom_input_that_was_split_is_incomplete(self):
        for arguments, status in (({"input": "a"}, "completed"), ({"input": "a", "path": "b"}, "incomplete")):
            asm = Assembler({}, "m", 1, {"edit": (None, "edit", "custom")}, False)
            asm.feed(Event("tool_call", call=ToolCall("edit", arguments)))
            asm.finish({"finish": "stop", "completion_tokens": 1})
            self.assertEqual((asm.response["output"][0]["status"], asm.response["status"]), (status, status))

    def test_whole_calls_stay_completed(self):
        call_ = ToolCall("edit", {"old": "x"})
        asm = Assembler({}, "m", 1, {}, False)
        for event in (Event("tool_start", call=call_), Event("tool_call", call=call_), Event("content", "Done.")):
            asm.feed(event)
        self.assertEqual(asm.finish({"finish": "stop", "completion_tokens": 1})[-1]["type"], "response.completed")


if __name__ == "__main__":
    unittest.main()
