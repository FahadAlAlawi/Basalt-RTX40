"""Where an argument of a Muse Glimmer call ends: the format escapes no value, so one can hold the format's own tags."""
from __future__ import annotations

import re
from enum import Enum

from serve import frontend

CALLS = "<atem:function_calls>"
CALLS_END = "</atem:function_calls>"
INVOKE_END = "</atem:invoke>"
PARAM_END = "</atem:parameter>"
PARAM_START = "<atem:parameter"
INVOKE_HEAD = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)">')
PARAM_HEAD = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>')
_GAP = r"[ \t\r\n\v\f]*"        # what may stand between two tags, as the engine's grammar reads it
_GAP_RUN = re.compile(_GAP)
_NESTED_TAG = re.compile(f"(?P<param>{PARAM_HEAD.pattern})|(?P<invoke>{INVOKE_HEAD.pattern})|(?P<close>{INVOKE_END})")
_CALL_END = re.compile(f"(?:{INVOKE_END}{_GAP})?{CALLS_END}|{INVOKE_END}")
_CLOSES = re.compile(f"{PARAM_END}{_GAP}(?:{INVOKE_END}|{CALLS_END})")     # a value's close at the end of a call
_INVOKE = f"{INVOKE_HEAD.pattern}{_GAP}(?:{PARAM_HEAD.pattern}|{INVOKE_END})"     # one that has begun, not a lone tag
_NEXT_CALL = re.compile(f"(?:{CALLS}{_GAP})?{_INVOKE}")
_CLOSES_OR_BLOCK = re.compile(f"{CALLS}{_GAP}{_INVOKE}|{_CLOSES.pattern}")
_JSON_STRING_EDGE = re.compile(r'\\.|"', re.S)


def unescape(s: str) -> str:
    """An attribute's text."""
    return (s.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">")
            .replace("&amp;", "&"))


def partial_tag(s: str, tag: str) -> bool:
    return tag.startswith(s) or (s.startswith(tag) and ">" not in s)


class Close(Enum):
    """What a `</atem:parameter>` inside a value is."""
    END = 0         # the value's end
    TEXT = 1        # part of the value
    WAIT = 2        # undecided until more of the message is there
    BROKEN = 3      # the value's end is lost: the call cannot be trusted


def properties(tool: dict | None) -> dict:
    """A tool's parameter schemas by name, references followed. A missing target is the empty schema, as in the grammar."""
    props = frontend._tool_properties(tool)
    for name, schema in props.items():
        if isinstance(schema, dict) and "$ref" in schema:
            target = frontend._deref(tool["parameters"], schema)
            props[name] = target if isinstance(target, dict) else {}
    return props


def _can_follow(tool: dict | None, given: set, name: str) -> bool:
    """Whether a call that has the arguments `given` can go on with `name`: the grammar takes a required one once, any other
    declared one again, and one that is not declared where the schema says so."""
    params = (tool or {}).get("parameters")
    if not isinstance(params, dict):
        return True
    if name in properties(tool):
        return name not in given or name not in (params.get("required") or ())
    return params.get("additionalProperties", "properties" not in params) is not False


def decode(value: str, schema) -> object:
    """A value's text as its declared type. A string where an object is allowed too is written as it is, quotes included."""
    if frontend._string_object_union(schema) and not frontend._starts_json_object(value):
        return value
    return frontend._decode_param(value, schema)


def _holds_text(schema, value: str) -> bool:
    """True when `value`, of this schema, is free text, whose literal closing tags only the rest of the message tells apart."""
    if frontend._string_object_union(schema):
        return not frontend._starts_json_object(value)
    return frontend._text_kinds(schema)[0] or not isinstance(schema, dict) or not any(
        k in schema for k in ("type", "enum", "const", "properties", "items", "anyOf", "oneOf", "allOf", "$ref"))


class ValueEnd:
    """Finds the `</atem:parameter>` that ends a value. A value is not escaped, so it can hold the format's own tags.
    A close ends it when the rest of a call follows, and is text when it closes a tag that the value itself opened or
    when the call closes again later in the message. The engine's grammar has the same rule (schema_free_text.cpp).
    A JSON object, array or string ends at the first close outside its strings.
    A value whose end stays ambiguous breaks the call: a changed argument must not look complete.
    `block_end`: the tag that ends the call's block in answer text, where another block can follow anywhere."""

    def __init__(self, tool: dict | None, key: str, args, block_end: str = ""):
        self.tool = tool
        self.schema = properties(tool).get(key)
        self.holds_text: bool | None = None     # known once the value's start is there
        self.json = self.in_string = False      # a JSON object, array or string, and whether a string is open
        self.given = {*args, key}       # the call's arguments up to and with this one
        self.block_end = block_end
        self.params = self.invokes = 0  # the value's own tags still open
        self.passed = False             # a close was read as text

    def text(self, value: str) -> None:
        """Take the value's text from the last close to the next one."""
        if self.holds_text is None:
            self.holds_text = _holds_text(self.schema, value)
            self.json = not self.holds_text and value.lstrip()[:1] in ("{", "[", '"')
        if self.json:
            for edge in _JSON_STRING_EDGE.finditer(value):
                self.in_string ^= edge.group() == '"'
        if not self.holds_text or "atem:" not in value:
            return
        for tag in _NESTED_TAG.finditer(value):
            if tag.group("param"):
                self.params += 1
            elif tag.group("invoke"):
                self.invokes += 1
            else:
                self.invokes = max(self.invokes - 1, 0)

    def judge(self, text: str, at: int, stop: int, final: bool) -> Close:
        """The close before `at` in a message that ends at `stop`; `final`: no more of the message comes."""
        if self.json and self.in_string:
            return Close.TEXT
        found = self._judge(text, at, stop, final)
        if found is Close.TEXT:
            if not self.holds_text:
                return Close.END       # what follows is stray text, which breaks the call
            self.params, self.passed = max(self.params - 1, 0), True
        return found

    def _judge(self, text: str, at: int, stop: int, final: bool) -> Close:
        at = _GAP_RUN.match(text, at, stop).end()
        if at == stop:
            return Close.END if final else Close.WAIT
        if head := PARAM_HEAD.match(text, at, stop):
            name = unescape(head.group(1))
            if self.params:             # the value quotes this one too, unless the call can take it
                return Close.BROKEN if _can_follow(self.tool, self.given, name) else Close.TEXT
            return Close.BROKEN if name in self.given else Close.END
        if end := _CALL_END.match(text, at, stop):
            return self._call_end(text, end.end(), stop, final)
        rest = text[at:min(stop, at + 512)]
        if any(tag.startswith(rest) for tag in (INVOKE_END, CALLS_END)) or partial_tag(rest, PARAM_START):
            return Close.END if final else Close.WAIT
        return Close.TEXT

    def _ends_block(self, text: str, at: int) -> bool:
        return self.block_end != "" and text.endswith(self.block_end, 0, at)

    def _call_end(self, text: str, at: int, stop: int, final: bool) -> Close:
        if not self.holds_text:
            return Close.END
        quoted = self.params > 0 and self.invokes > 0   # the end of a call that the value quotes
        after = _GAP_RUN.match(text, at, stop).end()
        block = text.startswith(CALLS, after, stop)
        if _NEXT_CALL.match(text, after, stop) and (not block or text.endswith(CALLS_END, 0, at)):
            if self.params and not quoted and not block:
                return Close.BROKEN
        elif again := (_CLOSES_OR_BLOCK if self._ends_block(text, at) else _CLOSES).search(text, at, stop):
            if not again.group().startswith(CALLS):
                return Close.TEXT
        elif not final:
            return Close.WAIT
        elif quoted or after < stop and not self._ends_block(text, at):
            return Close.BROKEN         # stray text after the call
        if quoted:
            return Close.TEXT
        return Close.BROKEN if self.params and self.passed else Close.END
