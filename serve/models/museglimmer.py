"""The Muse Glimmer dialect: the model's Jinja chat template, and a reply made of messages to recipients.

The prompt ends with `<|start|>assistant`; the model writes each message's header ` to=RECIPIENT<|message|>`, its body,
then `<|eom|>` (more messages follow, each opened with `<|start|>assistant`) or `<|eot|>` (the turn is over). Recipient
`self` is reasoning, `user` the answer, `commentary` text shown while the model goes on working, and any other name a
tool call whose body is

    <atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="KEY">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

a string value written as it is, any other as JSON. The template takes `reasoning_effort` as low, medium, high or xhigh
(a reasoning strength of 8, 32, 256 or 512) and has no switch that turns the reasoning off.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect
from serve.models.museglimmer_values import (CALLS, CALLS_END, INVOKE_END, INVOKE_HEAD as _INVOKE_HEAD, PARAM_END,
                                             PARAM_HEAD as _PARAM_HEAD, PARAM_START as _PARAM_START, Close, ValueEnd,
                                             decode, properties,
                                             partial_tag as _partial_tag, unescape)

BOS = "<|begin_of_text|>"
START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
END_TEXT = "<|end_of_text|>"
ROLE = "assistant"
IMAGE_PAD = "<|patch|>"
VIDEO_PAD = "<|video|>"
IMAGE_START, IMAGE_END = "<|image_start|>", "<|image_end|>"
VID_START, VID_END, VID_SEP = "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>"
OWN_TOKENS = (BOS, END_TEXT, START, MESSAGE, EOM, EOT, IMAGE_PAD, VIDEO_PAD)
MARK0 = 0xF2600                         # the marks of the dialect's own tokens while a message is rendered
FRAMING = (START, MESSAGE, EOM, EOT)    # the reply's framing tokens, which its parser reads by id
# The UTF-8 decoder can emit any private-use character. Only the parser sees these lone
# surrogates, one per framing id. Spell out misplaced tokens before returning their text.
MARK = {tag: chr(0xD800 + i) for i, tag in enumerate(FRAMING)}
_UNMARK = {ord(mark): tag for tag, mark in MARK.items()}
M_START, M_MESSAGE, M_EOM, M_EOT = (MARK[tag] for tag in FRAMING)
EFFORTS = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
_PARAM = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>', re.S)
_ATEM_TAG = re.compile(r"</?atem:[A-Za-z_][^>]*>")
_CALL_TAG = re.compile(_INVOKE_HEAD.pattern + "|" + _PARAM_HEAD.pattern + "|" + INVOKE_END + "|" + CALLS_END)
_OPENING = re.compile(f"{CALLS}|{_INVOKE_HEAD.pattern}|{_PARAM_HEAD.pattern}")
_CALL_CLOSE = re.compile(rf"\s*(?:{INVOKE_END}\s*(?:{CALLS_END}\s*)?|{CALLS_END}\s*)")
_INVOKE_START = "<atem:invoke"
_HEADER_STOPS = (MESSAGE, EOM, EOT, START)
_RECIPIENT = r"[A-Za-z_][A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]+)*"
_IDENT = r"[A-Za-z0-9_\-]+"
_CONSTRAIN = " constrain="
_BARE_HEADER_MAX = 512
_UNSAFE_EMPTY_SCHEMA_KEYS = (
    "$ref", "$dynamicRef", "allOf", "anyOf", "oneOf", "not",
    "if", "then", "else", "dependentRequired", "dependentSchemas", "dependencies",
)
_SUPPORTED_EMPTY_SCHEMA_URIS = frozenset({
    "http://json-schema.org/draft-04/schema",
    "https://json-schema.org/draft-04/schema",
    "http://json-schema.org/draft-06/schema",
    "https://json-schema.org/draft-06/schema",
    "http://json-schema.org/draft-07/schema",
    "https://json-schema.org/draft-07/schema",
    "http://json-schema.org/draft/2019-09/schema",
    "https://json-schema.org/draft/2019-09/schema",
    "http://json-schema.org/draft/2020-12/schema",
    "https://json-schema.org/draft/2020-12/schema",
})
_EXPLICIT_TO_HEADER = re.compile(rf"(?:{ROLE}\s+)?to=({_IDENT}(?:\.{_IDENT})*)(?:{_CONSTRAIN}{_IDENT})?")
# A header without `<|eom|><|start|>assistant` before it (Meta's framing makes `<|start|>assistant` optional).
_BARE_HEADER = re.compile(rf"\s?(?<![A-Za-z0-9_])to={_RECIPIENT}(?:{_CONSTRAIN}{_IDENT})?{M_MESSAGE}")
_BARE_START = re.compile(r"\s\Z|\s?(?<![A-Za-z0-9_])t")
_BARE_RECIP = re.compile(rf"\s?to={_RECIPIENT}")
_BARE_IDENT = re.compile(_IDENT)


def _is_word(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def _find_bare_header(buf: str, after: int) -> int:
    """Start index of the earliest bare header at/after `after` whose `to=...<|message|>` core is at most
    `_BARE_HEADER_MAX` characters (matching `_bare_tail`'s incremental lookback contract), or -1."""
    pos = after
    while h := _BARE_HEADER.search(buf, pos):
        # Count the spelled-out marker even though the detokenizer sends it as one character.
        core_len = h.end() - h.start() + len(MESSAGE) - 1 - (1 if buf[h.start()].isspace() else 0)
        if core_len <= _BARE_HEADER_MAX:
            return h.start()
        pos = h.start() + 1
    return -1


def _bare_tail(buf: str, prev_word: bool = False) -> int:
    """How many characters at the end of `buf` may still grow into a bare header of at most `_BARE_HEADER_MAX`
    core characters (held back while they stream; bounded so `self.buf` never grows past `_BARE_HEADER_MAX`)."""
    for m in _BARE_START.finditer(buf, max(0, len(buf) - _BARE_HEADER_MAX)):
        rest = buf[m.start():]
        if m.start() == 0 and prev_word and not rest[0].isspace():
            continue
        if rest.isspace() or "to=".startswith(rest.lstrip()):
            return len(rest)
        r = _BARE_RECIP.match(rest)
        if not r:
            continue
        core = len(rest) - (1 if rest[0].isspace() else 0)
        tail = rest[r.end():]
        if tail == ".":
            need = 1 + len(MESSAGE)
        elif not tail:
            need = len(MESSAGE)
        elif _CONSTRAIN.startswith(tail):
            need = len(_CONSTRAIN) - len(tail) + 1 + len(MESSAGE)
        elif tail.startswith(_CONSTRAIN):
            c = _BARE_IDENT.match(tail, len(_CONSTRAIN))
            if not c or c.end() != len(tail):
                continue
            need = len(MESSAGE)
        else:
            continue
        if core + need <= _BARE_HEADER_MAX:
            return len(rest)
    return 0


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _unmark(s: str) -> str:
    return s if s.isascii() else s.translate(_UNMARK)


def _allows_empty_object(schema) -> bool:
    """Whether `schema` clearly permits `{}` as tool arguments; complex or uncertain schemas return False."""
    if schema is None:
        return True
    if not isinstance(schema, dict):
        return False
    if any(k in schema for k in _UNSAFE_EMPTY_SCHEMA_KEYS):
        return False
    if "$schema" in schema:
        uri = schema["$schema"]
        if not isinstance(uri, str) or uri.rstrip("#") not in _SUPPORTED_EMPTY_SCHEMA_URIS:
            return False
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            return False
        if any(isinstance(v, dict) and v.get("required") is True for v in props.values()):
            return False
    if "type" in schema:
        kind = schema["type"]
        if isinstance(kind, str):
            if kind != "object":
                return False
        elif isinstance(kind, list):
            if "object" not in kind:
                return False
        else:
            return False
    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or len(req) > 0:
            return False
    if "minProperties" in schema:
        min_props = schema["minProperties"]
        if isinstance(min_props, bool) or not isinstance(min_props, int) or min_props > 0:
            return False
    if "maxProperties" in schema:
        max_props = schema["maxProperties"]
        if isinstance(max_props, bool) or not isinstance(max_props, int) or max_props < 0:
            return False
    if "const" in schema:
        if not isinstance(schema["const"], dict) or schema["const"] != {}:
            return False
    if "enum" in schema:
        vals = schema["enum"]
        if not isinstance(vals, list) or not any(isinstance(v, dict) and v == {} for v in vals):
            return False
    return True


def _unattr(s: str) -> str:
    """A name as the template's esc_attr wrote it, back to its text."""
    return unescape(_unmark(s))


def _read_calls(body: str, at: int, tools: dict, stop_at: str = "",
                prose: bool = False, final: bool = True) -> tuple[list[tuple[str, dict]] | None, int]:
    """The calls of `body` from `at`: ([(name, arguments)], where the reading ended). None in place of the list for a body
    without a call, -1 in place of the end for one whose last call is broken. `stop_at`: the tag to end after. `prose`: `body`
    is answer text. `final`: `body` ends where the message does, not where a cap cut it."""
    calls = []
    name, args = None, {}
    while tag := _CALL_TAG.search(body, at):
        invoke, param = tag.groups()
        # After a value only another parameter or the invoke close can follow. Never skip
        # stray text and present a truncated argument as a complete call.
        stray = name is not None and body[at:tag.start()].strip()
        if stray or args and (invoke is not None or tag.group() == CALLS_END):
            return calls, -1
        at = tag.end()
        if invoke is not None:
            # A fresh invoke can replace an unfinished header until the first argument starts.
            name = _unattr(invoke)
        elif tag.group() == CALLS_END:
            name = None
            if stop_at == CALLS_END:
                return calls or None, at
        elif name is None:
            continue
        elif param is None:
            calls.append((name, args))
            name, args = None, {}
            if stop_at == INVOKE_END:
                return calls, at
        else:
            key = _unattr(param)
            value = ValueEnd(tools.get(name), key, args, stop_at if prose else "")
            start = seen = at
            while True:
                end = body.find(PARAM_END, seen)
                if end < 0:
                    return calls, -1
                value.text(body[seen:end])
                seen = end + len(PARAM_END)
                found = value.judge(body, seen, len(body), final)
                if found in (Close.BROKEN, Close.WAIT):
                    return calls, -1
                if found is Close.END:
                    break
            args[key] = decode(_unmark(body[start:end]), value.schema)
            at = seen
    return (calls, -1) if args else (calls or None, at)


def parse_calls(body: str, tools: dict) -> list[tuple[str, dict]] | None:
    """The calls of a tool message's body: [(name, arguments)], or None for a body without a call."""
    return _read_calls(body, 0, tools)[0]


def _trail_space_end(text: str, end: int) -> int:
    """`end`, extended over trailing whitespace when only whitespace follows."""
    k = end
    while k < len(text) and text[k].isspace():
        k += 1
    return len(text) if k == len(text) else end


def recover_call(body: str, tools: dict) -> list[tuple[str, dict]] | None:
    """A tool call from an orphaned call tail (parameters without the opening tags), when one declared tool
    unambiguously owns every parameter written there; None otherwise. The tail must run to the call's closing tag."""
    params, at = [], len(body) - len(body.lstrip())
    while param := _PARAM.match(body, at):
        params.append(param)
        at = param.end() + len(body[param.end():]) - len(body[param.end():].lstrip())
    # Anything else before the close means that a call was opened, or a value cut at a `</atem:parameter>` of its own.
    # So does an opening tag inside a value: the close can be that of a call the value quotes.
    if not params or not _CALL_CLOSE.fullmatch(body, at) or any(_OPENING.search(p.group(2)) for p in params):
        return None
    keys = {_unattr(p.group(1)) for p in params}
    if len(keys) < len(params):
        return None
    matches = []
    for name, tool in tools.items():
        props = properties(tool)
        if not keys <= set(props):
            continue
        schema = tool.get("parameters") if isinstance(tool, dict) else None
        required = schema.get("required") if isinstance(schema, dict) else None
        if isinstance(required, list) and not set(required) <= keys:
            continue
        args = {_unattr(p.group(1)): decode(_unmark(p.group(2)), props.get(_unattr(p.group(1))))
                for p in params}
        matches.append((name, args))
    return matches if len(matches) == 1 else None

class GlimmerParser:
    """The reply's messages. `state` is "header" (a message's header is arriving), "reasoning" or "content" (a text
    message's body) or "call" (a tool message's body). Fed the Detokenizer's marks for the framing tokens
    (MuseGlimmer.marked_controls): the same characters written as ordinary text are text, so a message that quotes a
    marker keeps it."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "header"
        self.buf = ""
        self.stream_tools = stream_tools
        self.tools = {t.get("name"): t for t in tools or [] if isinstance(t, dict) and t.get("name")}
        self.recipient = ""
        self.forced_tool: str | None = None
        self.parallel_tools = True
        self._calls_emitted = 0
        self._explicit_to = False
        self.json_answer = False            # a JSON format: the answer is the value alone, so an update is not part of it
        self._prev_word = False
        self.ended = False                  # no more of the reply comes
        self.capped = False                 # a cap cut it, so its last message has no end
        self.header_prefix = ""   # the initial prompt already ends in <|start|>assistant
        self._reset_call()

    def message_prefix(self) -> str:
        """Finish a truncated header before inserting the required tool recipient."""
        if not self.buf:
            return self.header_prefix
        if ROLE.startswith(self.buf):
            return ROLE[len(self.buf):]
        # A recipient was already started. Abandon the partial header so its synthetic close cannot trigger a call.
        self.buf = ""
        return MESSAGE + EOM + START + ROLE

    def _reset_call(self) -> None:
        self.sub = "between"
        self.call = None
        self.args = {}
        self.first = True
        self.key = ""
        self.text_value = False
        self.raw = ""
        self.value_end = None       # the open value's ValueEnd
        self.seen = 0               # how much of `raw` it has read
        self.value_calls_end = False    # it holds a block's closing tag
        self.judged = False         # it has read the text up to the close at the start of `buf`
        self.block_called = False
        self.after_calls = False
        self.started = False

    def _can_emit_call(self) -> bool:
        return self.parallel_tools or self._calls_emitted == 0

    def unmatched_empty_call(self) -> bool:
        """True when sitting in an empty tool message rejected by a named forced choice."""
        return (self.state == "call" and self.forced_tool is not None
                and self.recipient != self.forced_tool and self.call is None
                and not self.block_called and not self.buf.strip())

    def _bare_call(self, out: list) -> bool:
        """An empty message with an explicit `to=TOOL` header whose schema clearly permits `{}`: emit a `{}` call."""
        if not self._explicit_to or not self._can_emit_call():
            return False
        if self.forced_tool is not None and self.recipient != self.forced_tool:
            return False
        tool = self.tools.get(self.recipient)
        if tool is None or not _allows_empty_object(tool.get("parameters")):
            return False
        call = ToolCall(name=self.recipient, arguments={})
        if self.stream_tools:
            out.append(Event("tool_start", call=call))
            out.append(Event("tool_args", "{}", call=call))
        out.append(Event("tool_call", call=call))
        self._calls_emitted += 1
        return True

    def _args(self, out: list, piece: str) -> None:
        if piece and self.stream_tools and self.call is not None:
            out.append(Event("tool_args", piece, call=self.call))

    def _emit_call_end(self, out: list) -> None:
        if self.call is None:
            return
        if not self.started:
            out.append(Event("tool_start", call=self.call))
            self._args(out, "{")
        self._args(out, "}")
        out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=self.args, id=self.call.id)))
        self._calls_emitted += 1
        self.call = None
        self.sub = "between"
        self.raw = ""
        self.started = False

    def _drop_call(self) -> None:
        """The open call was cut off: its streamed arguments stay open and no "tool_call" follows."""
        if self.started:
            self._calls_emitted += 1
        self.call, self.sub, self.raw, self.started = None, "between", "", False

    def _end_message(self, out: list) -> bool:
        i, n = self._end()
        if i < 0:
            return False
        if self.call is not None:
            self._drop_call()
        elif not self.block_called:
            body = _unmark(self.buf[:i])
            if body.strip():
                out.append(Event("content", body))
            else:
                self._bare_call(out)
        self.buf, self.state = self.buf[i + n:], "header"
        self._reset_call()
        self.header_prefix = START + ROLE
        return True

    def _header(self, out: list) -> bool:
        b = self.buf
        if b.startswith(M_START):
            self.header_prefix = ROLE
            self.buf = b[1:]
            return True
        at = b.find(M_MESSAGE)
        if at < 0:
            # a header that cannot be one (an end, or too long): the text is the answer's
            stray = min((i for i in (b.find(M_EOM), b.find(M_EOT)) if i >= 0), default=-1)
            if stray >= 0 or len(b) > 512:
                self.state, self.recipient = "content", "user"
                return True
            return False
        head = _unmark(b[:at]).strip()
        m_explicit = _EXPLICIT_TO_HEADER.fullmatch(head)
        if head.startswith(ROLE):
            head = head[len(ROLE):].strip()
        recipient = head[3:].split(_CONSTRAIN, 1)[0].strip() if head.startswith("to=") else head
        self.buf = b[at + 1:]
        self.recipient = recipient
        self._explicit_to = bool(m_explicit and m_explicit.group(1) == recipient)
        self._prev_word = False
        if recipient == "self" or recipient == "commentary" and self.json_answer:
            self.state = "reasoning"
        elif recipient in ("user", "commentary", "") or not self.tools:
            self.state = "content"
        else:
            self.state = "call"
            self._reset_call()
        return True

    def _end(self) -> tuple[int, int]:
        """Where the current message ends: (index, marker length), or (-1, 0) while it goes on."""
        ends = [(i, len(m)) for m in (M_EOM, M_EOT, M_START) if (i := self.buf.find(m)) >= 0]
        if self.state == "call":
            # A bare header follows the block's end; once that end is consumed (after_calls), the next
            # CALLS_END in buf belongs to a later block, so the search must start at 0.
            after = 0 if self.after_calls or self.value_calls_end else self.buf.find(CALLS_END)
        else:
            after = 1 if (self._prev_word and self.buf and not self.buf[0].isspace()) else 0
        if after >= 0 and (h := _find_bare_header(self.buf, after)) >= 0:
            ends.append((h, -1))       # a bare header: the message ends here, the header stays for _header
        if not ends:
            return -1, 0
        i, n = min(ends)
        return i, (0 if n < 0 or self.buf.startswith(M_START, i) else n)

    def _text(self, out: list) -> bool:
        i, n = self._end()
        kind = self.state
        if i >= 0:
            if i:
                out.append(Event(kind, self.buf[:i].replace(M_MESSAGE, MESSAGE)))
            self.buf, self.state, self._prev_word = self.buf[i + n:], "header", False
            self.header_prefix = START + ROLE
            return True
        keep = _bare_tail(self.buf, self._prev_word)
        if len(self.buf) > keep:
            chunk = self.buf[:len(self.buf) - keep]
            out.append(Event(kind, chunk.replace(M_MESSAGE, MESSAGE)))
            self._prev_word = _is_word(chunk[-1])
            self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _emit_calls(self, out: list, body: str) -> None:
        calls, _ = _read_calls(body, 0, self.tools, CALLS_END, final=not self.capped)
        if calls is None:                   # a message to a tool with no call in it: bare call or text
            if body.strip():
                out.append(Event("content", body))
            else:
                self._bare_call(out)
            return
        for name, args in calls:
            if not self._can_emit_call():
                break
            call = ToolCall(name=name, arguments=args)
            if self.stream_tools:
                out.append(Event("tool_start", call=call))
                out.append(Event("tool_args", _json(args), call=call))
            out.append(Event("tool_call", call=call))
            self._calls_emitted += 1

    def _emit_call_list(self, out: list, calls) -> None:
        for name, args in calls:
            if not self._can_emit_call():
                break
            call = ToolCall(name=name, arguments=args)
            if self.stream_tools:
                out.append(Event("tool_start", call=call))
                out.append(Event("tool_args", _json(args), call=call))
            out.append(Event("tool_call", call=call))
            self._calls_emitted += 1

    def _content_chunk(self, out: list, text: str) -> None:
        """Emit answer text, taking Muse tool markup out of it: a whole call block becomes its call, an orphaned
        tail is recovered when one tool owns its parameters, and unmatched markup never reaches content."""
        if not text:
            return
        if not self.tools:
            out.append(Event("content", text.replace(M_MESSAGE, MESSAGE)))
            return
        pos = 0
        while pos < len(text):
            m = _ATEM_TAG.search(text, pos)
            if not m:
                chunk = text[pos:]
                k = min((i for tag in ("<atem:", "</atem:") if (i := chunk.find(tag)) >= 0), default=-1)
                if k >= 0:
                    chunk = chunk[:k]           # a cut-off tag: markup, not answer text
                if chunk:
                    out.append(Event("content", chunk.replace(M_MESSAGE, MESSAGE)))
                return
            if m.start() > pos:
                out.append(Event("content", text[pos:m.start()].replace(M_MESSAGE, MESSAGE)))
            start = m.start()
            if text.startswith(CALLS, start):
                if text.find(CALLS_END, start + len(CALLS)) >= 0:
                    calls, end = _read_calls(text, start, self.tools, CALLS_END, True, not self.capped)
                    if end < 0:
                        end = text.rfind(CALLS_END) + len(CALLS_END)
                    if calls is None and not self.capped:
                        calls = recover_call(text[start:end], self.tools)
                    if calls:
                        self._emit_call_list(out, calls)
                    pos = _trail_space_end(text, end)
                    continue
            if text.startswith("<atem:invoke", start):
                if text.find(INVOKE_END, start) >= 0:
                    calls, end = _read_calls(text, start, self.tools, INVOKE_END, True, not self.capped)
                    if end < 0:
                        end = max(text.rfind(tag) + len(tag) for tag in (INVOKE_END, CALLS_END) if tag in text)
                    if calls:
                        self._emit_call_list(out, calls)
                        tail = text[end:].lstrip()
                        if tail.startswith(CALLS_END):
                            end = len(text) - len(tail) + len(CALLS_END)
                    pos = _trail_space_end(text, end)
                    continue
            last = max((text.rfind(tag, start) for tag in (PARAM_END, INVOKE_END, CALLS_END)), default=-1)
            if last >= 0:
                end = max(text.rfind(tag, start) + len(tag) for tag in (PARAM_END, INVOKE_END, CALLS_END)
                          if text.rfind(tag, start) >= 0)
                # Text right after the last value's close means that the close may be the value's own.
                cut = self.capped or text.endswith(PARAM_END, start, end) and text[end:].strip()
                calls = None if cut else recover_call(text[start:end], self.tools)
                if calls:
                    self._emit_call_list(out, calls)
                pos = _trail_space_end(text, end)
                continue
            pos = m.end()                   # a lone tag with no call body: drop the markup

    def _text_content(self, out: list) -> bool:
        i, n = self._end()
        if i >= 0:
            if i:
                self._content_chunk(out, self.buf[:i])
            self.buf, self.state, self._prev_word = self.buf[i + n:], "header", False
            self.header_prefix = START + ROLE
            self._reset_call()
            return True
        b = self.buf
        p = -1
        for tag in ("<atem:", "</atem:"):
            if (k := b.find(tag)) >= 0 and (p < 0 or k < p):
                p = k
        if p >= 0:
            if p:
                out.append(Event("content", b[:p].replace(M_MESSAGE, MESSAGE)))
                self._prev_word = _is_word(b[p - 1])
            self.buf = b[p:]               # hold the markup until the message ends and it can be resolved whole
            return False
        keep = _bare_tail(b, self._prev_word)
        for tag in ("<atem:", "</atem:"):
            for k in range(min(len(tag) - 1, len(b)), 0, -1):
                if b.endswith(tag[:k]):
                    keep = max(keep, k)
                    break
        if len(b) > keep:
            chunk = b[:len(b) - keep]
            out.append(Event("content", chunk.replace(M_MESSAGE, MESSAGE)))
            self._prev_word = _is_word(chunk[-1])
            self.buf = b[len(b) - keep:]
        return False

    def _value(self, out: list) -> bool:
        """The open argument's value. Its text goes out as it comes. A close waits until what follows shows what it is."""
        stop, _ = self._end()
        final = stop >= 0 or self.ended and not self.capped
        if stop < 0:
            stop = len(self.buf)
        end = self.buf.find(PARAM_END, 0, stop)
        if end:
            if end < 0:
                if final:
                    self._drop_call()
                    self.sub = "discard"
                    return True
                keep = frontend.hold_back(self.buf, (PARAM_END,))
                if self.value_calls_end or CALLS_END in self.raw[-len(CALLS_END):] + self.buf:
                    # a bare header can follow
                    keep = max(keep, _bare_tail(self.buf, False))
                end = stop - keep
            self._value_text(out, end)
            return self.buf.startswith(PARAM_END)
        if not self.judged:
            self.value_end.text(self.raw[self.seen:])
            self.judged = True
        found = self.value_end.judge(self.buf, len(PARAM_END), stop, final)
        if found is Close.WAIT:
            return False
        self.judged = False
        if found is Close.TEXT:
            self._value_text(out, len(PARAM_END))
            self.seen = len(self.raw)
        elif found is Close.BROKEN:
            self._drop_call()
            self.sub = "discard"
        else:
            self.args[self.key] = decode(self.raw, self.value_end.schema)
            self._args(out, '"' if self.text_value else _json(self.args[self.key]))
            self.buf = self.buf[len(PARAM_END):]
            self.sub = "invoke"
            self.raw, self.value_calls_end = "", False
        return True

    def _value_text(self, out: list, n: int) -> None:
        text, self.buf = _unmark(self.buf[:n]), self.buf[n:]
        self.raw += text
        self.value_calls_end = self.value_calls_end or CALLS_END in self.raw[-len(text) - len(CALLS_END):]
        if self.text_value:
            self._args(out, json.dumps(text, ensure_ascii=False)[1:-1])

    def _call(self, out: list) -> bool:
        if not self.stream_tools or not self._can_emit_call():
            i, n = self._end()
            if i < 0:
                return False
            if not self.block_called:
                self._emit_calls(out, self.buf[:i].replace(M_MESSAGE, MESSAGE))
            self.buf, self.state = self.buf[i + n:], "header"
            self._reset_call()
            self.header_prefix = START + ROLE
            return True

        if self.sub == "value":
            return self._value(out)

        if self.after_calls:
            if self._end_message(out):
                return True
            return False
        s = self.buf.lstrip()
        if self.sub == "discard":
            # Stay inside the malformed block until its close or a message boundary.
            if self._end_message(out):
                return True
            end = s.find(CALLS_END)
            if end >= 0:
                self.after_calls = True
                self.buf = s[end + len(CALLS_END):]
                return True
            keep = frontend.hold_back(s, (CALLS_END,))
            self.buf = s[-keep:] if keep else ""
            return False
        if self.sub == "between":
            if s.startswith(CALLS_END) and self.block_called:
                self.buf = s[len(CALLS_END):]
                self.after_calls = True
                return True
            rest = s
            m = _INVOKE_HEAD.match(rest)
            if not m and rest.startswith(CALLS):
                rest = rest[len(CALLS):].lstrip()
                m = _INVOKE_HEAD.match(rest)
            if m:
                self.call = ToolCall(name=_unattr(m.group(1)), arguments={})
                self.args = {}
                self.first = True
                self.sub = "invoke"
                self.block_called = True
                self.buf = rest[m.end():]
                return True
            if self._end_message(out):
                return True
            return False

        if s.startswith(INVOKE_END):
            self.buf = s[len(INVOKE_END):]
            self._emit_call_end(out)
            return True
        if s.startswith(CALLS_END):
            self._drop_call()
            self.buf = s[len(CALLS_END):]
            self.after_calls = True
            return True
        m = _PARAM_HEAD.match(s)
        if m and self.call is not None:
            self.key = _unattr(m.group(1))
            self.value_end = ValueEnd(self.tools.get(self.call.name), self.key, self.args)
            text, null = frontend._text_kinds(self.value_end.schema)
            self.text_value = text and not null
            self.raw, self.seen, self.judged, self.value_calls_end = "", 0, False, False
            if not self.started:
                out.append(Event("tool_start", call=self.call))
                self._args(out, "{")
                self.started = True
            self._args(out, ("" if self.first else ",") + _json(self.key) + ":")
            self.first = False
            if self.text_value:
                self._args(out, '"')
            self.buf = s[m.end():]
            self.sub = "value"
            return True
        if not s or INVOKE_END.startswith(s) or CALLS_END.startswith(s) or _partial_tag(s, _PARAM_START):
            if self._end_message(out):
                return True
            return False
        if self.call is not None and not self.first:
            self._drop_call()
            self.sub = "discard"
            return True
        self._drop_call()
        if _INVOKE_HEAD.match(s) or _partial_tag(s, _INVOKE_START):
            self.buf, self.sub = s, "between"
        else:
            self.sub = "discard"
        return True

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "header":
                more = self._header(out)
            elif self.state == "call":
                more = self._call(out)
            elif self.state == "content" and self.tools:
                more = self._text_content(out)
            else:
                more = self._text(out)
            if not more:
                return out

    def finish(self, capped: bool = False) -> list[Event]:
        """An uncapped empty tool message can be a bare call. An incomplete invoke stays cut off,
        with its streamed arguments left open."""
        out: list[Event] = []
        self.capped = capped
        if self.state == "call":
            if not self.block_called and not self.buf.strip():
                if not capped:
                    self._bare_call(out)
            elif self.stream_tools and self.sub == "value":
                self.ended = True
                while self.state == "call" and self._call(out):
                    pass
            elif not self.stream_tools:
                body = self.buf.replace(M_MESSAGE, MESSAGE)
                if parse_calls(body, self.tools):
                    self._emit_calls(out, body)
        elif self.state == "content" and self.tools:
            self._content_chunk(out, self.buf)
        elif self.state in ("reasoning", "content"):
            if self.buf:
                out.append(Event(self.state, _unmark(self.buf)))
        elif self.buf.strip() and M_MESSAGE not in self.buf:
            text = self.buf
            if text.startswith(M_START):
                text = text[1:]
            if text.strip() and not text.strip().startswith(("to=", ROLE)):
                out.append(Event("content", _unmark(text)))
        self.buf = ""
        return out


def image_ids(tok, pad: int, rows: int) -> list[int]:
    """One picture as MuseGlimmerProcessor writes it in place of the template's <|patch|>: <|image_start|>, a <|patch|>
    per row, <|image_end|>. Two pictures back to back stay two runs."""
    start, end = (tok.encode(t, parse_special=True)[0] for t in (IMAGE_START, IMAGE_END))
    return [start] + [pad] * rows + [end]


def video_text(times: list[float], rows: int) -> str:
    """One video in place of the template's <|video|>: <|vid_start|>, per two-frame group "Time: {t:.1f}s" and a
    <|video|> per row, the groups joined by <|vid_frame_separator|>, then <|vid_end|>. `times`: each group's first
    frame's time in seconds."""
    return VID_START + VID_SEP.join(f"Time: {t:.1f}s" + VIDEO_PAD * rows for t in times) + VID_END


class _Renderer:
    """The pack's template, with the template's own `bos_token`, transformers' `strftime_now` (the template writes the day's
    date with it unless the render names `current_date`), each tool result named after its call (the server
    orders a turn's results by their calls and drops the ids, so the n-th result of a run answers the turn's n-th call),
    and each call's arguments as an object (the template has no JSON parser)."""

    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        out, calls, n = [], [], 0
        for m in messages:
            if m.get("role") == "tool":
                if not m.get("name") and n < len(calls):
                    name = (calls[n].get("function") or {}).get("name")
                    if name:
                        m = dict(m, name=name)
                if not m.get("name"):
                    m = dict(m, name="tool")
                n += 1
            elif m.get("role") == "assistant" and m.get("tool_calls"):
                calls, n = [], 0
                for c in m["tool_calls"]:
                    fn = dict(c.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"] or "{}")
                        except ValueError:
                            pass
                    calls.append(dict(c, function=fn))
                m = dict(m, tool_calls=calls)
            else:
                calls, n = [], 0
            out.append(m)
        kwargs.setdefault("strftime_now", lambda fmt: datetime.now().strftime(fmt))
        return self.inner.render(out, tools=tools, add_generation_prompt=add_generation_prompt, bos_token=BOS, **kwargs)


class MuseGlimmer(Dialect):
    name = "museglimmer"
    stop_texts = (EOT, END_TEXT)
    # reasoning that reached its budget ends its message; the next message opens and the model names its recipient
    reasoning_close = EOM + START + ROLE
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer." + EOM + START + ROLE
    closes_message_for_call = True      # a call is a message of its own: the open one (commentary) ends first
    marked_controls = FRAMING
    late_system = True                  # the template writes a system turn wherever the conversation holds one
    answer_lead = ""
    call_newlines = 0
    image_pad = IMAGE_PAD
    image_start = ""
    video_pad = VIDEO_PAD
    video_marker = VIDEO_PAD
    in_engine_vision = True
    vision_layers_key = "museglimmer.vision.block_count"   # the tower is stored with the text tensors (v.*)
    none_effort = True                  # thinking off renders as low, and the model still opens its reasoning message
    capped_finish = True
    cancel_capped_finish = True
    # chat_template.jinja: tools and several calls per turn, four effort levels, system messages, and every assistant
    # message's reasoning_content kept in the prompt
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def session_date(self):
        return ("current_date", datetime.now().strftime("%Y-%m-%d"))

    def effort_level(self, level):
        """The frontend's level as the template takes it: low, medium and high are its own, max is its xhigh; a number
        is the level of the nearest reasoning strength (8, 32, 256, 512)."""
        if isinstance(level, int):
            return min(EFFORTS, key=lambda k: abs(EFFORTS[k] - level))
        if level in ("max", "xhigh"):
            return "xhigh"
        if level in ("none", "minimal"):
            return "low"
        return level

    def openai_to_messages(self, req):
        messages, tools, kwargs = super().openai_to_messages(req)
        current = (req.get("chat_template_kwargs") or {}).get("current_date")
        if current is not None:
            # This value goes straight into the system message. Accept only a calendar date.
            try:
                if not isinstance(current, str) or date.fromisoformat(current).isoformat() != current:
                    raise ValueError
            except ValueError:
                raise ValueError("chat_template_kwargs.current_date must be a date in YYYY-MM-DD format") from None
            kwargs["current_date"] = current
        return messages, tools, kwargs

    def template_kwargs(self, kwargs):
        """The template has no switch that turns the reasoning off: off is its lowest strength."""
        out = dict(kwargs)
        if out.pop("enable_thinking", True) is False:
            out["reasoning_effort"] = "low"
        out.pop("preserve_reasoning", None)    # the template keeps every message's reasoning_content
        return out

    def format_kwargs(self, response_format):
        """A json_schema format goes to the template, which states its schema in the system message."""
        kind = response_format.get("type") if isinstance(response_format, dict) else None
        return {"response_format": response_format} if kind == "json_schema" else {}

    def template(self, source):
        return _Renderer(source)

    def image_ids(self, tok, pad, rows):
        return image_ids(tok, pad, rows)

    def video_text(self, times, rows):
        return video_text(times, rows)

    def control_mark(self, tag):
        return MARK[tag]

    def parser(self, thinking, tools, stream_tools=True):
        return GlimmerParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def parser_for_prompt(self, prompt, tokenizer, thinking, tools, stream_tools=True, grammar=None):
        parser = self.parser(thinking, tools, stream_tools=stream_tools)
        parser.json_answer = isinstance(grammar, dict) and grammar.get("kind") in ("json_schema", "json_object")
        return parser

    def configure_tool_calls(self, parser, force: str | None, parallel: bool = True) -> None:
        """Pass named forced-tool and single-call (`parallel=False`) constraints to `parser`."""
        parser.parallel_tools = parallel
        if isinstance(force, str) and force.startswith(" to="):
            at = force.find(MESSAGE)
            if at > 4:
                parser.forced_tool = force[4:at].strip()

    def literal_tags(self, controls):
        # the template breaks "<|", "<image>" and "<video>" in every text ("< |", "< video>") to keep it from reading as
        # a marker; marked, they are encoded as text anyway, and code and HTML arrive as they were written
        own = {tok: chr(MARK0 + k) for k, tok in enumerate(OWN_TOKENS + ("<|", "<image>", "<video>"))}
        tags = {**frontend.literal_tags(controls), **own}
        return dict(sorted(tags.items(), key=lambda kv: -len(kv[0])))

    def forced_opening(self, name):
        """After the prompt's (or a closed reasoning's) `<|start|>assistant`: the header of a message to the tool."""
        if name is None:
            return " to="
        return " to=" + name + MESSAGE + CALLS + '\n<atem:invoke name="' + name + '">\n'

    def answer_lead_for(self, tools) -> str:
        # without tools the only answer recipient is user; with tools the model still chooses user, commentary, or a tool
        return "" if tools else " to=user" + MESSAGE
