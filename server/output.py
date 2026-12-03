"""Incremental model-output parsing, output blocks and final answer
validation."""

import ast
import re
import threading
from dataclasses import dataclass

from jsonschema.exceptions import ValidationError
from referencing.exceptions import Unresolvable

from . import json_codec
from .errors import APIError
from .schema_validation import SchemaEvaluationError
from .tool_schema import (
    CALL_OPEN,
    JSON_TYPES,
    MAX_NAME_LENGTH,
    NAME_SPACE,
    QWEN3_XML,
    THINK_END,
    THINK_OPEN,
    json_value,
)

TOOL_ARGUMENT_DELTA_CHARS = 16 * 1024
# A value read as JSON nests at most this deep, so that encoding it back never
# exhausts the stack.
MAX_JSON_NESTING = 256
_SURROGATE = re.compile("[\ud800-\udfff]")


def hold_partial(text, *markers):
    """`text` split before its longest end that begins one of `markers`, which
    more text may complete."""
    longest = max(len(marker) for marker in markers)
    for length in range(min(len(text), longest - 1), 0, -1):
        if any(
            length < len(marker) and text.endswith(marker[:length])
            for marker in markers
        ):
            return text[:-length], text[-length:]
    return text, ""


class ReasoningSplitter:
    def __init__(
        self,
        thinking,
        tool_calls=False,
        call_open=None,
        think_open=THINK_OPEN,
        think_end=THINK_END,
    ):
        self.reasoning = thinking
        self.pending = ""
        # The reasoning's open and close spellings: `<think>`/`</think>`
        # unless the served dialect frames reasoning differently (gemma4's
        # thought channel).
        self.think_open = think_open
        self.think_end = think_end
        # Whether the newlines after the think close, which set the answer
        # apart in the chat template's layout of a turn, are still to be
        # dropped.
        self.separator = False
        # Where a call may follow, a call's opening also ends the reasoning
        # and begins the answer; call_open is the tool dialect's marker, the
        # default dialect's where the request keeps it.
        if call_open is None:
            call_open = CALL_OPEN
        self.ends = (think_end, call_open) if tool_calls else (think_end,)
        # While no text has arrived, a leading think-open may still open
        # reasoning a template did not mark: a hybrid-thinking model whose
        # generation prompt ends at the role tag writes the tag itself
        # (minicpm5 without enable_thinking).
        self.undecided = not thinking

    def put(self, text):
        self.pending += text
        if not self.reasoning:
            if not self.undecided:
                pending, self.pending = self.pending, ""
                return self._content(pending)
            head = self.pending.lstrip(NAME_SPACE)
            if not head.startswith(self.think_open):
                # Hold the output while it may still grow into think-open.
                if self.think_open.startswith(head):
                    return []
                self.undecided = False
                pending, self.pending = self.pending, ""
                return self._content(pending)
            self.reasoning = True
            self.pending = head[len(self.think_open) :]
        # A template that leaves reasoning open ends the prompt at the role
        # tag, so the model writes the think-open itself; it marks the
        # reasoning rather than being part of it.
        self.pending = self.pending.removeprefix(self.think_open)
        ends = [
            (index, marker)
            for marker in self.ends
            if (index := self.pending.find(marker)) >= 0
        ]
        if ends:
            end, marker = min(ends)
            reasoning = self.pending[:end]
            content = self.pending[end:]
            if marker == self.think_end:
                content = content[len(self.think_end) :]
            self.pending = ""
            self.reasoning = False
            self.undecided = False
            self.separator = marker == self.think_end
            output = [("reasoning_content", reasoning)] if reasoning else []
            return output + self._content(content)
        ready, self.pending = hold_partial(self.pending, *self.ends, self.think_open)
        return [("reasoning_content", ready)] if ready else []

    def _content(self, text):
        if self.separator:
            text = text.lstrip("\n")
            if not text:
                return []
            self.separator = False
        return [("content", text)]

    def finish(self):
        if not self.pending:
            return []
        kind = "reasoning_content" if self.reasoning else "content"
        text, self.pending = self.pending, ""
        return [(kind, text)]


_NOT_JSON = object()
# A template that writes a value through Jinja's string filter, as Nex's and
# some of Qwen's do, spells a boolean or null as Python does.
_PYTHON_LITERALS = {"True": True, "False": False, "None": None}


def _json_value(text):
    """The JSON value `text` spells, if it can be written back as JSON: its
    numbers finite, its strings Unicode and its containers nested at most
    MAX_JSON_NESTING deep. Otherwise _NOT_JSON."""
    try:
        value = json_codec.loads(text)
    except (ValueError, RecursionError):
        return _NOT_JSON
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, str):
            if _SURROGATE.search(item):
                return _NOT_JSON
        elif isinstance(item, (dict, list)):
            if depth == MAX_JSON_NESTING:
                return _NOT_JSON
            children = [*item, *item.values()] if isinstance(item, dict) else item
            pending.extend((child, depth + 1) for child in children)
    return value


def _arguments_object(text):
    """Whether `text`, a closed call's arguments, is the JSON object every
    dialect returns a call's arguments as, within the bounds _json_value
    reads a value by."""
    return isinstance(_json_value(text), dict)


def convert_value(text, types):
    """A parameter's text as the JSON types its schema declares read it, any
    type where `types` is None: a string as the text, and another value as
    the JSON the text spells when that is of a declared type or when no
    declared type is a string. A boolean or null declared without a string
    may also be spelled as Python spells it. Otherwise the text."""
    value = _json_value(text)
    if value is _NOT_JSON:
        value = _PYTHON_LITERALS.get(text.strip(), _NOT_JSON)
        declared = (
            value is not _NOT_JSON
            and types is not None
            and "string" not in types
            and JSON_TYPES[type(value)] in types
        )
        return value if declared else text
    if types is None or "string" in types:
        kind = JSON_TYPES[type(value)]
        declared = (
            types is None or kind in types or (kind == "integer" and "number" in types)
        )
        return value if declared and kind != "string" else text
    return value


def StreamingToolCallProjector(policy, request_id, structured=False):
    """The output projector for the policy's tool-call dialect: its kind
    names the projector the dialect's spelling needs; an unknown kind gets
    the XML element reader."""
    dialect = getattr(policy, "dialect", None) or QWEN3_XML
    projector = _PROJECTORS.get(dialect.kind, _XmlToolCallProjector)
    return projector(policy, request_id, structured, dialect)


class _ProjectorBase:
    """Parse a model's tool-call framing as it arrives into OpenAI JSON
    argument deltas, for streamed and complete responses alike.

    Calls read as the chat template lays them out. Names lose the space
    around them; an opening that names no function, or a name too long to
    be one, opens no call and reads as the text the model wrote, other text
    inside a call is dropped, and a repeated parameter keeps its first
    value, which may have streamed. A value converts by the types its tool
    declares for it (convert_value), and one that may only be a string
    streams as it is written. Text outside calls streams as it arrives,
    after a call as before one, and a </think> there is dropped.
    """

    # The state the text after a call's opening enters, the state a read
    # name leaves for its arguments, and the state a finished call leaves
    # for its close.
    _after_open = "name"
    _after_name = "arguments"
    _after_call = "closing"

    def __init__(self, policy, request_id, structured, dialect):
        self.policy = policy
        self.dialect = dialect
        # The tools a call may name: those the request declares. A name the
        # model writes matches one whatever its case, and the call is
        # returned under the declared capitalization (declared_name).
        schemas = getattr(policy, "schemas", None) or {}
        self.declared = frozenset(schemas)
        by_case = {}
        for tool in self.declared:
            by_case.setdefault(tool.casefold(), []).append(tool)
        self._declared_cases = by_case
        # The output from the open call on (put), and where in it the call's
        # opening begins: a call that is not returned is the text the model
        # wrote.
        self.text = ""
        self.call_start = None
        # Where a closed call that was not returned began, until the text
        # after its close shows where the call ends; and why each call that
        # was not returned whole was not (REJECTED_CALL_REASONS).
        self.rejected_call = None
        self.rejections = []
        # Whether the open call names no declared tool: nothing of it
        # streams, and once it closes it is its text.
        self.call_rejected = False
        # The text that opens a call and begins its name: the call's open
        # marker and the prefix its name follows.
        self.call_marker = dialect.call_open + dialect.name_prefix
        # Text outside calls: a call's opening opens one, and a think-end,
        # which a model that called a tool from its reasoning may still
        # write, is dropped.
        self.text_tags = (self.call_marker, dialect.think_end)
        self.request_id = request_id
        self.pending = ""
        self.state = "output" if structured else "content"
        self.call_index = 0
        # The text consumed to open the current name read — the call's
        # marker, or a calls' join — emitted as content where the text
        # names no function.
        self.name_open = ""
        # The open call, None while the text names none.
        self.call_id = None
        self.function_name = None
        # The types by which its declared parameters and any others convert.
        self.parameter_types = {}
        self.other_types = None
        self.parameter_names = set()
        self.argument_fragments = []
        self.parameter_count = 0
        # The open parameter, None while its value is dropped.
        self.parameter_name = None
        self.value_types = None
        self.value_streams = False
        self.value_started = False
        self.value_parts = []
        self.content_fragments = []
        # How many content fragments the stream has published (the rest are
        # whitespace it holds), and whether the text since the start of the
        # output or the last call has shown a visible character yet.
        self.streamed_count = 0
        self.text_visible = False
        self.closed_calls = []
        # Whether the open parameter's value arrived as a CDATA section.
        self.cdata_open = None

    @staticmethod
    def _malformed():
        raise APIError(
            500, "model returned malformed tool output", "invalid_model_output"
        )

    def _literal(self, value):
        if self.pending.startswith(value):
            self.pending = self.pending[len(value) :]
            return True
        if value.startswith(self.pending):
            return False
        self._malformed()

    def _emit_content(self, value, events):
        if not value:
            return
        self.content_fragments.append(value)
        # The chat template sets calls apart from text with whitespace. Hold
        # whitespace that starts the output or follows a call until visible
        # text arrives. Before the first text or after the last, it only
        # frames the calls and is dropped; between two texts it separates
        # them and streams with the later one.
        if not self.text_visible:
            if not value.strip():
                return
            self.text_visible = True
        unsent = self.content_fragments[self.streamed_count :]
        self.streamed_count = len(self.content_fragments)
        events.append(("content", "".join(unsent)))

    def _streamed_content(self):
        return "".join(self.content_fragments[: self.streamed_count])

    def _emit_argument(self, fragment, events):
        if self.call_id is None:
            return
        self.argument_fragments.append(fragment)
        for chunk in argument_deltas(fragment):
            events.append(
                (
                    "tool",
                    {
                        "index": self.call_index,
                        "function": {"arguments": chunk},
                    },
                )
            )

    def _declared_name(self, name):
        """The declared tool a call's `name` names: that tool, or the one
        declared tool it matches whatever its case, as a model may write a
        name (Flint writes Bash as bash); None where it matches none, or
        several."""
        if name in self.declared:
            return name
        matches = self._declared_cases.get(name.casefold(), ())
        return matches[0] if len(matches) == 1 else None

    def _ingest(self, text):
        """Take `text` into the output put() reads, keeping the output from
        the open call on for the text a rejected call is returned as."""
        if self.call_start is None and self.rejected_call is None:
            # Outside a call only the text not yet read is kept.
            self.text = self.pending
        self.pending += text
        self.text += text

    def _consumed(self):
        """Where in the output the text put() has read ends."""
        return len(self.text) - len(self.pending)

    def _settle_rejected(self, events):
        """The text of the call _finish_call did not return, as content, once
        put() has read past the call's close."""
        start, self.rejected_call, self.call_start = self.rejected_call, None, None
        self._emit_content(self.text[start : self._consumed()], events)

    def _begin_call(self, name, events):
        if not name.strip(NAME_SPACE):
            # Nothing of a call has streamed yet: the opening, and the text
            # after it, are content.
            self.state = "content"
            self.call_start = None
            self._emit_content(self.name_open + name, events)
            return
        # The name's close, which _name kept for the text a nameless
        # opening emits.
        self.pending = self.pending[1:]
        self.state = self._after_name
        self.argument_fragments = []
        self.parameter_count = 0
        self.parameter_names = set()
        name = name.strip(NAME_SPACE)
        declared = self._declared_name(name)
        if declared is None:
            # A call of a tool the request does not declare is not a call:
            # nothing of it streams, and once it closes it is the text the
            # model wrote (_finish_call, _settle_rejected).
            self.call_rejected = True
            self.function_name = name
            self.parameter_types, self.other_types = {}, None
            return
        if not self.streamed_count:
            # Whitespace before the first text only framed the calls.
            self.content_fragments.clear()
        # A declared call is returned as sent however it ends, so the output
        # it was written as is never read back, and put() drops it.
        self.call_start = None
        self.function_name = declared
        self.call_id = f"call_{self.request_id}_{self.call_index}"
        self.parameter_types, self.other_types = self.policy.parameter_types(declared)
        events.append(
            (
                "tool",
                {
                    "index": self.call_index,
                    "id": self.call_id,
                    "type": "function",
                    "function": {"name": declared},
                },
            )
        )
        self._emit_argument("{", events)

    def _key(self, name):
        separator = "," if self.parameter_count else ""
        self.parameter_count += 1
        return f"{separator}{json_codec.dumps(name)}:"

    def _begin_parameter(self, name, events):
        name = name.strip(NAME_SPACE)
        # A repeated parameter keeps its first value, which may have streamed;
        # a parameter without a name, or read while no call is open, keeps
        # none.
        kept = name and name not in self.parameter_names and self.call_id is not None
        self.parameter_names.add(name)
        self.parameter_name = name if kept else None
        self.value_types = self.parameter_types.get(name, self.other_types)
        # A value that may only be a string streams as it is written; any
        # other waits for its end to convert.
        self.value_streams = self.value_types == {"string"}
        self.value_started = False
        self.value_parts = []
        if self.value_streams and self.parameter_name is not None:
            self._emit_argument(self._key(name) + '"', events)
        self.state = "value"

    def _put_value(self, text, events):
        if self.parameter_name is None:
            return
        if not self.value_started:
            if not text:
                return
            self.value_started = True
            text = text.removeprefix("\n")
        if not text:
            return
        if self.value_streams:
            self._emit_argument(json_codec.dumps(text)[1:-1], events)
        else:
            self.value_parts.append(text)

    def _end_parameter(self, text, events):
        if self.parameter_name is not None:
            if not self.value_started:
                self.value_started = True
                text = text.removeprefix("\n")
            self._put_value(text, events)
            if self.value_streams:
                self._emit_argument('"', events)
            else:
                value = convert_value("".join(self.value_parts), self.value_types)
                self._emit_argument(
                    self._key(self.parameter_name) + json_codec.dumps(value), events
                )
        self.parameter_name = None
        self.value_parts = []
        self.state = "arguments"

    def _finish_call(self, events):
        """Close the open call. A declared call, whose header and arguments
        streamed as it read, ends as sent and is returned; arguments that
        turned out not to be a JSON object are counted. A call of a tool the
        request does not declare, of which nothing streamed, is the text the
        model wrote once the text after it shows where the call ends
        (_settle_rejected)."""
        self._emit_argument("}", events)
        if self.call_id is not None:
            arguments = "".join(self.argument_fragments)
            if not _arguments_object(arguments):
                # The call streamed as it read, so it is returned as sent;
                # the rejection is counted.
                self.rejections.append("invalid_arguments")
            self.closed_calls.append(
                {
                    "id": self.call_id,
                    "type": "function",
                    "function": {
                        "name": self.function_name,
                        "arguments": arguments,
                    },
                }
            )
            self.call_index += 1
            self.text_visible = False
            self.call_start = None
        elif self.call_rejected:
            self.rejections.append("undeclared")
            self.rejected_call = self.call_start
        self.call_id = None
        self.function_name = None
        self.call_rejected = False
        self.argument_fragments = []
        self.state = self._after_call

    def _next_tag(self, *tags):
        """The tag of `tags` that the pending text spells first, and where."""
        found = [(index, tag) for tag in tags if (index := self.pending.find(tag)) >= 0]
        return min(found) if found else (-1, None)

    def _name(self, delimiter, keep=False):
        """The name the pending text spells up to `delimiter`, taken off the
        text, `delimiter` left on it where `keep` holds; "" for a longer
        one, and None while it may yet end."""
        end = self.pending.find(delimiter, 0, MAX_NAME_LENGTH + 1)
        if end < 0:
            return None if len(self.pending) <= MAX_NAME_LENGTH else ""
        name = self.pending[:end]
        self.pending = self.pending[end if keep else end + 1 :]
        return name

    def _output_state(self, events):
        """The "output" and "json" states of a structured answer, which is
        one JSON value or tool calls: once JSON starts, call spellings
        inside its strings are just data. True to keep reading, False while
        more text must arrive, None in any other state."""
        if self.state == "output":
            first = self.pending.lstrip()
            if not first:
                return False
            self.state = "content" if first.startswith("<") else "json"
        if self.state == "json":
            self._emit_content(self.pending, events)
            self.pending = ""
            return False
        return None

    def _content_state(self, events):
        """The "content" state every dialect shares: emit text up to the
        next call's opening, skip a call separator, drop a </think>. False
        while only a marker's partial prefix remains."""
        separator = self.dialect.call_separator
        markers = self.text_tags + ((separator,) if separator else ())
        start, tag = self._next_tag(*markers)
        if tag is None:
            ready, self.pending = hold_partial(self.pending, *markers)
            self._emit_content(ready, events)
            return False
        self._emit_content(self.pending[:start], events)
        self.pending = self.pending[start + len(tag) :]
        if tag == separator:
            return True
        if tag == self.call_marker:
            # What a name read by this call's opening emits back as text
            # when it names no function.
            self.name_open = tag
            self.state = self._after_open
            # Where the call's opening begins in the output, for the text a
            # call that is not returned is read back as.
            self.call_start = self._consumed() - len(tag)
        return True

    def _drain(self, events):
        """Close whatever complete output ended inside."""

    @property
    def in_call(self):
        """Whether the output so far ends inside a call, past its opening."""
        return self.state not in ("content", "output", "json", "closing", "call_sep")

    def finish(self, incomplete):
        """The content and calls of the output, and the events the stream
        still owes for what put() held back.

        Output cut at the token limit drops the call it cut where nothing of
        it streamed — one whose name it cut, or one of a tool the request
        does not declare: a call that did not close is not a call. A call
        that was streaming, as every declared call here does once its name
        reads, ends incomplete with the arguments it streamed, and the
        projector keeps its id for the response to tell it by. Other output
        that ends inside a call closes the call, and what it held back after
        a value could only begin the value's close. Cut output with a call,
        made or cut, has the content the stream published, which leaves out
        whitespace that no visible text has followed since the start or the
        last call. Otherwise the content is the text outside calls without
        whitespace that only frames them and, when cut, a trailing partial
        tag."""
        events = []
        cut_call = incomplete and self.in_call
        if cut_call:
            # A call the output cut before it closed is counted, returned or
            # not; what it held back is nothing the client may read as text.
            self.rejections.append("cut")
        if not incomplete:
            self._drain(events)
        if self.state in ("closing", "call_sep"):
            self.pending = ""
            self.state = "content"
        separator = self.dialect.call_separator
        if separator and self.pending == separator:
            self.pending = ""
        if self.rejected_call is not None:
            self._settle_rejected(events)
        if (
            self.state in ("content", "output", "json")
            and self.pending
            and not (
                incomplete
                and any(
                    tag.startswith(self.pending)
                    for tag in self.text_tags + ((separator,) if separator else ())
                )
            )
        ):
            self.content_fragments.append(self.pending)
        elif self.closed_calls or cut_call:
            # Whitespace held after the last text only framed the calls.
            del self.content_fragments[self.streamed_count :]
        self.pending = ""
        calls = list(self.closed_calls)
        if self.call_id is not None:
            calls.append(
                {
                    "id": self.call_id,
                    "type": "function",
                    "function": {
                        "name": self.function_name,
                        "arguments": "".join(self.argument_fragments),
                    },
                }
            )
        streamed = self._streamed_content()
        content = (
            streamed
            if (calls or cut_call) and incomplete
            else "".join(self.content_fragments)
        )
        if unsent := content[len(streamed) :]:
            events.append(("content", unsent))
        return content, calls, events


_CDATA_OPEN = "<![CDATA["


class _XmlToolCallProjector(_ProjectorBase):
    """The projector of an XML dialect: calls are elements whose parameters
    are elements wrapping a value that ends at the parameter's close where
    the next tag follows."""

    def __init__(self, policy, request_id, structured, dialect):
        super().__init__(policy, request_id, structured, dialect)
        # Where a value ends: the close the template writes after it, then
        # the next parameter, the function's close, or the call's close a
        # model may write without the function's. A value may hold the tags
        # in any other order.
        follows = (dialect.param_open, dialect.body_close) + (
            (dialect.block_close,) if dialect.block_close else ()
        )
        ends = tuple(dialect.param_close + tag for tag in follows)
        if dialect.bare_close:
            ends = (dialect.param_close,) + ends
        self.value_ends = ends
        self.argument_tags = follows

    def _drain(self, events):
        if self.state == "name":
            # A name too long to be one stays text, as the content reads it.
            name = ""
            if len(self.pending) <= MAX_NAME_LENGTH:
                name, self.pending = self.pending, ""
            self._begin_call(name, events)
        if self.state == "value":
            self.pending = ""
            self._end_parameter("", events)
        if self.state in ("arguments", "parameter"):
            self.pending = ""
            self._finish_call(events)

    def put(self, text):
        self._ingest(text)
        events = []
        while self.pending:
            if self.rejected_call is not None and self.state == "content":
                self._settle_rejected(events)
            handled = self._output_state(events)
            if handled is not None:
                if not handled:
                    break
                continue
            if self.state == "content":
                if not self._content_state(events):
                    break
                continue
            if self.state == "name":
                # The character that ends the name stays: the arguments
                # read past it, or the content reads it with the name.
                if (name := self._name(self.dialect.name_close[0], keep=True)) is None:
                    break
                self._begin_call(name, events)
                continue
            if self.state == "arguments":
                # Text between parameters is dropped, but for a tag it may
                # begin.
                start, tag = self._next_tag(*self.argument_tags)
                if tag is None:
                    self.pending = hold_partial(self.pending, *self.argument_tags)[1]
                    break
                self.pending = self.pending[start + len(tag) :]
                if tag == self.dialect.param_open:
                    self.state = "parameter"
                else:
                    self._finish_call(events)
                    if not self.dialect.block_close or tag == self.dialect.block_close:
                        self.state = "content"
                continue
            if self.state == "parameter":
                if (name := self._name(self.dialect.param_name_close[0])) is None:
                    break
                self._begin_parameter(name, events)
                continue
            if self.state == "value":
                ends = self.value_ends
                skip = len(self.dialect.param_close)
                if not self.value_started and not self.value_parts:
                    # The name's close may end in markup the name scan leaves
                    # for the value (minicpm5's `">`), unlike a whitespace
                    # tail, which _put_value's leading-newline strip covers.
                    tail = self.dialect.param_name_close[1:]
                    if tail and tail.strip(NAME_SPACE):
                        if self.pending.startswith(tail):
                            self.pending = self.pending[len(tail) :]
                        elif tail.startswith(self.pending):
                            break
                if (
                    self.dialect.cdata
                    and not self.value_started
                    and not self.value_parts
                ):
                    # A value may open as a CDATA section; wait until that
                    # much text has arrived or ruled it out.
                    if self.cdata_open is None:
                        if self.pending.startswith(_CDATA_OPEN):
                            self.pending = self.pending[len(_CDATA_OPEN) :]
                            self.cdata_open = True
                        elif _CDATA_OPEN.startswith(self.pending):
                            break
                        else:
                            self.cdata_open = False
                # A CDATA value's close starts with ]]>; keep the prefixed
                # ends past the value's first part.
                if self.cdata_open:
                    ends = tuple("]]>" + end for end in ends)
                    skip += 3
                start, tag = self._next_tag(*ends)
                if tag is None:
                    held = hold_partial(self.pending, *ends)[1]
                    self._put_value(
                        self.pending[: len(self.pending) - len(held)], events
                    )
                    self.pending = held
                    break
                self._end_parameter(self.pending[:start], events)
                # The tag after the close stays for the arguments to read.
                self.pending = self.pending[start + skip :]
                self.cdata_open = None
                continue
            if self.state == "closing":
                # After the function's close, the template closes the call's
                # block.
                rest = self.pending.lstrip(NAME_SPACE)
                if rest.startswith(self.dialect.block_close):
                    self.pending = rest[len(self.dialect.block_close) :]
                elif self.dialect.block_close.startswith(rest):
                    break
                self.state = "content"
        if self.rejected_call is not None and self.state == "content":
            self._settle_rejected(events)
        return events


class _PythonCallProjector(_ProjectorBase):
    """The projector of a python-call dialect: ``[name(arg='v', ...)]``
    between the call-list tokens. Bare values read to the next ``, `` or
    ``)`` at bracket depth zero; a quoted string's escapes decode as it
    reads."""

    _after_open = "call_started"
    _after_name = "argument_head"
    _after_call = "call_sep"

    def _begin_parameter(self, name, events):
        name = name.strip(NAME_SPACE)
        kept = name and name not in self.parameter_names and self.call_id is not None
        self.parameter_names.add(name)
        self.parameter_name = name if kept else None
        self.value_types = self.parameter_types.get(name, self.other_types)
        self.value_started = True
        self.value_parts = []

    def _end_parameter_value(self, value, events, raw=None):
        """Emit the parameter's value as the JSON its declared types read it
        as, as convert_value does: a string converts, any other kind emits
        where declared and otherwise the raw token."""
        if self.parameter_name is not None:
            types = self.value_types
            if isinstance(value, str):
                value = convert_value(value, types)
            elif (
                types is not None
                and JSON_TYPES[type(value)] not in types
                and not (JSON_TYPES[type(value)] == "integer" and "number" in types)
            ):
                value = raw if raw is not None else str(value)
            self._emit_argument(
                self._key(self.parameter_name) + json_codec.dumps(value), events
            )
        self.parameter_name = None
        self.value_parts = []

    def _begin_argument(self, events):
        # The name ends at "="; "(", ")" or "," first is malformed.
        equals = self.pending.find("=")
        earlier = [
            found for character in "()," if (found := self.pending.find(character)) >= 0
        ]
        if equals < 0:
            if earlier:
                self._malformed()
            return False
        if earlier and min(earlier) < equals:
            self._malformed()
        name = self.pending[:equals]
        self.pending = self.pending[equals + 1 :]
        self._begin_parameter(name, events)
        self.state = "argument_value"
        return True

    _ESCAPES = {"\\": "\\", "'": "'", "n": "\n", "r": "\r"}

    def _finish_string(self, events):
        """Read a quoted string's characters, decoding its escapes, to its
        close quote."""
        index = 0
        while index < len(self.pending):
            character = self.pending[index]
            if character == "'":
                value = "".join(self.value_parts)
                self.pending = self.pending[index + 1 :]
                self._end_parameter_value(value, events)
                self.state = "argument_sep"
                return True
            if character == "\\":
                if index + 1 >= len(self.pending):
                    break
                escaped = self._ESCAPES.get(self.pending[index + 1])
                if escaped is None:
                    self._malformed()
                self.value_parts.append(escaped)
                index += 2
                continue
            self.value_parts.append(character)
            index += 1
        self.pending = self.pending[index:]
        return False

    def _finish_value(self, events):
        """Read a bare value to its ``, `` or ``)`` delimiter at depth zero,
        honoring JSON strings and containers, then emit it."""
        depth = 0
        quote = None
        index = 0
        while index < len(self.pending):
            character = self.pending[index]
            if quote is not None:
                if character == "\\":
                    index += 1
                elif character == quote:
                    quote = None
            elif character in "'\"":
                quote = character
            elif character in "[{":
                depth += 1
            elif character in "]}":
                depth -= 1
            elif character in ",)" and depth == 0:
                break
            index += 1
        else:
            return False
        token = self.pending[:index].strip()
        self.pending = self.pending[index:]
        self._end_parameter_value(_python_call_value(token), events, raw=token)
        self.state = "argument_sep"
        return True

    def _drain(self, events):
        if self.state == "call_started":
            # A name the output ended inside opens the call it names, or
            # reads as its text; a name too long to be one stays for the
            # content.
            name = ""
            if len(self.pending) <= MAX_NAME_LENGTH:
                name, self.pending = self.pending, ""
            self._begin_call(name, events)
        if self.state == "argument_string":
            # A quoted string that never closed keeps the text it decoded.
            self._end_parameter_value("".join(self.value_parts), events)
            self.pending = ""
        elif self.state == "argument_value":
            token, self.pending = self.pending.strip(), ""
            self._end_parameter_value(_python_call_value(token), events, raw=token)
        if self.state in ("argument_head", "argument_sep"):
            self._finish_call(events)

    def put(self, text):
        self._ingest(text)
        events = []
        while self.pending:
            if self.rejected_call is not None and self.state == "content":
                self._settle_rejected(events)
            handled = self._output_state(events)
            if handled is not None:
                if not handled:
                    break
                continue
            if self.state == "content":
                if not self._content_state(events):
                    break
                continue
            if self.state == "call_started":
                # The name runs to "("; space the calls' join leaves
                # around it reads with a nameless one.
                if (name := self._name("(", keep=True)) is None:
                    break
                self._begin_call(name, events)
                continue
            if self.state == "argument_head":
                stripped = self.pending.lstrip(" ")
                if stripped != self.pending:
                    self.pending = stripped
                    continue
                if self.pending.startswith(")"):
                    self.pending = self.pending[1:]
                    self._finish_call(events)
                    continue
                if not self._begin_argument(events):
                    break
                continue
            if self.state == "argument_value":
                # A quote opens a string; anything else is a bare literal or
                # JSON container read to its delimiter.
                if self.pending.startswith("'"):
                    self.pending = self.pending[1:]
                    self.state = "argument_string"
                    continue
                if not self._finish_value(events):
                    break
                continue
            if self.state == "argument_string":
                if not self._finish_string(events):
                    break
                continue
            if self.state == "argument_sep":
                if self.pending.startswith(","):
                    self.pending = self.pending[1:]
                    self.state = "argument_head"
                    continue
                if self.pending.startswith(")"):
                    self.pending = self.pending[1:]
                    self._finish_call(events)
                    continue
                if ",)".find(self.pending[0]) < 0:
                    self._malformed()
                break
            if self.state == "call_sep":
                if self.pending.startswith(","):
                    if self.rejected_call is not None:
                        # The calls' join ends the rejected call's text.
                        self._settle_rejected(events)
                    self.pending = self.pending[1:]
                    # What opens a name here is the calls' join, not the
                    # list's open a first name's text carries.
                    self.name_open = ","
                    self.state = "call_started"
                    self.call_start = self._consumed() - 1
                    continue
                if self._literal(self.dialect.call_close):
                    self.state = "content"
                    continue
                break
        if self.rejected_call is not None and self.state == "content":
            self._settle_rejected(events)
        return events


_GEMMA4_QUOTE = '<|"|>'


class _Gemma4CallProjector(_ProjectorBase):
    """The projector of a gemma4 call: `call:NAME{key:value,...}` between
    the call tokens, with `<|"|>`-delimited strings, bare scalars and
    containers of the same. Calls run together; each ends at its `}` and
    the call close follows it."""

    _after_open = "name"
    _after_call = "closing"

    def _begin_parameter(self, name, events):
        name = name.strip(NAME_SPACE)
        kept = name and name not in self.parameter_names and self.call_id is not None
        self.parameter_names.add(name)
        self.parameter_name = name if kept else None
        self.value_types = self.parameter_types.get(name, self.other_types)
        self.value_streams = self.value_types == {"string"}
        self.value_started = False
        self.value_parts = []

    def _end_parameter_value(self, value, events, raw=None):
        """Emit the parameter's value as the JSON its declared types read it
        as, as the python projector does: a string converts, any other kind
        emits where declared and otherwise the raw token."""
        if self.parameter_name is not None:
            types = self.value_types
            if isinstance(value, str):
                value = convert_value(value, types)
            elif (
                types is not None
                and JSON_TYPES[type(value)] not in types
                and not (JSON_TYPES[type(value)] == "integer" and "number" in types)
            ):
                value = raw if raw is not None else str(value)
            self._emit_argument(
                self._key(self.parameter_name) + json_codec.dumps(value), events
            )
        self.parameter_name = None
        self.value_parts = []

    def _drain(self, events):
        if self.state == "name":
            # A name too long to be one stays text, as the content reads it.
            name = ""
            if len(self.pending) <= MAX_NAME_LENGTH:
                name, self.pending = self.pending, ""
            self._begin_call(name, events)
        if self.state == "string":
            # A string that never closed keeps the text it decoded; a
            # streamed one closes on the text it already emitted.
            if self.value_streams:
                if self.parameter_name is not None:
                    self._emit_argument('"', events)
                    self.parameter_name = None
            else:
                self._end_parameter_value("".join(self.value_parts), events)
            self.pending = ""
        elif self.state == "scalar":
            token, self.pending = self.pending.strip(), ""
            self._end_parameter_value(_gemma4_value(token), events, raw=token)
        if self.state in ("arguments", "key"):
            self.pending = ""
            self._finish_call(events)
        if self.state == "closing":
            self.pending = ""
            self.state = "content"

    def _string(self, events):
        """Read a `<|"|>`-delimited string's text to its close, emitting
        a declared string's characters as it goes."""
        if not self.value_started:
            self.value_started = True
            if self.value_streams and self.parameter_name is not None:
                self._emit_argument(self._key(self.parameter_name) + '"', events)
        end = self.pending.find(_GEMMA4_QUOTE)
        if end < 0:
            held = hold_partial(self.pending, _GEMMA4_QUOTE)[1]
            body = self.pending[: len(self.pending) - len(held)]
            self.pending = held
            if self.value_streams:
                if body:
                    self._emit_argument(json_codec.dumps(body)[1:-1], events)
            else:
                self.value_parts.append(body)
            return False
        body = self.pending[:end]
        self.pending = self.pending[end + len(_GEMMA4_QUOTE) :]
        parts = self.value_parts + [body]
        if self.value_streams:
            if body:
                self._emit_argument(json_codec.dumps(body)[1:-1], events)
            self._emit_argument('"', events)
            # The value has been emitted key and all; nothing converts.
            self.parameter_name = None
            self.value_parts = []
        else:
            self._end_parameter_value("".join(parts), events)
        self.state = "arguments"
        return True

    def _scalar(self, events):
        """Read a bare value to its `,` or `}` delimiter at container depth
        zero, `<|"|>` strings inside it skipped, then emit it."""
        depth = 0
        index = 0
        text = self.pending
        while index < len(text):
            if text.startswith(_GEMMA4_QUOTE, index):
                close = text.find(_GEMMA4_QUOTE, index + len(_GEMMA4_QUOTE))
                if close < 0:
                    return False
                index = close + len(_GEMMA4_QUOTE)
                continue
            character = text[index]
            if character in "[{":
                depth += 1
            elif character in "]}":
                if depth == 0:
                    break
                depth -= 1
            elif character == "," and depth == 0:
                break
            index += 1
        else:
            return False
        token = text[:index].strip()
        self.pending = text[index:]
        self._end_parameter_value(_gemma4_value(token), events, raw=token)
        self.state = "arguments"
        return True

    def put(self, text):
        self._ingest(text)
        events = []
        while self.pending:
            if self.rejected_call is not None and self.state == "content":
                self._settle_rejected(events)
            handled = self._output_state(events)
            if handled is not None:
                if not handled:
                    break
                continue
            if self.state == "content":
                if not self._content_state(events):
                    break
                continue
            if self.state == "name":
                # The "{" that ends the name stays: the arguments read
                # past it, or the content reads it with the name.
                if (name := self._name("{", keep=True)) is None:
                    break
                self._begin_call(name, events)
                continue
            if self.state == "arguments":
                stripped = self.pending.lstrip(NAME_SPACE)
                if stripped != self.pending:
                    self.pending = stripped
                    continue
                if self.pending.startswith(","):
                    self.pending = self.pending[1:]
                    continue
                if self.pending.startswith("}"):
                    self.pending = self.pending[1:]
                    self._finish_call(events)
                    continue
                self.state = "key"
                continue
            if self.state == "key":
                if (name := self._name(":")) is None:
                    break
                self._begin_parameter(name, events)
                self.state = "value"
                continue
            if self.state == "value":
                stripped = self.pending.lstrip(NAME_SPACE)
                if stripped != self.pending:
                    self.pending = stripped
                    continue
                if self.pending.startswith(_GEMMA4_QUOTE):
                    self.pending = self.pending[len(_GEMMA4_QUOTE) :]
                    self.state = "string"
                    continue
                if _GEMMA4_QUOTE.startswith(self.pending):
                    break
                self.state = "scalar"
                continue
            if self.state == "string":
                if not self._string(events):
                    break
                continue
            if self.state == "scalar":
                if not self._scalar(events):
                    break
                continue
            if self.state == "closing":
                rest = self.pending.lstrip(NAME_SPACE)
                close = self.dialect.call_close[1:]
                if rest.startswith(close):
                    self.pending = rest[len(close) :]
                    self.state = "content"
                    continue
                if close.startswith(rest):
                    break
                self._malformed()
        if self.rejected_call is not None and self.state == "content":
            self._settle_rejected(events)
        return events


def _gemma4_value(token):
    """A bare gemma4 argument value: `<|"|>` strings, the JSON scalars,
    and containers of the same syntax, or the token itself where it spells
    none."""
    token = token.strip()
    try:
        value, end = _gemma4_read(token, 0)
    except (ValueError, RecursionError):
        return token
    return value if end == len(token) else token


def _gemma4_read(text, index):
    """One value at `index`, as the template writes it, and where it ends;
    ValueError where no value starts there."""
    if index >= len(text):
        raise ValueError("empty value")
    if text.startswith(_GEMMA4_QUOTE, index):
        close = text.find(_GEMMA4_QUOTE, index + len(_GEMMA4_QUOTE))
        if close < 0:
            return text[index + len(_GEMMA4_QUOTE) :], len(text)
        return text[index + len(_GEMMA4_QUOTE) : close], close + len(_GEMMA4_QUOTE)
    if text[index] == "{":
        index += 1
        result = {}
        while index < len(text) and text[index] != "}":
            colon = _gemma4_key_end(text, index)
            key = text[index:colon]
            value, index = _gemma4_read(text, colon + 1)
            result[key] = value
            if index < len(text) and text[index] == ",":
                index += 1
        if index >= len(text):
            raise ValueError("unclosed object")
        return result, index + 1
    if text[index] == "[":
        index += 1
        result = []
        while index < len(text) and text[index] != "]":
            value, index = _gemma4_read(text, index)
            result.append(value)
            if index < len(text) and text[index] == ",":
                index += 1
        if index >= len(text):
            raise ValueError("unclosed array")
        return result, index + 1
    end = index
    while end < len(text) and text[end] not in ",}]":
        end += 1
    scalar = text[index:end].strip()
    if not scalar:
        raise ValueError("empty value")
    try:
        return json_codec.loads(scalar), end
    except ValueError:
        return scalar, end


def _gemma4_key_end(text, index):
    """Where the `:` that ends an object key sits; a `<|"|>` key ends
    where its delimiter does."""
    if text.startswith(_GEMMA4_QUOTE, index):
        close = text.find(_GEMMA4_QUOTE, index + len(_GEMMA4_QUOTE))
        if close < 0:
            raise ValueError("unclosed key")
        index = close + len(_GEMMA4_QUOTE)
    colon = text.find(":", index)
    if colon < 0:
        raise ValueError("key without colon")
    return colon


def _python_call_value(token):
    """A bare argument value of a python-call dialect: the template's scalar
    spellings, or JSON for containers and quoted strings, else the literal
    Python spellings of the same (single-quoted strings and containers),
    else the token itself."""
    token = token.strip()
    if token in _PYTHON_LITERALS:
        return _PYTHON_LITERALS[token]
    value = json_value(token)
    if value is not token:
        return value
    try:
        value = ast.literal_eval(token)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return token
    try:
        return _jsonable(value)
    except (TypeError, RecursionError):
        return token


# The projector a dialect kind binds: StreamingToolCallProjector reads it.
# Kinds not listed read as XML elements.
_PROJECTORS = {
    "python": _PythonCallProjector,
    "gemma4": _Gemma4CallProjector,
}


def _jsonable(value):
    """`value` with tuples as lists, as JSON writes them; TypeError for a
    literal with no JSON form (sets, bytes, dicts with unsized keys)."""
    if isinstance(value, (str, int, float)) or value is None or isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {_jsonable(key): _jsonable(item) for key, item in value.items()}
    raise TypeError("no JSON form")


# Why a call the model wrote was not returned whole: it named a tool the
# request does not declare (returned as text), its arguments are not a JSON
# object (returned as sent, having streamed), or the output ended before it
# closed (dropped where nothing of it streamed, ended incomplete where it
# had).
REJECTED_CALL_REASONS = ("undeclared", "invalid_arguments", "cut")
_REJECTED_CALL_WORDS = {
    "undeclared": "undeclared tool",
    "invalid_arguments": "arguments not a JSON object",
    "cut": "cut before its close",
}


class RejectedCalls:
    """How many calls the server has not returned, by reason, for /status
    and Prometheus."""

    def __init__(self):
        self._lock = threading.Lock()
        self._counts = dict.fromkeys(REJECTED_CALL_REASONS, 0)

    def add(self, reasons):
        with self._lock:
            for reason in reasons:
                self._counts[reason] += 1

    def stats(self):
        with self._lock:
            return dict(self._counts)


def rejected_calls_line(reasons):
    """The part of a log line that says which calls were not returned."""
    counts = {reason: reasons.count(reason) for reason in REJECTED_CALL_REASONS}
    return " · ".join(
        f"{count} {_REJECTED_CALL_WORDS[reason]}"
        for reason, count in counts.items()
        if count
    )


def argument_deltas(arguments):
    # Keep individual SSE frames bounded even when a tool has a large string
    # argument. Callers preserve fragment order.
    for offset in range(0, len(arguments), TOOL_ARGUMENT_DELTA_CHARS):
        yield arguments[offset : offset + TOOL_ARGUMENT_DELTA_CHARS]


@dataclass(slots=True)
class Block:
    """One block of output: the reasoning, a run of text or a tool call."""

    kind: str  # "reasoning", "text" or "tool"
    # The text streamed into the block, or a call's argument fragments.
    parts: list[str]
    call_id: str | None = None
    name: str | None = None
    # "completed" or "incomplete" once the block closes.
    status: str = "in_progress"

    @property
    def text(self):
        return "".join(self.parts)


class BlockSequencer:
    """Output in order as blocks, one open at a time: the reasoning, each run
    of text, each tool call. A new kind or a tool header closes the open
    block. Messages and Responses render the same sequence, streamed or not;
    each callback receives a block with its position."""

    def __init__(self, on_open=None, on_delta=None, on_close=None):
        self.on_open = on_open
        self.on_delta = on_delta
        self.on_close = on_close
        self.blocks = []
        self.open = None

    def _start(self, block):
        self._close("completed")
        self.blocks.append(block)
        self.open = block
        if self.on_open is not None:
            self.on_open(len(self.blocks) - 1, block)

    def _append(self, text):
        self.open.parts.append(text)
        if self.on_delta is not None:
            self.on_delta(len(self.blocks) - 1, self.open, text)

    def _close(self, status):
        block, self.open = self.open, None
        if block is None:
            return
        block.status = status
        if self.on_close is not None:
            self.on_close(len(self.blocks) - 1, block)

    def text(self, field, text):
        """Collected text, in field "reasoning_content" or "content"."""
        kind = "reasoning" if field == "reasoning_content" else "text"
        if self.open is None or self.open.kind != kind:
            self._start(Block(kind, []))
        self._append(text)

    def tool(self, delta):
        """A projected tool delta: a call's header or its arguments."""
        function = delta["function"]
        if "name" in function:
            self._start(Block("tool", [], call_id=delta["id"], name=function["name"]))
        if arguments := function.get("arguments"):
            self._append(arguments)

    def finish(self, incomplete, reasoning_open):
        """Close the open block, cut if the output was cut inside it, and end
        with an empty text block when there is neither text nor a call."""
        if self.open is not None:
            cut = incomplete and (self.open.kind != "reasoning" or reasoning_open)
            self._close("incomplete" if cut else "completed")
        if all(block.kind == "reasoning" for block in self.blocks):
            self._start(Block("text", []))
            self._close("incomplete" if incomplete else "completed")
        return self.blocks


def _validate(validator, value):
    try:
        validator.validate(value)
    except AttributeError as error:
        # referencing's draft 3 crawls the keys of an extends object as schemas
        # whenever a reference lookup scans the document for identifiers.
        raise SchemaEvaluationError(
            "schema reference could not be evaluated"
        ) from error


def validate_response_content(content, validator):
    if validator is None:
        return
    try:
        value = json_codec.loads(content)
        _validate(validator, value)
    except SchemaEvaluationError as error:
        raise APIError(500, str(error), "output_validation_failed") from error
    except (ValueError, ValidationError, Unresolvable, RecursionError) as error:
        raise APIError(
            500,
            f"model returned invalid structured output: {error}",
            "invalid_model_output",
        ) from error
