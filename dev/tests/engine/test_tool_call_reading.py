"""Tool calls as they read out of model output.

Each expectation is the content and calls an output reads as, or a value as
it converts by its declared types. The edge cases at the end say why they
read as they do.
"""

import json
import unittest

from dev.tests.tool_output import (
    project,
    put,
    streamed_arguments,
    streamed_text,
    tool_policy,
)
from server import output as model_output
from server import tool_schema

SCHEMAS = {
    "roll_cut": {
        "type": "object",
        "properties": {
            "cut_at": {"type": "string"},
            "shift": {"type": "number"},
            "new_time": {"type": "string"},
            "item": {"type": "string"},
        },
    },
    "cut_at": {
        "type": "object",
        "properties": {"time": {"type": ["string", "number"]}},
        "required": ["time"],
    },
}


def call(name, *arguments):
    return (
        f"<tool_call>\n<function={name}>\n"
        + "".join(
            f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in arguments
        )
        + "</function>\n</tool_call>"
    )


PARSES = {
    "the order the model writes (#293)": (
        call("roll_cut", ("item", "s1"), ("shift", "-0.5")),
        [("roll_cut", {"item": "s1", "shift": -0.5})],
    ),
    "a union with a string (#294)": (
        call("cut_at", ("time", "12:00")),
        [("cut_at", {"time": "12:00"})],
    ),
    "no </tool_call>": (
        "<tool_call>\n<function=roll_cut>\n<parameter=item>\ns1\n</parameter>\n"
        "</function>",
        [("roll_cut", {"item": "s1"})],
    ),
    "the call's close in place of its function's": (
        "<tool_call>\n<function=roll_cut>\n<parameter=item>\ns1\n</parameter>\n"
        "</tool_call>",
        [("roll_cut", {"item": "s1"})],
    ),
    "space around the names": (
        "<tool_call>\n<function= roll_cut >\n<parameter= item >\ns1\n"
        "</parameter>\n</function>\n</tool_call>",
        [("roll_cut", {"item": "s1"})],
    ),
    "a parameter the tool does not declare": (
        call("roll_cut", ("item", "s1"), ("count", "2")),
        [("roll_cut", {"item": "s1", "count": 2})],
    ),
    "a value keeps inner newlines and markup": (
        call("roll_cut", ("item", "\nline 1\n<b>line 2</b>\n")),
        [("roll_cut", {"item": "\nline 1\n<b>line 2</b>\n"})],
    ),
    "a value holds the tags in any other order": (
        call(
            "roll_cut",
            (
                "item",
                '<p>\n</parameter>\n</p>\nEND = "</function>"\n'
                'OPEN = "<parameter=" "<tool_call>"\n</parameter>',
            ),
        ),
        [
            (
                "roll_cut",
                {
                    "item": '<p>\n</parameter>\n</p>\nEND = "</function>"\n'
                    'OPEN = "<parameter=" "<tool_call>"\n</parameter>'
                },
            )
        ],
    ),
    "output that ends inside a call": (
        "<tool_call>\n<function=roll_cut>\n<parameter=item>\ns1\n</parameter>\n",
        [("roll_cut", {"item": "s1"})],
    ),
}

# The value a parameter's text converts to by its declared types: the JSON
# the text spells, but a string where one may be the value and the JSON is
# not of another declared type.
CONVERSIONS = (
    ({"type": "string"}, "123", "123"),
    ({"type": "string"}, "true", "true"),
    ({"type": "integer"}, "42", 42),
    ({"type": "integer"}, " 12 ", 12),
    ({"type": "integer"}, "1_000", "1_000"),
    ({"type": "integer"}, "+5", "+5"),
    ({"type": "integer"}, "012", "012"),
    ({"type": "integer"}, "4.5", 4.5),
    ({"type": "integer"}, "abc", "abc"),
    ({"type": "number"}, "-0.5", -0.5),
    ({"type": "number"}, "2.0", 2.0),
    ({"type": "number"}, "1e3", 1000.0),
    ({"type": "number"}, "12345678901234567890", 12345678901234567890),
    ({"type": "number"}, "inf", "inf"),
    ({"type": "number"}, "NaN", "NaN"),
    ({"type": "boolean"}, "true", True),
    ({"type": "boolean"}, "True", True),
    ({"type": "boolean"}, " False ", False),
    ({"type": "boolean"}, "TRUE", "TRUE"),
    ({"type": ["integer", "null"]}, "None", None),
    ({"type": "integer"}, "True", "True"),
    ({"type": ["string", "boolean"]}, "True", "True"),
    ({"type": ["string", "null"]}, "None", "None"),
    ({"type": "object"}, '{"a": 1}', {"a": 1}),
    ({"type": "object"}, "{", "{"),
    ({"type": "array"}, "[1, 2]", [1, 2]),
    ({"type": "array"}, '"x"', "x"),
    ({"type": ["string", "null"]}, "null", None),
    ({"type": ["string", "null"]}, "NULL", "NULL"),
    ({"type": ["string", "null"]}, '"null"', '"null"'),
    ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "null", None),
    ({"oneOf": [{"type": "string"}, {"type": "null"}]}, "none", "none"),
    ({"type": ["string", "number"]}, "12:00", "12:00"),
    ({"type": ["string", "number"]}, "12", 12),
    ({"type": ["string", "integer"]}, "0800", "0800"),
    ({"type": ["string", "boolean"]}, "1", "1"),
    ({"type": ["string", "object"]}, "123", "123"),
    ({"type": ["string", "object"]}, '{"a": 1}', {"a": 1}),
    ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, "abc", "abc"),
    ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, "7", 7),
    ({"anyOf": [{"type": "integer"}, {}]}, "x", "x"),
    ({"allOf": [{"type": "integer"}, {"minimum": 0}]}, "5", 5),
    ({"enum": [1, 2, "x"]}, "1", 1),
    ({"enum": [1, 2, "x"]}, "x", "x"),
    ({}, '{"a": 1}', {"a": 1}),
    ({}, "7", 7),
    ({}, "seven", "seven"),
    ({}, "True", "True"),
)


def unique_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) < len(keys):
        raise AssertionError(f"repeated keys: {keys}")
    return dict(pairs)


class ToolCallReadingTests(unittest.TestCase):
    def read(self, text, schemas=None):
        """The content and calls read from `text`, the same however the text
        arrives, and streamed as they are reported, each object's keys
        once."""
        policy = tool_policy(SCHEMAS if schemas is None else schemas)
        results = set()
        for size in (None, 1, 5):
            content, calls, events = project(text, policy, size=size)
            self.assertEqual(streamed_text(events), content)
            self.assertEqual(
                streamed_arguments(events),
                "".join(call["function"]["arguments"] for call in calls),
            )
            results.add(json.dumps([content, calls]))
        self.assertEqual(len(results), 1)
        return content, [
            (
                call["function"]["name"],
                json.loads(
                    call["function"]["arguments"], object_pairs_hook=unique_keys
                ),
            )
            for call in calls
        ]

    def test_outputs_read_into_calls_and_content(self):
        for name, (text, calls) in PARSES.items():
            with self.subTest(name):
                self.assertEqual(self.read(text), ("", calls))
        content, calls = self.read("Let me cut it.\n\n" + call("cut_at", ("time", "1")))
        self.assertEqual(
            (content.strip(), calls), ("Let me cut it.", [("cut_at", {"time": 1})])
        )
        # A </think> in text is dropped.
        content, calls = self.read("Sure.</think> Here" + call("roll_cut"))
        self.assertEqual((content, calls), ("Sure. Here", [("roll_cut", {})]))

    def test_a_call_that_names_no_function_reads_as_its_text(self):
        # Nothing of a call has streamed by the time its name is read, so an
        # opening without a name, or with one too long to be a name, is the
        # text the model wrote, and a call after it still reads.
        for name in ("", "  ", "x" * (tool_schema.MAX_NAME_LENGTH + 1)):
            nameless = call(name, ("item", "x"))
            with self.subTest(name=name[:8]):
                self.assertEqual(self.read(nameless), (nameless, []))
                content, calls = self.read(
                    nameless + "\n" + call("roll_cut", ("item", "y"))
                )
                self.assertEqual(
                    (content.strip(), calls), (nameless, [("roll_cut", {"item": "y"})])
                )
        # Output that ends inside the name.
        for ending in (
            "<tool_call>\n<function= ",
            "<tool_call>\n<function=" + "x" * (tool_schema.MAX_NAME_LENGTH + 1),
        ):
            with self.subTest(ending=ending[:24]):
                self.assertEqual(self.read(ending), (ending, []))
        # A nameless opening in the minicpm5 dialect reads the same.
        policy = tool_schema.ToolPolicy(
            schemas=SCHEMAS,
            required=False,
            parallel=True,
            strict=frozenset(),
            constrained=False,
            dialect=tool_schema.MINICPM5_XML,
        )
        nameless = '<function name=""><param name="item">x</param></function>'
        for size in (None, 1, 5):
            content, calls, events = project(nameless, policy, size=size)
            self.assertEqual((content, calls), (nameless, []))
            self.assertEqual(streamed_text(events), nameless)

    def test_minicpm5_dialect_reads(self):
        """The minicpm5 dialect's calls — `<function name="n"><param
        name="p">v</param></function>` elements apart by `<tool_sep>` or
        space, values possibly CDATA-wrapped — read as the default
        dialect's do."""
        policy = tool_schema.ToolPolicy(
            schemas=SCHEMAS,
            required=False,
            parallel=True,
            strict=frozenset(),
            constrained=False,
            dialect=tool_schema.MINICPM5_XML,
        )
        cases = (
            (
                'Up next.\n<function name="roll_cut"><param name="item">s1</param>'
                '<param name="shift">-0.5</param></function><tool_sep>'
                '<function name="cut_at"><param name="time">'
                "<![CDATA[12:00\n]]></param></function>",
                "Up next.",
                [
                    ("roll_cut", {"item": "s1", "shift": -0.5}),
                    ("cut_at", {"time": "12:00\n"}),
                ],
            ),
            # Space the model leaves between the elements.
            (
                '<function name="roll_cut">\n<param name="item">s1</param>\n'
                '<param name="shift">-0.5</param>\n</function>',
                "",
                [("roll_cut", {"item": "s1", "shift": -0.5})],
            ),
        )
        for text, expected_content, expected_calls in cases:
            for size in (None, 1, 5):
                with self.subTest(size=size):
                    content, calls, _ = project(text, policy, size=size)
                    self.assertEqual(content.strip(), expected_content)
                    self.assertEqual(
                        [
                            (
                                call_["function"]["name"],
                                json.loads(call_["function"]["arguments"]),
                            )
                            for call_ in calls
                        ],
                        expected_calls,
                    )

    def test_values_convert_by_their_declared_types(self):
        for schema, text, value in CONVERSIONS:
            with self.subTest(schema=schema, text=text):
                tool = {"type": "object", "properties": {"value": schema}}
                _, calls = self.read(call("f", ("value", text)), {"f": tool})
                self.assertEqual(calls, [("f", {"value": value})])
                self.assertIs(type(calls[0][1]["value"]), type(value))

    def test_edge_cases(self):
        # Calls open only where the template writes them: the tags in prose,
        # and a call written as JSON, stay text.
        for prose in (
            "Fix the </parameter> and <function= handling.\n",
            "Wrap calls in <tool_call> tags with <function=NAME> inside.\n",
            '<tool_call>\n{"name": "roll_cut", "arguments": {}}\n</tool_call>\n',
        ):
            with self.subTest(prose=prose):
                self.assertEqual(
                    self.read(prose + call("roll_cut", ("item", "x"))),
                    (prose, [("roll_cut", {"item": "x"})]),
                )
        # A repeated parameter keeps its first value, which has streamed, so
        # the arguments stay valid JSON.
        repeated = call("roll_cut", ("item", "a"), ("shift", "1"), ("item", "b"))
        self.assertEqual(
            self.read(repeated)[1], [("roll_cut", {"item": "a", "shift": 1})]
        )
        # A const converts as an enum of its value.
        schema = {
            "type": "object",
            "properties": {"n": {"const": 5}, "on": {"const": True}},
        }
        self.assertEqual(
            self.read(call("f", ("n", "5"), ("on", "true")), {"f": schema})[1],
            [("f", {"n": 5, "on": True})],
        )
        # Text after a call stays content (#231), with or without the call's
        # close.
        for closed in (
            call("roll_cut"),
            call("roll_cut").removesuffix("\n</tool_call>"),
        ):
            with self.subTest(closed=closed):
                self.assertEqual(self.read(closed + "\nDone.")[0].strip(), "Done.")
        # A call the token limit cuts keeps the arguments it streamed.
        cut = (
            "<tool_call>\n<function=roll_cut>\n<parameter=item>\ns1\n"
            "</parameter>\n<parameter=cut_at>\n12:"
        )
        _, calls, events = project(cut, tool_policy(SCHEMAS), incomplete=True)
        arguments = '{"item":"s1","cut_at":"12:'
        self.assertEqual(
            [(c["function"]["name"], c["function"]["arguments"]) for c in calls],
            [("roll_cut", arguments)],
        )
        self.assertEqual(streamed_arguments(events), arguments)
        # Types are read through local references, a parameter's own and the
        # one a model such as pydantic's recursive one puts at the top.
        point = {
            "type": "object",
            "properties": {"point": {"$ref": "#/$defs/Point"}},
            "$defs": {"Point": {"type": "object"}},
        }
        node = {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "size": {"type": "integer"},
                        "children": {
                            "type": "array",
                            "items": {"$ref": "#/$defs/Node"},
                        },
                    },
                }
            },
            "$ref": "#/$defs/Node",
        }
        for schema, arguments, expected in (
            (point, (("point", '{"x": 1}'),), {"point": {"x": 1}}),
            (
                node,
                (("name", "root"), ("size", "3"), ("children", "[]")),
                {"name": "root", "size": 3, "children": []},
            ),
        ):
            with self.subTest(schema=schema):
                self.assertEqual(
                    self.read(call("f", *arguments), {"f": schema})[1],
                    [("f", expected)],
                )


class DeclaredToolFilteringTests(unittest.TestCase):
    """Only the tools a request declares become tool calls: a call of any
    other is the text the model wrote, counted as rejected; a cut call ends
    as upstream 1.7.4 hardened output projection."""

    def project(self, text, policy, incomplete=False, size=None):
        """The content, calls, events and rejections of `text`."""
        projector = model_output.StreamingToolCallProjector(policy, "test")
        events = put(projector, text, size)
        content, calls, owed = projector.finish(incomplete)
        return content, calls, events + owed, projector.rejections

    def test_a_call_of_an_undeclared_tool_reads_as_its_text(self):
        text = call("search", ("limit", "5"), ("query", "a b"))
        for size in (None, 1, 5):
            with self.subTest(size=size):
                content, calls, events, rejections = self.project(
                    text, tool_policy(SCHEMAS), size=size
                )
                self.assertEqual((content, calls), (text, []))
                self.assertEqual(streamed_text(events), text)
                self.assertNotIn("tool", [kind for kind, _ in events])
                self.assertEqual(rejections, ["undeclared"])

    def test_an_undeclared_call_keeps_the_text_and_calls_around_it(self):
        undeclared = call("search", ("query", "x"))
        declared = call("roll_cut", ("item", "s1"))
        text = "Before.\n" + undeclared + "Between.\n" + declared + "\nAfter."
        content, calls, events, rejections = self.project(text, tool_policy(SCHEMAS))
        self.assertIn(undeclared, content)
        self.assertTrue(content.startswith("Before.\n"), content)
        self.assertTrue(content.endswith("After."), content)
        self.assertEqual(
            [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls],
            [("roll_cut", {"item": "s1"})],
        )
        self.assertEqual(rejections, ["undeclared"])
        # The text streamed in order: the rejected call's text is content.
        self.assertEqual(streamed_text(events), content)

    def test_a_call_names_a_tool_whatever_its_case(self):
        # A name the model writes in another case is the declared tool,
        # returned under the declared capitalization, its values converting
        # by the declared schema.
        for written in ("Roll_Cut", "ROLL_CUT", "roll_cut"):
            with self.subTest(written=written):
                content, calls, _, rejections = self.project(
                    call(written, ("item", "s1"), ("shift", "-0.5")),
                    tool_policy(SCHEMAS),
                )
                self.assertEqual((content, rejections), ("", []))
                self.assertEqual(
                    [
                        (c["function"]["name"], json.loads(c["function"]["arguments"]))
                        for c in calls
                    ],
                    [("roll_cut", {"item": "s1", "shift": -0.5})],
                )

    def test_a_case_match_ambiguous_between_tools_is_undeclared(self):
        schemas = {"Tool": {}, "tool": {}}
        content, calls, _, rejections = self.project(
            call("TOOL"), tool_policy(schemas)
        )
        self.assertEqual(calls, [])
        self.assertEqual(rejections, ["undeclared"])
        self.assertIn("<function=TOOL>", content)
        # An exact match names its tool even so.
        _, calls, _, _ = self.project(call("Tool"), tool_policy(schemas))
        self.assertEqual([c["function"]["name"] for c in calls], ["Tool"])

    def test_a_cut_inside_an_undeclared_call_drops_it(self):
        # Nothing of the call streamed, so a call the token limit cuts
        # before its close is no call: it is dropped, and counted cut.
        text = "Deleting.\n<tool_call>\n<function=search>\n<parameter=query>\nrm"
        content, calls, events, rejections = self.project(
            text, tool_policy(SCHEMAS), incomplete=True
        )
        self.assertEqual((content, calls), ("Deleting.\n", []))
        self.assertNotIn("rm", content)
        self.assertNotIn("tool", [kind for kind, _ in events])
        self.assertEqual(rejections, ["cut"])

    def test_a_cut_inside_a_declared_call_ends_it_incomplete(self):
        # A declared call streams as it reads, so a cut ends it with the
        # arguments it streamed.
        text = "<tool_call>\n<function=roll_cut>\n<parameter=item>\ns1\n</parameter>\n<parameter=cut_at>\n12:"
        content, calls, events, rejections = self.project(
            text, tool_policy(SCHEMAS), incomplete=True
        )
        arguments = '{"item":"s1","cut_at":"12:'
        self.assertEqual(
            [(c["function"]["name"], c["function"]["arguments"]) for c in calls],
            [("roll_cut", arguments)],
        )
        self.assertEqual(streamed_arguments(events), arguments)
        self.assertEqual(rejections, ["cut"])

    def test_output_ending_inside_an_undeclared_call_reads_it_as_text(self):
        # Output the model ended (not the token limit) closes the call it
        # ended inside, and a call of an undeclared tool is then its text.
        text = "<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n"
        content, calls, _, rejections = self.project(text, tool_policy(SCHEMAS))
        self.assertEqual(calls, [])
        self.assertIn("<function=search>", content)
        self.assertEqual(rejections, ["undeclared"])

    def test_an_undeclared_call_in_the_python_dialect_reads_as_its_text(self):
        policy = tool_schema.ToolPolicy(
            schemas=SCHEMAS,
            required=False,
            parallel=True,
            strict=frozenset(),
            constrained=False,
            dialect=tool_schema.LFM25_PYTHON,
        )
        text = "<|tool_call_start|>[search(query='x')]<|tool_call_end|>"
        content, calls, events, rejections = self.project(text, policy)
        self.assertEqual(calls, [])
        self.assertIn("search(query='x')", content)
        self.assertEqual(rejections, ["undeclared"])
        self.assertNotIn("tool", [kind for kind, _ in events])

    def test_a_second_python_call_after_a_rejected_one_still_reads(self):
        policy = tool_schema.ToolPolicy(
            schemas=SCHEMAS,
            required=False,
            parallel=True,
            strict=frozenset(),
            constrained=False,
            dialect=tool_schema.LFM25_PYTHON,
        )
        text = (
            "<|tool_call_start|>[search(query='x'), roll_cut(item='s1')]"
            "<|tool_call_end|>"
        )
        content, calls, _, rejections = self.project(text, policy)
        self.assertEqual(
            [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls],
            [("roll_cut", {"item": "s1"})],
        )
        self.assertIn("search(query='x')", content)
        self.assertEqual(rejections, ["undeclared"])

    def test_arguments_object_validation(self):
        self.assertTrue(model_output._arguments_object('{"a": 1}'))
        self.assertTrue(model_output._arguments_object("{}"))
        self.assertFalse(model_output._arguments_object('{"a": 1'))
        self.assertFalse(model_output._arguments_object("[1]"))
        self.assertFalse(model_output._arguments_object("1"))
        self.assertFalse(model_output._arguments_object(""))

    def test_rejected_calls_counters(self):
        counters = model_output.RejectedCalls()
        self.assertEqual(
            counters.stats(), {"undeclared": 0, "invalid_arguments": 0, "cut": 0}
        )
        counters.add(["undeclared", "cut", "undeclared"])
        self.assertEqual(
            counters.stats(), {"undeclared": 2, "invalid_arguments": 0, "cut": 1}
        )
        self.assertEqual(
            model_output.rejected_calls_line(["undeclared", "cut", "undeclared"]),
            "2 undeclared tool · 1 cut before its close",
        )
        self.assertEqual(model_output.rejected_calls_line([]), "")


if __name__ == "__main__":
    unittest.main()
