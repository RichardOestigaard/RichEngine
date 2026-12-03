"""The server's side of the RichEngine native protocol.

It encodes client frames and decodes engine events; ``runtime/engine/
Protocol.*`` does the reverse. ``dev/tests/engine/protocol_golden.txt`` pins
the bytes both sides agree on.
"""

from __future__ import annotations

import array
import math
import struct
import sys
from dataclasses import dataclass, fields
from enum import IntEnum, IntFlag
from typing import TypeAlias

PROTOCOL_VERSION = 11
FRAME_HEADER_BYTES = 24
STATUS_SCHEMA_VERSION = 10
# Score-only requests carry 2..255 distinct option token ids and produce no
# generated tokens; a successful score DoneEvent returns one raw
# final-position logit per requested token, in request order.
MIN_SCORE_TOKENS = 2
MAX_SCORE_TOKENS = 255
# Patches per image, the most the vision encoder takes; the server's pixel
# cap may allow fewer.
MAX_IMAGE_PATCHES = 16384
# Image pixels travel inside the request frame; a multi-image agent turn can
# carry well over 64 MiB of resized RGB bytes.
MAX_FRAME_PAYLOAD_BYTES = 256 * 1024 * 1024
MAX_STATUS_JSON_BYTES = 32 * 1024 * 1024
MAX_ERROR_STRING_BYTES = 1024 * 1024
MAX_PROMPT_TOKENS = 1 << 20
MAX_LOGICAL_OUTPUT_TOKENS = 1 << 20
MAX_TOKEN_BATCH = 4096
# Speech frames carry fp32 samples: 1920 per codec frame plus the flush tail.
MAX_AUDIO_PCM_SAMPLES = 1 << 16
MAX_SIMULATION_TOKENS = 32
MAX_FORCED_TOKENS = 4096
# Video input spends spans fast: one per temporal frame pair (up to 192
# for a 384-frame clip) and one per soundtrack piece.
MAX_IMAGE_SPANS = 256
MAX_AUDIO_SPANS = 256
# One mel frame is 128 float32 values (10 ms of 16 kHz audio); a clip is
# bounded by the frontend's duration cap, the protocol by this frame count.
MAX_AUDIO_MEL_FRAMES = 64_000
MAX_MASK_WORDS = 1 << 20
# A shipped vocabulary names at most 4M tokens of at most 64 MiB of bytes.
MAX_VOCABULARY_TOKENS = 1 << 22
MAX_VOCABULARY_BYTES = 1 << 26
# A shipped constraint DFA fits its states in a signed 15-bit id.
MAX_DFA_STATES = 32767

_MAGIC = b"RICH"
_HEADER = struct.Struct("<4sHHHHQI")
# Replay can update the integer deadlines without decoding sampling floats.
_REQUEST_HEAD = struct.Struct("<QBBQQ")
_REQUEST = struct.Struct(_REQUEST_HEAD.format + "IIIIffIffffQBIIIIII")
_IMAGE_SPAN = struct.Struct("<IIIIQQI")
_AUDIO_SPAN = struct.Struct("<IIIQQ")
_CANCEL = struct.Struct("<Q")
_MASK_RESPONSE = struct.Struct("<QQI")
_STATUS_REQUEST = struct.Struct("<Q")
_FORCED_TOKENS = struct.Struct("<QI")
_VOCABULARY = struct.Struct("<II")
_CONSTRAINT_DFA = struct.Struct("<QII")
# The u32 length prefixes on the frames' variable tails (spec-bitset bytes,
# eos ids, marker bytes).
_SPEC_BITS_LEN = struct.Struct("<I")
_READY = struct.Struct("<IIBBBx")
_AUDIO_PCM = struct.Struct("<QII")
_START = struct.Struct("<QII")
_PROMPT_PROGRESS = struct.Struct("<QIQ")
_TOKENS = struct.Struct("<QII")
_MASK_REQUEST = struct.Struct("<QQII")
_DONE = struct.Struct("<QBIIQQQIII")
_ERROR = struct.Struct("<BBQII")
_STATUS_JSON = struct.Struct("<Q")

assert (
    array.array("I").itemsize == 4
    and array.array("f").itemsize == 4
    and sys.byteorder == "little"
)
assert _HEADER.size == FRAME_HEADER_BYTES
assert _REQUEST.size == 103
assert _IMAGE_SPAN.size == 36
assert _AUDIO_SPAN.size == 28
assert _READY.size == 12
assert _START.size == 16
assert _DONE.size == 53
assert _ERROR.size == 18
assert _STATUS_JSON.size == 8

REQUEST_FIXED_BYTES = _REQUEST.size
IMAGE_SPAN_BYTES = _IMAGE_SPAN.size
AUDIO_SPAN_BYTES = _AUDIO_SPAN.size


class FrameType(IntEnum):
    REQUEST = 0x0001
    CANCEL = 0x0002
    MASK_RESPONSE = 0x0003
    STATUS_REQUEST = 0x0004
    FORCED_TOKENS = 0x0005
    CONSTRAINT_DFA = 0x0006
    VOCABULARY = 0x0007
    SCORE_BATCH = 0x0008
    CORPUS_APPEND = 0x0009

    READY = 0x0100
    START = 0x0101
    TOKENS = 0x0102
    MASK_REQUEST = 0x0103
    DONE = 0x0104
    ERROR = 0x0105
    STATUS_JSON = 0x0107
    PROMPT_PROGRESS = 0x0108
    AUDIO_PCM = 0x0109


# The frame types the engine sends; the others are the server's.
_EVENT_TYPES = frozenset(
    {
        FrameType.READY,
        FrameType.START,
        FrameType.TOKENS,
        FrameType.MASK_REQUEST,
        FrameType.DONE,
        FrameType.ERROR,
        FrameType.STATUS_JSON,
        FrameType.PROMPT_PROGRESS,
        FrameType.AUDIO_PCM,
    }
)


class FailureClass(IntEnum):
    REQUEST_ERROR = 1
    ENGINE_UNHEALTHY = 2
    PROTOCOL_FATAL = 3


# Issue codes travel by name; the values need not be contiguous.
class IssueCode(IntEnum):
    NONE = 0
    BAD_MAGIC = 1
    UNSUPPORTED_VERSION = 2
    INVALID_HEADER_SIZE = 3
    UNKNOWN_FRAME_TYPE = 4
    NON_ZERO_HEADER_FLAGS = 5
    NON_ZERO_RESERVED_FIELD = 6
    FRAME_TOO_LARGE = 7
    INVALID_PAYLOAD_LENGTH = 8
    TRUNCATED_FRAME = 9
    INVALID_REQUEST_ID = 10
    INVALID_ENUM_VALUE = 11
    INVALID_DEADLINE = 12
    INVALID_SAMPLING = 13
    INVALID_COUNT = 14
    INVALID_CONSTRAINT = 15
    INVALID_ERROR_CLASSIFICATION = 16
    LIMIT_EXCEEDED = 18
    INTEGER_OVERFLOW = 19
    ALLOCATION_FAILURE = 20


def frame_type_name(frame_type: FrameType) -> str:
    return frame_type.name.lower()


def failure_class_name(failure_class: FailureClass) -> str:
    return failure_class.name.lower()


def issue_code_name(code: IssueCode) -> str:
    return code.name.lower()


@dataclass(slots=True, frozen=True)
class ProtocolIssue:
    failure_class: FailureClass
    code: IssueCode
    request_id: int
    message: str

    def describe(self) -> str:
        result = (
            f"{failure_class_name(self.failure_class)}:{issue_code_name(self.code)}"
        )
        if self.request_id:
            result += f" request={self.request_id}"
        if self.message:
            result += f": {self.message}"
        return result


class ProtocolError(Exception):
    def __init__(self, issue: ProtocolIssue):
        self.issue = issue
        super().__init__(issue.describe())


class RequestPriority(IntEnum):
    FOREGROUND = 0
    NORMAL = 1
    BACKGROUND = 2


class ConstraintMode(IntEnum):
    NONE = 0
    TOKEN_MASK = 1


class RequestFlag(IntFlag):
    # Never select the model's stop tokens, so generation runs to its output
    # limit. Only unconstrained generation can carry it.
    IGNORE_END_OF_SEQUENCE = 1 << 0
    # The serving layer expects reuse of earlier traffic (session
    # continuation, prompt-prefix match or corpus suffix hit): the
    # cross-request n-gram corpus may draft for this lane when enabled in
    # hinted mode (RICHENGINE_NGRAM_CORPUS=2).
    NGRAM_CORPUS_HINT = 1 << 1
    # The request never drafts from the cross-request n-gram corpus and
    # its stream never joins it — for traffic that must not feed later
    # requests.
    NGRAM_CORPUS_OPT_OUT = 1 << 2


# A request with any other bit set is a request error.
_REQUEST_FLAG_BITS = int(
    RequestFlag.IGNORE_END_OF_SEQUENCE
    | RequestFlag.NGRAM_CORPUS_HINT
    | RequestFlag.NGRAM_CORPUS_OPT_OUT
)


@dataclass(slots=True, frozen=True)
class SamplingParameters:
    """The defaults are greedy selection with nothing changing the logits,
    which score requests require. A top_k of 0, or one past the vocabulary,
    keeps every token; the default penalties change nothing, and a min_p of
    0 drops no token."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    min_p: float = 0.0


# The sampling options a request names, in the frame's order.
SAMPLING_FIELDS: tuple[str, ...] = tuple(
    field.name for field in fields(SamplingParameters)
)


@dataclass(slots=True, frozen=True)
class ImageSpan:
    """One image in the prompt: its placeholder token run, the patch grid of
    the resized pixels, and a 128-bit digest of that content. Placeholder
    token ids are identical for every image, so cache identity keys on spans.
    """

    offset: int
    tokens: int
    grid_height: int
    grid_width: int
    digest_lo: int
    digest_hi: int
    # Temporal frames the pixel payload carries: 1 for a still image, 2 for
    # a video frame pair (the LFM3-VL tower's two temporal conv slices,
    # frame 0 first). The token count is the merged grid's either way.
    frames: int = 1

    @property
    def pixel_bytes(self) -> int:
        return self.frames * self.grid_height * 16 * self.grid_width * 16 * 3


@dataclass(slots=True, frozen=True)
class AudioSpan:
    """One audio clip in the prompt: the run of placeholder tokens it
    occupies (one per 8 mel frames), its mel frame count, and a 128-bit
    digest of the float32 [128, mel_frames] mel payload it carries."""

    offset: int
    tokens: int
    mel_frames: int
    digest_lo: int
    digest_hi: int

    @property
    def mel_bytes(self) -> int:
        return self.mel_frames * 128 * 4


class ByteSegments:
    """Immutable byte chunks carried without joining them first."""

    __slots__ = ("_parts", "_size")

    def __init__(self, parts):
        chunks = []
        for part in parts:
            if type(part) is not bytes:
                raise ValueError("byte segments must contain bytes")
            if part:
                chunks.append(part)
        self._parts = tuple(chunks)
        self._size = sum(len(part) for part in chunks)

    @property
    def parts(self):
        return self._parts

    @property
    def size(self):
        return self._size

    def __len__(self):
        return self.size

    def __bool__(self):
        return bool(self.size)

    def tobytes(self):
        if not self.parts:
            return b""
        if len(self.parts) == 1:
            return self.parts[0]
        return b"".join(self.parts)

    def __bytes__(self):
        return self.tobytes()

    def __eq__(self, other):
        if type(other) is bytes:
            return self.tobytes() == other
        if type(other) is ByteSegments:
            return self.parts == other.parts or self.tobytes() == other.tobytes()
        return NotImplemented

    def __repr__(self):
        return f"ByteSegments(parts={len(self.parts)}, bytes={self.size})"


@dataclass(slots=True, frozen=True)
class RequestFrame:
    request_id: int
    priority: RequestPriority
    absolute_deadline_unix_micros: int
    remaining_deadline_micros: int
    logical_max_output_tokens: int
    prompt_tokens: tuple[int, ...]
    sampling: SamplingParameters
    seed: int
    constraint: ConstraintMode
    # Sorted, non-overlapping image spans and their resized uint8 RGB pixels
    # concatenated in span order; both empty for text-only requests.
    image_spans: tuple[ImageSpan, ...]
    image_pixels: bytes | ByteSegments
    # Sorted, non-overlapping audio spans and their float32 [128, T] mels
    # concatenated in span order; both empty without audio input.
    audio_spans: tuple[AudioSpan, ...]
    audio_mel: bytes | ByteSegments
    return_progress: bool
    # Option token ids for score-only requests; empty means ordinary
    # generation. Score tokens serialize after the image pixel bytes.
    score_tokens: tuple[int, ...]
    # Trailing prompt tokens of the chat template's generation prompt; zero
    # when unknown. It must leave at least one prompt token.
    generation_prompt_tokens: int
    flags: RequestFlag
    # Leading prompt tokens that later requests are expected to share, such
    # as the chat template's system prompt and tools; zero when unknown. It
    # must not exceed the prompt.
    shared_prefix_tokens: int = 0
    # Leading prompt tokens before the final user/branch point sibling
    # continuations share; zero when unknown. It must not exceed the prompt.
    branch_boundary_tokens: int = 0
    # A shared prefix held outside prompt_tokens so batch jobs never copy it
    # per request; the serialized prompt is prefix_tokens + prompt_tokens.
    prefix_tokens: tuple = ()
    # Experimental sparse-prefill positions: empty, or one strictly increasing
    # original prompt position per reduced prompt token.
    sparse_positions: tuple[int, ...] = ()


@dataclass(slots=True, frozen=True)
class CancelFrame:
    request_id: int


@dataclass(slots=True, frozen=True)
class MaskResponseFrame:
    request_id: int
    mask_request_id: int
    # Little-endian uint32 words, words_per_mask per mask row.
    mask_words: bytes


@dataclass(slots=True, frozen=True)
class ForcedTokensFrame:
    """Grammar-forced tokens the next constrained decode may feed verbatim.

    tokens[0] must equal the request's pending anchor for the span to
    apply; the engine treats tokens[1:] as guaranteed proposals."""

    request_id: int
    tokens: tuple[int, ...]


@dataclass(slots=True, frozen=True)
class CorpusAppendFrame:
    """A standalone token stream for the cross-request n-gram corpus:
    workspace files, tool outputs, emission-format copies pushed ahead of
    the request that re-emits them (RICHENGINE_NGRAM_CORPUS)."""

    tokens: tuple[int, ...]
    # Conversation key the corpus doc inherits; 0 = workspace/global.
    session: int = 0


@dataclass(slots=True, frozen=True)
class ConstraintDfaFrame:
    """A compiled byte-level constraint DFA for one request.

    table is n_states rows of 256 little-endian int16 next-state ids, -1 for
    a dead transition (the host prunes edges that cannot reach an accepting
    state, so a non-dead end always stays live); accepting is the
    EOS-admitting bitset — the DFA's accepting ∪ free-text states; eos_ids
    is the grammar's EOS set (≤ 8 ids), admitted from an EOS-admitting
    state; marker is n_states*32 bytes, bit b of state s marking edge
    (s, b) special-only. costs is the optional trailing budget section:
    n_states little-endian int16 termination bounds, 32767 where no bounded
    walk exists; empty keeps the frame on engines without it."""

    request_id: int
    n_states: int
    table: bytes
    accepting: bytes
    eos_ids: tuple
    marker: bytes
    costs: tuple = ()


@dataclass(slots=True, frozen=True)
class VocabularyFrame:
    """Every token's raw bytes, in token-id order, once per engine generation.

    Serialized as the concatenated bytes plus vocab+1 prefix offsets, so an
    empty token reads as equal consecutive offsets, then the special-token
    bitset — bit t of spec_bits names token t special for the marker rule.
    special_tokens is the id set the bitset is packed from."""

    vocab_tokens: tuple
    special_tokens: tuple = ()


@dataclass(slots=True, frozen=True)
class StatusRequestFrame:
    correlation_id: int


@dataclass(slots=True, frozen=True)
class ScoreBatchItem:
    """One score-only request's own tokens within a ScoreBatchFrame: its
    prompt is the batch prefix plus these suffix tokens."""

    request_id: int
    suffix_tokens: tuple[int, ...]
    score_tokens: tuple[int, ...]


@dataclass(slots=True, frozen=True)
class ScoreBatchFrame:
    """A batch of score-only requests sharing one prompt prefix — the
    decision pathway's questions over one state. The engine expands each
    item to a score request whose shared prefix is the prefix length."""

    priority: RequestPriority
    absolute_deadline_unix_micros: int
    remaining_deadline_micros: int
    prefix_tokens: tuple[int, ...]
    items: tuple[ScoreBatchItem, ...]


# A batch covers a /v1/systemone request's question cap.
MAX_SCORE_BATCH_ITEMS = 64


@dataclass(slots=True, frozen=True)
class ReadyEvent:
    max_concurrent_requests: int
    max_context_tokens: int
    # Requests may carry image spans; false for a model serving without vision.
    vision: bool
    # Requests may carry audio spans; false without the audio encoder.
    audio: bool = False
    # The speech tower is loaded: generated audio frames stream as
    # AudioPcmEvent beside the text tokens (lfm3a_gen mmproj sections).
    speech: bool = False


@dataclass(slots=True, frozen=True)
class StartEvent:
    request_id: int
    lane: int
    # The cached prefix the request starts from; zero for a cold start.
    matched_prompt_tokens: int


@dataclass(slots=True, frozen=True)
class PromptProgressEvent:
    request_id: int
    processed_tokens: int
    elapsed_micros: int


@dataclass(slots=True, frozen=True)
class TokensEvent:
    request_id: int
    sequence_offset: int
    tokens: tuple[int, ...]


@dataclass(slots=True, frozen=True)
class AudioPcmEvent:
    """One decoded speech segment of a generating request.

    A non-EOS codec frame carries 1920 fp32 samples (6 STFT columns x 320 @
    24 kHz); the end-of-audio frame carries the ISTFT tail. frame_index
    counts the request's emitted frames.
    """

    request_id: int
    frame_index: int
    pcm: bytes  # fp32 little-endian samples


@dataclass(slots=True, frozen=True)
class MaskRequestEvent:
    request_id: int
    mask_request_id: int
    words_per_mask: int
    simulation_tokens: tuple[int, ...]

    @property
    def mask_rows(self) -> int:
        """Rows before and after each simulated context token.

        The initial request carries no tokens and therefore has one row. A
        verify request carries ``(pending_anchor, *draft_proposals)``; its
        target-logit rows consume masks beginning at row one.
        """
        return len(self.simulation_tokens) + 1


class FinishReason(IntEnum):
    STOP = 0
    LENGTH = 1
    CANCELLED = 2


@dataclass(slots=True, frozen=True)
class DoneEvent:
    request_id: int
    reason: FinishReason
    prompt_tokens: int
    completion_tokens: int
    prefill_micros: int
    decode_micros: int
    wall_micros: int
    # The request's lifetime speculative counts: draft proposals the verify
    # stages read, and the share of them accepted into the output.
    drafted_tokens: int
    accepted_draft_tokens: int
    # Raw final-position logits for a score-only request, in requested token
    # order; empty for generation and for cancelled or failed scoring.
    option_logits: tuple[float, ...]


@dataclass(slots=True, frozen=True)
class ErrorEvent:
    failure_class: FailureClass
    request_id: int
    retryable: bool
    code: bytes
    message: bytes


# The JSON is opaque to the transport: the document carries its own
# schema_version.
@dataclass(slots=True, frozen=True)
class StatusJsonEvent:
    correlation_id: int
    json: bytes


ClientMessage: TypeAlias = (
    RequestFrame
    | CancelFrame
    | MaskResponseFrame
    | StatusRequestFrame
    | ForcedTokensFrame
    | ConstraintDfaFrame
    | VocabularyFrame
    | ScoreBatchFrame
    | CorpusAppendFrame
)
EngineEvent: TypeAlias = (
    ReadyEvent
    | StartEvent
    | PromptProgressEvent
    | TokensEvent
    | AudioPcmEvent
    | MaskRequestEvent
    | DoneEvent
    | ErrorEvent
    | StatusJsonEvent
)


@dataclass(slots=True, frozen=True)
class Frame:
    type: FrameType
    payload: bytes


@dataclass(slots=True, frozen=True)
class ParseStep:
    consumed_bytes: int = 0
    frame: Frame | None = None
    issue: ProtocolIssue | None = None


def _issue(
    failure_class: FailureClass,
    code: IssueCode,
    message: str,
    request_id: int = 0,
) -> ProtocolIssue:
    return ProtocolIssue(failure_class, code, request_id, message)


def _fail(
    failure_class: FailureClass,
    code: IssueCode,
    message: str,
    request_id: int = 0,
) -> None:
    raise ProtocolError(_issue(failure_class, code, message, request_id))


def _fatal(code: IssueCode, message: str, request_id: int = 0) -> None:
    """An engine event that breaks the protocol: the stream is not trusted."""
    _fail(FailureClass.PROTOCOL_FATAL, code, message, request_id)


def _allocation_issue(message: str) -> ProtocolIssue:
    return _issue(FailureClass.ENGINE_UNHEALTHY, IssueCode.ALLOCATION_FAILURE, message)


def _integer(value: object, minimum: int, maximum: int, label: str) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be an integer in [{minimum}, {maximum}]")
    return value


def _u32(value: object, label: str) -> int:
    return _integer(value, 0, 0xFFFFFFFF, label)


def _u64(value: object, label: str) -> int:
    return _integer(value, 0, 0xFFFFFFFFFFFFFFFF, label)


def _float32(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a float32 value")
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError(f"{label} must be a float32 value") from error


def _sampling_values(sampling: SamplingParameters) -> tuple:
    """The sampling block as the frame carries it, in its wire order."""
    return (
        _float32(sampling.temperature, "temperature"),
        _float32(sampling.top_p, "top_p"),
        _u32(sampling.top_k, "top_k"),
        _float32(sampling.presence_penalty, "presence_penalty"),
        _float32(sampling.frequency_penalty, "frequency_penalty"),
        _float32(sampling.repetition_penalty, "repetition_penalty"),
        _float32(sampling.min_p, "min_p"),
    )


_NEUTRAL_SAMPLING = _sampling_values(SamplingParameters())
# A sampling temperature is 0 or a normal float32: the kernels divide by it,
# and Metal flushes a subnormal one to zero.
_FLOAT32_MIN = float.fromhex("0x1p-126")


def _enum_value(value: object, enum_type: type[IntEnum], label: str) -> IntEnum:
    if isinstance(value, bool):
        raise ValueError(f"{label} is not defined by native protocol")
    try:
        return enum_type(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} is not defined by native protocol") from error


def _bytes(value: object, label: str) -> bytes:
    if type(value) is not bytes:
        raise ValueError(f"{label} must be bytes")
    return value


def _media_parts(value: object, label: str) -> tuple[bytes, ...]:
    if type(value) is bytes:
        return (value,)
    if type(value) is ByteSegments:
        if any(type(part) is not bytes for part in value.parts):
            raise ValueError(f"{label} must be bytes")
        return value.parts
    raise ValueError(f"{label} must be bytes")


def _media_len(value: object, label: str) -> int:
    return sum(len(part) for part in _media_parts(value, label))


def _words(values: object, label: str) -> array.array:
    """A tuple of uint32 words, packed as the frame carries them."""
    if type(values) is not tuple:
        raise ValueError(f"{label} must be a tuple of uint32 values")
    # Prompts run to a million words, so scan for a non-int word first —
    # bools and IntEnums pack silently through __index__ but are not the
    # exact ints the frame means — then let array refuse an out-of-range
    # int in C. Anything else falls through to the per-word check for its
    # exact error.
    for value in values:
        if type(value) is not int:
            break
    else:
        try:
            return array.array("I", values)
        except OverflowError:
            pass
    return array.array("I", (_u32(value, f"{label} element") for value in values))


def _payload_bounds(frame_type: FrameType) -> tuple[int, int]:
    match frame_type:
        case FrameType.REQUEST:
            # Image pixels dominate prompt tokens; the frame limit is the bound.
            bounds = (_REQUEST.size, MAX_FRAME_PAYLOAD_BYTES)
        case FrameType.CANCEL:
            bounds = (_CANCEL.size, _CANCEL.size)
        case FrameType.MASK_RESPONSE:
            bounds = (_MASK_RESPONSE.size, _MASK_RESPONSE.size + MAX_MASK_WORDS * 4)
        case FrameType.FORCED_TOKENS:
            bounds = (
                _FORCED_TOKENS.size,
                _FORCED_TOKENS.size + MAX_FORCED_TOKENS * 4,
            )
        case FrameType.CONSTRAINT_DFA:
            bounds = (
                _CONSTRAINT_DFA.size,
                _CONSTRAINT_DFA.size
                + MAX_DFA_STATES * 512
                + (MAX_DFA_STATES + 7) // 8
                + 4
                + 8 * 4
                + 4
                + MAX_DFA_STATES * 32,
            )
        case FrameType.VOCABULARY:
            bounds = (
                _VOCABULARY.size + 4 + 4,
                _VOCABULARY.size
                + MAX_VOCABULARY_BYTES
                + (MAX_VOCABULARY_TOKENS + 1) * 4
                + 4
                + (MAX_VOCABULARY_TOKENS + 7) // 8,
            )
        case FrameType.STATUS_REQUEST:
            bounds = (_STATUS_REQUEST.size, _STATUS_REQUEST.size)
        case FrameType.CORPUS_APPEND:
            bounds = (4, 4 + MAX_PROMPT_TOKENS * 4)
        case FrameType.READY:
            bounds = (_READY.size, _READY.size)
        case FrameType.PROMPT_PROGRESS:
            bounds = (_PROMPT_PROGRESS.size, _PROMPT_PROGRESS.size)
        case FrameType.START:
            bounds = (_START.size, _START.size)
        case FrameType.TOKENS:
            bounds = (_TOKENS.size, _TOKENS.size + MAX_TOKEN_BATCH * 4)
        case FrameType.AUDIO_PCM:
            bounds = (_AUDIO_PCM.size, _AUDIO_PCM.size + MAX_AUDIO_PCM_SAMPLES * 4)
        case FrameType.MASK_REQUEST:
            bounds = (
                _MASK_REQUEST.size,
                _MASK_REQUEST.size + MAX_SIMULATION_TOKENS * 4,
            )
        case FrameType.DONE:
            bounds = (_DONE.size, _DONE.size + MAX_SCORE_TOKENS * 4)
        case FrameType.ERROR:
            bounds = (_ERROR.size, _ERROR.size + MAX_ERROR_STRING_BYTES * 2)
        case FrameType.STATUS_JSON:
            bounds = (_STATUS_JSON.size, _STATUS_JSON.size + MAX_STATUS_JSON_BYTES)
    return bounds[0], min(bounds[1], MAX_FRAME_PAYLOAD_BYTES)


def _payload_length_issue(
    frame_type: FrameType, payload_bytes: int
) -> ProtocolIssue | None:
    minimum, maximum = _payload_bounds(frame_type)
    if payload_bytes > maximum:
        return _issue(
            FailureClass.PROTOCOL_FATAL,
            IssueCode.FRAME_TOO_LARGE,
            f"{frame_type_name(frame_type)} payload length {payload_bytes} "
            f"exceeds its safe limit {maximum}",
        )
    if payload_bytes < minimum:
        return _issue(
            FailureClass.PROTOCOL_FATAL,
            IssueCode.INVALID_PAYLOAD_LENGTH,
            f"{frame_type_name(frame_type)} payload length {payload_bytes} "
            f"is below its required minimum {minimum}",
        )
    return None


def _image_spans_check(request: RequestFrame, prompt_tokens: int) -> None:
    previous_end = 0
    pixel_bytes = 0
    for span in request.image_spans:
        offset = _u32(span.offset, "image span offset")
        tokens = _u32(span.tokens, "image span tokens")
        grid_height = _u32(span.grid_height, "image grid height")
        grid_width = _u32(span.grid_width, "image grid width")
        _u64(span.digest_lo, "image digest")
        _u64(span.digest_hi, "image digest")
        frames = _u32(span.frames, "image span frames")
        if frames not in (1, 2):
            raise ValueError("image span frames must be 1 or 2")
        if (
            grid_height < 2
            or grid_width < 2
            or grid_height % 2
            or grid_width % 2
            or grid_height * grid_width > MAX_IMAGE_PATCHES
        ):
            raise ValueError("image grid must be even-sided and within the patch limit")
        if tokens != (grid_height // 2) * (grid_width // 2):
            raise ValueError("image span tokens must equal the merged grid size")
        if offset < previous_end or offset + tokens > prompt_tokens:
            raise ValueError(
                "image spans must be sorted, non-overlapping runs inside the prompt"
            )
        previous_end = offset + tokens
        pixel_bytes += span.pixel_bytes
    if _media_len(request.image_pixels, "image pixels") != pixel_bytes:
        raise ValueError("image pixels do not match the image grids")


def _audio_spans_check(request: RequestFrame, prompt_tokens: int) -> None:
    previous_end = 0
    mel_bytes = 0
    for span in request.audio_spans:
        offset = _u32(span.offset, "audio span offset")
        tokens = _u32(span.tokens, "audio span tokens")
        mel_frames = _u32(span.mel_frames, "audio mel frames")
        _u64(span.digest_lo, "audio digest")
        _u64(span.digest_hi, "audio digest")
        if not mel_frames or mel_frames > MAX_AUDIO_MEL_FRAMES:
            raise ValueError("audio mel frame count exceeds its limit")
        if tokens != -(-mel_frames // 8):
            raise ValueError("audio span tokens must equal ceil(frames/8)")
        if offset < previous_end or offset + tokens > prompt_tokens:
            raise ValueError(
                "audio spans must be sorted, non-overlapping runs inside the prompt"
            )
        previous_end = offset + tokens
        mel_bytes += span.mel_bytes
    if _media_len(request.audio_mel, "audio mel") != mel_bytes:
        raise ValueError("audio mel payload does not match the audio spans")


def _validated_request(
    request: RequestFrame,
) -> tuple[array.array, array.array, array.array, tuple]:
    """The request's prompt and score words as uint32 arrays and its float32
    sampling block, each checked once; raises a ProtocolError with the first
    rule the request breaks."""
    request_id = request.request_id if type(request.request_id) is int else 0
    try:
        request_id = _u64(request.request_id, "request id")
        if not request_id:
            raise ValueError("request id must be non-zero")
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_REQUEST_ID,
            str(error),
            request_id,
        )
    try:
        if not isinstance(request.return_progress, bool):
            raise ValueError("return_progress must be a boolean")
        _enum_value(request.priority, RequestPriority, "request priority")
        constraint = _enum_value(request.constraint, ConstraintMode, "constraint mode")
        flags = _u32(
            int(request.flags)
            if isinstance(request.flags, RequestFlag)
            else request.flags,
            "request flags",
        )
        if flags & ~_REQUEST_FLAG_BITS:
            raise ValueError("request flags are not defined by native protocol")
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_ENUM_VALUE,
            str(error),
            request_id,
        )
    try:
        absolute = _u64(request.absolute_deadline_unix_micros, "absolute deadline")
        remaining = _u64(request.remaining_deadline_micros, "remaining deadline")
        if not absolute or not remaining:
            raise ValueError("absolute and remaining deadlines must be non-zero")
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_DEADLINE,
            str(error),
            request_id,
        )
    try:
        output_tokens = _u32(request.logical_max_output_tokens, "logical max output")
        prompt = _words(
            (
                request.prefix_tokens + request.prompt_tokens
                if request.prefix_tokens
                else request.prompt_tokens
            ),
            "prompt tokens",
        )
        scores = _words(request.score_tokens, "score tokens")
        sparse = _words(request.sparse_positions, "sparse positions")
        if scores:
            if output_tokens:
                _fail(
                    FailureClass.REQUEST_ERROR,
                    IssueCode.INVALID_COUNT,
                    "score requests must not generate output tokens",
                    request_id,
                )
        elif not output_tokens or output_tokens > MAX_LOGICAL_OUTPUT_TOKENS:
            raise ValueError("logical max output token count exceeds its limit")
        if not prompt or len(prompt) > MAX_PROMPT_TOKENS:
            raise ValueError("prompt token count exceeds its limit")
        if len(request.image_spans) > MAX_IMAGE_SPANS:
            raise ValueError("image span count exceeds its limit")
        if len(request.audio_spans) > MAX_AUDIO_SPANS:
            raise ValueError("audio span count exceeds its limit")
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.LIMIT_EXCEEDED,
            str(error),
            request_id,
        )
    try:
        _image_spans_check(request, len(prompt))
        _audio_spans_check(request, len(prompt))
        generation = _u32(request.generation_prompt_tokens, "generation prompt tokens")
        if generation >= len(prompt):
            raise ValueError("generation prompt must leave a prompt token")
        shared = _u32(request.shared_prefix_tokens, "shared prefix tokens")
        if shared > len(prompt):
            raise ValueError("shared prefix must lie within the prompt")
        branch = _u32(request.branch_boundary_tokens, "branch boundary tokens")
        if branch > len(prompt):
            raise ValueError("branch boundary must lie within the prompt")
        if scores and (
            request.image_spans or request.image_pixels or request.audio_spans
        ):
            raise ValueError("score requests are text-only")
        if sparse:
            if len(sparse) != len(prompt):
                raise ValueError("sparse positions must cover every prompt token")
            if any(b <= a for a, b in zip(sparse, sparse[1:])):
                raise ValueError("sparse positions must strictly increase")
            if sparse[-1] + 1 < len(prompt):
                raise ValueError("sparse positions end before the prompt")
            if scores or request.image_spans or request.image_pixels or request.audio_spans:
                raise ValueError("sparse prefill requests are text-only generation")
        if scores and (
            len(scores) < MIN_SCORE_TOKENS
            or len(scores) > MAX_SCORE_TOKENS
            or len(set(scores)) != len(scores)
        ):
            raise ValueError(
                f"score requests need {MIN_SCORE_TOKENS}..{MAX_SCORE_TOKENS} "
                "distinct option tokens"
            )
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_COUNT,
            str(error),
            request_id,
        )
    try:
        sampling = _sampling_values(request.sampling)
        temperature, top_p, _, presence, frequency, repetition, min_p = sampling
        if (
            not (temperature == 0.0 or _FLOAT32_MIN <= temperature < math.inf)
            or not math.isfinite(top_p)
            or not 0.0 < top_p <= 1.0
            or not 0.0 <= min_p <= 1.0
        ):
            raise ValueError(
                "sampling requires temperature 0 or at least FLT_MIN, top_p in "
                "(0,1] and min_p in [0,1]"
            )
        if (
            not abs(presence) <= 2.0
            or not abs(frequency) <= 2.0
            or not math.isfinite(repetition)
            or repetition <= 0.0
        ):
            raise ValueError(
                "sampling requires presence and frequency penalties in "
                "[-2,2] and a positive repetition penalty"
            )
        if scores and sampling != _NEUTRAL_SAMPLING:
            raise ValueError("score requests require default greedy sampling")
    except (AttributeError, ValueError) as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_SAMPLING,
            str(error),
            request_id,
        )
    if scores and constraint is not ConstraintMode.NONE:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_CONSTRAINT,
            "score requests do not accept output constraints",
            request_id,
        )
    # A grammar decides where constrained output ends.
    if flags & RequestFlag.IGNORE_END_OF_SEQUENCE and (
        scores or constraint is not ConstraintMode.NONE
    ):
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_CONSTRAINT,
            "only unconstrained generation can ignore end-of-sequence",
            request_id,
        )
    try:
        _u64(request.seed, "seed")
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INTEGER_OVERFLOW,
            str(error),
            request_id,
        )
    return prompt, scores, sparse, sampling


def _mask_payload(values):
    if not isinstance(values, bytes):
        raise ValueError("mask words must be packed bytes")
    if len(values) % 4:
        raise ValueError("mask bytes must contain complete uint32 words")
    return values


def _frame(frame_type: FrameType, payload_bytes: int) -> bytearray:
    """A frame's header, in a buffer sized for the payload written after it."""
    frame = bytearray(FRAME_HEADER_BYTES + payload_bytes)
    _HEADER.pack_into(
        frame,
        0,
        _MAGIC,
        PROTOCOL_VERSION,
        FRAME_HEADER_BYTES,
        int(frame_type),
        0,
        payload_bytes,
        0,
    )
    return frame


def _request_frame(request: RequestFrame) -> bytearray:
    """The whole request frame, header included, in one buffer that each part
    is copied into once: image pixels run to hundreds of MiB."""
    prompt, scores, sparse, sampling = _validated_request(request)
    prompt_offset = FRAME_HEADER_BYTES + _REQUEST.size
    spans_offset = prompt_offset + 4 * len(prompt)
    audio_offset = spans_offset + _IMAGE_SPAN.size * len(request.image_spans)
    pixels_offset = audio_offset + _AUDIO_SPAN.size * len(request.audio_spans)
    mel_offset = pixels_offset + len(request.image_pixels)
    sparse_offset = mel_offset + len(request.audio_mel)
    scores_offset = sparse_offset + 4 * len(sparse)
    payload_bytes = scores_offset + 4 * len(scores) - FRAME_HEADER_BYTES
    if issue := _payload_length_issue(FrameType.REQUEST, payload_bytes):
        _fail(FailureClass.REQUEST_ERROR, issue.code, issue.message, request.request_id)
    frame = _frame(FrameType.REQUEST, payload_bytes)
    _REQUEST.pack_into(
        frame,
        FRAME_HEADER_BYTES,
        request.request_id,
        int(request.priority),
        int(request.constraint),
        request.absolute_deadline_unix_micros,
        request.remaining_deadline_micros,
        request.logical_max_output_tokens,
        len(request.prompt_tokens),
        len(request.image_spans),
        len(request.audio_spans),
        *sampling,
        request.seed,
        request.return_progress,
        len(request.score_tokens),
        request.generation_prompt_tokens,
        request.flags,
        request.shared_prefix_tokens,
        request.branch_boundary_tokens,
        len(sparse),
    )
    for index, span in enumerate(request.image_spans):
        _IMAGE_SPAN.pack_into(
            frame,
            spans_offset + index * _IMAGE_SPAN.size,
            span.offset,
            span.tokens,
            span.grid_height,
            span.grid_width,
            span.digest_lo,
            span.digest_hi,
            span.frames,
        )
    for index, span in enumerate(request.audio_spans):
        _AUDIO_SPAN.pack_into(
            frame,
            audio_offset + index * _AUDIO_SPAN.size,
            span.offset,
            span.tokens,
            span.mel_frames,
            span.digest_lo,
            span.digest_hi,
        )
    # A bytearray copies a slice assignment's source first; its view does not.
    with memoryview(frame) as view:
        view[prompt_offset:spans_offset] = memoryview(prompt).cast("B")
        offset = pixels_offset
        for part in _media_parts(request.image_pixels, "image pixels"):
            view[offset : offset + len(part)] = part
            offset += len(part)
        offset = mel_offset
        for part in _media_parts(request.audio_mel, "audio mel"):
            view[offset : offset + len(part)] = part
            offset += len(part)
        view[sparse_offset:scores_offset] = memoryview(sparse).cast("B")
        view[scores_offset:] = memoryview(scores).cast("B")
    return frame


def _request_segments(request: RequestFrame) -> tuple[memoryview, ...]:
    """A request frame as vectored parts, byte-identical to _request_frame."""
    prompt, scores, sparse, sampling = _validated_request(request)
    image_parts = _media_parts(request.image_pixels, "image pixels")
    audio_parts = _media_parts(request.audio_mel, "audio mel")
    image_bytes = sum(len(part) for part in image_parts)
    audio_bytes = sum(len(part) for part in audio_parts)
    fixed_bytes = FRAME_HEADER_BYTES + _REQUEST.size
    span_bytes = _IMAGE_SPAN.size * len(request.image_spans)
    audio_span_bytes = _AUDIO_SPAN.size * len(request.audio_spans)
    payload_bytes = (
        _REQUEST.size
        + 4 * len(prompt)
        + span_bytes
        + audio_span_bytes
        + image_bytes
        + audio_bytes
        + 4 * len(sparse)
        + 4 * len(scores)
    )
    if issue := _payload_length_issue(FrameType.REQUEST, payload_bytes):
        _fail(FailureClass.REQUEST_ERROR, issue.code, issue.message, request.request_id)
    head = bytearray(fixed_bytes)
    _HEADER.pack_into(
        head,
        0,
        _MAGIC,
        PROTOCOL_VERSION,
        FRAME_HEADER_BYTES,
        int(FrameType.REQUEST),
        0,
        payload_bytes,
        0,
    )
    _REQUEST.pack_into(
        head,
        FRAME_HEADER_BYTES,
        request.request_id,
        int(request.priority),
        int(request.constraint),
        request.absolute_deadline_unix_micros,
        request.remaining_deadline_micros,
        request.logical_max_output_tokens,
        len(request.prompt_tokens),
        len(request.image_spans),
        len(request.audio_spans),
        *sampling,
        request.seed,
        request.return_progress,
        len(request.score_tokens),
        request.generation_prompt_tokens,
        request.flags,
        request.shared_prefix_tokens,
        request.branch_boundary_tokens,
        len(sparse),
    )
    tables = bytearray(span_bytes + audio_span_bytes)
    for index, span in enumerate(request.image_spans):
        _IMAGE_SPAN.pack_into(
            tables,
            index * _IMAGE_SPAN.size,
            span.offset,
            span.tokens,
            span.grid_height,
            span.grid_width,
            span.digest_lo,
            span.digest_hi,
            span.frames,
        )
    for index, span in enumerate(request.audio_spans):
        _AUDIO_SPAN.pack_into(
            tables,
            span_bytes + index * _AUDIO_SPAN.size,
            span.offset,
            span.tokens,
            span.mel_frames,
            span.digest_lo,
            span.digest_hi,
        )
    parts = [memoryview(head), memoryview(prompt).cast("B")]
    if tables:
        parts.append(memoryview(tables))
    parts.extend(memoryview(part) for part in image_parts if part)
    parts.extend(memoryview(part) for part in audio_parts if part)
    if sparse:
        parts.append(memoryview(sparse).cast("B"))
    if scores:
        parts.append(memoryview(scores).cast("B"))
    return tuple(parts)


def _cancel_frame(cancel: CancelFrame) -> bytearray:
    try:
        if not _u64(cancel.request_id, "cancel request id"):
            raise ValueError("cancel request id must be non-zero")
    except ValueError as error:
        _fail(FailureClass.REQUEST_ERROR, IssueCode.INVALID_REQUEST_ID, str(error))
    frame = _frame(FrameType.CANCEL, _CANCEL.size)
    _CANCEL.pack_into(frame, FRAME_HEADER_BYTES, cancel.request_id)
    return frame


def _mask_response_frame(response: MaskResponseFrame) -> bytearray:
    request_id = response.request_id if type(response.request_id) is int else 0
    try:
        request_id = _u64(response.request_id, "mask response request id")
        mask_request_id = _u64(response.mask_request_id, "mask request id")
        if not request_id or not mask_request_id:
            raise ValueError("mask response request ids must be non-zero")
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_REQUEST_ID,
            str(error),
            request_id,
        )
    try:
        mask = _mask_payload(response.mask_words)
        if not mask or len(mask) // 4 > MAX_MASK_WORDS:
            raise ValueError("mask response word count exceeds its limit")
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.LIMIT_EXCEEDED,
            str(error),
            request_id,
        )
    frame = _frame(FrameType.MASK_RESPONSE, _MASK_RESPONSE.size + len(mask))
    _MASK_RESPONSE.pack_into(
        frame, FRAME_HEADER_BYTES, request_id, mask_request_id, len(mask) // 4
    )
    frame[FRAME_HEADER_BYTES + _MASK_RESPONSE.size :] = mask
    return frame


def _forced_tokens_frame(forced: ForcedTokensFrame) -> bytearray:
    request_id = forced.request_id if type(forced.request_id) is int else 0
    try:
        request_id = _u64(forced.request_id, "forced tokens request id")
        if not request_id:
            raise ValueError("forced tokens request id must be non-zero")
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_REQUEST_ID,
            str(error),
            request_id,
        )
    try:
        packed = array.array("I", forced.tokens)
        if not len(packed) or len(packed) > MAX_FORCED_TOKENS:
            raise ValueError("forced token count exceeds its limit")
    except (TypeError, ValueError, OverflowError) as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.LIMIT_EXCEEDED,
            str(error),
            request_id,
        )
    frame = _frame(FrameType.FORCED_TOKENS, _FORCED_TOKENS.size + 4 * len(packed))
    _FORCED_TOKENS.pack_into(
        frame, FRAME_HEADER_BYTES, request_id, len(packed)
    )
    frame[FRAME_HEADER_BYTES + _FORCED_TOKENS.size :] = packed.tobytes()
    return frame


def _corpus_append_frame(append: CorpusAppendFrame) -> bytearray:
    packed = array.array("I", append.tokens)
    if not len(packed):
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_COUNT,
            "corpus append carries no tokens",
        )
    # u64 session, u32 count, then count u32 tokens.
    frame = _frame(FrameType.CORPUS_APPEND, 12 + 4 * len(packed))
    _HEADER = struct.Struct("<QI")
    _HEADER.pack_into(frame, FRAME_HEADER_BYTES, append.session, len(packed))
    frame[FRAME_HEADER_BYTES + 12 :] = packed.tobytes()
    return frame


def _vocabulary_frame(message: VocabularyFrame) -> bytearray:
    try:
        tokens = message.vocab_tokens
        if type(tokens) is not tuple:
            raise ValueError("vocabulary must be a tuple of token byte strings")
        offsets = array.array("I")
        offset = 0
        chunks = []
        for token in tokens:
            if not isinstance(token, (bytes, bytearray)):
                raise ValueError("vocabulary token must be bytes")
            offsets.append(offset)
            offset += len(token)
            chunks.append(token)
        offsets.append(offset)
        if len(tokens) > MAX_VOCABULARY_TOKENS or offset > MAX_VOCABULARY_BYTES:
            raise ValueError("vocabulary exceeds its wire limits")
        special = message.special_tokens
        if type(special) is not tuple or any(
            type(token_id) is not int or not 0 <= token_id < len(tokens)
            for token_id in special
        ):
            raise ValueError("vocabulary special tokens must be in-range ids")
        spec_bits = bytearray((len(tokens) + 7) // 8)
        for token_id in special:
            spec_bits[token_id >> 3] |= 1 << (token_id & 7)
    except (TypeError, ValueError, OverflowError) as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.LIMIT_EXCEEDED,
            str(error),
        )
    tbytes = b"".join(chunks)
    frame = _frame(
        FrameType.VOCABULARY,
        _VOCABULARY.size + len(tbytes) + 4 * len(offsets) + 4 + len(spec_bits),
    )
    _VOCABULARY.pack_into(frame, FRAME_HEADER_BYTES, len(tokens), len(tbytes))
    offset = FRAME_HEADER_BYTES + _VOCABULARY.size
    frame[offset : offset + len(tbytes)] = tbytes
    offset += len(tbytes)
    frame[offset : offset + 4 * len(offsets)] = offsets.tobytes()
    offset += 4 * len(offsets)
    _SPEC_BITS_LEN.pack_into(frame, offset, len(spec_bits))
    offset += _SPEC_BITS_LEN.size
    frame[offset:] = spec_bits
    return frame


def _constraint_dfa_frame(message: ConstraintDfaFrame) -> bytearray:
    request_id = message.request_id if type(message.request_id) is int else 0
    try:
        request_id = _u64(message.request_id, "constraint DFA request id")
        if not request_id:
            raise ValueError("constraint DFA request id must be non-zero")
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_REQUEST_ID,
            str(error),
            request_id,
        )
    try:
        n_states = _integer(message.n_states, 1, MAX_DFA_STATES, "DFA state count")
        table = message.table
        if isinstance(table, array.array):
            if table.typecode != "h":
                raise ValueError("DFA table must be an int16 array")
            table = table.tobytes()
        if not isinstance(table, (bytes, bytearray)) or len(table) != n_states * 512:
            raise ValueError("DFA table must carry n_states*256 int16 entries")
        accepting = bytes(message.accepting)
        if len(accepting) != (n_states + 7) // 8:
            raise ValueError("DFA accepting mask must have ceil(n_states/8) bytes")
        eos_ids = array.array(
            "I", (_u32(token_id, "DFA eos id") for token_id in message.eos_ids)
        )
        if len(eos_ids) > 8:
            raise ValueError("DFA eos set exceeds its limit of 8")
        marker = bytes(message.marker)
        if len(marker) != n_states * 32:
            raise ValueError("DFA marker mask must have n_states*32 bytes")
        costs = message.costs
        if isinstance(costs, array.array):
            if costs.typecode != "h":
                raise ValueError("DFA cost table must be an int16 array")
            costs = costs.tobytes()
        elif costs:
            costs = array.array("h", (int(v) for v in costs)).tobytes()
        if costs and len(costs) != n_states * 2:
            raise ValueError("DFA cost table must carry n_states int16 entries")
    except (TypeError, ValueError, OverflowError) as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_CONSTRAINT,
            str(error),
            request_id,
        )
    payload_bytes = (
        _CONSTRAINT_DFA.size
        + len(table)
        + len(accepting)
        + 4
        + 4 * len(eos_ids)
        + 4
        + len(marker)
        + (4 + len(costs) if costs else 0)
    )
    frame = _frame(FrameType.CONSTRAINT_DFA, payload_bytes)
    _CONSTRAINT_DFA.pack_into(frame, FRAME_HEADER_BYTES, request_id, n_states, 0)
    offset = FRAME_HEADER_BYTES + _CONSTRAINT_DFA.size
    frame[offset : offset + len(table)] = table
    offset += len(table)
    frame[offset : offset + len(accepting)] = accepting
    offset += len(accepting)
    _SPEC_BITS_LEN.pack_into(frame, offset, len(eos_ids))
    offset += _SPEC_BITS_LEN.size
    frame[offset : offset + 4 * len(eos_ids)] = eos_ids.tobytes()
    offset += 4 * len(eos_ids)
    _SPEC_BITS_LEN.pack_into(frame, offset, len(marker))
    offset += _SPEC_BITS_LEN.size
    frame[offset : offset + len(marker)] = marker
    offset += len(marker)
    if costs:
        _SPEC_BITS_LEN.pack_into(frame, offset, len(costs))
        offset += _SPEC_BITS_LEN.size
        frame[offset:] = costs
    return frame


def _status_request_frame(request: StatusRequestFrame) -> bytearray:
    try:
        correlation_id = _u64(request.correlation_id, "status correlation id")
    except ValueError as error:
        _fail(FailureClass.REQUEST_ERROR, IssueCode.INTEGER_OVERFLOW, str(error))
    frame = _frame(FrameType.STATUS_REQUEST, _STATUS_REQUEST.size)
    _STATUS_REQUEST.pack_into(frame, FRAME_HEADER_BYTES, correlation_id)
    return frame


_SCORE_BATCH_HEAD = struct.Struct("<QQBBII")
_SCORE_BATCH_ITEM_HEAD = struct.Struct("<QII")


def _score_batch_frame(batch: ScoreBatchFrame) -> bytearray:
    """Validate and pack one score batch: the shared prefix once, then each
    item's own suffix and score tokens."""
    request_id = 0
    try:
        absolute = _u64(
            batch.absolute_deadline_unix_micros, "absolute deadline"
        )
        remaining = _u64(batch.remaining_deadline_micros, "remaining deadline")
        if not absolute or not remaining:
            raise ValueError("absolute and remaining deadlines must be non-zero")
        _enum_value(batch.priority, RequestPriority, "request priority")
        prefix = _words(batch.prefix_tokens, "prefix tokens")
        if not prefix:
            raise ValueError("a score batch needs a nonempty prefix")
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_DEADLINE,
            str(error),
            request_id,
        )
    try:
        count = _u32(len(batch.items), "score batch count")
        if not count or count > MAX_SCORE_BATCH_ITEMS:
            raise ValueError("score batch item count is out of range")
        seen = set()
        parts = []
        for item in batch.items:
            request_id = _u64(item.request_id, "request id")
            if not request_id:
                raise ValueError("request id must be non-zero")
            if request_id in seen:
                raise ValueError("score batch request ids must be distinct")
            seen.add(request_id)
            suffix = _words(item.suffix_tokens, "suffix tokens")
            scores = _words(item.score_tokens, "score tokens")
            if not suffix or len(prefix) + len(suffix) > MAX_PROMPT_TOKENS:
                raise ValueError("prompt token count exceeds its limit")
            if (
                len(scores) < MIN_SCORE_TOKENS
                or len(scores) > MAX_SCORE_TOKENS
                or len(set(scores)) != len(scores)
            ):
                raise ValueError(
                    f"score requests need {MIN_SCORE_TOKENS}..{MAX_SCORE_TOKENS} "
                    "distinct option tokens"
                )
            parts.append(
                _SCORE_BATCH_ITEM_HEAD.pack(request_id, len(suffix), len(scores))
                + suffix.tobytes()
                + scores.tobytes()
            )
    except ValueError as error:
        _fail(
            FailureClass.REQUEST_ERROR,
            IssueCode.INVALID_COUNT,
            str(error),
            request_id,
        )
    payload = (
        _SCORE_BATCH_HEAD.pack(
            absolute, remaining, int(batch.priority), 0, count, len(prefix)
        )
        + prefix.tobytes()
        + b"".join(parts)
    )
    frame = _frame(FrameType.SCORE_BATCH, len(payload))
    frame[FRAME_HEADER_BYTES:] = payload
    return frame


def serialize_message(message: ClientMessage) -> bytearray:
    """Validate and serialize one client message as a whole frame, built in
    one buffer: a request's image pixels are copied once."""
    try:
        if isinstance(message, RequestFrame):
            return _request_frame(message)
        if isinstance(message, CancelFrame):
            return _cancel_frame(message)
        if isinstance(message, MaskResponseFrame):
            return _mask_response_frame(message)
        if isinstance(message, ForcedTokensFrame):
            return _forced_tokens_frame(message)
        if isinstance(message, ConstraintDfaFrame):
            return _constraint_dfa_frame(message)
        if isinstance(message, VocabularyFrame):
            return _vocabulary_frame(message)
        if isinstance(message, StatusRequestFrame):
            return _status_request_frame(message)
        if isinstance(message, ScoreBatchFrame):
            return _score_batch_frame(message)
        if isinstance(message, CorpusAppendFrame):
            return _corpus_append_frame(message)
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while serializing a client frame")
        ) from error
    _fail(
        FailureClass.PROTOCOL_FATAL,
        IssueCode.UNKNOWN_FRAME_TYPE,
        "message is not a native protocol client message",
    )


def serialize_message_segments(message: ClientMessage) -> tuple[memoryview, ...]:
    """Validate and serialize one message as writeable vectored parts."""
    try:
        if isinstance(message, RequestFrame):
            return _request_segments(message)
        encoded = serialize_message(message)
        return (memoryview(encoded),)
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while serializing a client frame")
        ) from error


def _checked_frame(frame: Frame) -> tuple[FrameType, bytes]:
    try:
        frame_type = FrameType(frame.type)
    except (TypeError, ValueError) as error:
        raise ProtocolError(
            _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.UNKNOWN_FRAME_TYPE,
                "frame type is not defined by native protocol",
            )
        ) from error
    try:
        payload = _bytes(frame.payload, "frame payload")
    except ValueError as error:
        _fatal(IssueCode.INVALID_PAYLOAD_LENGTH, str(error))
    if issue := _payload_length_issue(frame_type, len(payload)):
        raise ProtocolError(issue)
    return frame_type, payload


def serialize_frame(frame: Frame) -> bytes:
    """Serialize a validated low-level frame with a strict runtime header."""

    frame_type, payload = _checked_frame(frame)
    try:
        return (
            _HEADER.pack(
                _MAGIC,
                PROTOCOL_VERSION,
                FRAME_HEADER_BYTES,
                int(frame_type),
                0,
                len(payload),
                0,
            )
            + payload
        )
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while serializing protocol frame")
        ) from error


def refresh_request_deadline(frame: bytes, now_unix_micros: int) -> bytes:
    """Re-stamp a REQUEST frame's absolute deadline as ``now`` plus its budget.

    Every other byte, and every other frame type, is left as it is. Only the
    integer head is unpacked: decoding and repacking a signaling NaN would
    change its bits. Invalid and incomplete frames may be the reason for the
    trace, so no validator runs and short fixed prefixes pass through.
    """
    if len(frame) < _HEADER.size + _REQUEST.size:
        return frame
    _, _, _, frame_type, _, _, _ = _HEADER.unpack_from(frame)
    if frame_type != FrameType.REQUEST:
        return frame
    request_id, priority, constraint, _, remaining = _REQUEST_HEAD.unpack_from(
        frame, _HEADER.size
    )
    head = _REQUEST_HEAD.pack(
        request_id,
        priority,
        constraint,
        min(now_unix_micros + remaining, 0xFFFFFFFFFFFFFFFF),
        remaining,
    )
    return frame[: _HEADER.size] + head + frame[_HEADER.size + _REQUEST_HEAD.size :]


def _tail(
    payload: bytes, offset: int, count: int, code: str, label: str, request_id: int
) -> tuple:
    """The ``count`` words (``I``) or floats (``f``) that end an event payload."""
    if len(payload) - offset != count * 4:
        _fatal(
            IssueCode.INVALID_PAYLOAD_LENGTH,
            f"{label} count does not match the binary event payload",
            request_id,
        )
    values = array.array(code)
    values.frombytes(payload[offset:])
    return tuple(values)


def _decode_event(frame: Frame) -> EngineEvent:
    frame_type, payload = _checked_frame(frame)
    if frame_type is FrameType.READY:
        concurrent, context, vision, audio, speech = _READY.unpack(payload)
        if vision > 1 or audio > 1 or speech > 1:
            _fatal(IssueCode.INVALID_ENUM_VALUE, "ready capabilities must be booleans")
        if not concurrent or not context:
            _fatal(IssueCode.INVALID_COUNT, "ready event capacities must be non-zero")
        return ReadyEvent(concurrent, context, bool(vision), bool(audio), bool(speech))
    if frame_type is FrameType.START:
        request_id, lane, matched = _START.unpack(payload)
        if not request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID, "start event request id must be non-zero"
            )
        return StartEvent(request_id, lane, matched)
    if frame_type is FrameType.PROMPT_PROGRESS:
        request_id, processed, elapsed = _PROMPT_PROGRESS.unpack(payload)
        if not request_id or processed > MAX_PROMPT_TOKENS:
            _fatal(
                IssueCode.INVALID_COUNT,
                "prompt progress id or token count is invalid",
                request_id,
            )
        return PromptProgressEvent(request_id, processed, elapsed)
    if frame_type is FrameType.TOKENS:
        request_id, offset, count = _TOKENS.unpack_from(payload)
        tokens = _tail(payload, _TOKENS.size, count, "I", "token", request_id)
        if not request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID, "tokens event request id must be non-zero"
            )
        if not tokens:
            _fatal(
                IssueCode.LIMIT_EXCEEDED, "tokens event carries no token", request_id
            )
        if offset + len(tokens) > 0xFFFFFFFF:
            _fatal(
                IssueCode.INTEGER_OVERFLOW,
                "tokens event sequence range overflows uint32",
                request_id,
            )
        return TokensEvent(request_id, offset, tokens)
    if frame_type is FrameType.AUDIO_PCM:
        request_id, frame_index, count = _AUDIO_PCM.unpack_from(payload)
        if len(payload) - _AUDIO_PCM.size != count * 4:
            _fatal(
                IssueCode.INVALID_PAYLOAD_LENGTH,
                "pcm sample count does not match the binary event payload",
                request_id,
            )
        if not request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID,
                "audio event request id must be non-zero",
            )
        return AudioPcmEvent(request_id, frame_index, payload[_AUDIO_PCM.size :])
    if frame_type is FrameType.MASK_REQUEST:
        request_id, mask_request_id, words_per_mask, count = _MASK_REQUEST.unpack_from(
            payload
        )
        tokens = _tail(
            payload, _MASK_REQUEST.size, count, "I", "simulation token", request_id
        )
        if not request_id or not mask_request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID,
                "mask request ids must be non-zero",
                request_id,
            )
        if not words_per_mask:
            _fatal(
                IssueCode.INVALID_COUNT,
                "mask request dimensions are invalid",
                request_id,
            )
        if words_per_mask * (len(tokens) + 1) > MAX_MASK_WORDS:
            _fatal(
                IssueCode.LIMIT_EXCEEDED,
                "mask request output would exceed the mask limit",
                request_id,
            )
        return MaskRequestEvent(request_id, mask_request_id, words_per_mask, tokens)
    if frame_type is FrameType.DONE:
        request_id, reason, *counts, logit_count = _DONE.unpack_from(payload)
        logits = _tail(
            payload, _DONE.size, logit_count, "f", "option logit", request_id
        )
        try:
            reason = FinishReason(reason)
        except ValueError:
            _fatal(
                IssueCode.INVALID_ENUM_VALUE,
                "done finish reason is invalid",
                request_id,
            )
        if not request_id:
            _fatal(
                IssueCode.INVALID_REQUEST_ID, "done event request id must be non-zero"
            )
        event = DoneEvent(request_id, reason, *counts, logits)
        if logits and (
            len(logits) < MIN_SCORE_TOKENS
            or not all(map(math.isfinite, logits))
            or reason is not FinishReason.STOP
            or event.completion_tokens
            or event.decode_micros
        ):
            _fatal(
                IssueCode.INVALID_COUNT,
                "scored done events need 2..255 finite logits, stop, and no "
                "completion or decode activity",
                request_id,
            )
        return event
    if frame_type is FrameType.ERROR:
        failure, retryable, request_id, code_bytes, message_bytes = _ERROR.unpack_from(
            payload
        )
        if retryable > 1 or code_bytes + message_bytes != len(payload) - _ERROR.size:
            _fatal(
                IssueCode.INVALID_PAYLOAD_LENGTH,
                "error string lengths do not match the frame payload",
            )
        try:
            classification = FailureClass(failure)
        except ValueError:
            _fatal(
                IssueCode.INVALID_ERROR_CLASSIFICATION,
                "error event classification is invalid",
                request_id,
            )
        if (classification is FailureClass.REQUEST_ERROR) != bool(request_id):
            _fatal(
                IssueCode.INVALID_ERROR_CLASSIFICATION,
                "only request errors may carry a non-zero request id",
                request_id,
            )
        if (
            not code_bytes
            or code_bytes > MAX_ERROR_STRING_BYTES
            or message_bytes > MAX_ERROR_STRING_BYTES
        ):
            _fatal(
                IssueCode.LIMIT_EXCEEDED,
                "error code or message exceeds its safe limit",
                request_id,
            )
        message_start = _ERROR.size + code_bytes
        return ErrorEvent(
            classification,
            request_id,
            bool(retryable),
            payload[_ERROR.size : message_start],
            payload[message_start:],
        )
    if frame_type is FrameType.STATUS_JSON:
        (correlation_id,) = _STATUS_JSON.unpack_from(payload)
        json = payload[_STATUS_JSON.size :]
        if not json:
            _fatal(IssueCode.LIMIT_EXCEEDED, "status JSON is empty")
        return StatusJsonEvent(correlation_id, json)
    _fatal(IssueCode.UNKNOWN_FRAME_TYPE, "frame type is not a native protocol event")


def decode_frame(frame: Frame) -> EngineEvent:
    """Decode and strictly validate one engine event."""

    try:
        return _decode_event(frame)
    except MemoryError as error:
        raise ProtocolError(
            _allocation_issue("allocation failed while decoding protocol message")
        ) from error


class FrameParser:
    """Incremental, one-frame-at-a-time parser of engine events. A client
    frame type is an unknown frame type."""

    def __init__(self):
        self._header = bytearray()
        self._reading_payload = False
        self._current_type = FrameType.READY
        self._expected_payload_bytes = 0
        self._payload = bytearray()
        self._terminal_issue: ProtocolIssue | None = None

    def _fail(self, consumed: int, issue: ProtocolIssue) -> ParseStep:
        self._terminal_issue = issue
        return ParseStep(consumed, issue=issue)

    def _reset_current_frame(self) -> None:
        self._header.clear()
        self._reading_payload = False
        self._expected_payload_bytes = 0
        self._payload.clear()

    def _parse_header(self) -> ProtocolIssue | None:
        magic, version, header_bytes, raw_type, flags, payload_bytes, reserved = (
            _HEADER.unpack(self._header)
        )
        if magic != _MAGIC:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.BAD_MAGIC,
                "frame magic is not RICH",
            )
        if version != PROTOCOL_VERSION:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.UNSUPPORTED_VERSION,
                "unsupported native protocol version",
            )
        if header_bytes != FRAME_HEADER_BYTES:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.INVALID_HEADER_SIZE,
                "native protocol frame header must be exactly 24 bytes",
            )
        if raw_type not in _EVENT_TYPES:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.UNKNOWN_FRAME_TYPE,
                "frame type is not a native protocol event",
            )
        self._current_type = FrameType(raw_type)
        if flags:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.NON_ZERO_HEADER_FLAGS,
                "native protocol frame flags must be zero",
            )
        if reserved:
            return _issue(
                FailureClass.PROTOCOL_FATAL,
                IssueCode.NON_ZERO_RESERVED_FIELD,
                "native protocol reserved header field must be zero",
            )
        if issue := _payload_length_issue(self._current_type, payload_bytes):
            return issue
        self._expected_payload_bytes = payload_bytes
        self._payload.clear()
        self._reading_payload = True
        return None

    def consume(self, data: bytes | bytearray | memoryview) -> ParseStep:
        """Consume up to one frame and report exactly how many bytes were used."""

        if self._terminal_issue:
            raise RuntimeError("frame parser used after it failed")
        try:
            view = memoryview(data).cast("B")
        except (TypeError, ValueError) as error:
            return self._fail(
                0,
                _issue(
                    FailureClass.PROTOCOL_FATAL,
                    IssueCode.INVALID_PAYLOAD_LENGTH,
                    f"parser input must be a contiguous byte buffer: {error}",
                ),
            )

        consumed = 0
        while consumed < len(view):
            if not self._reading_payload:
                count = min(
                    FRAME_HEADER_BYTES - len(self._header), len(view) - consumed
                )
                self._header.extend(view[consumed : consumed + count])
                consumed += count
                if len(self._header) < FRAME_HEADER_BYTES:
                    return ParseStep(consumed)
                if issue := self._parse_header():
                    return self._fail(consumed, issue)
                if not self._expected_payload_bytes:
                    frame = Frame(self._current_type, b"")
                    self._reset_current_frame()
                    return ParseStep(consumed, frame)

            needed = self._expected_payload_bytes - len(self._payload)
            available = len(view) - consumed
            if not self._payload and needed <= available:
                end = consumed + needed
                try:
                    payload = bytes(view[consumed:end])
                except MemoryError:
                    return self._fail(
                        end,
                        _allocation_issue(
                            "allocation failed while publishing frame payload"
                        ),
                    )
                frame = Frame(self._current_type, payload)
                self._reset_current_frame()
                return ParseStep(end, frame)
            count = min(needed, available)
            try:
                self._payload.extend(view[consumed : consumed + count])
            except MemoryError:
                return self._fail(
                    consumed,
                    _allocation_issue(
                        "allocation failed while receiving frame payload"
                    ),
                )
            consumed += count
            if len(self._payload) == self._expected_payload_bytes:
                try:
                    payload = bytes(self._payload)
                except MemoryError:
                    return self._fail(
                        consumed,
                        _allocation_issue(
                            "allocation failed while publishing frame payload"
                        ),
                    )
                frame = Frame(self._current_type, payload)
                self._reset_current_frame()
                return ParseStep(consumed, frame)
        return ParseStep(consumed)

    def finish(self) -> ProtocolIssue | None:
        """Finish EOF processing, making any partial frame terminally fatal."""

        if self._terminal_issue:
            raise RuntimeError("frame parser used after it failed")
        if not self._header and not self._reading_payload:
            return None
        if not self._reading_payload:
            message = f"stream ended after {len(self._header)} of 24 frame-header bytes"
        else:
            message = (
                f"stream ended after {len(self._payload)} of "
                f"{self._expected_payload_bytes} "
                f"{frame_type_name(self._current_type)} payload bytes"
            )
        self._terminal_issue = _issue(
            FailureClass.PROTOCOL_FATAL,
            IssueCode.TRUNCATED_FRAME,
            message,
        )
        return self._terminal_issue
