"""Translate crewai stream events into AG-UI wire events.

crewai's public streaming contract (``StreamFrame`` / ``AsyncStreamSession``,
landed 1.6.0) emits one ordered frame per event a flow raises. The frame gives
us ORDERING and the identity of the emitting flow; the RAW event object (parked
by our scoped stream sink, keyed by ``event.event_id == StreamFrame.id``) gives
us the EXACT payload. This module is the SINGLE translation seam that maps the
raw events the bridge cares about onto AG-UI events.

Why raw events, not ``frame.data``:
``StreamFrame.data`` is ``event.to_json(exclude=...)`` -> crewai's
``to_serializable(max_depth=5)``, which (a) ``repr()``-quotes anything at depth
>= 5 (plain strings become ``"'text'"``) and (b) recursively drops any dict key
named ``type`` / ``timestamp`` / ``event_id`` / ... . That silently corrupts the
progressive ``STATE_SNAPSHOT`` payloads ``copilotkit_emit_state`` exists to
stream (verified against the crewai 1.15.7 wheel). Emitting straight from the
raw event object bypasses all of it.

Two raw event sources feed us (verified against the 1.15.7 wheel):

* Flow-lifecycle events (``FlowStartedEvent`` / ``MethodExecutionStartedEvent``
  / ``MethodExecutionFinishedEvent`` / ``FlowFinishedEvent``), whose ``.type``
  is the crewai lifecycle string (``"flow_started"`` etc.).
* The bridge's own ``Bridged*`` events (emitted by ``sdk.copilotkit_stream`` &
  friends via ``crewai_event_bus.emit``), whose ``.type`` is the AG-UI
  ``EventType`` string and whose typed attributes (``snapshot`` / ``delta`` /
  ``message_id`` / ...) carry the verbatim, un-serialized payload.

Source filtering: a ``crew.kickoff`` inside a flow method drives a NESTED flow
whose own lifecycle/method events leak onto the same scoped sink. The driver
drops those nested flow/method events by source identity (only events whose
``source is flow_copy`` are parked) before they reach this translator. Crew and
Agent lifecycle events are the exception: they arrive with a non-outer source
but are surfaced deliberately (the sink parks them because they are scoped to
this run) so this translator can attribute the Crew / Agent hierarchy. The
translator therefore sees outer-source flow/method events plus run-scoped
crew/agent events, but never nested-flow frames.

UPSTREAM FRAME RETENTION: crewai's ``AsyncStreamSession``
(``crewai.types.streaming.StreamSessionBase``) appends EVERY iterated frame to
its ``self._frames`` list and keeps them for the session's life (to back its
``.frames`` / ``.result`` replay accessors) — we cannot drop consumed frames
without forking upstream, and doing so would break those accessors. The growth
is bounded per-request (one session per run, torn down when the request ends),
NOT a cross-request leak. The bridge's OWN raw-event lookup buffer does not
share this behavior: ``endpoint._run_flow_frame_stream`` ``pop``s each parked
raw event by ``frame.id`` the moment its frame is consumed, so our buffer stays
proportional to in-flight (not total) frames. If a future crewai release makes
frame retention opt-out, revisit the session consumption in ``endpoint.py``.

EMISSION SHAPE: LLM text / tool-call output ships as START/CONTENT/END triples by
default, the canonical discrete form any AG-UI consumer can apply without a
chunk-transform stage. ``emission_shape="chunks"`` opts back into the previous
CHUNK form. The message / tool-call open-close lifecycle lives in a shared
``EmissionShaper`` so both transports emit the same shape; STEP lifecycle is owned
separately by the attribution ``BoundaryTracker``. Under ``"chunks"`` the shaper is
an identity passthrough, so that mode is byte-for-byte the previous behaviour.

MCP EVENTS are the ONE exception to "chunks-only": crewai's discrete
MCP tool executions (name + full args + result arrive together, not streamed)
map to canonical ``TOOL_CALL_START/ARGS/END/RESULT`` triples via the shared
``mcp.translate_mcp_event`` seam, and MCP lifecycle events map to ``CUSTOM``.
This is independent of the ``emission_shape`` strategy above (which governs only
the streaming LLM text / tool-call channel); see the wire-shape note in
``mcp.py`` for why discrete MCP calls use triples.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from typing import Any

from ag_ui.core import (
    EventType,
    RunStartedEvent,
    RunFinishedEvent,
)
from ag_ui.core.events import (
    RawEvent,
    TextMessageChunkEvent,
    TextMessageStartEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    ToolCallChunkEvent,
    ToolCallStartEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    StepFinishedEvent,
    MessagesSnapshotEvent,
    StateSnapshotEvent,
    CustomEvent,
)

from .sdk import litellm_messages_to_ag_ui_messages
from .mcp import is_mcp_event, translate_mcp_event
from .attribution import (
    BoundaryTracker,
    FLOW_METHOD,
    CREW,
    AGENT,
    step_started_event,
    step_finished_event,
)

_LOGGER = logging.getLogger(__name__)

# crewai lifecycle-event ``type`` strings. Pinned as constants so a rename
# upstream surfaces here rather than silently producing no wire events.
_FLOW_STARTED = "flow_started"
_FLOW_FINISHED = "flow_finished"
_METHOD_STARTED = "method_execution_started"
_METHOD_FINISHED = "method_execution_finished"
_METHOD_FAILED = "method_execution_failed"

# Crew- and Agent-level ``type`` strings. The ordered StreamFrame path sees
# these (crew/agent frames arrive on the outer flow's ``astream`` with a source
# that is NOT the outer flow; see ``endpoint._sink``), so it can reconstruct the
# Flow-method -> Crew -> Agent hierarchy. Pinned as constants for rename safety.
_CREW_STARTED = "crew_kickoff_started"
_CREW_COMPLETED = "crew_kickoff_completed"
_CREW_FAILED = "crew_kickoff_failed"
_AGENT_STARTED = "agent_execution_started"
_AGENT_COMPLETED = "agent_execution_completed"
_AGENT_ERROR = "agent_execution_error"

# Single source of truth for identifying crew/agent lifecycle events. The sink
# in ``endpoint.py`` parks these regardless of source; the translator matches
# them by the individual constants above.
CREW_AGENT_LIFECYCLE_TYPES = frozenset({
    _CREW_STARTED,
    _CREW_COMPLETED,
    _CREW_FAILED,
    _AGENT_STARTED,
    _AGENT_COMPLETED,
    _AGENT_ERROR,
})

_SUPPORTED_EMISSION_SHAPES = frozenset({"chunks", "triples"})


def _coerce_name(value: Any, fallback: str) -> str:
    """Coerce a crewai identity (method / crew name) to a non-empty ``str``.

    crewai populates ``method_name`` / ``crew_name`` as strings today, but the
    attribution path joins them into ``path`` / ``qualified_name`` and uses them
    as the boundary pairing key, so a stray ``None`` (an event constructed via
    ``model_construct`` that skipped the field) or a non-str must never reach it
    and raise. Empty / whitespace-only values fall back too.
    """
    if value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _agent_role(event: Any) -> str:
    """Derive a stable, always-``str`` role for an agent lifecycle event.

    Prefers the agent's ``role``, falls back to its ``id`` (a UUID object on
    crewai's ``BaseAgent``, hence the ``str(...)`` coercion), then to the
    literal ``"agent"``. The SAME derivation is used on start and on
    completion/error so the boundary pairs by a stable name.
    """
    agent = getattr(event, "agent", None)
    role = getattr(agent, "role", None) if agent is not None else None
    if role is None or not str(role).strip():
        role = getattr(agent, "id", None) if agent is not None else None
    return _coerce_name(role, "agent")


class EmissionShaper:
    """Message- and tool-call-level open/close state for START/CONTENT/END triples.

    Shared by both transports so the wire shape never depends on which runs: the
    StreamFrame translator delegates its text / tool handling here, and the legacy
    driver runs its already-wire events through :meth:`reshape`. STEP lifecycle is
    NOT handled here — the attribution ``BoundaryTracker`` owns it. Under
    ``"chunks"`` every method is an identity passthrough.
    """

    def __init__(
        self,
        shape: str = "triples",
        *,
        thread_id: str | None = None,
        run_id: str | None = None,
    ) -> None:
        if shape not in _SUPPORTED_EMISSION_SHAPES:
            raise ValueError(
                f"Unknown emission_shape {shape!r}; "
                f"expected one of {sorted(_SUPPORTED_EMISSION_SHAPES)}"
            )
        self.shape = shape
        self._thread_id = thread_id
        self._run_id = run_id
        self._text_open = False
        self._open_message_id: str | None = None
        self._open_tool_calls: list[str] = []
        self._closed_tool_calls: set[str] = set()

    @property
    def open_tool_calls(self) -> tuple[str, ...]:
        return tuple(self._open_tool_calls)

    def text(self, event: Any) -> list[Any]:
        message_id = getattr(event, "message_id", None)
        role = getattr(event, "role", None)
        delta = getattr(event, "delta", None)
        if self.shape == "chunks":
            return [
                TextMessageChunkEvent(
                    type=EventType.TEXT_MESSAGE_CHUNK,
                    message_id=message_id,
                    role=role,
                    delta=delta,
                )
            ]
        out: list[Any] = []
        # A different message id, or an open tool call, is a sequence boundary.
        if (
            self._text_open and message_id is not None
            and message_id != self._open_message_id
        ) or self._open_tool_calls:
            out.extend(self.flush())
        if not self._text_open:
            self._text_open = True
            # message_id is a required str on the triple events; a producer that
            # omits it (litellm always sets it, but the shaper is a public seam)
            # gets a generated id so START/CONTENT/END stay valid and paired.
            self._open_message_id = message_id or uuid.uuid4().hex
            out.append(
                TextMessageStartEvent(
                    type=EventType.TEXT_MESSAGE_START,
                    message_id=self._open_message_id,
                    role=role or "assistant",
                )
            )
        if delta is not None:
            out.append(
                TextMessageContentEvent(
                    type=EventType.TEXT_MESSAGE_CONTENT,
                    message_id=self._open_message_id,
                    delta=delta,
                )
            )
        return out

    def tool(self, event: Any) -> list[Any]:
        tool_call_id = getattr(event, "tool_call_id", None)
        tool_call_name = getattr(event, "tool_call_name", None)
        delta = getattr(event, "delta", None)
        if self.shape == "chunks":
            return [
                ToolCallChunkEvent(
                    type=EventType.TOOL_CALL_CHUNK,
                    tool_call_id=tool_call_id,
                    tool_call_name=tool_call_name,
                    delta=delta,
                    parent_message_id=getattr(event, "parent_message_id", None),
                )
            ]
        out: list[Any] = []
        if self._text_open:
            out.extend(self.flush(tools=False))
        if tool_call_id is not None and tool_call_id in self._open_tool_calls:
            if delta is not None:
                out.append(
                    ToolCallArgsEvent(
                        type=EventType.TOOL_CALL_ARGS,
                        tool_call_id=tool_call_id,
                        delta=delta,
                    )
                )
            return out
        if tool_call_id is not None and tool_call_id in self._closed_tool_calls:
            _LOGGER.error(
                "ag-ui-crewai dropped a TOOL_CALL_CHUNK for the already-closed call "
                "%r: reopening it would duplicate the tool call client-side "
                "(thread=%s run=%s)",
                tool_call_id,
                self._thread_id,
                self._run_id,
            )
            return out
        if tool_call_id is None or tool_call_name is None:
            _LOGGER.error(
                "ag-ui-crewai dropped a TOOL_CALL_CHUNK with no open call to attach "
                "to: the first chunk must carry tool_call_id and tool_call_name "
                "(got id=%r name=%r, thread=%s run=%s)",
                tool_call_id,
                tool_call_name,
                self._thread_id,
                self._run_id,
            )
            return out
        self._open_tool_calls.append(tool_call_id)
        out.append(
            ToolCallStartEvent(
                type=EventType.TOOL_CALL_START,
                tool_call_id=tool_call_id,
                tool_call_name=tool_call_name,
                parent_message_id=getattr(event, "parent_message_id", None),
            )
        )
        if delta is not None:
            out.append(
                ToolCallArgsEvent(
                    type=EventType.TOOL_CALL_ARGS,
                    tool_call_id=tool_call_id,
                    delta=delta,
                )
            )
        return out

    def flush(self, *, tools: bool = True) -> list[Any]:
        """Close the open text message, and (when ``tools``) the open tool calls."""
        if self.shape == "chunks":
            return []
        out: list[Any] = []
        if self._text_open:
            out.append(
                TextMessageEndEvent(
                    type=EventType.TEXT_MESSAGE_END,
                    message_id=self._open_message_id,
                )
            )
            self._text_open = False
            self._open_message_id = None
        if tools and self._open_tool_calls:
            for tool_call_id in reversed(self._open_tool_calls):
                out.append(
                    ToolCallEndEvent(
                        type=EventType.TOOL_CALL_END, tool_call_id=tool_call_id
                    )
                )
                self._closed_tool_calls.add(tool_call_id)
            self._open_tool_calls = []
        return out

    def reshape(self, event: Any) -> list[Any]:
        """Reshape one already-wire event (the legacy driver's queue output).

        Chunk events become triples; a boundary event flushes the open message /
        tool sequence first, so the legacy transport emits the same shape as the
        StreamFrame path. STEP events pass through (the listener already emits the
        attributed steps) after a flush. Passthrough under ``"chunks"``.
        """
        if self.shape == "chunks":
            return [event]
        event_type = getattr(event, "type", None)
        if event_type == EventType.TEXT_MESSAGE_CHUNK:
            return self.text(event)
        if event_type == EventType.TOOL_CALL_CHUNK:
            return self.tool(event)
        if event_type == EventType.MESSAGES_SNAPSHOT:
            # Only the method-finish path emits this; its message + tool calls are
            # complete, so a full flush closes tools BEFORE the snapshot.
            return [*self.flush(), event]
        if event_type in (EventType.STATE_SNAPSHOT, EventType.CUSTOM):
            # Progressive side-channel: close an open TEXT message, keep tools open.
            return [*self.flush(tools=False), event]
        if event_type in (
            EventType.STEP_STARTED,
            EventType.STEP_FINISHED,
            EventType.RUN_FINISHED,
        ):
            return [*self.flush(), event]
        return [event]


class StreamFrameTranslator:
    """Stateless-ish mapper from a RAW crewai/bridge event to AG-UI events.

    One instance per run (it carries the run correlation ids and a
    ``state_provider`` closure over the live flow copy). ``translate`` returns
    zero or more AG-UI events for a single raw event; unrecognised event types
    return ``[]`` (behavior-preserving: the legacy listener produced nothing for
    crewai's native llm / tools / messages channels or internal events).

    The driver forwards outer-flow lifecycle/method events (``source is
    flow_copy``) plus the run-scoped Crew/Agent lifecycle events (which carry a
    non-outer source); nested-flow frames are filtered out before they reach
    the translator, so every event it sees belongs to the outer run.
    """

    def __init__(
        self,
        *,
        thread_id: str,
        run_id: str,
        state_provider: Callable[[], Any],
        emission_shape: str = "triples",
    ) -> None:
        if emission_shape not in _SUPPORTED_EMISSION_SHAPES:
            raise ValueError(
                f"Unknown emission_shape {emission_shape!r}; "
                f"expected one of {sorted(_SUPPORTED_EMISSION_SHAPES)}"
            )
        self._thread_id = thread_id
        self._run_id = run_id
        self._state_provider = state_provider
        self.emission_shape = emission_shape
        # Message / tool-call triple lifecycle (STEP lifecycle is the tracker's).
        self._shaper = EmissionShaper(
            emission_shape, thread_id=thread_id, run_id=run_id
        )
        # One ordered boundary stack per run, driven in emit order by
        # ``translate``: ``enter`` on a start frame, ``exit`` on the matching
        # finish, ``drain_all`` at run end so every STEP_STARTED is closed.
        self._tracker = BoundaryTracker()
        # Run-lifecycle idempotency. A single AG-UI HTTP run must
        # emit EXACTLY ONE ``RUN_STARTED`` (first) and ONE ``RUN_FINISHED``
        # (last). Nested-flow lifecycle events are already filtered out by the
        # driver's source gate, so no depth counter is needed; these flags are
        # a cheap belt-and-braces guard against a double emit.
        self._run_started_emitted = False
        self._run_finished_emitted = False

    # -- public API --------------------------------------------------------

    @property
    def run_started(self) -> bool:
        """Whether RUN_STARTED has been emitted for this run."""
        return self._run_started_emitted

    @property
    def run_finished(self) -> bool:
        """Whether RUN_FINISHED has been emitted (the run terminated)."""
        return self._run_finished_emitted

    def translate(self, event: Any) -> list[Any]:
        """Map one raw crewai/bridge event to the AG-UI events it produces."""
        event_type = getattr(event, "type", None)

        if event_type == _FLOW_STARTED:
            # Emit RUN_STARTED for the outermost flow only; the driver drops
            # nested-flow events, so a second one would be a defect.
            if self._run_started_emitted:
                return []
            self._run_started_emitted = True
            return [
                RunStartedEvent(
                    type=EventType.RUN_STARTED,
                    thread_id=self._thread_id,
                    run_id=self._run_id,
                )
            ]
        if event_type == _FLOW_FINISHED:
            if self._run_finished_emitted or not self._run_started_emitted:
                # Never emit a second RUN_FINISHED, and never synthesize one for
                # a run that never opened.
                return []
            self._run_finished_emitted = True
            # Close open message / tool sequences, then every STEP still open,
            # before RUN_FINISHED (``drain_all`` returns steps deepest-first).
            events: list[Any] = list(self._shaper.flush())
            events += [
                step_finished_event(b) for b in self._tracker.drain_all()
            ]
            events.append(
                RunFinishedEvent(
                    type=EventType.RUN_FINISHED,
                    thread_id=self._thread_id,
                    run_id=self._run_id,
                )
            )
            return events
        if event_type == _METHOD_STARTED:
            return [*self._shaper.flush(), *self._method_started_events(event)]
        if event_type == _METHOD_FINISHED:
            return [*self._shaper.flush(), *self._method_finished_events(event)]
        if event_type == _METHOD_FAILED:
            # Close the method boundary so a failed flow method (the flow may
            # continue) does not leave a dangling STEP_STARTED. No snapshots.
            method_name = _coerce_name(getattr(event, "method_name", None), "method")
            return [
                *self._shaper.flush(),
                *self._close_boundaries(
                    self._tracker.exit(FLOW_METHOD, method_name), _METHOD_FAILED
                ),
            ]
        if event_type == _CREW_STARTED:
            return [*self._shaper.flush(), *self._crew_started_events(event)]
        if event_type in (_CREW_COMPLETED, _CREW_FAILED):
            return [*self._shaper.flush(), *self._crew_finished_events(event)]
        if event_type == _AGENT_STARTED:
            return [*self._shaper.flush(), *self._agent_started_events(event)]
        if event_type in (_AGENT_COMPLETED, _AGENT_ERROR):
            return [*self._shaper.flush(), *self._agent_finished_events(event)]

        # crewai's first-class MCP events (crewai >= 1.4). Emitted with
        # the agent/crew as source (not the flow), so the driver's sink parks
        # them by TYPE rather than source identity; here they map to TOOL_CALL_*
        # (tool executions) and CUSTOM (lifecycle) via the shared translator.
        if is_mcp_event(event):
            return translate_mcp_event(event)

        # Bridge-emitted events carry the AG-UI EventType string as ``.type``
        # and the verbatim payload on typed attributes (no ``to_serializable``).
        if event_type == EventType.TEXT_MESSAGE_CHUNK:
            return self._shaper.text(event)
        if event_type == EventType.TOOL_CALL_CHUNK:
            return self._shaper.tool(event)
        if event_type == EventType.CUSTOM:
            return [
                *self._shaper.flush(tools=False),
                CustomEvent(
                    type=EventType.CUSTOM,
                    name=getattr(event, "name", None),
                    value=getattr(event, "value", None),
                ),
            ]
        if event_type == EventType.STATE_SNAPSHOT:
            return [
                *self._shaper.flush(tools=False),
                StateSnapshotEvent(
                    type=EventType.STATE_SNAPSHOT,
                    snapshot=getattr(event, "snapshot", None),
                ),
            ]

        # crewai native llm / tools / messages / lifecycle events and internal
        # events (e.g. ``cc_env``) are intentionally dropped — the legacy
        # listener never surfaced them, so ignoring them keeps the wire output
        # identical. Surfacing them is a Parity-lane decision.
        return []

    def finalize(self) -> list[Any]:
        """Belt-and-braces terminal.

        Called once when the frame stream exhausts cleanly. If the run opened
        (RUN_STARTED) but no outer ``flow_finished`` closed it — e.g. the outer
        method caught a nested-flow error and the stream just ended — emit the
        missing RUN_FINISHED so the client NEVER sees a run that never ends. The
        errored path terminates via RUN_ERROR instead and must not call this.
        """
        if self._run_started_emitted and not self._run_finished_emitted:
            self._run_finished_emitted = True
            # Same drain-before-terminal discipline as ``flow_finished``: close
            # message / tool sequences, then every open boundary (deepest-first).
            events: list[Any] = list(self._shaper.flush())
            events += [
                step_finished_event(b) for b in self._tracker.drain_all()
            ]
            events.append(
                RunFinishedEvent(
                    type=EventType.RUN_FINISHED,
                    thread_id=self._thread_id,
                    run_id=self._run_id,
                )
            )
            return events
        return []

    # -- lifecycle --------------------------------------------------------

    def _method_started_events(self, event: Any) -> list[Any]:
        """Open a Flow-method boundary and emit its attributed STEP_STARTED.

        The ``step_name`` on the wire is unchanged (the method name); the
        ``raw_event.attribution`` payload is the additive part so nested Crew /
        Agent steps chain under it.
        """
        method_name = _coerce_name(getattr(event, "method_name", None), "method")
        boundary = self._tracker.enter(
            FLOW_METHOD,
            method_name,
            fingerprint=getattr(event, "source_fingerprint", None),
            flow_name=getattr(event, "flow_name", None),
        )
        return [step_started_event(boundary, source_event_type=_METHOD_STARTED)]

    def _crew_started_events(self, event: Any) -> list[Any]:
        """Open a Crew boundary (child of the current method) -> STEP_STARTED."""
        crew_name = _coerce_name(getattr(event, "crew_name", None), "crew")
        boundary = self._tracker.enter(
            CREW,
            crew_name,
            fingerprint=getattr(event, "source_fingerprint", None),
        )
        return [step_started_event(boundary, source_event_type=_CREW_STARTED)]

    def _crew_finished_events(self, event: Any) -> list[Any]:
        """Close the nearest matching Crew boundary -> balanced STEP_FINISHED(s).

        ``exit`` returns the matched boundary plus any dangling inners
        (deepest-first); only the matched (last) boundary is tagged with the
        source event type. An empty return (no open crew of that name) emits
        nothing rather than an unbalanced close.
        """
        crew_name = _coerce_name(getattr(event, "crew_name", None), "crew")
        source_type = getattr(event, "type", None)
        return self._close_boundaries(
            self._tracker.exit(CREW, crew_name), source_type
        )

    def _agent_started_events(self, event: Any) -> list[Any]:
        """Open an Agent boundary (child of the current crew) -> STEP_STARTED."""
        role = _agent_role(event)
        boundary = self._tracker.enter(
            AGENT,
            role,
            fingerprint=getattr(event, "source_fingerprint", None),
        )
        return [step_started_event(boundary, source_event_type=_AGENT_STARTED)]

    def _agent_finished_events(self, event: Any) -> list[Any]:
        """Close the nearest matching Agent boundary -> balanced STEP_FINISHED(s).

        Uses the SAME ``_agent_role`` derivation as the start so the boundary
        pairs by a stable name. Empty return => emit nothing.
        """
        role = _agent_role(event)
        source_type = getattr(event, "type", None)
        return self._close_boundaries(
            self._tracker.exit(AGENT, role), source_type
        )

    @staticmethod
    def _close_boundaries(closed: list[Any], source_event_type: Any) -> list[Any]:
        """Turn an ``exit``/``drain`` result into balanced STEP_FINISHED events.

        ``closed`` is deepest-first (inner boundaries first). Only the matched
        boundary (the LAST element, i.e. the one whose finish frame we actually
        received) is tagged with ``source_event_type`` for provenance; the
        dangling inners closed alongside it get no source tag (their own finish
        frame never arrived). An empty list yields no events.
        """
        events: list[Any] = []
        last_index = len(closed) - 1
        for index, boundary in enumerate(closed):
            tag = source_event_type if index == last_index else None
            events.append(step_finished_event(boundary, source_event_type=tag))
        return events

    def _method_finished_events(self, event: Any) -> list[Any]:
        """MESSAGES_SNAPSHOT + STATE_SNAPSHOT + balanced STEP_FINISHED(s).

        Reads the LIVE flow state via ``state_provider`` — exactly what the
        legacy listener did with ``source.state`` — rather than the serialized
        ``event`` payload, so message / state shapes round-trip through the same
        ``litellm_messages_to_ag_ui_messages`` path as before. The two snapshots
        are emitted VERBATIM (unchanged behaviour).

        The final close is balanced: ``exit(FLOW_METHOD, method_name)`` returns
        the matched method boundary plus any Crew / Agent boundaries left
        dangling by a lost completion frame (deepest-first). If no boundary
        matches (the tracker never saw this method's start), fall back to a flat
        ``StepFinishedEvent(step_name=method_name)`` rather than dropping the
        close entirely.
        """
        state = self._state_provider()
        raw_messages = (
            getattr(state, "messages", None)
            or (state.get("messages") if isinstance(state, dict) else None)
            or []
        )
        messages = litellm_messages_to_ag_ui_messages(raw_messages)
        snapshot = (
            state
            if isinstance(state, dict)
            else state.model_dump()
            if hasattr(state, "model_dump")
            else {}
        )
        method_name = _coerce_name(getattr(event, "method_name", None), "method")
        events: list[Any] = [
            MessagesSnapshotEvent(
                type=EventType.MESSAGES_SNAPSHOT,
                messages=messages,
            ),
            StateSnapshotEvent(
                type=EventType.STATE_SNAPSHOT,
                snapshot=snapshot,
            ),
        ]
        closed = self._tracker.exit(FLOW_METHOD, method_name)
        if closed:
            events.extend(self._close_boundaries(closed, _METHOD_FINISHED))
        else:
            # No open boundary for this method: fall back to a flat close,
            # using the same coerced ``method_name`` the START used so a None
            # cannot leak onto the wire.
            events.append(
                StepFinishedEvent(
                    type=EventType.STEP_FINISHED,
                    step_name=method_name,
                )
            )
        return events

    def close_pending(self) -> list[Any]:
        """Close open message / tool sequences before a terminal RUN_ERROR.

        Open STEPS are deliberately left open: the error is the explanation, and
        claiming a step finished when it did not would be a lie on the wire.
        """
        return self._shaper.flush()


# Event types the translator recognises. Used to decide whether an event is
# "unmapped" and therefore eligible for RAW passthrough: an event we DO map but
# deliberately suppress must not leak out as a RAW event as well.
_RECOGNIZED_EVENT_TYPES = frozenset(
    {
        _FLOW_STARTED,
        _FLOW_FINISHED,
        _METHOD_STARTED,
        _METHOD_FINISHED,
        _METHOD_FAILED,
        EventType.TEXT_MESSAGE_CHUNK,
        EventType.TOOL_CALL_CHUNK,
        EventType.CUSTOM,
        EventType.STATE_SNAPSHOT,
    }
    | CREW_AGENT_LIFECYCLE_TYPES
)

# Source tag on emitted RAW events, so a consumer can tell CrewAI passthrough apart
# from other producers' raw channels.
_RAW_SOURCE = "crewai"

# One WARNING per process for the first RAW-passthrough loss, then DEBUG. An
# operator who turned RAW on is debugging something and would never see a
# DEBUG-only drop, but a per-event WARNING under sustained pressure is its own
# problem.
_RAW_LOSS_WARNED = False


def log_raw_loss(message: str, *args: Any) -> None:
    """Log a RAW-passthrough loss: WARNING the first time, DEBUG thereafter."""
    global _RAW_LOSS_WARNED  # pylint: disable=global-statement
    if _RAW_LOSS_WARNED:
        _LOGGER.debug(message, *args)
        return
    _RAW_LOSS_WARNED = True
    _LOGGER.warning(message, *args)


def is_recognized_event(event: Any) -> bool:
    """True when the translator maps this event, so RAW must not duplicate it.

    Includes the crew/agent lifecycle and MCP events that ``translate`` maps: with
    ``emit_raw_events`` on, a recognized event must NOT also be mirrored as RAW.
    """
    return (
        getattr(event, "type", None) in _RECOGNIZED_EVENT_TYPES
        or is_mcp_event(event)
    )


def raw_event_for(event: Any) -> RawEvent | None:
    """Wrap an unmapped crewai event as an AG-UI ``RAW`` event.

    Payload preference order:

    1. ``model_dump(mode="json")`` - every crewai event is a Pydantic model, and
       ``mode="json"`` resolves enums / datetimes for us.
    2. the event's own ``__dict__``, filtered to JSON-safe scalars and containers.

    A RAW passthrough must never be able to break the run, so a payload we cannot
    build at all yields ``None`` (the caller drops the mirror) rather than raising
    into the driver's event loop.
    """
    event_type = getattr(event, "type", None)
    if event_type is None:
        return None

    payload: Any = None
    model_dump = getattr(event, "model_dump", None)
    if callable(model_dump):
        try:
            payload = model_dump(mode="json")
        except Exception as dump_exc:  # noqa: BLE001 - falls back below
            # Surface WHY the richer payload was unavailable; silence made a degraded
            # RAW payload indistinguishable from a complete one.
            _LOGGER.debug(
                "ag-ui-crewai RAW passthrough could not model_dump a %r event (%s); "
                "falling back to instance attributes",
                event_type,
                type(dump_exc).__name__,
            )
            payload = None

    if payload is None:
        source_dict = getattr(event, "__dict__", None)
        if isinstance(source_dict, dict):
            payload = {
                key: value
                for key, value in source_dict.items()
                if not key.startswith("_")
                and isinstance(value, (str, int, float, bool, type(None), list, dict))
            }

    if payload is None:
        return None
    if not isinstance(payload, dict):
        payload = {"value": payload}
    payload.setdefault("type", str(event_type))
    return RawEvent(type=EventType.RAW, event=payload, source=_RAW_SOURCE)
