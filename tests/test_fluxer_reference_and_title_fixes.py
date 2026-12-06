"""Three thread defects seen live, and the shapes they turn on.

Reply anchors
-------------
Fluxer refuses ``message_reference`` to a system-type message with
``400 INVALID_FORM_BODY / CANNOT_REPLY_TO_SYSTEM_MESSAGE``. In a thread this is
not an edge case: the system-type posts (thread notices, redirected-run and
recovery markers) carry bot text, so the message a thread turn most naturally
anchors on can be one of them. Before the fix the plugin attached the reference
anyway, and because only ``404 UNKNOWN_MESSAGE`` was recognised as
"the reference is the problem", every retry resent the identical refused body.
The response died after the delivery budget and only reached the chat on the
obligation redelivery ~30s later -- a reply that looked lost, then arrived late
and unquoted.

Session titles
--------------
The title read called ``find_session_by_origin`` unconditionally. The store the
current core hands over does not have that name, so every poll raised
``AttributeError``, the optional-naming guard swallowed it, and every automatic
thread kept its placeholder name for its whole life. The lookup now works across
the store surfaces core actually ships.

System-type messages
--------------------
Renaming a thread reached the adapter as an ordinary inbound message: Fluxer marks
it ``type`` 4 and puts the NEW NAME in ``content`` under the renamer's author, so
the plugin opened a full agent run to answer the title as if it had been typed, and
then recorded that system message as the chat's reply anchor -- which the server
refuses to quote, the same pairing as the first defect. Only type 0 is a turn.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

import adapter as fluxer_adapter
from gateway.config import PlatformConfig

PARENT = "chan-1"
ANCHOR = "msg-anchor-1"  # Fluxer: a thread's id IS its anchor message's id
SYSTEM_POST = "msg-system-1"
OWNER = "owner-user"
SESSION_ID = "session-1"
REFUSAL_BODY = json.dumps({
    "code": "INVALID_FORM_BODY",
    "message": "Invalid form body.",
    "errors": [{
        "path": "message_reference",
        "message": "You can't reply to a system message.",
        "code": "CANNOT_REPLY_TO_SYSTEM_MESSAGE",
    }],
})


def _adapter(**extra) -> fluxer_adapter.FluxerAdapter:
    options = {
        "bot_token": "app.secret",
        "allow_all_users": True,
        "require_mention": False,
        "delivery_verification": False,
    }
    options.update(extra)
    adapter = fluxer_adapter.FluxerAdapter(PlatformConfig(enabled=True, extra=options))
    adapter.bot_user_id = "bot-1"
    return adapter


def _refusal(status_code: int, body: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", f"https://fluxer.test/api/channels/{PARENT}/messages")
    response = httpx.Response(status_code, request=request, text=body)
    return httpx.HTTPStatusError("refused", request=request, response=response)


# --------------------------------------------------------------------------
# Reply anchors: never attach a reference the server is known to refuse
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_known_system_anchor_is_sent_without_a_reference():
    """A refused anchor must never go back on the wire."""
    adapter = _adapter()
    adapter._mark_unreferenceable(ANCHOR, 19)
    bodies: list[dict] = []

    async def fake_request(method, path, **kwargs):
        bodies.append(kwargs.get("json") or {})
        return {"id": "reply-1"}

    adapter._request = fake_request
    result = await adapter.send(PARENT, "carried on", reply_to=ANCHOR)

    assert result.success
    assert len(bodies) == 1
    assert "message_reference" not in bodies[0]


@pytest.mark.asyncio
async def test_refused_reference_is_reposted_once_in_the_same_container():
    """The 400 names the reference: repost without it instead of burning retries."""
    adapter = _adapter()
    calls: list[dict] = []

    async def fake_request(method, path, **kwargs):
        body = kwargs.get("json") or {}
        calls.append({"path": path, "body": body})
        if "message_reference" in body:
            raise _refusal(400, REFUSAL_BODY)
        return {"id": "reply-1"}

    adapter._request = fake_request
    result = await adapter.send(PARENT, "carried on", reply_to=ANCHOR)

    assert result.success
    assert len(calls) == 2, "the refusal must cost one repost, not the whole retry budget"
    assert calls[0]["path"] == calls[1]["path"], "the retry stays in the same container"
    assert "message_reference" not in calls[1]["body"]
    assert adapter._is_unreferenceable(ANCHOR), "the anchor is remembered for the rest of the turn"


@pytest.mark.asyncio
async def test_unrelated_body_rejection_is_not_mistaken_for_a_reference_refusal():
    """A 400 about some other field must not silently drop the reply's reference."""
    adapter = _adapter()
    calls: list[dict] = []

    async def fake_request(method, path, **kwargs):
        calls.append(kwargs.get("json") or {})
        raise _refusal(400, json.dumps({"code": "INVALID_FORM_BODY", "errors": [
            {"path": "content", "message": "Too long.", "code": "MESSAGE_TOO_LONG"},
        ]}))

    adapter._request = fake_request
    result = await adapter.send(PARENT, "carried on", reply_to=ANCHOR)

    assert not result.success
    assert all("message_reference" in body for body in calls)


@pytest.mark.asyncio
async def test_unknown_message_still_recovers_without_the_reference():
    """The pre-existing 404 recovery keeps working through the same predicate."""
    adapter = _adapter()
    calls: list[dict] = []

    async def fake_request(method, path, **kwargs):
        body = kwargs.get("json") or {}
        calls.append(body)
        if "message_reference" in body:
            raise _refusal(404, json.dumps({"code": "UNKNOWN_MESSAGE"}))
        return {"id": "reply-1"}

    adapter._request = fake_request
    result = await adapter.send(PARENT, "carried on", reply_to=ANCHOR)

    assert result.success
    assert len(calls) == 2
    assert "message_reference" not in calls[1]


# --------------------------------------------------------------------------
# Learning which ids cannot be anchors
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inbound_system_post_is_learned_before_the_bot_author_check():
    """A system-type post carries bot text; recording must precede the early return."""
    adapter = _adapter()

    await adapter._handle_message_create(
        {"id": SYSTEM_POST, "channel_id": PARENT, "type": 19, "content": "↪ Redirected current run",
         "author": {"id": "bot-1", "bot": True}},
        {},
    )

    assert adapter._is_unreferenceable(SYSTEM_POST)


@pytest.mark.asyncio
async def test_embedded_referenced_message_is_learned_with_the_event():
    """A reply quote hands the quoted message's id back as the next anchor."""
    adapter = _adapter()

    adapter._record_event_message_types({
        "id": "msg-human-1",
        "type": 0,
        "referenced_message": {"id": SYSTEM_POST, "type": 19},
    })

    assert adapter._is_unreferenceable(SYSTEM_POST)
    assert not adapter._is_unreferenceable("msg-human-1"), "ordinary posts stay referenceable"


@pytest.mark.asyncio
async def test_own_reply_posted_as_a_system_message_is_not_reused_as_an_anchor():
    """The readback of a send teaches the next send in the same thread."""
    adapter = _adapter()
    bodies: list[dict] = []

    async def fake_request(method, path, **kwargs):
        bodies.append(kwargs.get("json") or {})
        return {"id": "reply-1", "type": 19}

    adapter._request = fake_request
    await adapter.send(PARENT, "carried on")
    await adapter.send(PARENT, "and then", reply_to="reply-1")

    assert adapter._is_unreferenceable("reply-1")
    assert len(bodies) == 2
    assert "message_reference" not in bodies[1]


# --------------------------------------------------------------------------
# Session titles across the store surfaces core actually ships
# --------------------------------------------------------------------------


def _current_core_store(rows=None, session_row=None):
    """A store shaped like the one core hands over today: no origin finder, no title accessors."""
    return SimpleNamespace(
        list_gateway_sessions=lambda platform=None: list(rows or []),
        get_session=lambda session_id: dict(session_row or {}),
    )


def _title_lookup(adapter, store):
    adapter._get_session_store = lambda *args, **kwargs: store
    return adapter._session_title_for_chat(ANCHOR, OWNER)


def test_title_resolves_when_the_store_has_no_origin_finder():
    """The live defect: ``find_session_by_origin`` is absent on the current store."""
    adapter = _adapter()
    store = _current_core_store(
        rows=[
            {"id": "session-old", "chat_id": ANCHOR, "user_id": OWNER, "last_active": 10},
            {"id": SESSION_ID, "chat_id": ANCHOR, "user_id": OWNER, "last_active": 20},
            {"id": "session-other", "chat_id": "chan-9", "user_id": OWNER, "last_active": 30},
        ],
        session_row={"title": "Deploy the thing", "title_source": "llm"},
    )

    assert _title_lookup(adapter, store) == "Deploy the thing"


def test_title_still_prefers_a_store_that_offers_the_origin_finder():
    """A core that does expose the original API keeps using it."""
    adapter = _adapter()
    store = SimpleNamespace(
        find_session_by_origin=lambda **kwargs: SESSION_ID,
        get_session_title_source=lambda session_id: "user",
        get_session_title=lambda session_id: "Renamed by hand",
        list_gateway_sessions=lambda platform=None: pytest.fail("the preferred rung was skipped"),
    )

    assert _title_lookup(adapter, store) == "Renamed by hand"


def test_title_falls_through_a_finder_that_raises(caplog):
    """A rung that errors is skipped, not fatal -- and the breakage stays visible."""
    adapter = _adapter()

    def boom(**kwargs):
        raise AttributeError("find_session_by_origin")

    store = SimpleNamespace(
        find_session_by_origin=boom,
        session_for_origin=lambda **kwargs: SESSION_ID,
        get_session_title_source=lambda session_id: "llm",
        get_session_title=lambda session_id: "Routing notes",
    )
    with caplog.at_level("INFO", logger=fluxer_adapter.logger.name):
        assert _title_lookup(adapter, store) == "Routing notes"
    # The next rung answered, so the title is not lost -- and nothing was logged,
    # which is correct while a rename still happens.
    assert caplog.text == ""

    # When no rung answers, the breakage has to be visible: a store missing an API
    # must not read as "the session row has not been written yet".
    dead = SimpleNamespace(find_session_by_origin=boom, list_gateway_sessions=boom)
    with caplog.at_level("INFO", logger=fluxer_adapter.logger.name):
        assert _title_lookup(adapter, dead) is None
    assert "AttributeError" in caplog.text


def test_title_lookup_declines_a_title_of_unknown_provenance():
    """Only a model-written or user-set title may rename a thread."""
    adapter = _adapter()
    store = _current_core_store(
        rows=[{"id": SESSION_ID, "chat_id": ANCHOR, "user_id": OWNER, "last_active": 5}],
        session_row={"title": "you can stop searching", "title_source": "derived"},
    )

    assert _title_lookup(adapter, store) is None


def test_title_lookup_is_quiet_when_no_session_row_exists_yet():
    """The ordinary first seconds of a turn: keep the placeholder, raise nothing."""
    adapter = _adapter()

    assert _title_lookup(adapter, _current_core_store(rows=[])) is None


def test_title_lookup_does_not_adopt_another_participants_session():
    """A shared channel must not rename one thread from another person's title."""
    adapter = _adapter()
    store = _current_core_store(
        rows=[{"id": "session-sibling", "chat_id": ANCHOR, "user_id": "someone-else", "last_active": 5}],
        session_row={"title": "Not mine", "title_source": "llm"},
    )

    assert _title_lookup(adapter, store) is None


# --------------------------------------------------------------------------
# System-type messages are not turns
# --------------------------------------------------------------------------


def _rename_event(message_id: str = "msg-rename-1", message_type: int = 4):
    """The live shape of a thread rename: author and text, but a system type."""
    return {
        "id": message_id,
        "channel_id": PARENT,
        "type": message_type,
        "content": "fork fluxer plugin with fixes",
        "author": {"id": OWNER, "username": "Gwyn", "bot": False},
    }


def _stub_admission(adapter):
    """Neutralize everything after the admission gate so a test cannot hang on REST."""
    adapter._extract_attachments = AsyncMock(return_value=([], []))
    adapter._resolve_reply_context = AsyncMock(return_value=(None, None))
    adapter._resolve_channel_kind = AsyncMock(return_value=None)
    adapter._resolve_thread_info = AsyncMock(return_value=None)
    adapter._classify_untyped_event = Mock(return_value="channel")
    admission = Mock(return_value=(False, ""))
    adapter._should_process_message = admission
    return admission


@pytest.mark.asyncio
async def test_renamed_thread_does_not_open_a_turn():
    """A rename is a system message; answering it burns a run on the new name."""
    adapter = _adapter()
    admission = _stub_admission(adapter)

    await adapter._handle_message_create(_rename_event(), {})

    assert admission.called is False, "a system-type message reached admission"
    assert adapter._last_inbound_by_chat.get(PARENT) is None


@pytest.mark.asyncio
async def test_renamed_thread_does_not_become_the_reply_anchor():
    """The anchor poisoned here is what the server later refused to quote."""
    adapter = _adapter()
    _stub_admission(adapter)

    await adapter._handle_message_create(_rename_event(), {})

    assert adapter._last_inbound_by_chat.get(PARENT) is None
    assert adapter._is_unreferenceable("msg-rename-1")


@pytest.mark.asyncio
async def test_thread_notice_does_not_open_a_turn():
    adapter = _adapter()
    admission = _stub_admission(adapter)

    await adapter._handle_message_create(_rename_event("msg-notice-1", 19), {})

    assert admission.called is False


@pytest.mark.asyncio
async def test_ordinary_message_still_reaches_admission():
    """The filter must not swallow what a participant actually wrote."""
    adapter = _adapter()
    admission = _stub_admission(adapter)

    await adapter._handle_message_create(_rename_event("msg-ordinary-1", 0), {})

    assert admission.called is True


@pytest.mark.parametrize(("value", "system"), [
    (0, False), ("0", False), (None, False), ("", False),
    (4, True), (19, True), ("19", True),
    ("not-a-type", False),
])
def test_system_type_detection(value, system):
    """Unreadable kinds stay ordinary: a discarded turn beats silence."""
    assert fluxer_adapter._is_system_message_type(value) is system
