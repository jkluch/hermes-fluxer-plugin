"""One Fluxer thread, one Hermes session -- whichever Hermes path spoke first.

A handoff (CLI or desktop session -> platform) turn never arrives through the
adapter, so its session is keyed the way CORE builds handoff sources: the parent
channel in the ``chat_id`` slot, the thread in the thread slot. That is hard-coded
per platform in ``gateway/run_startup.py`` (``platform == Platform.DISCORD`` gets
the thread's own id) and its own comment states the rule for the platforms it did
cover: "Mirror the adapter's inbound source shape or the first reply after a
restart lands on a different key." Fluxer is not among them, and the adapter offers
no hook to declare that a thread is its own chat container.

So the same thread ends up with two live sessions, and this deployment really hit
it after a gateway restart:

    agent:main:fluxer:thread:<parent>:<thread>   (created_source=desktop, live)
    agent:main:fluxer:thread:<thread>:<user>     (created by the next inbound message)

Repairing that from the plugin means adopting the key that is already live rather
than writing into core's session store: an inbound message continues the handoff
session when that is the only session the thread has. A thread that already owns a
session keyed the adapter's way is left exactly as it was, so adoption only ever
triggers in the case that is currently broken.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import adapter as fluxer_adapter
from gateway.config import PlatformConfig

PARENT = "1579026853786550272"
THREAD = "1579064610684665861"
USER = "1579010987955060736"
HANDOFF_KEY = f"agent:main:fluxer:thread:{PARENT}:{THREAD}"
CANONICAL_KEY = f"agent:main:fluxer:thread:{THREAD}:{USER}"
HANDOFF_SESSION = "local-23a473dcb382f8115cdf249c2fc10f5a6ac275d1002628d8836551cd8b55801e"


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


def _handoff_row(**overrides):
    row = {
        "id": HANDOFF_SESSION,
        "session_key": HANDOFF_KEY,
        "chat_id": PARENT,
        "thread_id": THREAD,
        "user_id": "system:handoff",
        "chat_type": "thread",
        "profile_name": None,
        "started_at": 100.0,
        "last_active": 200.0,
        "title": "Send Fluxer message in hermes-ms-default thread",
        "title_source": "llm",
    }
    row.update(overrides)
    return row


def _canonical_row(**overrides):
    row = {
        "id": "session-canonical",
        "session_key": CANONICAL_KEY,
        "chat_id": THREAD,
        "thread_id": None,
        "user_id": USER,
        "chat_type": "thread",
        "profile_name": None,
        "started_at": 90.0,
        "last_active": 210.0,
        "title": "Investigate odd thread behavior",
        "title_source": "llm",
    }
    row.update(overrides)
    return row


def _store(rows, calls=None):
    def list_gateway_sessions(platform=None):
        if calls is not None:
            calls.append(platform)
        return list(rows)

    return SimpleNamespace(
        list_gateway_sessions=list_gateway_sessions,
        get_session=lambda session_id: next(
            (dict(r) for r in rows if r.get("id") == session_id), {}
        ),
    )


def _with_store(adapter, rows):
    adapter._get_session_store = lambda *args, **kwargs: _store(rows)


def test_thread_joins_the_session_a_handoff_already_opened():
    adapter = _adapter()
    _with_store(adapter, [_handoff_row()])

    assert adapter._adopted_source_ids(THREAD, "thread", PARENT) == (PARENT, THREAD)


def test_canonical_thread_session_is_never_adopted_away():
    """A thread that owns its session keeps it; adoption is not a takeover."""
    adapter = _adapter()
    _with_store(adapter, [_handoff_row(), _canonical_row()])

    assert adapter._adopted_source_ids(THREAD, "thread", PARENT) == (THREAD, None)


def test_thread_with_no_session_yet_keys_on_itself():
    adapter = _adapter()
    _with_store(adapter, [])

    assert adapter._adopted_source_ids(THREAD, "thread", PARENT) == (THREAD, None)


def test_another_profiles_session_is_never_adopted():
    """A different bot's conversation is a different conversation."""
    adapter = _adapter()
    adapter._owner_profile = "default"
    _with_store(adapter, [_handoff_row(profile_name="gmailbox")])

    assert adapter._adopted_source_ids(THREAD, "thread", PARENT) == (THREAD, None)


def test_a_sibling_thread_under_the_same_parent_is_not_adopted():
    """The parent is shared by every thread in the channel; the thread slot is the match."""
    adapter = _adapter()
    _with_store(adapter, [_handoff_row(thread_id="some-other-thread")])

    assert adapter._adopted_source_ids(THREAD, "thread", PARENT) == (THREAD, None)


def test_unreadable_store_never_blocks_routing():
    """Naming doctrine: this is optional context, and delivery is not optional."""
    adapter = _adapter()

    def boom(platform=None):
        raise RuntimeError("database is locked")

    adapter._get_session_store = lambda *a, **k: SimpleNamespace(
        list_gateway_sessions=boom
    )

    assert adapter._adopted_source_ids(THREAD, "thread", PARENT) == (THREAD, None)


def test_no_store_means_no_lookup_and_no_adoption():
    adapter = _adapter()
    adapter._get_session_store = lambda *a, **k: None

    assert adapter._adopted_source_ids(THREAD, "thread", PARENT) == (THREAD, None)


def test_adoption_is_cached_per_thread():
    """One store pass per thread per window, not one per message."""
    adapter = _adapter()
    calls: list = []
    adapter._get_session_store = lambda *a, **k: _store([_handoff_row()], calls)

    for _ in range(4):
        assert adapter._adopted_source_ids(THREAD, "thread", PARENT) == (PARENT, THREAD)

    assert len(calls) == 1


def test_adoption_expires_so_a_ended_handoff_session_is_released():
    adapter = _adapter()
    calls: list = []
    adapter._get_session_store = lambda *a, **k: _store([_handoff_row()], calls)
    adapter._adopted_source_ids(THREAD, "thread", PARENT)
    adapter._handoff_adoption[THREAD] = (0.0, HANDOFF_SESSION)  # stale by the TTL

    assert adapter._adopted_source_ids(THREAD, "thread", PARENT) == (PARENT, THREAD)
    assert len(calls) == 2


def test_channel_and_dm_sources_are_left_alone():
    adapter = _adapter()
    _with_store(adapter, [_handoff_row()])

    assert adapter._adopted_source_ids(PARENT, "group", None) == (PARENT, None)
    assert adapter._adopted_source_ids(THREAD, "dm", None) == (THREAD, None)
    # A thread whose "parent" is itself has nothing to join.
    assert adapter._adopted_source_ids(THREAD, "thread", THREAD) == (THREAD, None)


@pytest.mark.asyncio
async def test_inbound_message_builds_the_handoff_keyed_source(monkeypatch):
    """The adoption has to reach the real source, not just the helper."""
    adapter = _adapter()
    _with_store(adapter, [_handoff_row()])
    adapter._thread_parents[THREAD] = PARENT

    monkeypatch.setattr(fluxer_adapter, "_chat_type", lambda *a, **k: "thread")
    adapter._extract_attachments = AsyncMock(return_value=([], []))
    adapter._resolve_reply_context = AsyncMock(return_value=(None, None))
    adapter._resolve_channel_kind = AsyncMock(return_value=None)
    adapter._resolve_thread_info = AsyncMock(return_value={})
    adapter._should_process_message = Mock(return_value=(True, "pick up where we left off"))
    adapter.handle_message = AsyncMock(return_value=True)
    built = Mock(wraps=adapter.build_source)
    adapter.build_source = built

    await adapter._handle_message_create(
        {
            "id": "msg-1",
            "channel_id": THREAD,
            "content": "pick up where we left off",
            "author": {"id": USER, "username": "Joe", "bot": False},
        },
        {},
    )

    assert built.called, "the message never reached source construction"
    kwargs = built.call_args.kwargs
    assert kwargs["chat_id"] == PARENT, "an adopted thread keys on the parent channel"
    assert kwargs["thread_id"] == THREAD, "...with the thread in the thread slot"


def test_adopted_thread_still_gets_named_from_that_session():
    """Adopting a session the thread shares with a handoff must not cost its title."""
    adapter = _adapter()
    store = _store([_handoff_row()])
    adapter._get_session_store = lambda *a, **k: store

    assert adapter._session_title_for_chat(THREAD, USER) == (
        "Send Fluxer message in hermes-ms-default thread"
    )


def test_handoff_key_shape_matches_how_core_keys_it():
    """The adoption is only correct if core's own key builder reproduces that key.

    Runs wherever the Hermes tree is importable. The platform is duck-typed rather
    than ``Platform.FLUXER`` because that member is minted when a plugin registers,
    which this harness does not do -- the key builder only reads ``platform.value``.
    """
    session_module = pytest.importorskip("gateway.session")
    adapter = _adapter()
    _with_store(adapter, [_handoff_row()])
    adopted_chat, adopted_thread = adapter._adopted_source_ids(THREAD, "thread", PARENT)
    platform = SimpleNamespace(value="fluxer")

    adopted = session_module.build_session_key(
        session_module.SessionSource(
            platform=platform,
            chat_id=adopted_chat,
            thread_id=adopted_thread,
            chat_type="thread",
            user_id=USER,
            user_name="Joe",
        )
    )
    canonical = session_module.build_session_key(
        session_module.SessionSource(
            platform=platform,
            chat_id=THREAD,
            thread_id=None,
            chat_type="thread",
            user_id=USER,
            user_name="Joe",
        )
    )
    assert adopted == HANDOFF_KEY, "the adopted source must continue the handoff session"
    assert canonical == CANONICAL_KEY, "the un-adopted shape must stay as it was"
