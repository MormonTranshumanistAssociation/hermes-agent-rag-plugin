"""Hermes user plugin for the local agent-rag repository."""

from __future__ import annotations

from . import schemas, tools


def register(ctx):
    """Register agent-rag workflow tools with Hermes."""
    ctx.register_tool(
        name="agent_rag_validate_subject",
        toolset="agent_rag",
        schema=schemas.VALIDATE_SUBJECT,
        handler=tools.agent_rag_validate_subject,
        description=schemas.VALIDATE_SUBJECT["description"],
        emoji="✅",
    )
    ctx.register_tool(
        name="agent_rag_build_subject",
        toolset="agent_rag",
        schema=schemas.BUILD_SUBJECT,
        handler=tools.agent_rag_build_subject,
        description=schemas.BUILD_SUBJECT["description"],
        emoji="🧱",
    )
    ctx.register_tool(
        name="agent_rag_elevenlabs_sync",
        toolset="agent_rag",
        schema=schemas.ELEVENLABS_SYNC,
        handler=tools.agent_rag_elevenlabs_sync,
        description=schemas.ELEVENLABS_SYNC["description"],
        emoji="🗣️",
    )
    ctx.register_tool(
        name="agent_rag_elevenlabs_eval",
        toolset="agent_rag",
        schema=schemas.ELEVENLABS_EVAL,
        handler=tools.agent_rag_elevenlabs_eval,
        description=schemas.ELEVENLABS_EVAL["description"],
        emoji="🧪",
    )
