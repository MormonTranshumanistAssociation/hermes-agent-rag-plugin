"""Tool schemas for the agent-rag Hermes plugin."""

VALIDATE_SUBJECT = {
    "name": "agent_rag_validate_subject",
    "description": "Validate an agent-rag subject pack using the local agent-rag repository and its own environment.",
    "parameters": {
        "type": "object",
        "properties": {
            "subject_dir": {
                "type": "string",
                "description": "Subject pack path inside the agent-rag repo, e.g. subjects/parley-p-pratt.",
            },
        },
        "required": ["subject_dir"],
        "additionalProperties": False,
    },
}

BUILD_SUBJECT = {
    "name": "agent_rag_build_subject",
    "description": "Build canonical corpus outputs and provider target packages from an agent-rag subject pack.",
    "parameters": {
        "type": "object",
        "properties": {
            "subject_dir": {
                "type": "string",
                "description": "Subject pack path inside the agent-rag repo, e.g. subjects/parley-p-pratt.",
            },
            "output_dir": {
                "type": "string",
                "description": "Optional output directory inside the agent-rag repo. Defaults to the subject's exports directory behavior in agent-rag.",
            },
            "chunk_size": {
                "type": "integer",
                "description": "Chunk size to pass to agent-rag build.",
                "default": 900,
                "minimum": 1,
            },
            "chunk_overlap": {
                "type": "integer",
                "description": "Chunk overlap to pass to agent-rag build.",
                "default": 120,
                "minimum": 0,
            },
            "targets": {
                "type": "array",
                "description": "Optional downstream export targets to limit generation to, e.g. [\"elevenlabs\"] or [\"bedrock\"].",
                "items": {
                    "type": "string",
                    "enum": ["elevenlabs", "bedrock"],
                },
            },
        },
        "required": ["subject_dir"],
        "additionalProperties": False,
    },
}

ELEVENLABS_SYNC = {
    "name": "agent_rag_elevenlabs_sync",
    "description": "Sync the agent-rag ElevenLabs target package into ElevenLabs and update/create the downstream conversational agent.",
    "parameters": {
        "type": "object",
        "properties": {
            "subject_dir": {
                "type": "string",
                "description": "Subject pack path inside the agent-rag repo, e.g. subjects/parley-p-pratt.",
            },
            "output_dir": {
                "type": "string",
                "description": "Optional exports directory override inside the agent-rag repo.",
            },
            "rebuild": {
                "type": "boolean",
                "description": "If true, rebuild exports before syncing into ElevenLabs.",
                "default": False,
            },
            "agent_name": {
                "type": "string",
                "description": "Optional ElevenLabs agent name override. Defaults to Parley's Ghost inside agent-rag.",
            },
            "voice_id": {
                "type": "string",
                "description": "Optional ElevenLabs voice ID override.",
            },
            "voice_name": {
                "type": "string",
                "description": "Optional human-readable ElevenLabs voice name override.",
            },
        },
        "required": ["subject_dir"],
        "additionalProperties": False,
    },
}

ELEVENLABS_EVAL = {
    "name": "agent_rag_elevenlabs_eval",
    "description": "Run the canned agent-rag ElevenLabs simulated-conversation eval pack against the synced agent.",
    "parameters": {
        "type": "object",
        "properties": {
            "subject_dir": {
                "type": "string",
                "description": "Subject pack path inside the agent-rag repo, e.g. subjects/parley-p-pratt.",
            },
            "output_dir": {
                "type": "string",
                "description": "Optional exports directory override inside the agent-rag repo.",
            },
            "agent_id": {
                "type": "string",
                "description": "Optional ElevenLabs agent ID override. If omitted, agent-rag uses sync-state.json when available.",
            },
        },
        "required": ["subject_dir"],
        "additionalProperties": False,
    },
}
