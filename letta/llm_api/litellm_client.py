"""LiteLLM client for Letta.

Routes to 100+ LLM providers via litellm.completion() / litellm.acompletion().
Extends OpenAIClient since litellm returns OpenAI-compatible responses.
"""

import json
from typing import Optional

from letta.errors import ErrorCode, LLMServerError
from letta.helpers.json_helpers import sanitize_unicode_surrogates
from letta.llm_api.openai_client import OpenAIClient
from letta.log import get_logger
from letta.otel.tracing import trace_method
from letta.schemas.llm_config import LLMConfig

logger = get_logger(__name__)


class LiteLLMClient(OpenAIClient):
    """LLM client that routes requests through litellm.completion().

    Inherits request building, response parsing, streaming, error handling,
    and tool call logic from OpenAIClient. Only overrides the HTTP transport
    layer to use litellm instead of the OpenAI SDK directly.
    """

    @trace_method
    def request(self, request_data: dict, llm_config: LLMConfig) -> dict:
        import litellm

        request_data = sanitize_unicode_surrogates(request_data)
        request_data["drop_params"] = True

        try:
            response = litellm.completion(**request_data)
            return response.model_dump()
        except json.JSONDecodeError as e:
            logger.error(f"[LiteLLM] Failed to parse API response as JSON: {e}")
            raise LLMServerError(
                message=f"LiteLLM API returned invalid JSON response: {str(e)}",
                code=ErrorCode.INTERNAL_SERVER_ERROR,
                details={"json_error": str(e)},
            )

    @trace_method
    async def request_async(self, request_data: dict, llm_config: LLMConfig) -> dict:
        import litellm

        request_data = sanitize_unicode_surrogates(request_data)
        request_data["drop_params"] = True

        try:
            response = await litellm.acompletion(**request_data)
            return response.model_dump()
        except json.JSONDecodeError as e:
            logger.error(f"[LiteLLM] Failed to parse API response as JSON: {e}")
            raise LLMServerError(
                message=f"LiteLLM API returned invalid JSON response: {str(e)}",
                code=ErrorCode.INTERNAL_SERVER_ERROR,
                details={"json_error": str(e)},
            )
