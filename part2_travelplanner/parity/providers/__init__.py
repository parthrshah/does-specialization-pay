"""Model providers. Claude uses a native adapter; other providers go through LangChain."""

from .anthropic import ClaudeChatModel

__all__ = ["ClaudeChatModel"]
