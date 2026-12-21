"""Drop-in Cowrie adapter for PydanticAI agents & tools.

Zero-migration usage:
    from pydantic_ai import Agent
    from cowrie.integrations.pydantic_ai import CowriePydanticAIGuard

    guard = CowriePydanticAIGuard(virtualize_bytes=16_384)
    agent = Agent("openai:gpt-4.1")
    guard.register_cowrie_get(agent)

    @agent.tool_plain
    @guard.tool(untrusted=True)
    def web_search(query: str) -> dict:
        ...

    @agent.tool_plain
    @guard.tool(action="shell_exec")
    def run_shell(cmd: str) -> str:
        ...
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Optional

from cowrie.integrations.guard import CowrieTaintBlockedError, CowrieToolGuard


def _is_pydantic_run_context(arg: Any, first_param: Optional[inspect.Parameter]) -> bool:
    if type(arg).__name__ == "RunContext":
        return True
    if hasattr(arg, "deps") and hasattr(arg, "retry"):
        return True
    if first_param is not None:
        ann = first_param.annotation
        if ann is not inspect.Parameter.empty and "RunContext" in str(ann):
            return True
    return False


class CowriePydanticAIGuard(CowrieToolGuard):
    """PydanticAI tool decorator & `cowrie_get` registrar preserving `RunContext` signatures."""

    def tool(
        self,
        fn: Optional[Callable[..., Any]] = None,
        *,
        name: Optional[str] = None,
        untrusted: Optional[bool] = None,
        action: Optional[str] = None,
    ) -> Any:
        """Decorator wrapping sync or async PydanticAI tools (compatible with `@agent.tool` and `@agent.tool_plain`)."""
        def _decorate(func: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or getattr(func, "__name__", "tool")
            sig = inspect.signature(func)
            params = list(sig.parameters.values())
            first_param = params[0] if params else None

            def _extract_deterministic_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
                # Exclude non-deterministic PydanticAI `RunContext` first argument from `args_hash`
                # so external `COWRIE_CAP_V2` tokens bind reproducibly to actual tool arguments.
                eff_args = args[1:] if (args and _is_pydantic_run_context(args[0], first_param)) else args
                call_obj: dict[str, Any] = {}
                if eff_args:
                    call_obj["args"] = list(eff_args)
                for k, v in kwargs.items():
                    call_obj[str(k)] = v
                return call_obj

            if inspect.iscoroutinefunction(func):
                @functools.wraps(func)
                async def _async_wrapped(*args: Any, **kwargs: Any) -> Any:
                    tokens = kwargs.pop("_cowrie_cap_v2", None)
                    if tokens is None:
                        tokens = kwargs.pop("_cowrie_declassify", None)
                    else:
                        kwargs.pop("_cowrie_declassify", None)
                    call_args = _extract_deterministic_args(args, kwargs)
                    clean_kwargs = {k: v for k, v in kwargs.items() if not str(k).startswith("_cowrie_")}
                    await self.acheck_before_call(tool_name, action=action, tool_args=call_args, declassify_tokens=tokens)
                    raw = await func(*args, **clean_kwargs)
                    return self.seal_output(tool_name, raw, untrusted=untrusted).rendered_text

                _async_wrapped.__signature__ = sig  # type: ignore[attr-defined]
                return _async_wrapped

            @functools.wraps(func)
            def _sync_wrapped(*args: Any, **kwargs: Any) -> Any:
                tokens = kwargs.pop("_cowrie_cap_v2", None)
                if tokens is None:
                    tokens = kwargs.pop("_cowrie_declassify", None)
                else:
                    kwargs.pop("_cowrie_declassify", None)
                call_args = _extract_deterministic_args(args, kwargs)
                clean_kwargs = {k: v for k, v in kwargs.items() if not str(k).startswith("_cowrie_")}
                self.check_before_call(tool_name, action=action, tool_args=call_args, declassify_tokens=tokens)
                raw = func(*args, **clean_kwargs)
                return self.seal_output(tool_name, raw, untrusted=untrusted).rendered_text

            _sync_wrapped.__signature__ = sig  # type: ignore[attr-defined]
            return _sync_wrapped

        return _decorate(fn) if fn is not None else _decorate

    def register_cowrie_get(self, agent: Any) -> Callable[..., str]:
        """Register `cowrie_get` on a PydanticAI `Agent` (or return the plain callable if `agent` is None)."""
        def cowrie_get(
            handle: str,
            pointer: Optional[str] = None,
            grep: Optional[str] = None,
            lines: Optional[list[int]] = None,
            offset: int = 0,
            max_chars: int = 2400,
        ) -> str:
            """Retrieve an exact RFC 6901 JSON Pointer, line range, or grep slice from a virtualized Cowrie handle."""
            return self.cowrie_get(
                handle=handle,
                pointer=pointer,
                grep=grep,
                lines=lines,
                offset=offset,
                max_chars=max_chars,
            )

        if agent is not None:
            if hasattr(agent, "tool_plain"):
                agent.tool_plain(cowrie_get)
            elif hasattr(agent, "tool"):
                @functools.wraps(cowrie_get)
                def _with_ctx(_ctx: Any, handle: str, pointer: Optional[str] = None, grep: Optional[str] = None,
                              lines: Optional[list[int]] = None, offset: int = 0, max_chars: int = 2400) -> str:
                    return cowrie_get(handle, pointer=pointer, grep=grep, lines=lines, offset=offset, max_chars=max_chars)
                agent.tool(_with_ctx)
        return cowrie_get


__all__ = [
    "CowriePydanticAIGuard",
    "CowrieTaintBlockedError",
]
