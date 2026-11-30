"""CLI entry point (sync).

Reads natural language (English/Persian), extracts structured intents via a
provider, prints validated JSON to stdout. Errors -> stderr + non-zero exit.
Default provider is `mock` (offline, no API key); `--provider kilo` needs
KILO_API_KEY and KILO_MODEL in `.env`. Reference datetime + timezone can be supplied.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import Config, ConfigError
from .engine import EngineError, extract_intents, extract_structured
from .llm_client import build_provider
from .parser import ParseError
from .provider import Provider, ProviderError
from .schemas import IntentExtractionResult

__all__ = ["extract_intents", "extract_structured", "main"]

PROG = "llm-structured-engine"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=PROG,
        description="Convert natural language (English/Persian) into structured, validated intent JSON.",
    )
    p.add_argument("text", nargs="?", help="Message to analyze. Use '-' to read from stdin.")
    p.add_argument("--file", type=Path, help="Read input text from a UTF-8 file.")
    p.add_argument("--provider", choices=["mock", "kilo"], help="Provider (env LLM_PROVIDER; default mock).")
    p.add_argument("--mock-response", help="Controlled raw provider response for the mock provider.")
    p.add_argument("--mock-response-file", type=Path, help="Read controlled mock response from a UTF-8 file.")
    p.add_argument("--reference-datetime", help="Explicit reference ISO-8601 datetime for relative dates (env REFERENCE_DATETIME).")
    p.add_argument("--timezone", help="Explicit IANA timezone, e.g. Asia/Tehran (env TIMEZONE).")
    p.add_argument("--indent", type=int, default=2, help="JSON indentation (default 2).")
    p.add_argument("--compact", action="store_true", help="Emit compact single-line JSON.")
    return p


def _read_input(args: argparse.Namespace) -> str:
    if args.file is not None:
        return args.file.read_text(encoding="utf-8")
    text: str | None = args.text
    if text is None or text == "-":
        if sys.stdin.isatty() and text != "-":
            raise ValueError("No input. Pass text, --file PATH, or pipe via stdin.")
        return sys.stdin.read()
    return text


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        text = _read_input(args)
    except (OSError, ValueError) as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 1

    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(f"{PROG}: configuration error: {exc}", file=sys.stderr)
        return 1

    provider_name = args.provider or config.provider
    mock_response = args.mock_response
    if args.mock_response_file is not None:
        try:
            mock_response = args.mock_response_file.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"{PROG}: error reading mock response file: {exc}", file=sys.stderr)
            return 1

    try:
        provider: Provider = _build_provider(config, provider_name, mock_response)
    except ProviderError as exc:
        print(f"{PROG}: provider error: {exc}", file=sys.stderr)
        return 1

    reference_datetime = args.reference_datetime or os.environ.get("REFERENCE_DATETIME")
    timezone = args.timezone or os.environ.get("TIMEZONE")

    try:
        try:
            result: IntentExtractionResult = extract_intents(
                text, provider, reference_datetime=reference_datetime, timezone=timezone
            )
        except ParseError as exc:
            print(f"{PROG}: invalid LLM output: {exc}", file=sys.stderr)
            return 1
        except ProviderError as exc:
            print(f"{PROG}: provider error: {exc}", file=sys.stderr)
            return 1
        except EngineError as exc:
            print(f"{PROG}: error: {exc}", file=sys.stderr)
            return 1
        except ValueError as exc:
            print(f"{PROG}: error: {exc}", file=sys.stderr)
            return 1

        print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False,
                         indent=None if args.compact else args.indent))
    finally:
        provider.close()
    return 0


def _build_provider(config: Config, provider_name: str, mock_response: str | None) -> Provider:
    from dataclasses import replace
    cfg = replace(config, provider=provider_name)
    return build_provider(cfg, mock_response=mock_response)  # raises ProviderError on missing key


if __name__ == "__main__":
    raise SystemExit(main())
