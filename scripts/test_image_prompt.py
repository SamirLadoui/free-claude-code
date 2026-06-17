#!/usr/bin/env python3
"""Send an image inside a prompt through the OpenAI-chat converter to NVIDIA NIM.

This exercises the same conversion path the proxy uses (``build_base_request_body``
in ``core/anthropic``) to prove that Anthropic ``image`` blocks are now translated
into OpenAI ``image_url`` content parts instead of raising::

    API Error: 400 User message image blocks are not supported for OpenAI chat
    conversion; use a vision-capable native Anthropic provider or extend the converter.

Configuration is read from a ``values.md`` file (key=value lines), with optional
overrides from CLI flags / env vars:

    base_url=https://integrate.api.nvidia.com
    api_key=nvapi-...
    model=meta/llama-3.2-11b-vision-instruct   # optional; vision-capable model

Usage (from the repo root):

    uv run python scripts/test_image_prompt.py                 # live call to NIM
    uv run python scripts/test_image_prompt.py --dry-run       # just print the body
    uv run python scripts/test_image_prompt.py --image path/to/pic.png \
        --model meta/llama-3.2-90b-vision-instruct \
        --prompt "What is happening in this picture?"

By default the script looks for ``values.md`` and ``image.jpg`` in the parent
directory of the repo (where this clone lives), then falls back to the repo root.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
from pathlib import Path

import httpx

# Make the repo importable when run directly (uv run already handles this, but this
# keeps `python scripts/test_image_prompt.py` working too).
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.models.anthropic import MessagesRequest  # noqa: E402
from core.anthropic import build_base_request_body  # noqa: E402

# values.md / image.jpg live alongside the clone in this setup.
DEFAULT_SEARCH_DIRS = (REPO_ROOT.parent, REPO_ROOT)
DEFAULT_MODEL = "meta/llama-3.2-11b-vision-instruct"


def _find_default(name: str) -> Path | None:
    for directory in DEFAULT_SEARCH_DIRS:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def parse_values(path: Path) -> dict[str, str]:
    """Parse simple ``key=value`` lines (ignoring blanks and ``#`` comments)."""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


def encode_image(path: Path) -> tuple[str, str]:
    """Return ``(media_type, base64_data)`` for an image file."""
    media_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return media_type, encoded


def build_body(image_path: Path, model: str, prompt: str, max_tokens: int) -> dict:
    """Build the OpenAI-format request body via the real proxy conversion code."""
    media_type, encoded = encode_image(image_path)
    request = MessagesRequest.model_validate(
        {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": encoded,
                            },
                        },
                    ],
                }
            ],
        }
    )
    # This is the call that previously raised OpenAIConversionError on images.
    return build_base_request_body(request, default_max_tokens=max_tokens)


def normalize_chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return f"{base}/chat/completions"


def summarize_body(body: dict) -> str:
    """Return a copy of the body with image data truncated for readable logs."""
    preview = json.loads(json.dumps(body))
    for message in preview.get("messages", []):
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                url = (
                    part.get("image_url", {}).get("url", "")
                    if isinstance(part, dict)
                    else ""
                )
                if isinstance(url, str) and url.startswith("data:") and len(url) > 80:
                    part["image_url"]["url"] = url[:60] + f"...<{len(url)} chars>"
    return json.dumps(preview, indent=2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--values", type=Path, default=_find_default("values.md"))
    parser.add_argument("--image", type=Path, default=_find_default("image.jpg"))
    parser.add_argument("--model", default=None, help="Override the vision model slug.")
    parser.add_argument(
        "--prompt",
        default="Describe this image in detail. What animal is it and what is it doing?",
    )
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only build/print the converted body; do not call the API.",
    )
    args = parser.parse_args()

    if args.values is None or not args.values.is_file():
        parser.error("values.md not found; pass --values /path/to/values.md")
    if args.image is None or not args.image.is_file():
        parser.error("image not found; pass --image /path/to/image.jpg")

    values = parse_values(args.values)
    base_url = values.get("base_url", "https://integrate.api.nvidia.com")
    api_key = values.get("api_key", "")
    model = args.model or values.get("model") or DEFAULT_MODEL

    print(f"image    : {args.image}")
    print(f"base_url : {base_url}")
    print(f"model    : {model}")
    if not values.get("model") and not args.model:
        print(
            "note     : values.md has no `model=` line; using vision-capable default "
            f"`{DEFAULT_MODEL}`.\n"
            "           The repo default `nvidia/nemotron-3-super-120b-a12b` is not a "
            "vision model. Set `model=` to any NIM vision model."
        )

    body = build_body(args.image, model, args.prompt, args.max_tokens)
    print("\n=== Converted OpenAI request body (image truncated) ===")
    print(summarize_body(body))
    print(
        "\n[OK] Image block converted to an OpenAI `image_url` part "
        "(no OpenAIConversionError)."
    )

    if args.dry_run:
        print("\n--dry-run: skipping the live API call.")
        return 0

    if not api_key:
        parser.error("api_key missing in values.md; cannot make the live call.")

    url = normalize_chat_url(base_url)
    body["stream"] = False
    print(f"\n=== POST {url} ===")
    try:
        response = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json=body,
            timeout=120.0,
        )
    except httpx.HTTPError as exc:
        print(f"[ERROR] HTTP request failed: {exc}")
        return 1

    print(f"status: {response.status_code}")
    if response.status_code != 200:
        print(response.text[:2000])
        return 1

    data = response.json()
    try:
        message = data["choices"][0]["message"]["content"]
    except KeyError, IndexError, TypeError:
        print(json.dumps(data, indent=2)[:2000])
        return 1

    print("\n=== Model response ===")
    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
