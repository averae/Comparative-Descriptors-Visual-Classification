"""Load or optionally generate target-vs-similar-class descriptors."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def descriptor_prompt(target_class: str, similar_class: str) -> str:
    """Build the paper-inspired prompt for one class pair."""
    return (
        "What are useful visual features for distinguishing a "
        f"{target_class} from a {similar_class} in a photo? "
        "List concise, visible distinguishing characteristics."
    )


def load_descriptors(path: str | Path) -> dict[str, dict[str, list[str]]]:
    """Load descriptors in {target: {similar_class: [descriptor, ...]}} format."""
    descriptor_path = Path(path)
    if not descriptor_path.is_file():
        raise FileNotFoundError(f"Descriptor file not found: {descriptor_path}")
    try:
        raw = json.loads(descriptor_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid descriptor JSON in {descriptor_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Descriptor JSON must be an object keyed by target class.")

    normalized: dict[str, dict[str, list[str]]] = {}
    for target, comparisons in raw.items():
        if not isinstance(target, str) or not isinstance(comparisons, dict):
            raise ValueError("Each target class must map to a similar-class object.")
        normalized[target] = {}
        for similar, descriptors in comparisons.items():
            if (
                not isinstance(similar, str)
                or not isinstance(descriptors, list)
                or any(not isinstance(item, str) or not item.strip() for item in descriptors)
            ):
                raise ValueError(
                    f"Descriptors for {target!r} vs {similar!r} must be non-empty strings."
                )
            normalized[target][similar] = [item.strip() for item in descriptors]
    return normalized


class OpenAICompatibleDescriptorAPI:
    """Optional OpenAI-compatible chat-completions client using an env API key."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "LLM_API_KEY",
        timeout: float = 30,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout

    def __call__(self, prompt: str) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ValueError(
                f"Set {self.api_key_env} to use the optional descriptor API."
            )
        endpoint = self.base_url
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        request = Request(
            endpoint,
            data=json.dumps(
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                }
            ).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"Descriptor API request failed: {exc}") from exc
        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Descriptor API returned an unexpected response.") from exc


def generate_descriptors(
    target_class: str,
    similar_classes: list[str],
    generate_text: Callable[[str], str],
) -> dict[str, list[str]]:
    """Generate descriptor lists for a target class using a caller-supplied API."""
    generated: dict[str, list[str]] = {}
    for similar_class in similar_classes:
        response = generate_text(descriptor_prompt(target_class, similar_class))
        lines = [line.strip(" -•\t") for line in response.splitlines()]
        descriptors = [line for line in lines if line]
        if not descriptors:
            raise ValueError(
                f"No descriptors generated for {target_class!r} vs {similar_class!r}."
            )
        generated[similar_class] = descriptors
    return generated
