"""Thin async client for the steering-gemma backend.

Supports streaming chat completions with extra `steering` payload, and
vector listing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import AsyncIterator

import httpx


@dataclass
class SteeringEntry:
    name: str
    magnitude: float


@dataclass
class VectorMeta:
    name: str
    description: str = ""
    positive_persona: str = ""
    negative_persona: str = ""
    layers: list[int] | None = None
    num_samples: int = 0
    created_at: float = 0.0


class APIError(RuntimeError):
    pass


class SteeringClient:
    def __init__(self, base_url: str, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self._timeout = httpx.Timeout(timeout, connect=10.0)

    async def health(self) -> dict:
        async with httpx.AsyncClient(timeout=self._timeout) as cx:
            r = await cx.get(f"{self.base_url}/health")
            r.raise_for_status()
            return r.json()

    async def list_vectors(self) -> list[VectorMeta]:
        async with httpx.AsyncClient(timeout=self._timeout) as cx:
            r = await cx.get(f"{self.base_url}/v1/steering/vectors")
            r.raise_for_status()
            body = r.json()
        out: list[VectorMeta] = []
        for entry in body.get("data", []):
            out.append(
                VectorMeta(
                    name=entry.get("name", ""),
                    description=entry.get("description", ""),
                    positive_persona=entry.get("positive_persona", ""),
                    negative_persona=entry.get("negative_persona", ""),
                    layers=entry.get("layers"),
                    num_samples=entry.get("num_samples", 0),
                    created_at=entry.get("created_at", 0.0),
                )
            )
        return out

    async def refresh_vectors(self) -> None:
        async with httpx.AsyncClient(timeout=self._timeout) as cx:
            r = await cx.post(f"{self.base_url}/v1/steering/refresh")
            r.raise_for_status()

    async def delete_vector(self, name: str) -> dict:
        async with httpx.AsyncClient(timeout=self._timeout) as cx:
            r = await cx.delete(f"{self.base_url}/v1/steering/vectors/{name}")
            if r.status_code >= 400:
                raise APIError(f"HTTP {r.status_code}: {r.text}")
            return r.json()

    async def train_vector(
        self,
        name: str,
        positive: str,
        negative: str,
        description: str = "",
        overwrite: bool = False,
    ) -> dict:
        async with httpx.AsyncClient(timeout=self._timeout) as cx:
            r = await cx.post(
                f"{self.base_url}/v1/steering/train",
                json={
                    "name": name,
                    "positive": positive,
                    "negative": negative,
                    "description": description,
                    "overwrite": overwrite,
                },
            )
            if r.status_code >= 400:
                raise APIError(f"HTTP {r.status_code}: {r.text}")
            return r.json()

    async def chat_stream(
        self,
        messages: list[dict],
        steering: list[SteeringEntry] | None = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        """Yield token deltas as they arrive."""
        payload = {
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "steering": [
                {"name": s.name, "magnitude": s.magnitude}
                for s in (steering or [])
                if s.magnitude != 0.0
            ],
        }
        async with httpx.AsyncClient(timeout=self._timeout) as cx:
            async with cx.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json=payload,
            ) as r:
                if r.status_code >= 400:
                    body = await r.aread()
                    raise APIError(f"HTTP {r.status_code}: {body.decode(errors='replace')}")
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        return
                    try:
                        parsed = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if "error" in parsed:
                        raise APIError(parsed["error"].get("message", "unknown error"))
                    for choice in parsed.get("choices", []):
                        delta = choice.get("delta", {})
                        text = delta.get("content")
                        if text:
                            yield text
