"""Token-aware text chunking service preserving document and page metadata."""

from __future__ import annotations

import re
from typing import Protocol

import tiktoken

from app.schemas.documents import ExtractedDocument, TextChunk


class Tokenizer(Protocol):
    """Minimal tokenizer interface used for chunk sizing."""

    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...


class WhitespaceFallbackTokenizer:
    """Documented regex token approximation fallback if BPE assets are unavailable.

    Splits words and punctuation so 1 token ~= 0.75-1.0 English words.
    """

    _pattern = re.compile(r"\S+\s*")

    def __init__(self) -> None:
        self._vocab: list[str] = []
        self._lookup: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for match in self._pattern.finditer(text):
            piece = match.group(0)
            idx = self._lookup.get(piece)
            if idx is None:
                idx = len(self._vocab)
                self._vocab.append(piece)
                self._lookup[piece] = idx
            ids.append(idx)
        return ids

    def decode(self, tokens: list[int]) -> str:
        return "".join(self._vocab[idx] for idx in tokens)


def build_default_tokenizer() -> tuple[Tokenizer, str]:
    """Return tiktoken cl100k_base when available, else the fallback tokenizer."""
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        # Trigger BPE load once to confirm offline/cached availability.
        encoding.encode("health check")
        return encoding, "tiktoken:cl100k_base"
    except Exception:
        return WhitespaceFallbackTokenizer(), "regex-word-approximation"


class TextChunker:
    """Splits extracted documents into overlapping token-bounded chunks."""

    def __init__(
        self,
        *,
        chunk_size_tokens: int = 700,
        chunk_overlap_tokens: int = 100,
        min_chunk_tokens: int = 40,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        if chunk_size_tokens <= 0:
            raise ValueError("chunk_size_tokens must be positive.")
        if chunk_overlap_tokens < 0:
            raise ValueError("chunk_overlap_tokens cannot be negative.")
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens.")

        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.min_chunk_tokens = min(min_chunk_tokens, chunk_size_tokens // 2)

        if tokenizer is not None:
            self._tokenizer = tokenizer
            self.tokenizer_name = "custom"
        else:
            self._tokenizer, self.tokenizer_name = build_default_tokenizer()

    def count_tokens(self, text: str) -> int:
        """Count tokens in a text string using the configured tokenizer."""
        if not text:
            return 0
        return len(self._tokenizer.encode(text))

    def chunk_document(self, document: ExtractedDocument) -> list[TextChunk]:
        """Split an extracted document into ordered chunks with preserved metadata."""
        chunks: list[TextChunk] = []
        chunk_index = 0

        for segment in document.segments:
            segment_text = segment.text.strip()
            if not segment_text:
                continue

            tokens = self._tokenizer.encode(segment_text)
            if not tokens:
                continue

            windows = self._build_token_windows(tokens)
            for token_slice in windows:
                decoded = self._tokenizer.decode(token_slice).strip()
                if not decoded:
                    continue

                chunks.append(
                    TextChunk(
                        chunk_id=f"{document.document_id}_chunk_{chunk_index:04d}",
                        document_id=document.document_id,
                        filename=document.filename,
                        page_number=segment.page_number,
                        chunk_index=chunk_index,
                        text=decoded,
                        token_count=len(token_slice),
                    )
                )
                chunk_index += 1

        return chunks

    def _build_token_windows(self, tokens: list[int]) -> list[list[int]]:
        total = len(tokens)
        if total <= self.chunk_size_tokens:
            return [tokens]

        step = self.chunk_size_tokens - self.chunk_overlap_tokens
        windows: list[list[int]] = []
        start = 0

        while start < total:
            end = min(start + self.chunk_size_tokens, total)
            remaining_after_prev = total - start

            # Avoid emitting an unnecessarily tiny trailing chunk by shifting
            # the final window backward to cover the tail cleanly.
            if (
                windows
                and end == total
                and remaining_after_prev < self.min_chunk_tokens
            ):
                adjusted_start = max(0, total - self.chunk_size_tokens)
                if adjusted_start < start:
                    windows[-1] = tokens[adjusted_start:total]
                break

            windows.append(tokens[start:end])
            if end >= total:
                break
            start += step

        return windows
