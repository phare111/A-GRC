"""Black-box VLM interface, prompt templates, and OpenAI-compatible HTTP client."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from contextlib import closing
from enum import Enum
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import io
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
from PIL import Image

Point = Tuple[float, float]
Box = Tuple[float, float, float, float]


class TargetStatus(str, Enum):
    LOCATED = "LOCATED"
    NOT_VISIBLE = "NOT_VISIBLE"
    INVALID = "INVALID"


_NOT_VISIBLE_RE = re.compile(
    r"\b(not[\s_-]*visible|cannot[\s_-]*locate|not[\s_-]*found|absent|none)\b",
    re.IGNORECASE,
)
_BOX_4_RE = re.compile(
    r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]"
)
_PT_2_RE = re.compile(
    r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]"
)


def _normalize_coord(x: float, y: float) -> Optional[Point]:
    """Normalize coordinates from [0, 1] or [0, 1000] into [0, 1]^2."""
    if x < 0 or y < 0:
        return None
    if x <= 1.0 and y <= 1.0:
        return (float(x), float(y))
    if x <= 1000.0 and y <= 1000.0:
        return (float(x) / 1000.0, float(y) / 1000.0)
    return None


def parse_grounding_output(
    raw_text: str,
    allow_not_visible: bool = False,
) -> Tuple[TargetStatus, Optional[Point]]:
    """Parse VLM grounding text into (TargetStatus, normalized Point)."""
    text = (raw_text or "").strip()
    if not text:
        return TargetStatus.INVALID, None

    if allow_not_visible and _NOT_VISIBLE_RE.search(text):
        if not _PT_2_RE.search(text) and not _BOX_4_RE.search(text):
            return TargetStatus.NOT_VISIBLE, None

    json_match = re.search(r"\{.*?\}", text, re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict):
                if allow_not_visible and str(obj.get("status", "")).upper() == "NOT_VISIBLE":
                    return TargetStatus.NOT_VISIBLE, None
                for key in ("point", "point_2d", "click", "coord"):
                    if key in obj and isinstance(obj[key], (list, tuple)) and len(obj[key]) == 2:
                        pt = _normalize_coord(float(obj[key][0]), float(obj[key][1]))
                        if pt is not None:
                            return TargetStatus.LOCATED, pt
                for key in ("bbox", "bbox_2d", "box"):
                    if key in obj and isinstance(obj[key], (list, tuple)) and len(obj[key]) == 4:
                        x1, y1, x2, y2 = [float(v) for v in obj[key]]
                        pt = _normalize_coord(0.5 * (x1 + x2), 0.5 * (y1 + y2))
                        if pt is not None:
                            return TargetStatus.LOCATED, pt
        except (ValueError, TypeError, json.JSONDecodeError):
            pass

    m4 = _BOX_4_RE.search(text)
    if m4:
        x1, y1, x2, y2 = [float(m4.group(i)) for i in range(1, 5)]
        pt = _normalize_coord(0.5 * (x1 + x2), 0.5 * (y1 + y2))
        if pt is not None:
            return TargetStatus.LOCATED, pt

    m2 = _PT_2_RE.search(text)
    if m2:
        pt = _normalize_coord(float(m2.group(1)), float(m2.group(2)))
        if pt is not None:
            return TargetStatus.LOCATED, pt

    return TargetStatus.INVALID, None


def build_grounding_prompt(instruction: str, allow_not_visible: bool = False) -> str:
    if allow_not_visible:
        return (
            "Locate the UI element described by the instruction in this screenshot.\n"
            f"Instruction: {instruction}\n"
            "Output ONLY the target center coordinate as [x, y] on a 0-1000 normalized grid "
            "(where [0, 0] is top-left and [1000, 1000] is bottom-right).\n"
            "If the target element has been erased or is no longer visible, output ONLY: NOT_VISIBLE"
        )
    return (
        "Locate the UI element described by the instruction in this screenshot.\n"
        f"Instruction: {instruction}\n"
        "Output ONLY the target center coordinate as [x, y] on a 0-1000 normalized grid "
        "(where [0, 0] is top-left and [1000, 1000] is bottom-right)."
    )


def build_format_recovery_prompt(instruction: str, previous_output: str) -> str:
    return (
        f"Instruction: {instruction}\n"
        f"Your previous response could not be parsed: {previous_output!r}\n"
        "Re-output ONLY the single coordinate [x, y] with integers from 0 to 1000."
    )


def build_compare_prompt(instruction: str) -> str:
    return (
        f"Instruction: {instruction}\n"
        "The image shows two zoomed candidate regions side by side: "
        "LEFT (A, marked with a red circle) and RIGHT (B, marked with a blue circle).\n"
        "Which marked location (A or B) accurately targets the instructed UI element?\n"
        "Output ONLY a single letter: A or B."
    )


def _encode_image_data_url(image: Image.Image, max_bytes: int = 2_500_000) -> str:
    """Encode an image as a JPEG data URL while preserving exact pixel dimensions."""
    rgb = image.convert("RGB")
    raw = b""
    for quality in (90, 82, 72):
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        raw = buf.getvalue()
        if len(raw) <= max_bytes:
            break
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _decode_chat_answer(body: str) -> str:
    answer = json.loads(body)["choices"][0]["message"]["content"]
    if isinstance(answer, list):
        answer = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in answer
        )
    if not isinstance(answer, str):
        raise ValueError("Expected assistant content string")
    return answer


class BaseVLM(ABC):
    """Minimal black-box image-to-coordinate VLM oracle."""

    @abstractmethod
    def ground(
        self,
        image: Image.Image,
        instruction: str,
        allow_not_visible: bool = False,
    ) -> Tuple[TargetStatus, Optional[Point], str]:
        """Locate the instructed UI element and return (status, normalized_point, raw_text)."""

    def recover_format(
        self,
        instruction: str,
        previous_output: str,
    ) -> Tuple[TargetStatus, Optional[Point], str]:
        """Optional text-only format recovery when initial grounding is unparseable."""
        return TargetStatus.INVALID, None, ""

    def compare_candidates(
        self,
        image_ab: Image.Image,
        instruction: str,
    ) -> Tuple[Optional[str], str]:
        """Choose between side-by-side Option A (left) and Option B (right)."""
        return "A", "A"


class OpenAICompatibleVLM(BaseVLM):
    """OpenAI-compatible chat-completions VLM client using Python stdlib HTTP.

    Reads defaults from environment variables when arguments are omitted:
    - `AGRC_API_KEY` (or `OPENAI_API_KEY`)
    - `AGRC_BASE_URL` (or `OPENAI_BASE_URL`)
    - `AGRC_MODEL`
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 120,
        max_tokens: int = 64,
        disable_thinking: bool = True,
        max_retries: int = 5,
        retry_backoff: float = 1.5,
    ) -> None:
        self.model = model or os.environ.get("AGRC_MODEL", "").strip()
        self.base_url = (
            base_url
            or os.environ.get("AGRC_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        ).strip().rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("AGRC_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
        )
        if not self.model:
            raise ValueError("Specify `model` or set AGRC_MODEL in the environment.")
        if not self.base_url:
            raise ValueError("Specify `base_url` or set AGRC_BASE_URL / OPENAI_BASE_URL.")
        if not self.api_key:
            raise ValueError("Specify `api_key` or set AGRC_API_KEY / OPENAI_API_KEY.")

        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid base_url: {self.base_url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.netloc
        self._endpoint_path = f"{parsed.path.rstrip('/')}/chat/completions"

        self.timeout = int(timeout)
        self.max_tokens = int(max_tokens)
        self.disable_thinking = disable_thinking
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff = float(retry_backoff)

    def _request_params(self, max_tokens: Optional[int] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if self.disable_thinking:
            if "deepseek" in self.model.lower():
                params["thinking"] = {"type": "disabled"}
            else:
                params["enable_thinking"] = False
        return params

    def _chat(self, messages: List[Dict[str, Any]], max_tokens: Optional[int] = None) -> str:
        payload = {**self._request_params(max_tokens), "messages": messages}
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        conn_cls = HTTPSConnection if self._scheme == "https" else HTTPConnection
        retryable_http = {408, 429, 500, 502, 503, 504, 520, 521, 522, 524}
        status = 0
        raw_body = ""

        for attempt in range(1, self.max_retries + 1):
            retry_after: Optional[float] = None
            try:
                with closing(conn_cls(self._host, timeout=self.timeout)) as conn:
                    conn.request("POST", self._endpoint_path, body=body_bytes, headers=headers)
                    with conn.getresponse() as resp:
                        status = resp.status
                        ra_hdr = resp.getheader("Retry-After")
                        if ra_hdr:
                            try:
                                retry_after = float(ra_hdr)
                            except ValueError:
                                retry_after = None
                        raw_body = resp.read().decode("utf-8", errors="replace")
            except (OSError, HTTPException) as err:
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise RuntimeError(f"VLM request failed: {type(err).__name__}: {err}") from err

            if status in retryable_http and attempt < self.max_retries:
                if status == 429:
                    wait_sec = retry_after if retry_after is not None else min(45.0, 8.0 * (2 ** (attempt - 1)))
                else:
                    wait_sec = self.retry_backoff * (2 ** (attempt - 1))
                time.sleep(wait_sec)
                continue
            break

        if not (200 <= status < 300):
            redacted = raw_body.replace(self.api_key, "[redacted]")
            raise RuntimeError(f"VLM HTTP {status}: {redacted[:300]}")
        return _decode_chat_answer(raw_body)

    def ground(
        self,
        image: Image.Image,
        instruction: str,
        allow_not_visible: bool = False,
    ) -> Tuple[TargetStatus, Optional[Point], str]:
        data_url = _encode_image_data_url(image)
        prompt = build_grounding_prompt(instruction, allow_not_visible=allow_not_visible)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        raw = self._chat(messages)
        status, pt = parse_grounding_output(raw, allow_not_visible=allow_not_visible)
        return status, pt, raw

    def recover_format(
        self,
        instruction: str,
        previous_output: str,
    ) -> Tuple[TargetStatus, Optional[Point], str]:
        prompt = build_format_recovery_prompt(instruction, previous_output)
        raw = self._chat([{"role": "user", "content": prompt}], max_tokens=32)
        status, pt = parse_grounding_output(raw, allow_not_visible=False)
        return status, pt, raw

    def compare_candidates(
        self,
        image_ab: Image.Image,
        instruction: str,
    ) -> Tuple[Optional[str], str]:
        data_url = _encode_image_data_url(image_ab)
        prompt = build_compare_prompt(instruction)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        raw = self._chat(messages, max_tokens=8)
        for ch in raw.strip().upper():
            if ch in ("A", "B"):
                return ch, raw
        return None, raw


class MockVLM(BaseVLM):
    """Deterministic mock VLM for offline demonstrations and quick verification.

    When `target_rgb` is supplied, cropped and erased views locate the colored
    target patch directly in pixel space, preserving exact spatial equivariance
    under off-center `MOVE` crops and counterfactual removal under `ERASE`.
    """

    def __init__(
        self,
        initial_point: Point = (0.30, 0.40),
        true_point: Point = (0.302, 0.401),
        escape_on_erase: bool = False,
        target_rgb: Optional[Tuple[int, int, int]] = None,
        prefer_compare_choice: str = "A",
    ) -> None:
        self.initial_point = initial_point
        self.true_point = true_point
        self.escape_on_erase = escape_on_erase
        self.target_rgb = target_rgb
        self.prefer_compare_choice = prefer_compare_choice
        self._call_idx = 0
        self._escaped = False

    @staticmethod
    def _locate_color(image: Image.Image, rgb: Tuple[int, int, int]) -> Optional[Point]:
        arr = np.asarray(image.convert("RGB"), dtype=np.int16)
        diff = np.abs(arr - np.array(rgb, dtype=np.int16)).max(axis=-1)
        ys, xs = np.where(diff <= 12)
        if xs.size < 4:
            return None
        w, h = image.size
        return (float(xs.mean()) / max(1, w), float(ys.mean()) / max(1, h))

    def ground(
        self,
        image: Image.Image,
        instruction: str,
        allow_not_visible: bool = False,
    ) -> Tuple[TargetStatus, Optional[Point], str]:
        self._call_idx += 1
        if self._call_idx == 1:
            pt = self.initial_point
            return TargetStatus.LOCATED, pt, f"[{int(pt[0] * 1000)}, {int(pt[1] * 1000)}]"

        if allow_not_visible:
            if self.escape_on_erase:
                self._escaped = True
                pt = (
                    self._locate_color(image, self.target_rgb)
                    if self.target_rgb is not None
                    else None
                ) or self.true_point
                return TargetStatus.LOCATED, pt, f"[{int(pt[0] * 1000)}, {int(pt[1] * 1000)}]"
            return TargetStatus.NOT_VISIBLE, None, "NOT_VISIBLE"

        if self.escape_on_erase and not self._escaped:
            # Simulate unstable spatial drift on a misleading initial distractor
            pt = (0.82, 0.78)
        elif self.target_rgb is not None:
            pt = self._locate_color(image, self.target_rgb) or (0.501, 0.500)
        else:
            pt = (0.501, 0.500)
        return TargetStatus.LOCATED, pt, f"[{int(pt[0] * 1000)}, {int(pt[1] * 1000)}]"

    def compare_candidates(
        self,
        image_ab: Image.Image,
        instruction: str,
    ) -> Tuple[Optional[str], str]:
        return self.prefer_compare_choice, self.prefer_compare_choice
