"""Configurable LLM service supporting Gemini, OpenAI, and deterministic offline Mock mode."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Callable

import httpx

from app.config import ConfigurationError, Settings


class LLMServiceError(RuntimeError):
    """Base error for LLM provider failures."""


class LLMAuthError(LLMServiceError):
    """Raised when provider authentication fails (invalid or unauthorized API key)."""


class LLMRateLimitError(LLMServiceError):
    """Raised when provider rate limits are exceeded."""


class LLMTimeoutError(LLMServiceError):
    """Raised when provider API request times out."""


class LLMResponseError(LLMServiceError):
    """Raised when provider returns empty or malformed JSON output."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw LLM output, stripping markdown code fences if present."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMResponseError("LLM returned an empty response.")

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx > start_idx:
            cleaned = cleaned[start_idx : end_idx + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(f"LLM output is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMResponseError("Expected a JSON object from LLM response.")
    return parsed


class BaseLLMProvider(ABC):
    """Abstract interface for pluggable LLM providers."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        stage: str = "generic",
        temperature: float | None = None,
    ) -> str:
        """Generate a raw JSON string response for the given stage prompts."""


class GeminiProvider(BaseLLMProvider):
    """Google Gemini REST API provider using httpx (no secret logging)."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, settings: Settings) -> None:
        settings.validate_active_provider()
        self._api_key = settings.gemini_api_key
        model = settings.gemini_model.strip()
        self._model = model[7:] if model.startswith("models/") else model
        self._temperature = settings.temperature
        self._timeout = settings.request_timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        stage: str = "generic",
        temperature: float | None = None,
    ) -> str:
        url = f"{self.BASE_URL}/{self._model}:generateContent"
        temp = self._temperature if temperature is None else temperature
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temp,
                "responseMimeType": "application/json",
            },
        }
        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Gemini API request timed out after {self._timeout}s.") from exc
        except httpx.HTTPError as exc:
            raise LLMServiceError(f"Gemini API network error: {type(exc).__name__}") from exc

        if response.status_code in (401, 403):
            raise LLMAuthError("Gemini API authentication failed. Verify GEMINI_API_KEY.")
        if response.status_code == 429:
            raise LLMRateLimitError("Gemini API rate limit exceeded. Please retry later.")
        if response.status_code >= 400:
            detail = ""
            try:
                err_msg = response.json().get("error", {}).get("message", "")
                if err_msg:
                    detail = f": {err_msg}"
            except ValueError:
                detail = ""
            raise LLMServiceError(f"Gemini API returned HTTP {response.status_code}{detail}")

        try:
            body = response.json()
            candidates = body.get("candidates") or []
            parts = candidates[0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError("Gemini API response did not contain expected candidate text.") from exc

        if not text.strip():
            raise LLMResponseError("Gemini API returned empty text.")
        return text


class OpenAIProvider(BaseLLMProvider):
    """OpenAI Chat Completions REST API provider using httpx."""

    ENDPOINT = "https://api.openai.com/v1/chat/completions"

    def __init__(self, settings: Settings) -> None:
        settings.validate_active_provider()
        self._api_key = settings.openai_api_key
        self._model = settings.openai_model
        self._temperature = settings.temperature
        self._timeout = settings.request_timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        stage: str = "generic",
        temperature: float | None = None,
    ) -> str:
        temp = self._temperature if temperature is None else temperature
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload = {
            "model": self._model,
            "temperature": temp,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(self.ENDPOINT, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"OpenAI API request timed out after {self._timeout}s.") from exc
        except httpx.HTTPError as exc:
            raise LLMServiceError(f"OpenAI API network error: {type(exc).__name__}") from exc

        if response.status_code in (401, 403):
            raise LLMAuthError("OpenAI API authentication failed. Verify OPENAI_API_KEY.")
        if response.status_code == 429:
            raise LLMRateLimitError("OpenAI API rate limit exceeded. Please retry later.")
        if response.status_code >= 400:
            raise LLMServiceError(f"OpenAI API returned HTTP {response.status_code}.")

        try:
            body = response.json()
            text = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError("OpenAI API response did not contain expected message content.") from exc

        if not text or not text.strip():
            raise LLMResponseError("OpenAI API returned empty text.")
        return text


class MockLLMProvider(BaseLLMProvider):
    """Deterministic offline LLM provider for testing, evaluation, and offline demos.

    Parses the stage prompt payload and produces structured JSON for Planner, Executor,
    and Verifier stages. Supports optional custom handler injection for unit tests.
    """

    def __init__(
        self,
        custom_handler: Callable[[str, str, str], str] | None = None,
    ) -> None:
        self._custom_handler = custom_handler

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        stage: str = "generic",
        temperature: float | None = None,
    ) -> str:
        if self._custom_handler is not None:
            return self._custom_handler(stage, system_prompt, user_prompt)

        payload = self._extract_payload(user_prompt)
        if stage == "planner":
            return json.dumps(self._mock_plan(payload), ensure_ascii=False)
        if stage == "executor":
            return json.dumps(self._mock_execute(payload), ensure_ascii=False)
        if stage == "verifier":
            return json.dumps(self._mock_verify(payload), ensure_ascii=False)
        raise LLMResponseError(f"Unsupported mock stage: {stage}")

    @staticmethod
    def _extract_payload(user_prompt: str) -> dict[str, Any]:
        start_idx = user_prompt.find("{")
        end_idx = user_prompt.rfind("}")
        if start_idx == -1 or end_idx <= start_idx:
            return {"question": user_prompt}
        try:
            return json.loads(user_prompt[start_idx : end_idx + 1])
        except json.JSONDecodeError:
            return {"question": user_prompt}

    @staticmethod
    def _extract_times(text: str) -> list[str]:
        pattern = re.compile(r"\b(\d{1,2}:\d{2}(?:\s*(?:AM|PM|am|pm))?|\d{1,2}\s*(?:AM|PM|am|pm))\b")
        return [m.strip() for m in pattern.findall(text)]

    @staticmethod
    def _extract_numbers(text: str) -> list[float]:
        # Remove clock times before extracting plain numbers
        without_times = re.sub(r"\b\d{1,2}:\d{2}(?:\s*(?:AM|PM|am|pm))?\b", " ", text)
        matches = re.findall(r"-?\d+(?:\.\d+)?", without_times)
        nums: list[float] = []
        for m in matches:
            val = float(m)
            nums.append(int(val) if val.is_integer() else val)
        return nums

    def _analyze_problem(self, question: str) -> dict[str, Any]:
        q_lower = question.lower().strip()
        times = self._extract_times(question)
        nums = self._extract_numbers(question)

        # 1. Impossible / contradictory constraint checks
        if ("at most" in q_lower or "maximum capacity" in q_lower or "holds at most" in q_lower) and len(nums) >= 3:
            # e.g., box holds at most 10 items, currently contains 12 red and 3 blue
            cap = nums[0]
            current = sum(nums[1:])
            if current > cap:
                return {
                    "kind": "impossible_capacity",
                    "capacity": cap,
                    "items": nums[1:],
                    "reason": f"Current item count ({current}) already exceeds maximum capacity ({cap}).",
                }

        if ("gives away" in q_lower or "spent" in q_lower or "withdraws" in q_lower or "removes" in q_lower) and len(nums) == 2:
            if nums[1] > nums[0] and any(w in q_lower for w in ["books", "apples", "items", "marbles", "candies", "pencils"]):
                return {
                    "kind": "impossible_negative_items",
                    "start": nums[0],
                    "remove": nums[1],
                    "reason": f"Cannot remove {nums[1]} items when starting with only {nums[0]}.",
                }

        if "triangle" in q_lower and "angle" in q_lower and len(nums) >= 3:
            total_angle = sum(nums[:3])
            if total_angle != 180:
                return {
                    "kind": "impossible_triangle",
                    "angles": nums[:3],
                    "reason": f"A Euclidean triangle's angles must sum to 180 degrees, but {nums[:3]} sum to {total_angle}.",
                }

        if any(phrase in q_lower for phrase in ["divide by 0", "divided by 0", "divide by zero", "divided by zero"]) or (
            re.search(r"(/\s*0(?:\.0+)?\b|\bamong\s+0\b|\bbetween\s+0\b)", q_lower)
        ):
            return {
                "kind": "impossible_div_zero",
                "reason": "Division by zero is mathematically undefined.",
            }

        # 2. Ambiguous / missing information checks
        ambiguous_markers = [
            "some ",
            "several ",
            "a few ",
            "unspecified",
            "unknown ",
            "certain number",
            "a discount",
            "some discount",
            "in the evening",
            "later that day",
        ]
        if any(marker in q_lower for marker in ambiguous_markers) and (
            "discount" in q_lower and "%" not in question and "percent" not in q_lower
            or "some " in q_lower
            or "several " in q_lower
            or "unspecified" in q_lower
            or "unknown " in q_lower
            or ("arrives" in q_lower and len(times) < 2)
        ):
            missing = []
            if "discount" in q_lower and "%" not in question and "percent" not in q_lower:
                missing.append("Missing discount percentage or amount")
            if "tax" in q_lower and ("%" not in question or q_lower.count("%") < 1):
                missing.append("Missing tax rate")
            if "some " in q_lower or "several " in q_lower or "a few " in q_lower:
                missing.append("Unspecified quantity ('some'/'several'/'a few')")
            if "arrives" in q_lower and len(times) < 2:
                missing.append("Missing exact arrival time")
            if not missing:
                missing.append("Insufficient numerical information to compute a unique answer")
            return {"kind": "ambiguous", "missing": missing}

        # Check ambiguous time with only 1 time and no duration
        if any(k in q_lower for k in ["how long", "duration", "journey"]) and len(times) == 1 and len(nums) == 0:
            return {"kind": "ambiguous", "missing": ["Missing second timestamp or duration"]}

        # 3. Scheduling availability / boundary conditions
        if (
            ("schedule" in q_lower or "available" in q_lower or "free" in q_lower or "busy" in q_lower or "slot" in q_lower)
            and len(times) >= 4
            and len(nums) >= 1
        ):
            req_mins = int(nums[-1])
            if "hour" in q_lower and req_mins <= 8 and "minute" not in q_lower:
                req_mins *= 60
            # Case A: explicit candidate available slots without busy/except window
            if (
                ("available slot" in q_lower or "open slot" in q_lower or "free slot" in q_lower)
                and "busy" not in q_lower
                and "except" not in q_lower
                and len(times) % 2 == 0
            ):
                slot_pairs = [[times[i], times[i + 1]] for i in range(0, len(times), 2)]
                # Convert candidate open slots into busy gaps over full day [00:00, 24:00] or evaluate via window
                busy_gaps: list[list[str]] = []
                cursor_t = "00:00"
                for s_t, e_t in slot_pairs:
                    if s_t != cursor_t:
                        busy_gaps.append([cursor_t, s_t])
                    cursor_t = e_t
                if cursor_t != "24:00":
                    busy_gaps.append([cursor_t, "24:00"])
                return {
                    "kind": "scheduling",
                    "window_start": "00:00",
                    "window_end": "24:00",
                    "busy_intervals": busy_gaps,
                    "required_minutes": req_mins,
                }
            # Case B: availability window (first 2 times) minus busy intervals (remaining pairs)
            window_start, window_end = times[0], times[1]
            busy_pairs = []
            for idx in range(2, len(times) - 1, 2):
                busy_pairs.append([times[idx], times[idx + 1]])
            return {
                "kind": "scheduling",
                "window_start": window_start,
                "window_end": window_end,
                "busy_intervals": busy_pairs,
                "required_minutes": req_mins,
            }

        # 4. Time difference / midnight crossing / meeting duration
        if len(times) >= 2 and any(k in q_lower for k in ["leave", "depart", "arrive", "from", "until", "to", "long", "duration", "meeting", "flight", "train", "shift", "sleep"]):
            midnight = any(
                k in q_lower
                for k in ["next day", "next morning", "overnight", "midnight", "following day"]
            )
            # Also auto-detect crossing if 24h times clearly cross midnight
            start_t, end_t = times[0], times[1]
            # Check explicit same-day contradiction
            same_day_only = "same day" in q_lower
            return {
                "kind": "time_difference",
                "start_time": start_t,
                "end_time": end_t,
                "allow_midnight_crossing": midnight or not same_day_only,
            }

        if len(times) == 1 and len(nums) >= 1 and any(k in q_lower for k in ["starts at", "begins at", "leaves at", "lasts", "takes", "ends", "finish"]):
            dur = nums[0]
            if "hour" in q_lower and "minute" not in q_lower:
                dur = dur * 60
            elif "hour" in q_lower and "minute" in q_lower and len(nums) >= 2:
                dur = nums[0] * 60 + nums[1]
            return {
                "kind": "add_duration",
                "start_time": times[0],
                "duration_minutes": dur,
            }

        # 5. Apple / comparative multiplier problem (e.g., "twice as many green apples as red")
        if ("twice as many" in q_lower or "three times as many" in q_lower or "times as many" in q_lower) and len(nums) >= 1:
            multiplier = 2 if "twice" in q_lower else (3 if "three times" in q_lower else (nums[1] if len(nums) > 1 else 2))
            unit = "apples" if "apple" in q_lower else "items"
            return {
                "kind": "comparative_sum",
                "base": nums[0],
                "multiplier": multiplier,
                "unit": unit,
            }

        # 6. Percentage problems
        if "%" in question or "percent" in q_lower:
            if len(nums) >= 2:
                if "discount" in q_lower or "off" in q_lower or "reduced" in q_lower or "decrease" in q_lower:
                    # Identify which number is percent (usually near %)
                    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", q_lower)
                    pct = float(pct_match.group(1)) if pct_match else nums[0]
                    pct = int(pct) if pct.is_integer() else pct
                    price = nums[1] if nums[0] == pct else nums[0]
                    return {"kind": "percent_change", "value": price, "percent": pct, "increase": False, "is_currency": "$" in question}
                if "increase" in q_lower or "tax" in q_lower or "tip" in q_lower or "markup" in q_lower or "added" in q_lower:
                    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", q_lower)
                    pct = float(pct_match.group(1)) if pct_match else nums[0]
                    pct = int(pct) if pct.is_integer() else pct
                    price = nums[1] if nums[0] == pct else nums[0]
                    return {"kind": "percent_change", "value": price, "percent": pct, "increase": True, "is_currency": "$" in question}
                if "what percent" in q_lower or "what percentage" in q_lower:
                    return {"kind": "percent_of", "part": nums[0], "whole": nums[1]}
                pct_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", q_lower)
                pct = float(pct_match.group(1)) if pct_match else nums[0]
                pct = int(pct) if pct.is_integer() else pct
                val = nums[1] if nums[0] == pct else nums[0]
                return {"kind": "percentage_of", "value": val, "percent": pct, "is_currency": "$" in question}

        # 7. Multi-step shopping / remaining budget / total cost
        if ("starts with" in q_lower or "has $" in q_lower or "budget" in q_lower) and ("spends" in q_lower or "buys" in q_lower) and ("left" in q_lower or "remain" in q_lower) and len(nums) >= 3:
            if ("each" in q_lower or "per " in q_lower) and len(nums) >= 5:
                return {
                    "kind": "multi_step_budget",
                    "budget": nums[0],
                    "pairs": [(nums[i], nums[i + 1]) for i in range(1, len(nums) - 1, 2)],
                    "is_currency": "$" in question,
                }
            if ("each" in q_lower or "per " in q_lower) and len(nums) == 4:
                return {
                    "kind": "multi_step_budget_mixed",
                    "budget": nums[0],
                    "direct_spend": nums[1],
                    "qty": nums[2],
                    "unit_price": nums[3],
                    "is_currency": "$" in question,
                }
            return {
                "kind": "sequential_subtract",
                "start": nums[0],
                "deductions": nums[1:],
                "is_currency": "$" in question,
            }

        if ("each" in q_lower or "per " in q_lower) and len(nums) >= 4 and ("and" in q_lower or "plus" in q_lower):
            pairs = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
            return {"kind": "total_cost", "pairs": pairs, "is_currency": "$" in question}

        if ("each" in q_lower or "per " in q_lower) and len(nums) == 3 and ("and" in q_lower or "plus" in q_lower or "fee" in q_lower or "shipping" in q_lower):
            return {
                "kind": "total_cost_plus_fee",
                "qty": nums[0],
                "unit_price": nums[1],
                "fee": nums[2],
                "is_currency": "$" in question,
            }

        # 8. Simple numerical constraints (e.g. buses/boxes capacity with ceiling or divisibility)
        if any(k in q_lower for k in ["hold", "holds", "capacity", "per bus", "per box", "at most"]) and len(nums) == 2:
            if "how many" in q_lower and ("bus" in q_lower or "box" in q_lower or "cars" in q_lower or "vans" in q_lower):
                return {"kind": "ceiling_division", "total": nums[0], "capacity": nums[1]}

        # 9. Basic single-step arithmetic (division & multiplication checked before generic 'total'/'left')
        if len(nums) == 2:
            a, b = nums[0], nums[1]
            if any(k in q_lower for k in ["divide", "split", "equally", "share", "average", "per person"]):
                return {"kind": "binary", "op": "divide", "a": a, "b": b, "is_currency": "$" in question}
            if any(k in q_lower for k in ["each", "times", "multiply", "product", "per ", "every"]):
                return {"kind": "binary", "op": "multiply", "a": a, "b": b, "is_currency": "$" in question}
            if any(k in q_lower for k in ["left", "remain", "difference", "minus", "subtract", "fewer", "less", "gave away", "spent"]):
                return {"kind": "binary", "op": "subtract", "a": a, "b": b, "is_currency": "$" in question}
            if any(k in q_lower for k in ["total", "sum", "altogether", "plus", "more", "combined", "add"]):
                return {"kind": "binary", "op": "add", "a": a, "b": b, "is_currency": "$" in question}

        if len(nums) >= 3 and any(k in q_lower for k in ["total", "sum", "altogether", "combined"]):
            return {"kind": "sum_list", "values": nums, "is_currency": "$" in question}

        if len(nums) == 0:
            return {"kind": "ambiguous", "missing": ["No quantitative values or times found in question"]}

        return {"kind": "sum_list", "values": nums, "is_currency": "$" in question}

    def _mock_plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        question = str(payload.get("question", ""))
        analysis = self._analyze_problem(question)
        kind = analysis["kind"]

        if kind == "ambiguous":
            return {
                "problem_type": "ambiguous",
                "extracted_entities": {},
                "units": [],
                "constraints": ["Do not fabricate missing values"],
                "ambiguities_or_missing_info": analysis["missing"],
                "is_ambiguous": True,
                "is_impossible": False,
                "concise_plan": "Identify missing information in the question and report ambiguity instead of guessing.",
                "steps": [
                    {"step_number": 1, "action": "Inspect question for required inputs.", "operation_hint": "interpret", "inputs": ["question"]},
                    {"step_number": 2, "action": "Report missing quantities or timestamps.", "operation_hint": "validate_constraints", "inputs": analysis["missing"]},
                ],
            }

        if kind.startswith("impossible_"):
            return {
                "problem_type": "impossible",
                "extracted_entities": {k: v for k, v in analysis.items() if k not in {"kind", "reason"}},
                "units": [],
                "constraints": [analysis["reason"]],
                "ambiguities_or_missing_info": [],
                "is_ambiguous": False,
                "is_impossible": True,
                "concise_plan": "Validate the problem constraints and report the logical or physical contradiction.",
                "steps": [
                    {"step_number": 1, "action": "Extract quantities and problem constraints.", "operation_hint": "interpret", "inputs": []},
                    {"step_number": 2, "action": "Check constraint consistency and flag contradiction.", "operation_hint": "validate_constraints", "inputs": []},
                ],
            }

        if kind == "time_difference":
            return {
                "problem_type": "time_duration",
                "extracted_entities": {"start_time": analysis["start_time"], "end_time": analysis["end_time"]},
                "units": ["hours", "minutes"],
                "constraints": [f"allow_midnight_crossing={analysis['allow_midnight_crossing']}"],
                "ambiguities_or_missing_info": [],
                "is_ambiguous": False,
                "is_impossible": False,
                "concise_plan": "Identify start and end times, compute elapsed minutes deterministically, and format in hours and minutes.",
                "steps": [
                    {"step_number": 1, "action": "Identify start time and end time.", "operation_hint": "interpret", "inputs": [analysis["start_time"], analysis["end_time"]]},
                    {"step_number": 2, "action": "Compute time difference in minutes.", "operation_hint": "time_difference", "inputs": ["start_time", "end_time"]},
                    {"step_number": 3, "action": "Format elapsed time as hours and minutes.", "operation_hint": "format", "inputs": ["elapsed_minutes"]},
                ],
            }

        if kind == "add_duration":
            return {
                "problem_type": "time_duration",
                "extracted_entities": {"start_time": analysis["start_time"], "duration_minutes": analysis["duration_minutes"]},
                "units": ["time"],
                "constraints": ["non-negative duration"],
                "ambiguities_or_missing_info": [],
                "is_ambiguous": False,
                "is_impossible": False,
                "concise_plan": "Convert start time to minutes, add the duration, and format the resulting clock time.",
                "steps": [
                    {"step_number": 1, "action": "Extract start time and duration in minutes.", "operation_hint": "interpret", "inputs": [analysis["start_time"], str(analysis["duration_minutes"])]},
                    {"step_number": 2, "action": "Add duration to start time.", "operation_hint": "add_duration", "inputs": ["start_time", "duration_minutes"]},
                ],
            }

        if kind == "scheduling":
            return {
                "problem_type": "scheduling",
                "extracted_entities": {
                    "window_start": analysis["window_start"],
                    "window_end": analysis["window_end"],
                    "busy_intervals": analysis["busy_intervals"],
                    "required_minutes": analysis["required_minutes"],
                },
                "units": ["minutes"],
                "constraints": ["adjacent intervals do not overlap", "required duration > 0"],
                "ambiguities_or_missing_info": [],
                "is_ambiguous": False,
                "is_impossible": False,
                "concise_plan": "Merge busy intervals within the availability window, compute free gaps, and check if the requested duration fits.",
                "steps": [
                    {"step_number": 1, "action": "Parse availability window and busy intervals.", "operation_hint": "interpret", "inputs": ["window_start", "window_end", "busy_intervals"]},
                    {"step_number": 2, "action": "Check free intervals against required meeting duration.", "operation_hint": "check_schedule_availability", "inputs": ["required_minutes"]},
                ],
            }

        if kind == "comparative_sum":
            return {
                "problem_type": "multi_step",
                "extracted_entities": {"base": analysis["base"], "multiplier": analysis["multiplier"]},
                "units": [analysis["unit"]],
                "constraints": ["quantities must be non-negative"],
                "ambiguities_or_missing_info": [],
                "is_ambiguous": False,
                "is_impossible": False,
                "concise_plan": "Identify base quantity, multiply to calculate the second quantity, and sum both for the total.",
                "steps": [
                    {"step_number": 1, "action": "Multiply base quantity by the stated multiplier.", "operation_hint": "multiply", "inputs": ["base", "multiplier"]},
                    {"step_number": 2, "action": "Add base and derived quantities to obtain the total.", "operation_hint": "add", "inputs": ["base", "derived"]},
                ],
            }

        return {
            "problem_type": kind,
            "extracted_entities": {k: v for k, v in analysis.items() if k != "kind"},
            "units": ["dollars"] if analysis.get("is_currency") else [],
            "constraints": ["use deterministic arithmetic"],
            "ambiguities_or_missing_info": [],
            "is_ambiguous": False,
            "is_impossible": False,
            "concise_plan": f"Extract numerical inputs for {kind} calculation and execute deterministic arithmetic steps.",
            "steps": [
                {"step_number": 1, "action": "Extract numerical values and operation rules.", "operation_hint": "interpret", "inputs": []},
                {"step_number": 2, "action": "Execute deterministic calculation steps.", "operation_hint": kind, "inputs": []},
            ],
        }

    def _mock_execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        question = str(payload.get("question", ""))
        analysis = self._analyze_problem(question)
        kind = analysis["kind"]

        if kind == "ambiguous":
            missing_text = "; ".join(analysis["missing"])
            return {
                "status": "ambiguous",
                "operations": [],
                "result_variable": None,
                "unit": None,
                "answer_template": f"Insufficient information: {missing_text}.",
                "explanation_template": f"Cannot determine a unique answer without guessing missing details ({missing_text}).",
                "error_reason": missing_text,
            }

        if kind.startswith("impossible_"):
            return {
                "status": "impossible",
                "operations": [],
                "result_variable": None,
                "unit": None,
                "answer_template": f"Impossible problem: {analysis['reason']}",
                "explanation_template": analysis["reason"],
                "error_reason": analysis["reason"],
            }

        if kind == "time_difference":
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "time_difference",
                        "args": {
                            "start_time": analysis["start_time"],
                            "end_time": analysis["end_time"],
                            "allow_midnight_crossing": analysis["allow_midnight_crossing"],
                        },
                        "description": f"Calculate duration between {analysis['start_time']} and {analysis['end_time']}",
                        "store_as": "duration",
                    }
                ],
                "result_variable": "duration",
                "unit": "duration",
                "answer_template": "{duration.formatted}",
                "explanation_template": f"From {analysis['start_time']} to {analysis['end_time']} is {{duration.minutes}} minutes ({{duration.formatted}}).",
                "error_reason": None,
            }

        if kind == "add_duration":
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "add_duration",
                        "args": {
                            "start_time": analysis["start_time"],
                            "duration_minutes": analysis["duration_minutes"],
                        },
                        "description": f"Add {analysis['duration_minutes']} minutes to {analysis['start_time']}",
                        "store_as": "end_info",
                    }
                ],
                "result_variable": "end_info",
                "unit": "time",
                "answer_template": "{end_info.end_time}",
                "explanation_template": f"Starting at {analysis['start_time']} and adding {analysis['duration_minutes']} minutes ends at {{end_info.end_time}}.",
                "error_reason": None,
            }

        if kind == "scheduling":
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "check_schedule_availability",
                        "args": {
                            "window_start": analysis["window_start"],
                            "window_end": analysis["window_end"],
                            "busy_intervals": analysis["busy_intervals"],
                            "required_minutes": analysis["required_minutes"],
                        },
                        "description": "Find available schedule slots meeting required duration",
                        "store_as": "sched",
                    }
                ],
                "result_variable": "sched",
                "unit": "availability",
                "answer_template": "{sched.availability_summary}",
                "explanation_template": "{sched.availability_explanation}",
                "error_reason": None,
            }

        if kind == "comparative_sum":
            unit = analysis["unit"]
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "multiply",
                        "args": {"a": analysis["base"], "b": analysis["multiplier"]},
                        "description": "Compute derived quantity",
                        "store_as": "derived",
                    },
                    {
                        "operation": "add",
                        "args": {"a": analysis["base"], "b": "$derived"},
                        "description": "Compute total quantity",
                        "store_as": "total",
                    },
                ],
                "result_variable": "total",
                "unit": unit,
                "answer_template": f"{{total}} {unit}",
                "explanation_template": f"There are {analysis['base']} initial {unit} and {{derived}} additional {unit}, giving a total of {{total}} {unit}.",
                "error_reason": None,
            }

        if kind == "percent_change":
            prefix = "$" if analysis.get("is_currency") else ""
            verb = "increase" if analysis["increase"] else "discount"
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "percentage",
                        "args": {"value": analysis["value"], "percent": analysis["percent"]},
                        "description": "Compute percentage delta",
                        "store_as": "delta",
                    },
                    {
                        "operation": "apply_percentage_change",
                        "args": {"value": analysis["value"], "percent": analysis["percent"], "increase": analysis["increase"]},
                        "description": "Apply percentage change",
                        "store_as": "final_val",
                    },
                ],
                "result_variable": "final_val",
                "unit": "dollars" if analysis.get("is_currency") else None,
                "answer_template": f"{prefix}{{final_val}}",
                "explanation_template": f"A {analysis['percent']}% {verb} on {prefix}{analysis['value']} is {prefix}{{delta}}, resulting in {prefix}{{final_val}}.",
                "error_reason": None,
            }

        if kind == "percentage_of":
            prefix = "$" if analysis.get("is_currency") else ""
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "percentage",
                        "args": {"value": analysis["value"], "percent": analysis["percent"]},
                        "description": f"Compute {analysis['percent']}% of {analysis['value']}",
                        "store_as": "pct_val",
                    }
                ],
                "result_variable": "pct_val",
                "unit": "dollars" if analysis.get("is_currency") else None,
                "answer_template": f"{prefix}{{pct_val}}",
                "explanation_template": f"{analysis['percent']}% of {prefix}{analysis['value']} is {prefix}{{pct_val}}.",
                "error_reason": None,
            }

        if kind == "percent_of":
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "percent_of",
                        "args": {"part": analysis["part"], "whole": analysis["whole"]},
                        "description": "Compute percentage ratio",
                        "store_as": "pct",
                    }
                ],
                "result_variable": "pct",
                "unit": "%",
                "answer_template": "{pct}%",
                "explanation_template": f"{analysis['part']} out of {analysis['whole']} is {{pct}}%.",
                "error_reason": None,
            }

        if kind == "total_cost":
            ops = []
            sub_vars = []
            for idx, (qty, price) in enumerate(analysis["pairs"], start=1):
                var = f"sub_{idx}"
                ops.append(
                    {
                        "operation": "multiply",
                        "args": {"a": qty, "b": price},
                        "description": f"Multiply {qty} by {price}",
                        "store_as": var,
                    }
                )
                sub_vars.append(f"${var}")
            ops.append(
                {
                    "operation": "sum_values",
                    "args": {"values": sub_vars},
                    "description": "Sum all line item costs",
                    "store_as": "total",
                }
            )
            prefix = "$" if analysis.get("is_currency") else ""
            return {
                "status": "solved",
                "operations": ops,
                "result_variable": "total",
                "unit": "dollars" if analysis.get("is_currency") else None,
                "answer_template": f"{prefix}{{total}}",
                "explanation_template": f"Summing the line-item costs yields a total of {prefix}{{total}}.",
                "error_reason": None,
            }

        if kind == "total_cost_plus_fee":
            prefix = "$" if analysis.get("is_currency") else ""
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "multiply",
                        "args": {"a": analysis["qty"], "b": analysis["unit_price"]},
                        "description": "Compute subtotal for items",
                        "store_as": "subtotal",
                    },
                    {
                        "operation": "add",
                        "args": {"a": "$subtotal", "b": analysis["fee"]},
                        "description": "Add fixed fee to subtotal",
                        "store_as": "total",
                    },
                ],
                "result_variable": "total",
                "unit": "dollars" if analysis.get("is_currency") else None,
                "answer_template": f"{prefix}{{total}}",
                "explanation_template": f"The items cost {prefix}{{subtotal}}, plus {prefix}{analysis['fee']}, giving {prefix}{{total}}.",
                "error_reason": None,
            }

        if kind == "multi_step_budget":
            ops = []
            sub_vars = []
            for idx, (qty, price) in enumerate(analysis["pairs"], start=1):
                var = f"item_{idx}"
                ops.append(
                    {
                        "operation": "multiply",
                        "args": {"a": qty, "b": price},
                        "description": f"Cost for item group {idx}",
                        "store_as": var,
                    }
                )
                sub_vars.append(f"${var}")
            ops.append(
                {
                    "operation": "sum_values",
                    "args": {"values": sub_vars},
                    "description": "Total spent",
                    "store_as": "spent",
                }
            )
            ops.append(
                {
                    "operation": "subtract",
                    "args": {"a": analysis["budget"], "b": "$spent", "allow_negative": False},
                    "description": "Remaining budget",
                    "store_as": "remaining",
                }
            )
            prefix = "$" if analysis.get("is_currency") else ""
            return {
                "status": "solved",
                "operations": ops,
                "result_variable": "remaining",
                "unit": "dollars" if analysis.get("is_currency") else None,
                "answer_template": f"{prefix}{{remaining}}",
                "explanation_template": f"Total spent is {prefix}{{spent}}, leaving {prefix}{{remaining}} from {prefix}{analysis['budget']}.",
                "error_reason": None,
            }

        if kind == "multi_step_budget_mixed":
            prefix = "$" if analysis.get("is_currency") else ""
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "multiply",
                        "args": {"a": analysis["qty"], "b": analysis["unit_price"]},
                        "description": "Compute cost of multiple items",
                        "store_as": "items_cost",
                    },
                    {
                        "operation": "add",
                        "args": {"a": analysis["direct_spend"], "b": "$items_cost"},
                        "description": "Compute total spending",
                        "store_as": "total_spent",
                    },
                    {
                        "operation": "subtract",
                        "args": {"a": analysis["budget"], "b": "$total_spent", "allow_negative": False},
                        "description": "Subtract total spending from starting amount",
                        "store_as": "remaining",
                    },
                ],
                "result_variable": "remaining",
                "unit": "dollars" if analysis.get("is_currency") else None,
                "answer_template": f"{prefix}{{remaining}}",
                "explanation_template": f"Total spent is {prefix}{{total_spent}}, leaving {prefix}{{remaining}} from {prefix}{analysis['budget']}.",
                "error_reason": None,
            }

        if kind == "sequential_subtract":
            prefix = "$" if analysis.get("is_currency") else ""
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "sum_values",
                        "args": {"values": analysis["deductions"]},
                        "description": "Sum all deductions",
                        "store_as": "deducted",
                    },
                    {
                        "operation": "subtract",
                        "args": {"a": analysis["start"], "b": "$deducted", "allow_negative": False},
                        "description": "Subtract total deductions",
                        "store_as": "remaining",
                    },
                ],
                "result_variable": "remaining",
                "unit": "dollars" if analysis.get("is_currency") else None,
                "answer_template": f"{prefix}{{remaining}}",
                "explanation_template": f"Subtracting {prefix}{{deducted}} from {prefix}{analysis['start']} leaves {prefix}{{remaining}}.",
                "error_reason": None,
            }

        if kind == "ceiling_division":
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": "safe_eval_arithmetic",
                        "args": {
                            "expression": f"({analysis['total']} + {analysis['capacity']} - 1) // {analysis['capacity']}"
                        },
                        "description": "Compute minimum whole containers needed via ceiling division",
                        "store_as": "containers",
                    }
                ],
                "result_variable": "containers",
                "unit": "units",
                "answer_template": "{containers}",
                "explanation_template": f"To accommodate {analysis['total']} with capacity {analysis['capacity']} each, {{containers}} full units are required.",
                "error_reason": None,
            }

        if kind == "binary":
            op = analysis["op"]
            prefix = "$" if analysis.get("is_currency") else ""
            return {
                "status": "solved",
                "operations": [
                    {
                        "operation": op,
                        "args": {"a": analysis["a"], "b": analysis["b"]},
                        "description": f"Compute {op} of {analysis['a']} and {analysis['b']}",
                        "store_as": "result",
                    }
                ],
                "result_variable": "result",
                "unit": "dollars" if analysis.get("is_currency") else None,
                "answer_template": f"{prefix}{{result}}",
                "explanation_template": f"Applying {op} to {analysis['a']} and {analysis['b']} gives {prefix}{{result}}.",
                "error_reason": None,
            }

        # sum_list fallback
        prefix = "$" if analysis.get("is_currency") else ""
        return {
            "status": "solved",
            "operations": [
                {
                    "operation": "sum_values",
                    "args": {"values": analysis["values"]},
                    "description": "Sum extracted values",
                    "store_as": "total",
                }
            ],
            "result_variable": "total",
            "unit": "dollars" if analysis.get("is_currency") else None,
            "answer_template": f"{prefix}{{total}}",
            "explanation_template": f"The sum of the values is {prefix}{{total}}.",
            "error_reason": None,
        }

    def _mock_verify(self, payload: dict[str, Any]) -> dict[str, Any]:
        question = str(payload.get("question", ""))
        exec_res = payload.get("execution_result", {})
        status = exec_res.get("status")
        proposed = str(exec_res.get("proposed_answer", ""))
        analysis = self._analyze_problem(question)
        kind = analysis["kind"]

        if kind == "ambiguous" and status != "ambiguous":
            return {
                "passed": False,
                "checks": [
                    {
                        "check_name": "Ambiguity and grounding check",
                        "passed": False,
                        "details": "Question lacks required data; Executor must not fabricate an answer.",
                    }
                ],
                "feedback": "Flag the question as ambiguous and identify the missing information.",
            }

        if kind.startswith("impossible_") and status != "impossible":
            return {
                "passed": False,
                "checks": [
                    {
                        "check_name": "Contradiction handling",
                        "passed": False,
                        "details": "Question contains contradictory or impossible constraints that were not flagged.",
                    }
                ],
                "feedback": "Identify and report the contradictory constraints instead of returning a solved answer.",
            }

        if not proposed.strip():
            return {
                "passed": False,
                "checks": [
                    {
                        "check_name": "Semantic and constraint alignment",
                        "passed": False,
                        "details": "Proposed answer is empty.",
                    }
                ],
                "feedback": "Provide a non-empty user-facing answer.",
            }

        return {
            "passed": True,
            "checks": [
                {
                    "check_name": "Semantic and constraint alignment",
                    "passed": True,
                    "details": "Proposed answer and explanation align with the question constraints.",
                }
            ],
            "feedback": "",
        }


class LLMService:
    """Factory and facade for the configured LLM provider."""

    def __init__(
        self,
        settings: Settings,
        provider: BaseLLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider or self._build_provider(settings)

    @staticmethod
    def _build_provider(settings: Settings) -> BaseLLMProvider:
        if settings.llm_provider == "gemini":
            return GeminiProvider(settings)
        if settings.llm_provider == "openai":
            return OpenAIProvider(settings)
        if settings.llm_provider == "mock":
            return MockLLMProvider()
        raise ConfigurationError(f"Unsupported LLM_PROVIDER: {settings.llm_provider!r}")

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        stage: str = "generic",
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Call the configured provider and return a validated JSON dictionary."""
        raw = self.provider.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            stage=stage,
            temperature=temperature,
        )
        return extract_json_object(raw)
