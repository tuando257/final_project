"""Self-contained methodology classification wrapper."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict

try:
    from ..config import Settings, get_settings
except ImportError:
    from config import Settings, get_settings  # type: ignore

logger = logging.getLogger(__name__)


class MethodologyServiceUnavailable(RuntimeError):
    """Raised when methodology classification cannot be performed."""


class MethodologyClassifier:
    """Minimal runtime classifier leveraging an LLM provider (OpenAI or Anthropic)."""

    METHOD_LABELS = [
        "theoretical_analysis_and_design",
        "experimental_evaluation_and_benchmarking",
        "systems_prototyping_and_measurement",
        "human_centered_studies",
        "data_collection_and_simulation",
        "literature_review_and_synthesis",
    ]

    LABEL_TO_READABLE = {
        "theoretical_analysis_and_design": "Theoretical Analysis & Algorithm Design",
        "experimental_evaluation_and_benchmarking": "Experimental Evaluation & Benchmarking",
        "systems_prototyping_and_measurement": "Systems Prototyping & Measurement",
        "human_centered_studies": "Human-Centered Studies",
        "data_collection_and_simulation": "Data Collection & Simulation",
        "literature_review_and_synthesis": "Literature Review & Synthesis",
    }

    def __init__(self, provider: str = "openai", model: str | None = None):
        self.provider = provider.lower()
        self.model = model
        self.client = None

        if self.provider == "openai":
            self._init_openai()
        elif self.provider == "anthropic":
            self._init_anthropic()
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    # ------------------------------------------------------------------
    # Provider initialisation
    # ------------------------------------------------------------------
    def _init_openai(self) -> None:
        try:
            import openai
        except ImportError as exc:
            raise MethodologyServiceUnavailable("openai package not installed") from exc

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise MethodologyServiceUnavailable("OPENAI_API_KEY not configured")

        self.client = openai.OpenAI(api_key=api_key)
        self.model = self.model or "gpt-5"
        logger.info("Methodology classifier initialised with OpenAI model %s", self.model)

    def _init_anthropic(self) -> None:
        try:
            import boto3
        except ImportError as exc:
            raise MethodologyServiceUnavailable("boto3 package not installed") from exc

        region = os.getenv("AWS_REGION", "us-west-2")
        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model = self.model or "us.anthropic.claude-sonnet-4-20250514-v1:0"
        logger.info("Methodology classifier initialised with Anthropic model %s", self.model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def classify_methodology(self, abstract: str, title: str) -> Dict[str, object]:
        prompt = self._build_prompt(title=title, abstract=abstract)

        if self.provider == "openai":
            result = self._call_openai(prompt)
        elif self.provider == "anthropic":
            result = self._call_anthropic(prompt)
        else:  # pragma: no cover - guarded above
            raise MethodologyServiceUnavailable("Unsupported provider")

        result["provider"] = self.provider
        result["model"] = self.model
        return result

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------
    def _build_prompt(self, title: str, abstract: str) -> str:
        lines = []
        for label in self.METHOD_LABELS:
            readable = self.LABEL_TO_READABLE[label]
            lines.append(f"- {label}: {readable}")
        catalogue = "\n".join(lines)

        prompt = f"""You are an expert computer science researcher tasked with classifying research methodologies based on paper abstracts.

METHODOLOGY CATEGORIES:
{catalogue}

PAPER TO ANALYSE:
Title: {title or 'Untitled'}
Abstract: {abstract}

STEP 1 - INITIAL ANALYSIS:
Summarise the research approach, validation strategy, and contributions.

STEP 2 - REFLECTION:
Reason about which methodology best matches the paper and cite supporting evidence.

STEP 3 - FINAL CLASSIFICATION:
Provide JSON with fields step1_analysis, step2_reflection, and step3_classification containing primary_methodology (choose ONE label), confidence (0-100), justification.
"""
        return prompt

    # ------------------------------------------------------------------
    # Provider integrations
    # ------------------------------------------------------------------
    def _call_openai(self, prompt: str) -> Dict[str, object]:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert CS researcher specialising in methodology classification.",
                    },
                    {"role": "user", "content": prompt},
                ],
                #temperature=0.3,
                #max_tokens=1500,
            )
        except Exception as exc:  # pragma: no cover - network interaction
            raise MethodologyServiceUnavailable(str(exc)) from exc

        content = response.choices[0].message.content.strip()
        return self._extract_json(content)

    def _call_anthropic(self, prompt: str) -> Dict[str, object]:
        payload = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1500,
            "temperature": 0.3,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "You are an expert CS researcher specialising in methodology classification.",
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "model": self.model,
        }

        try:
            raw = self.client.invoke_model(body=json.dumps(payload))
            answer = raw.get("body", b"")
            content = answer.read().decode("utf-8") if hasattr(answer, "read") else answer
        except Exception as exc:  # pragma: no cover - network interaction
            raise MethodologyServiceUnavailable(str(exc)) from exc

        return self._extract_json(content)

    # ------------------------------------------------------------------
    # JSON handling
    # ------------------------------------------------------------------
    def _extract_json(self, content: str) -> Dict[str, object]:
        start = content.find("{")
        end = content.rfind("}") + 1
        if start == -1 or end <= start:
            raise MethodologyServiceUnavailable("Model response did not contain JSON")

        candidate = content[start:end]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise MethodologyServiceUnavailable(f"Failed to parse model response: {exc}") from exc


@dataclass
class MethodologyService:
    settings: Settings
    _classifier: MethodologyClassifier | None = None
    _error: str | None = None

    def __post_init__(self) -> None:
        try:
            self._classifier = MethodologyClassifier(
                provider=self.settings.methodology_provider,
                model=self.settings.methodology_model,
            )
        except Exception as exc:
            self._classifier = None
            self._error = str(exc)
            logger.warning("Methodology classifier disabled: %s", exc)

    def classify(self, title: str, abstract: str) -> Dict[str, object]:
        if self._classifier is None:
            raise MethodologyServiceUnavailable(self._error or "Methodology classifier not available")

        result = self._classifier.classify_methodology(abstract=abstract, title=title)
        step3 = result.get("step3_classification", {})
        category = step3.get("primary_methodology", "unknown")
        confidence = float(step3.get("confidence", 0.0))
        justification = step3.get("justification", "No justification provided")
        analysis_steps = {
            "step1_analysis": result.get("step1_analysis", ""),
            "step2_reflection": result.get("step2_reflection", ""),
        }

        return {
            "category": category,
            "confidence": confidence,
            "justification": justification,
            "analysis_steps": analysis_steps,
            "provider": result.get("provider"),
            "model": result.get("model"),
        }


@lru_cache()
def get_methodology_service() -> MethodologyService:
    return MethodologyService(get_settings())


__all__ = ["MethodologyService", "MethodologyServiceUnavailable", "get_methodology_service"]
