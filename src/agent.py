"""Gemini-powered request routing for StudyMate AI tools."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from src.llm_client import DEFAULT_MODEL, get_gemini_client
from src.rag_pipeline import answer_question
from src.study_tools import generate_quiz, generate_study_notes, generate_summary


SUPPORTED_INTENTS = {
    "document_question",
    "summary",
    "quiz",
    "study_notes",
}


class AgentRoute(BaseModel):
    """Validated structured decision returned by the Gemini router."""

    intent: Literal[
        "document_question",
        "summary",
        "quiz",
        "study_notes",
    ]
    topic: str = ""
    answer_style: Literal["Simple", "Detailed", "Exam Notes"] = "Simple"
    detail_level: Literal["Short", "Standard", "Detailed"] = "Standard"
    question_count: int = Field(default=5, ge=3, le=10)
    difficulty: Literal["Easy", "Medium", "Hard"] = "Medium"
    question_type: Literal[
        "Multiple Choice",
        "True or False",
        "Short Answer",
        "Mixed",
    ] = "Multiple Choice"
    note_style: Literal[
        "Structured",
        "Revision Sheet",
        "Key Concepts",
        "Question and Answer",
    ] = "Structured"


LOGGER = logging.getLogger(__name__)

DEFAULT_ARGUMENTS: dict[str, Any] = {
    "topic": "",
    "answer_style": "Simple",
    "detail_level": "Standard",
    "question_count": 5,
    "difficulty": "Medium",
    "question_type": "Multiple Choice",
    "note_style": "Structured",
}

class AgentError(Exception):
    """Safe user-facing agent error with optional internal diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "agent",
        code: str = "agent_error",
        intent: str | None = None,
        arguments: dict[str, Any] | None = None,
        exception: Exception | None = None,
        detail: str = "",
    ) -> None:
        super().__init__(message)
        self.safe_message = message
        self.stage = stage
        self.code = code
        self.intent = intent
        self.arguments = arguments or {}
        self.exception_type = type(exception).__name__ if exception else ""
        clean_detail = " ".join((detail or str(exception or "")).split())
        if any(
            secret in clean_detail.lower()
            for secret in ("api_key", "apikey", "bearer ", "prompt:")
        ):
            clean_detail = "Sensitive service detail was removed."
        self.safe_detail = clean_detail[:240]

    def diagnostics(self) -> dict[str, Any]:
        """Return sanitized details for an opt-in developer panel."""
        return {
            "routing_stage": self.stage,
            "chosen_intent": self.intent or "Not selected",
            "extracted_arguments": self.arguments,
            "exception_type": self.exception_type or self.code,
            "safe_detail": self.safe_detail or self.code,
        }


def _extract_json_object(response_text: str) -> dict[str, Any]:
    """Parse one JSON object from a plain or fenced Gemini response."""
    clean_text = response_text.strip()
    if clean_text.startswith("```"):
        lines = clean_text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        clean_text = "\n".join(lines).strip()

    object_start = clean_text.find("{")
    object_end = clean_text.rfind("}")
    if object_start == -1 or object_end <= object_start:
        raise AgentError("Gemini did not return a routing JSON object.")

    try:
        routing_data = json.loads(clean_text[object_start : object_end + 1])
    except json.JSONDecodeError as error:
        raise AgentError("Gemini returned invalid routing JSON.") from error

    if not isinstance(routing_data, dict):
        raise AgentError("The routing response must be a JSON object.")
    return routing_data


def _format_recent_history(conversation_history: list[dict] | None) -> str:
    """Format up to six recent messages to clarify follow-up requests."""
    if not conversation_history:
        return "No recent conversation."

    formatted_messages = []
    for message in conversation_history[-6:]:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).strip().lower()
        content = str(message.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            formatted_messages.append(f"{role.title()}: {content[:600]}")

    return "\n".join(formatted_messages) or "No recent conversation."


def _safe_choice(value: Any, allowed: set[str], default: str) -> str:
    """Return an allowed routing option or its safe default."""
    clean_value = str(value or "").strip()
    return clean_value if clean_value in allowed else default


def _normalize_routing(routing_data: dict[str, Any]) -> dict[str, Any]:
    """Validate Gemini's decision and apply safe argument defaults."""
    intent = str(routing_data.get("intent", "")).strip().lower()
    if intent not in SUPPORTED_INTENTS:
        raise AgentError(
            "StudyMate selected an unsupported study tool.",
            stage="routing",
            code="unsupported_intent",
            intent=intent or None,
            detail=f"Unsupported intent: {intent or 'missing'}",
        )

    raw_question_count = routing_data.get(
        "question_count", DEFAULT_ARGUMENTS["question_count"]
    )
    try:
        question_count = int(raw_question_count)
    except (TypeError, ValueError):
        question_count = DEFAULT_ARGUMENTS["question_count"]
    question_count = max(3, min(10, question_count))

    return {
        "intent": intent,
        "topic": str(routing_data.get("topic", "")).strip(),
        "answer_style": _safe_choice(
            routing_data.get("answer_style"),
            {"Simple", "Detailed", "Exam Notes"},
            "Simple",
        ),
        "detail_level": _safe_choice(
            routing_data.get("detail_level"),
            {"Short", "Standard", "Detailed"},
            "Standard",
        ),
        "question_count": question_count,
        "difficulty": _safe_choice(
            routing_data.get("difficulty"),
            {"Easy", "Medium", "Hard"},
            "Medium",
        ),
        "question_type": _safe_choice(
            routing_data.get("question_type"),
            {"Multiple Choice", "True or False", "Short Answer", "Mixed"},
            "Multiple Choice",
        ),
        "note_style": _safe_choice(
            routing_data.get("note_style"),
            {"Structured", "Revision Sheet", "Key Concepts", "Question and Answer"},
            "Structured",
        ),
    }


def extract_topic(request: str, intent: str) -> str:
    """Remove common command wording to obtain a concise topic."""
    patterns = {
        "study_notes": (
            r"^\s*(?:please\s+)?(?:make|create|give me|prepare)?\s*"
            r"(?:(?:revision|study|exam)\s+)?"
            r"(?:notes?|sheet)\s*(?:about|on|for)?\s*"
        ),
        "summary": (
            r"^\s*(?:please\s+)?(?:give me|make|create)?\s*(?:a\s+)?"
            r"(?:short|standard|detailed)?\s*"
            r"(?:summary\s+(?:of|about)|summari[sz]e|overview\s+(?:of|about)?)\s*"
        ),
        "quiz": (
            r"^\s*(?:please\s+)?(?:create|make|generate)?\s*(?:\d+\s+)?"
            r"(?:easy|medium|hard)?\s*"
            r"(?:multiple[- ]choice questions?|mcqs?|quiz|questions?|"
            r"practice test)\s*(?:about|on|for)?\s*"
        ),
        "document_question": (
            r"^\s*(?:please\s+)?(?:explain|what is|tell me about)\s*"
        ),
    }
    topic = re.sub(patterns[intent], "", request, flags=re.IGNORECASE).strip()
    topic = re.sub(r"\s+(?:simply|in simple terms)[?.!]*$", "", topic, flags=re.I)
    topic = re.sub(r"^(?:the|a|an)\s+", "", topic, flags=re.IGNORECASE)
    return topic.strip(" .?!,:;-")


def _local_routing(request: str) -> dict[str, Any] | None:
    """Return an immediate deterministic route for clear student requests."""
    lowered = request.lower()
    study_note_phrases = (
        "revision notes",
        "study notes",
        "exam notes",
        "revision sheet",
        "study sheet",
        "make notes",
        "create notes",
        "key concepts",
        "question and answer notes",
    )
    summary_phrases = (
        "summarize",
        "summarise",
        "summary",
        "overview",
        "main ideas",
        "key points",
    )
    quiz_phrases = (
        "quiz",
        "mcq",
        "mcqs",
        "multiple-choice questions",
        "multiple choice questions",
        "test me",
        "practice test",
        "create questions",
    )
    question_phrases = ("explain", "what is", "why", "how", "compare")

    if any(phrase in lowered for phrase in study_note_phrases):
        intent = "study_notes"
    elif any(phrase in lowered for phrase in summary_phrases):
        intent = "summary"
    elif any(phrase in lowered for phrase in quiz_phrases):
        intent = "quiz"
    elif any(phrase in lowered for phrase in question_phrases) or request.strip().endswith("?"):
        intent = "document_question"
    else:
        return None

    route = {"intent": intent, **DEFAULT_ARGUMENTS}
    route["topic"] = extract_topic(request, intent)
    if intent == "study_notes" and "revision" in lowered:
        route["note_style"] = "Revision Sheet"
    elif intent == "study_notes" and "key concepts" in lowered:
        route["note_style"] = "Key Concepts"
    if intent == "quiz":
        count_match = re.search(r"\b(\d+)\b", request)
        if count_match:
            route["question_count"] = max(3, min(10, int(count_match.group(1))))
        for difficulty in ("Easy", "Medium", "Hard"):
            if difficulty.lower() in lowered:
                route["difficulty"] = difficulty
                break
        if "mcq" in lowered or "multiple choice" in lowered:
            route["question_type"] = "Multiple Choice"
        elif "true or false" in lowered:
            route["question_type"] = "True or False"
        elif "short answer" in lowered:
            route["question_type"] = "Short Answer"
    if intent == "summary":
        if "short summary" in lowered:
            route["detail_level"] = "Short"
        elif "detailed summary" in lowered:
            route["detail_level"] = "Detailed"
    return route


def _fallback_routing(request: str) -> dict[str, Any]:
    """Use grounded document Q&A when neither local nor Gemini routing works."""
    return {
        "intent": "document_question",
        **DEFAULT_ARGUMENTS,
        "topic": extract_topic(request, "document_question"),
    }


def _tool_failure_message(intent: str) -> str:
    """Name the selected tool without exposing internal data."""
    labels = {
        "document_question": ("a document answer", "answer generation"),
        "summary": ("a summary", "summary generation"),
        "quiz": ("a quiz", "quiz generation"),
        "study_notes": ("study notes", "study-note generation"),
    }
    requested, failed = labels.get(
        intent, ("the selected study tool", "tool execution")
    )
    return f"StudyMate understood that you wanted {requested}, but {failed} failed."


def _classified_service_error(
    error: Exception,
    *,
    stage: str,
    intent: str | None = None,
    arguments: dict[str, Any] | None = None,
) -> AgentError:
    """Classify rate-limit, connection, routing, and tool execution failures."""
    details = []
    current: BaseException | None = error
    while current is not None and len(details) < 4:
        details.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    diagnostic = " | ".join(details)
    lowered = diagnostic.lower()
    common = {
        "stage": stage,
        "intent": intent,
        "arguments": arguments,
        "exception": error,
        "detail": diagnostic,
    }
    if any(marker in lowered for marker in ("429", "rate limit", "resourceexhausted", "quota")):
        return AgentError(
            "Gemini is temporarily rate-limited. Please wait a moment and try again.",
            code="gemini_rate_limit",
            **common,
        )
    if any(
        marker in lowered
        for marker in (
            "connection",
            "connecterror",
            "timeout",
            "timed out",
            "network",
            "dns",
            "unavailable",
        )
    ):
        return AgentError(
            "StudyMate could not connect to Gemini. Check your connection and try again.",
            code="gemini_connection_failure",
            **common,
        )
    return AgentError(
        (
            "StudyMate could not determine the requested study tool."
            if stage == "routing"
            else _tool_failure_message(intent or "")
        ),
        code="routing_api_failure" if stage == "routing" else "selected_tool_failure",
        **common,
    )


def _classify_request(
    request: str,
    conversation_history: list[dict] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stage A: request a schema-constrained routing decision from Gemini."""
    prompt = f"""Classify a student's StudyMate request.

Supported intents:
- document_question: normal questions, explanations, comparisons, follow-ups,
  and requests such as "explain this simply"
- summary: summarize, overview, main ideas, or key points
- quiz: create questions, test me, MCQs, or a practice test
- study_notes: revision notes, exam notes, study sheets, key concepts, or
  question-and-answer notes

Extract a concise topic only when the request clearly provides one. Apply these
defaults when the student does not specify a setting:
- answer_style: Simple
- detail_level: Standard
- question_count: 5
- difficulty: Medium
- question_type: Multiple Choice
- note_style: Structured

Allowed values:
- answer_style: Simple, Detailed, Exam Notes
- detail_level: Short, Standard, Detailed
- difficulty: Easy, Medium, Hard
- question_type: Multiple Choice, True or False, Short Answer, Mixed
- note_style: Structured, Revision Sheet, Key Concepts, Question and Answer

Examples:
"Make revision notes about the bystander effect"
-> {{"intent":"study_notes","topic":"bystander effect","note_style":"Revision Sheet"}}

"Summarize reciprocal altruism"
-> {{"intent":"summary","topic":"reciprocal altruism","detail_level":"Standard"}}

"Create 5 medium MCQs about helping behaviour"
-> {{"intent":"quiz","topic":"helping behaviour","question_count":5,
     "difficulty":"Medium","question_type":"Multiple Choice"}}

"Explain altruism simply"
-> {{"intent":"document_question","topic":"altruism","answer_style":"Simple"}}

Recent conversation is only for understanding follow-up intent:
{_format_recent_history(conversation_history)}

Current student request:
{request}"""

    try:
        response = get_gemini_client().models.generate_content(
            model=DEFAULT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=AgentRoute,
                temperature=0,
            ),
        )
    except Exception as error:
        fallback = _fallback_routing(request)
        LOGGER.debug(
            "Agent routing source=fallback raw=%r parse_exception=%s intent=%s",
            "",
            type(error).__name__,
            fallback["intent"],
        )
        return fallback, {
            "routing_stage": "routing_fallback",
            "routing_method": "fallback",
            "chosen_intent": fallback["intent"],
            "extracted_arguments": {
                key: value for key, value in fallback.items() if key != "intent"
            },
            "exception_type": type(error).__name__,
            "safe_detail": "Gemini routing failed; used deterministic fallback.",
        }

    raw_text = (getattr(response, "text", "") or "").strip()
    try:
        parsed_response = getattr(response, "parsed", None)
        if isinstance(parsed_response, AgentRoute):
            route_model = parsed_response
        elif parsed_response is not None:
            route_model = AgentRoute.model_validate(parsed_response)
        else:
            route_model = AgentRoute.model_validate(json.loads(raw_text))
        normalized = _normalize_routing(route_model.model_dump())
        LOGGER.debug(
            "Agent routing source=gemini raw=%r parse_exception=%s intent=%s",
            raw_text[:1000],
            "",
            normalized["intent"],
        )
    except (AttributeError, json.JSONDecodeError, TypeError, ValueError, ValidationError) as error:
        fallback = _fallback_routing(request)
        LOGGER.debug(
            "Agent routing source=fallback raw=%r parse_exception=%s intent=%s",
            raw_text[:1000],
            type(error).__name__,
            fallback["intent"],
        )
        return fallback, {
            "routing_stage": "routing_fallback",
            "routing_method": "fallback",
            "chosen_intent": fallback["intent"],
            "extracted_arguments": {
                key: value for key, value in fallback.items() if key != "intent"
            },
            "exception_type": type(error).__name__,
            "safe_detail": "Invalid structured route; used deterministic fallback.",
        }

    return normalized, {
        "routing_stage": "routing_complete",
        "routing_method": "gemini",
        "chosen_intent": normalized["intent"],
        "extracted_arguments": {},
        "exception_type": "",
        "safe_detail": "",
    }


def _validate_tool_result(
    result: Any,
    *,
    intent: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Reject empty results and failure dictionaries returned by tools."""
    if not isinstance(result, dict) or not result:
        raise AgentError(
            _tool_failure_message(intent),
            stage="tool_execution",
            code="empty_tool_result",
            intent=intent,
            arguments=arguments,
            detail="The selected tool returned no structured result.",
        )
    tool_error = str(result.get("error", "")).strip()
    required_field = {
        "document_question": "answer",
        "summary": "content",
        "quiz": "questions",
        "study_notes": "content",
    }[intent]
    content = result.get(required_field)
    if tool_error:
        lowered_error = tool_error.lower()
        if any(
            marker in lowered_error
            for marker in (
                "429",
                "rate limit",
                "resourceexhausted",
                "quota",
                "connection",
                "timeout",
                "network",
                "unavailable",
            )
        ):
            raise _classified_service_error(
                RuntimeError(tool_error),
                stage="tool_execution",
                intent=intent,
                arguments=arguments,
            )
    if intent == "document_question" and isinstance(content, str):
        failure_prefixes = (
            "Gemini could not answer the question:",
            "The document search could not be completed:",
            "The question could not be answered safely:",
            "Internal data consistency error:",
        )
        if content.startswith(failure_prefixes):
            raise _classified_service_error(
                RuntimeError(content),
                stage="tool_execution",
                intent=intent,
                arguments=arguments,
            )
    if tool_error or content is None or content == "" or content == []:
        raise AgentError(
            _tool_failure_message(intent),
            stage="tool_execution",
            code="selected_tool_failure" if tool_error else "empty_tool_result",
            intent=intent,
            arguments=arguments,
            detail=tool_error or f"Missing result field: {required_field}",
        )
    return result


def route_student_request(
    request: str,
    document_set_id: str,
    conversation_history: list[dict] | None = None,
) -> dict[str, Any]:
    """Route a student request to one existing grounded StudyMate tool.

    Args:
        request: The student's natural-language request.
        document_set_id: Fingerprint of the active indexed document set.
        conversation_history: Optional recent chat records for follow-up intent.

    Returns:
        The normalized intent, extracted arguments, and selected tool result.

    Raises:
        AgentError: If the request or active document-set ID is missing, or the
            selected tool unexpectedly fails.
    """
    clean_request = str(request or "").strip()
    clean_document_set_id = str(document_set_id or "").strip()
    if not clean_request:
        raise AgentError(
            "Please enter a study request before using the AI Study Agent.",
            stage="validation",
            code="empty_request",
        )
    if not clean_document_set_id:
        raise AgentError(
            "Process study documents before using the AI Study Agent.",
            stage="validation",
            code="missing_document_set_id",
        )

    local_route = _local_routing(clean_request)
    if local_route is not None:
        routing = local_route
        routing_method = "local_rule"
        routing_diagnostics = {
            "routing_stage": "local_routing",
            "routing_method": routing_method,
            "chosen_intent": routing["intent"],
            "extracted_arguments": {
                key: value for key, value in routing.items() if key != "intent"
            },
            "exception_type": "",
            "safe_detail": "A clear local intent rule matched; Gemini routing was skipped.",
        }
        LOGGER.debug(
            "Agent routing source=local_rule raw=%r parse_exception=%s intent=%s",
            "",
            "",
            routing["intent"],
        )
    else:
        routing, routing_diagnostics = _classify_request(
            clean_request, conversation_history
        )
        routing_method = routing_diagnostics["routing_method"]
    # Revalidate and clamp every setting before Stage B begins.
    routing = _normalize_routing(routing)
    intent = routing["intent"]
    arguments = {key: value for key, value in routing.items() if key != "intent"}

    try:
        if intent == "document_question":
            # answer_question names this parameter active_document_set_id.
            result = answer_question(
                question=clean_request,
                conversation_history=conversation_history,
                answer_style=arguments["answer_style"],
                active_document_set_id=clean_document_set_id,
            )
        elif intent == "summary":
            result = generate_summary(
                topic=arguments["topic"],
                detail_level=arguments["detail_level"],
                document_set_id=clean_document_set_id,
            )
        elif intent == "quiz":
            result = generate_quiz(
                topic=arguments["topic"],
                question_count=arguments["question_count"],
                difficulty=arguments["difficulty"],
                question_type=arguments["question_type"],
                document_set_id=clean_document_set_id,
            )
        elif intent == "study_notes":
            result = generate_study_notes(
                topic=arguments["topic"],
                note_style=arguments["note_style"],
                document_set_id=clean_document_set_id,
            )
        else:
            # This is defensive; normalization already rejects unsupported intents.
            raise AgentError(
                "StudyMate selected an unsupported study tool.",
                stage="validation",
                code="unsupported_intent",
                intent=intent,
                arguments=arguments,
            )
    except AgentError:
        raise
    except Exception as error:
        raise _classified_service_error(
            error,
            stage="tool_execution",
            intent=intent,
            arguments=arguments,
        ) from error

    return {
        "intent": intent,
        **arguments,
        "routing_method": routing_method,
        "arguments": arguments,
        "result": _validate_tool_result(
            result,
            intent=intent,
            arguments=arguments,
        ),
        "diagnostics": {
            **routing_diagnostics,
            "chosen_intent": intent,
            "extracted_arguments": arguments,
        },
    }