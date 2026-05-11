"""Human eyes agent: 4-dimension early-exit screening"""
from typing import Dict, Any, List
from pydantic import BaseModel, Field
from graph.constants import AgentKey
from graph.schema import VideoCase, Verdict, EvidenceItem
from llm.inference import call_llm
from llm.prompt import HUMAN_EYES_PROMPT
from util.logger import logger


EARLY_EXIT_SCORE_THRESHOLD = 0.8
EARLY_EXIT_CONFIDENCE_THRESHOLD = 0.8


class HumanEyesDimension(BaseModel):
    """Single dimension assessment."""
    score: float = Field(
        description="Fake-evidence score for this dimension (0.0-1.0)",
        ge=0.0, le=1.0,
    )
    confidence: float = Field(
        description="Confidence in this dimension's assessment (0.0-1.0)",
        ge=0.0, le=1.0,
    )
    rationale: str = Field(
        description="One-sentence explanation of findings for this dimension",
    )


class HumanEyesOutput(BaseModel):
    """4-dimension early-exit screening output."""
    spatial: HumanEyesDimension = Field(
        description="Spatial artifacts: anatomical collapse, edge melting, boundary halos, compositing defects"
    )
    watermark: HumanEyesDimension = Field(
        description="Watermark presence: AI generator/editor tool marks (Runway, Pika, Sora, Kling, etc.)"
    )
    physics: HumanEyesDimension = Field(
        description="Physics anomalies: impossible trajectories, gravity violations, object interpenetration (live-action context only)"
    )
    style: HumanEyesDimension = Field(
        description="Style incoherence: AI-characteristic rendering, unnatural texture uniformity, frequency-domain anomalies"
    )


DIMENSION_NAMES = ["spatial", "watermark", "physics", "style"]


def human_eyes_agent(
    case: VideoCase, artifacts: Dict[str, Any], config: Dict[str, Any]
) -> tuple[Verdict, Dict[str, Any]]:
    """Analyze 3 key frames across 4 dimensions; early-exit if any dimension is conclusive.

    Returns:
        (verdict, observations) where observations is a per-dimension dict
        {dim_name: {"score": float, "confidence": float, "rationale": str}}
        used downstream by the Planner and sub-skill routers.
    """
    logger.log_agent_status(AgentKey.HUMAN_EYES, case.case_id, "Human eyes check started")

    frame_inputs = artifacts.get("frame_inputs", [])
    if not frame_inputs:
        logger.warning(f"No frames available for {case.case_id}, skipping human eyes check")
        return Verdict(label="uncertain", score_fake=None, confidence=0.0,
                       rationale="No frames available for analysis", evidence=[]), {}

    key_frames = []
    key_frames.append(frame_inputs[0])
    if len(frame_inputs) > 1:
        key_frames.append(frame_inputs[len(frame_inputs) // 2])
    if len(frame_inputs) > 2:
        key_frames.append(frame_inputs[-1])
    key_frames = [f for f in key_frames if f is not None]

    if not key_frames:
        logger.warning(f"No valid frames available for {case.case_id}, skipping human eyes check")
        return Verdict(label="uncertain", score_fake=None, confidence=0.0,
                       rationale="No valid frames available for analysis", evidence=[]), {}

    prompt = HUMAN_EYES_PROMPT.format(case_id=case.case_id)
    llm_response = call_llm(prompt, config["llm"], HumanEyesOutput, images=key_frames)

    evidence = []
    observations: Dict[str, Any] = {}
    triggered_dim = None

    for dim_name in DIMENSION_NAMES:
        dim: HumanEyesDimension = getattr(llm_response, dim_name)
        observations[dim_name] = {
            "score": dim.score,
            "confidence": dim.confidence,
            "rationale": dim.rationale,
        }
        evidence.append(EvidenceItem(
            agent=AgentKey.HUMAN_EYES,
            type=f"human_eyes_{dim_name}",
            detail=dim.rationale,
            score=dim.score,
        ))
        if (triggered_dim is None
                and dim.score >= EARLY_EXIT_SCORE_THRESHOLD
                and dim.confidence >= EARLY_EXIT_CONFIDENCE_THRESHOLD):
            triggered_dim = dim_name

    if triggered_dim is not None:
        dim = getattr(llm_response, triggered_dim)
        rationale = (
            f"Human eyes early-exit on dimension '{triggered_dim}': "
            f"score={dim.score:.2f}, confidence={dim.confidence:.2f}. {dim.rationale}"
        )
        logger.info(
            f"Human eyes detected fake for {case.case_id} via {triggered_dim} "
            f"(score={dim.score:.2f}, conf={dim.confidence:.2f}): {dim.rationale}"
        )
        verdict = Verdict(
            label="fake",
            score_fake=dim.score,
            confidence=dim.confidence,
            rationale=rationale,
            evidence=evidence,
        )
    else:
        rationale = "Human eyes check passed: no dimension triggered early-exit"
        logger.info(f"Human eyes check passed for {case.case_id}")
        verdict = Verdict(
            label="real",
            score_fake=0.0,
            confidence=max(
                getattr(llm_response, d).confidence for d in DIMENSION_NAMES
            ),
            rationale=rationale,
            evidence=evidence,
        )

    logger.log_agent_status(AgentKey.HUMAN_EYES, case.case_id, "completed")
    return verdict, observations
