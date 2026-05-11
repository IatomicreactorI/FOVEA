"""Judge agent that fuses results from multiple analysts into a verdict"""
import math
from typing import Dict, Any, List
from graph.constants import AgentKey
from graph.schema import Verdict, GraphState, JudgeLLMOutput
from llm.inference import call_llm
from llm.prompt import JUDGE_PROMPT, JUDGE_VISUAL_PROMPT
from util.logger import logger
from util.frame_sampling import sample_frames_for_llm


def clamp(value: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(max_val, value))


def decide_dynamic(
    analysis_results: Dict[str, Dict[str, Any]],
    cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Three-stage decision cascade (paper Section 4):
      Stage 1: Strong-Evidence Override
      Stage 2: Confidence-Filtered Majority Vote
      Stage 3: Disagreement-Penalized Weighted Fusion
    """
    tau_ovr = cfg.get("tau_ovr", 0.85)
    gamma_ovr = cfg.get("gamma_ovr", 0.6)
    gamma = cfg.get("gamma", 0.6)
    lambda_penalty = cfg.get("lambda_penalty", 0.15)

    agent_data = []
    for agent_name, result in analysis_results.items():
        if not isinstance(result, dict):
            continue
        score = result.get("score_fake")
        conf = result.get("confidence")
        if score is None or conf is None:
            continue
        agent_data.append({
            "name": agent_name,
            "score": clamp(float(score), 0.0, 1.0),
            "conf": clamp(float(conf), 0.0, 1.0),
            "evidence": result.get("evidence", []),
        })

    if not agent_data:
        logger.warning("[judge] No valid analysis results, returning uncertain")
        return {
            "label": "uncertain",
            "score_fake": 0.5,
            "confidence": 0.0,
            "rationale": "No valid analysis results available"
        }

    # ================================================================
    # Stage 1: Strong-Evidence Override
    # IF any analyst has s_a >= tau_ovr AND c_a >= gamma_ovr → FAKE
    # ================================================================
    for agent in agent_data:
        if agent["score"] >= tau_ovr and agent["conf"] >= gamma_ovr:
            logger.info(
                f"[judge] STRONG OVERRIDE triggered by {agent['name']}: "
                f"score={agent['score']:.3f}, conf={agent['conf']:.3f}"
            )
            return {
                "label": "fake",
                "score_fake": agent["score"],
                "confidence": agent["conf"],
                "rationale": (
                    f"Strong evidence override: {agent['name']} "
                    f"(score={agent['score']:.3f}, conf={agent['conf']:.3f})"
                )
            }

    # ================================================================
    # Stage 2: Confidence-Filtered Majority Vote
    # Filter to A' = {a | c_a >= gamma}, each votes y_a = 1[s_a >= 0.5]
    # Need >=2 agreeing AND strict majority
    # ================================================================
    confident_agents = [a for a in agent_data if a["conf"] >= gamma]

    if len(confident_agents) >= 2:
        fake_voters = [a for a in confident_agents if a["score"] >= 0.5]
        real_voters = [a for a in confident_agents if a["score"] < 0.5]
        fake_count = len(fake_voters)
        real_count = len(real_voters)

        if fake_count >= 2 and fake_count > real_count:
            avg_score = sum(a["score"] for a in fake_voters) / fake_count
            avg_conf = sum(a["conf"] for a in fake_voters) / fake_count
            logger.info(
                f"[judge] MAJORITY VOTE: fake ({fake_count}/{len(confident_agents)}), "
                f"score={avg_score:.3f}, conf={avg_conf:.3f}"
            )
            return {
                "label": "fake",
                "score_fake": avg_score,
                "confidence": avg_conf,
                "rationale": (
                    f"Majority vote: {fake_count}/{len(confident_agents)} "
                    f"confident analysts vote fake"
                )
            }

        if real_count >= 2 and real_count > fake_count:
            avg_score = sum(a["score"] for a in real_voters) / real_count
            avg_conf = sum(a["conf"] for a in real_voters) / real_count
            logger.info(
                f"[judge] MAJORITY VOTE: real ({real_count}/{len(confident_agents)}), "
                f"score={avg_score:.3f}, conf={avg_conf:.3f}"
            )
            return {
                "label": "real",
                "score_fake": avg_score,
                "confidence": avg_conf,
                "rationale": (
                    f"Majority vote: {real_count}/{len(confident_agents)} "
                    f"confident analysts vote real"
                )
            }

    # ================================================================
    # Stage 3: Disagreement-Penalized Weighted Fusion
    # Use confident set A' if non-empty, else fall back to full A
    # ================================================================
    pool = confident_agents if confident_agents else agent_data

    total_conf = sum(a["conf"] for a in pool)
    if total_conf == 0:
        logger.info("[judge] FUSION: all confidences zero, defaulting to real")
        return {
            "label": "real",
            "score_fake": 0.0,
            "confidence": 0.0,
            "rationale": "All analyst confidences are zero, defaulting to real"
        }

    # Confidence-weighted average score
    s_w = sum(a["conf"] * a["score"] for a in pool) / total_conf

    # Weighted standard deviation (disagreement)
    sigma_w = math.sqrt(
        sum(a["conf"] * (a["score"] - s_w) ** 2 for a in pool) / total_conf
    )

    # Penalize score by disagreement
    s_final = clamp(s_w - lambda_penalty * sigma_w, 0.0, 1.0)

    # Final confidence
    c_bar = sum(a["conf"] for a in pool) / len(pool)
    c_final = clamp(c_bar * (1.0 - sigma_w), 0.0, 1.0)

    if s_final >= 0.5:
        label = "fake"
    else:
        label = "real"

    per_agent_str = ", ".join(
        f"{a['name']}(s={a['score']:.3f},c={a['conf']:.3f})" for a in pool
    )
    logger.info(
        f"[judge] FUSION: s_w={s_w:.3f}, sigma={sigma_w:.3f}, "
        f"s_final={s_final:.3f}, c_final={c_final:.3f}, label={label}, "
        f"per_agent=[{per_agent_str}]"
    )

    return {
        "label": label,
        "score_fake": s_final,
        "confidence": c_final,
        "rationale": (
            f"Weighted fusion: s_w={s_w:.3f}, sigma={sigma_w:.3f}, "
            f"s_final={s_final:.3f}, c_final={c_final:.3f}"
        )
    }


def _should_trigger_visual_review(
    results: Dict[str, Any],
    judge_cfg: Dict[str, Any] = None
) -> bool:
    """Trigger visual review when agents conflict but no strong override fired."""
    high_th = 0.75
    low_th = 0.25
    min_conf = 0.6
    override_s = 0.85
    if judge_cfg:
        override_s = judge_cfg.get("tau_ovr", 0.85)

    high = 0
    low = 0
    for result in results.values():
        if getattr(result, "status", None) != "ok":
            continue
        score = getattr(result, "score_fake", None)
        conf = getattr(result, "confidence", None)
        if score is None or conf is None:
            continue
        if conf < min_conf:
            continue
        if score >= high_th and score < override_s:
            high += 1
        elif score <= low_th:
            low += 1

    return high >= 1 and low >= 1


def _run_visual_review(
    case,
    results: Dict[str, Any],
    artifacts: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any] | None:
    """Advisory visual review — returns a recommendation, does NOT override."""
    frame_inputs = None
    if artifacts is not None:
        frame_inputs = artifacts.get("frame_inputs")
    if not frame_inputs:
        logger.warning(
            f"[judge] Visual review requested for {case.case_id} but no frame_inputs available"
        )
        return None

    all_valid_frames = [f for f in frame_inputs if f is not None]
    if not all_valid_frames:
        return None

    llm_conf = config.get("llm", {})
    max_images = int(llm_conf.get("max_images") or 40)
    sampled_frames = sample_frames_for_llm(all_valid_frames, max_images)

    analysis_parts: List[str] = []
    for agent_key, result in results.items():
        if getattr(result, "status", None) != "ok":
            continue
        score = getattr(result, "score_fake", None)
        conf = getattr(result, "confidence", None)
        if score is None or conf is None:
            continue
        reasoning = getattr(result, "reasoning", "") or ""
        if len(reasoning) > 400:
            reasoning = reasoning[:400] + "..."
        part = (
            f"- {agent_key}: score_fake={score:.3f}, "
            f"confidence={conf:.3f}, reasoning={reasoning}"
        )
        analysis_parts.append(part)

    if not analysis_parts:
        return None

    analysis_results_str = "\n".join(analysis_parts)
    prompt = JUDGE_VISUAL_PROMPT.format(analysis_results=analysis_results_str)

    try:
        llm_response = call_llm(
            prompt=prompt,
            config=config["llm"],
            pydantic_model=JudgeLLMOutput,
            images=sampled_frames,
        )
    except Exception as error:  # noqa: BLE001
        logger.error(f"[judge] Visual review LLM call failed for {case.case_id}: {error}")
        return None

    if (llm_response is None
            or llm_response.score_fake is None
            or llm_response.confidence is None
            or not llm_response.label):
        return None

    label = llm_response.label
    if label not in ("real", "fake"):
        return None

    logger.info(
        f"[judge] VISUAL REVIEW (advisory): label={label}, "
        f"score={llm_response.score_fake:.3f}, conf={llm_response.confidence:.3f}"
    )

    return {
        "label": label,
        "score_fake": float(llm_response.score_fake),
        "confidence": float(llm_response.confidence),
        "rationale": llm_response.rationale,
    }


def _run_direct_visual_judge(
    case,
    artifacts: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any] | None:
    """Direct visual judge path when no analyst results are available."""
    frame_inputs = None
    if artifacts is not None:
        frame_inputs = artifacts.get("frame_inputs")
    if not frame_inputs:
        return None

    all_valid_frames = [f for f in frame_inputs if f is not None]
    if not all_valid_frames:
        return None

    llm_conf = config.get("llm", {})
    max_images = int(llm_conf.get("max_images") or 40)
    sampled_frames = sample_frames_for_llm(all_valid_frames, max_images)

    prompt = JUDGE_VISUAL_PROMPT.format(
        analysis_results=(
            "No analyst results are available for this case. "
            "You must judge directly from the provided video frames only."
        ),
    )

    try:
        llm_response = call_llm(
            prompt=prompt,
            config=config["llm"],
            pydantic_model=JudgeLLMOutput,
            images=sampled_frames,
        )
    except Exception as error:  # noqa: BLE001
        logger.error(f"[judge] Direct visual judge failed for {case.case_id}: {error}")
        return None

    if (llm_response is None
            or llm_response.score_fake is None
            or llm_response.confidence is None
            or not llm_response.label):
        return None

    label = llm_response.label
    if label not in ("real", "fake"):
        return None

    logger.info(
        f"[judge] DIRECT VISUAL JUDGE: label={label}, "
        f"score={llm_response.score_fake:.3f}, conf={llm_response.confidence:.3f}"
    )

    return {
        "label": label,
        "score_fake": float(llm_response.score_fake),
        "confidence": float(llm_response.confidence),
        "rationale": llm_response.rationale,
    }


def judge_agent(state: GraphState) -> GraphState:
    """Judge agent that fuses results from multiple analysts into a verdict"""
    agent_name = AgentKey.JUDGE
    case = state["case"]
    results = state["results"]
    config = state["config"]
    artifacts = state.get("artifacts")

    logger.log_agent_status(agent_name, case.case_id, "Fusing analyst results")

    judge_cfg = config.get("judge_dynamic", {})
    use_dynamic = judge_cfg.get("enabled", False)

    if not results:
        logger.info(f"[judge] No analyst results for {case.case_id}; using direct visual judge")
        direct_visual_decision = _run_direct_visual_judge(case, artifacts, config)
        if direct_visual_decision is not None:
            verdict = Verdict(
                label=direct_visual_decision["label"],
                score_fake=direct_visual_decision["score_fake"],
                confidence=direct_visual_decision["confidence"],
                rationale=direct_visual_decision["rationale"],
                evidence=[],
            )
        else:
            verdict = Verdict(
                label="uncertain",
                score_fake=0.5,
                confidence=0.0,
                rationale="No analyst results available and direct visual judge failed",
                evidence=[],
            )
    elif use_dynamic:
        analysis_results = {}
        for agent_key, result in results.items():
            if result.status == "ok" and result.score_fake is not None:
                analysis_results[agent_key] = {
                    "score_fake": result.score_fake,
                    "confidence": result.confidence,
                    "evidence": result.evidence,
                }

        decision = decide_dynamic(analysis_results, judge_cfg)

        # Visual review is advisory only — log it but do NOT override the cascade
        if _should_trigger_visual_review(results, judge_cfg):
            logger.info(
                f"[judge] Visual review triggered for {case.case_id} "
                f"(dynamic decision: label={decision['label']}, "
                f"S={decision['score_fake']:.3f})"
            )
            visual_decision = _run_visual_review(
                case=case, results=results, artifacts=artifacts, config=config,
            )
            if visual_decision is not None:
                logger.info(
                    f"[judge] Visual review advisory: {visual_decision['label']} "
                    f"(score={visual_decision['score_fake']:.3f}). "
                    f"Deterministic cascade result preserved: {decision['label']}"
                )

        all_evidence = []
        for result in results.values():
            all_evidence.extend(result.evidence)

        verdict = Verdict(
            label=decision["label"],
            score_fake=decision["score_fake"],
            confidence=decision["confidence"],
            rationale=decision["rationale"],
            evidence=all_evidence,
        )
    else:
        analysis_results_parts = []
        for agent_key, result in results.items():
            if result.status == "ok" and result.score_fake is not None:
                evidence_types = [ev.type for ev in result.evidence]
                parts = (
                    f"- {agent_key}: score_fake={result.score_fake:.3f}, "
                    f"confidence={result.confidence:.3f}, "
                    f"evidence_types={evidence_types}"
                )
                analysis_results_parts.append(parts)

        analysis_results_str = (
            "\n".join(analysis_results_parts)
            if analysis_results_parts
            else "No valid analysis results"
        )

        policy = config.get("decision_policy", {})
        threshold_fake = policy.get("threshold_fake", 0.7)
        threshold_real = policy.get("threshold_real", 0.3)

        prompt = JUDGE_PROMPT.format(
            analysis_results=analysis_results_str,
            threshold_fake=threshold_fake,
            threshold_real=threshold_real
        )

        llm_response = call_llm(
            prompt=prompt,
            config=config["llm"],
            pydantic_model=JudgeLLMOutput,
            images=None
        )

        all_evidence = []
        for result in results.values():
            all_evidence.extend(result.evidence)

        verdict = Verdict(
            label=llm_response.label,
            score_fake=llm_response.score_fake,
            confidence=llm_response.confidence,
            rationale=llm_response.rationale,
            evidence=all_evidence
        )

    logger.info(
        f"Verdict for {case.case_id}: {verdict.label} "
        f"(score_fake={verdict.score_fake:.3f}, "
        f"confidence={verdict.confidence:.3f})"
    )
    logger.log_agent_status(agent_name, case.case_id, "completed")

    return {"verdict": verdict}
