from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import dspy
from dotenv import load_dotenv

load_dotenv()


class HarborTacticsSignature(dspy.Signature):
    """
    LLM is the tactician of the 4-vessel fleet (vessel_0 cargo,
    vessel_1, vessel_3, vessel_3 escorts) navigating a harbor channel toward goal_x while
    avoiding a big island, channel walls, and moving obstacle (traffic_0).

    Choose tactical directives:
    - formation: "wedge", "line_abreast", or "split"
    - mode: "advance", "split_around_island", or "reform"
    - bypass_sign: 1 to route primarily above/north of an obstacle, -1 for below/south
    - active_vessels: list of currently available fleet vessel names (handles dropouts)
    - notes: short reason for the tactical choice

    Return ONLY valid JSON matching this schema:
    {
      "formation": "wedge",
      "mode": "advance",
      "bypass_sign": 1,
      "active_vessels": ["vessel_0", "vessel_1", "vessel_2", "vessel_3"],
      "notes": "..."
    }
    """

    mission_state: str = dspy.InputField(
        desc="JSON summary of fleet vessel positions, traffic position, island position, and goal_x."
    )
    tactical_plan_json: str = dspy.OutputField(
        desc="Valid JSON object with formation, mode, bypass_sign, active_vessels, and notes."
    )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


class HarborLLMController:
    def __init__(
        self,
        model: str = "gemini/gemini-3.8-flash",
        temperature: float = 0.1,
        timeout: float = 25.0,
        cache_path: str = "llm_tactics_cache.json",
    ):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment or .env")

        self.lm = dspy.LM(
            model=model,
            api_key=api_key,
            temperature=temperature,
            timeout=timeout,
        )
        dspy.configure(lm=self.lm)

        self.predictor = dspy.Predict(HarborTacticsSignature)
        self.cache_path = Path(cache_path)
        self.cache: dict[str, dict[str, Any]] = self._load_cache()
        self.live_calls = 0
        self.cache_hits = 0
        self.fallbacks = 0
        self.last_error = ""
        self.consecutive_errors = 0
        self.skip_live_until_step = -1

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.write_text(json.dumps(self.cache, indent=2), encoding="utf-8")

    @staticmethod
    def _quantize_state(state_payload: dict[str, Any]) -> dict[str, Any]:
        def q_pt(pt):
            return [round(float(pt[0]), 1), round(float(pt[1]), 1)]

        q_vessels = {k: q_pt(v) for k, v in state_payload.get("fleet_positions", {}).items()}
        q_traffic = q_pt(state_payload["traffic_pos"]) if state_payload.get("traffic_pos") is not None else None
        q_island = q_pt(state_payload["island_pos"]) if state_payload.get("island_pos") is not None else None

        return {
            "fleet_positions": q_vessels,
            "traffic_pos": q_traffic,
            "island_pos": q_island,
            "goal_x": round(float(state_payload.get("goal_x", 0.75)), 2),
        }

    def _fallback_tactics(self, state_payload: dict[str, Any]) -> dict[str, Any]:
        active = list(state_payload.get("fleet_positions", {}).keys())
        v0 = state_payload.get("fleet_positions", {}).get("vessel_0")
        island = state_payload.get("island_pos")
        traffic = state_payload.get("traffic_pos")

        bypass_sign = 1
        if traffic is not None and len(traffic) >= 2 and traffic[1] > 0.25:
            bypass_sign = -1

        if v0 is not None and island is not None:
            dx = island[0] - v0[0]
            if -0.15 <= dx <= 0.45:
                return {
                    "formation": "split",
                    "mode": "split_around_island",
                    "bypass_sign": bypass_sign,
                    "active_vessels": active,
                    "notes": "Fallback: split around island",
                }
            if dx < -0.15:
                return {
                    "formation": "wedge",
                    "mode": "reform",
                    "bypass_sign": bypass_sign,
                    "active_vessels": active,
                    "notes": "Fallback: re-form past island",
                }

        return {
            "formation": "wedge",
            "mode": "advance",
            "bypass_sign": bypass_sign,
            "active_vessels": active,
            "notes": "Fallback: advance in wedge",
        }

    def get_tactics(self, state_payload: dict[str, Any], step: int = 0) -> dict[str, Any]:
        quantized = self._quantize_state(state_payload)
        cache_key = hashlib.sha256(json.dumps(quantized, sort_keys=True).encode("utf-8")).hexdigest()

        if cache_key in self.cache:
            self.cache_hits += 1
            return dict(self.cache[cache_key])

        fallback = self._fallback_tactics(state_payload)

        if step < self.skip_live_until_step:
            self.fallbacks += 1
            fallback["notes"] = f"Cooldown fallback until step {self.skip_live_until_step}"
            return fallback

        mission_json = json.dumps(quantized, indent=2)

        try:
            self.live_calls += 1
            pred = self.predictor(mission_state=mission_json)
            parsed = _extract_json_object(pred.tactical_plan_json)

            formation = parsed.get("formation", fallback["formation"])
            if formation not in {"wedge", "line_abreast", "split"}:
                formation = fallback["formation"]

            mode = parsed.get("mode", fallback["mode"])
            if mode not in {"advance", "split_around_island", "reform"}:
                mode = fallback["mode"]

            bypass_sign = 1 if int(parsed.get("bypass_sign", fallback["bypass_sign"])) >= 0 else -1
            active_vessels = parsed.get("active_vessels")
            if not isinstance(active_vessels, list) or not active_vessels:
                active_vessels = fallback["active_vessels"]

            tactics = {
                "formation": formation,
                "mode": mode,
                "bypass_sign": bypass_sign,
                "active_vessels": active_vessels,
                "notes": str(parsed.get("notes", ""))[:120],
            }
            self.consecutive_errors = 0
            self.last_error = ""
            self.cache[cache_key] = tactics
            self._save_cache()
            return dict(tactics)

        except Exception as exc:
            self.fallbacks += 1
            self.consecutive_errors += 1
            self.last_error = str(exc)[:120]
            if self.consecutive_errors >= 2:
                self.skip_live_until_step = step + 100
            fallback["notes"] = f"Fallback due to error: {str(exc)[:90]}"
            return fallback