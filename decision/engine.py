# decision/engine.py
import math
import time
from decision.hysteresis import Hysteresis
from decision.adaptive_threshold import AdaptiveThreshold
from decision.scaling_log import log_scaling_event
import logging
logger = logging.getLogger(__name__)

def _finite(value) -> bool:
    """True for a real, finite number (bools and None are not readings)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class DecisionEngine:
    def __init__(self, config=None, actuator=None, config_path=None):
        # --- Accept either a dict OR a path (backward compat) ---
        if config is None and config_path is not None:
            import yaml
            with open(config_path) as f:
                config = yaml.safe_load(f) or {}
        if config is None:
            config = {}

        # --- Flatten nested scaling_rules so both config styles work ---
        flat = dict(config)
        flat.update(config.get("scaling_rules", {}))
        self.cfg = flat

        # --- Auto-construct actuator unless one was passed in ---
        # This is what the existing test fixture relies on
        # (engine.actuator.client.containers.list.return_value = [...])
        self.actuator = actuator
        if self.actuator is None:
            try:
                from actuator.docker_scaler import DockerActuator
                self.actuator = DockerActuator(self.cfg)
            except Exception:
                # Docker SDK missing / daemon down → engine still works,
                # just no real side effects. Tests that mock docker.from_env
                # will succeed here.
                self.actuator = None

        self.hysteresis = Hysteresis(
            cooldown_seconds=self.cfg.get("cooldown_seconds", 180)
        )
        self._validate_config()
        self.thresholds = AdaptiveThreshold(
            window_size=self.cfg.get("adaptive_window", 30),
            k=self.cfg.get("adaptive_k", 1.5),
            min_samples=self.cfg.get("adaptive_min_samples", 10),
            static_upper=self.cfg.get("cpu_upper_threshold", 75.0),
            static_lower=self.cfg.get("cpu_lower_threshold", 30.0),
            # Every adaptive limit is explicit config (audit M1: these used to be
            # hardcoded 60/90/15/45, so config.yaml's cpu_upper_threshold: 75
            # silently became 60 after 10 polls with nothing saying so).
            floor_upper=self.cfg.get("adaptive_floor_upper", 60.0),
            ceil_upper=self.cfg.get("adaptive_ceil_upper", 90.0),
            floor_lower=self.cfg.get("adaptive_floor_lower"),
            ceil_lower=self.cfg.get("adaptive_ceil_lower", 45.0),
            min_band=self.cfg.get("adaptive_min_band", 10.0),
        )
        # Effective thresholds of the most recent evaluate() call -- read by
        # main.py so the dashboard plots the values actually used (M2).
        self.last_thresholds = self.thresholds.describe()

    # ---------------------------------------------------------------- config
    def _validate_config(self) -> None:
        """Fail loudly on a config that cannot produce a sane decision."""
        errors = []
        upper = self.cfg.get("cpu_upper_threshold", 75.0)
        lower = self.cfg.get("cpu_lower_threshold", 30.0)
        try:
            upper, lower = float(upper), float(lower)
        except (TypeError, ValueError):
            errors.append("cpu_upper_threshold / cpu_lower_threshold must be numbers")
        else:
            if not (0.0 <= lower < upper <= 100.0):
                errors.append(
                    "need 0 <= cpu_lower_threshold < cpu_upper_threshold <= 100 "
                    f"(got {lower} / {upper})"
                )
        cooldown = self.cfg.get("cooldown_seconds", 180)
        try:
            if float(cooldown) < 0:
                errors.append("cooldown_seconds must be >= 0")
        except (TypeError, ValueError):
            errors.append("cooldown_seconds must be a number")
        min_c = self.cfg.get("min_containers", 1)
        max_c = self.cfg.get("max_containers", 10)
        try:
            if not (0 <= int(min_c) <= int(max_c)):
                errors.append(
                    f"need 0 <= min_containers <= max_containers (got {min_c} / {max_c})"
                )
        except (TypeError, ValueError):
            errors.append("min_containers / max_containers must be integers")
        if errors:
            raise ValueError(f"Invalid scaling config ({self.cfg.get('_source', 'config')}): "
                             + "; ".join(errors))

    # ---------------------------------------------------------------- evaluate
    def evaluate(self, predicted_cpu, upper_bound=None, anomaly_flag=False, current_cpu=None):
        """
         Returns one of "scale_up" | "scale_down" | "hold"  (locked 3-value contract).

            Why a non-scaling decision was made is exposed via `self.last_reason`,
            one of:
        "in_band"       — CPU inside the adaptive band
        "invalid_forecast" — predicted_cpu missing or not finite (NaN/inf):
                          never acted on, the band is not updated
        "scale_down_guard_no_reading" — scale-down requested, a guard is set,
                          and current_cpu was passed but is not a number
        "scale_down_guard" — the forecast says scale down, but the CURRENT
                          reading is still above scale_down_max_current_cpu
                          (only when current_cpu is passed and the key is set)
        "cooldown"      — still inside the hysteresis window
        "anomaly_interval" — anomaly detected, but the last scale_up of ANY
                          reason is younger than anomaly_min_interval_seconds
        "max_reached"   — scale_up requested, but actuator at max replicas
            "min_reached"   — scale_down requested, but actuator at min replicas
            "<reason>_no_actuator" — actuator unavailable (Docker down / not wired)
             "<reason>_error"       — SDK call raised
          "anomaly" | "upper_bound_risk" | "cpu_high" | "current_cpu_high" | "cpu_low"  — on success
        ("current_cpu_high": the reactive floor, scale_up_on_current_cpu)

        Ordering (and why the cooldown gate sits where it does):
          1. anomaly                — genuine emergencies bypass the risk branch
              and the cooldown, but NOT anomaly_min_interval_seconds: that
              spacing is measured from the last successful scale_up of ANY
              reason, so one sustained spike adds at most one container per
              interval instead of one per poll (the 3-in-70s storm).
          2. cooldown               — gates upper_bound_risk too. The upper bound
              is a *statistical* risk signal, not a measured emergency; without
              this gate a decaying spike re-fires scale_up on every poll because
              the bound lags the mean downward (observed as the scale-up storm
              followed by scale_down/cooldown oscillation). One scale_up per
              cooldown window is the correct response to one spike.
          3. upper_bound_risk       — preemptive scale-up, cooldown-free only
          4. cpu_high               — measured mean above the upper threshold
          5. cpu_low                — mean below the lower threshold
          6. in_band                — nothing to do
         """
        self.last_reason = "in_band"

        # Recovery fix R2: a missing or non-finite forecast is never acted on.
        # It used to reach the comparisons below: NaN compares False with
        # everything (silent hold), +inf scaled up, -inf scaled down, and None
        # raised TypeError inside the control loop. The adaptive band is not
        # updated with it either.
        if not _finite(predicted_cpu):
            self.last_reason = "invalid_forecast"
            self.last_thresholds = {
                "upper": None, "lower": None, "anomaly_flag": bool(anomaly_flag),
                "current_cpu": float(current_cpu) if _finite(current_cpu) else None,
                "upper_bound": None, "predicted_cpu": None,
            }
            return "hold"
        predicted_cpu = float(predicted_cpu)
        if upper_bound is not None and not _finite(upper_bound):
            upper_bound = None                      # an unusable bound is ignored
        # A reading that was passed but is not a number (NaN/inf) means the
        # current load is UNKNOWN: scaling down is then refused below.
        reading_invalid = current_cpu is not None and not _finite(current_cpu)
        if reading_invalid:
            current_cpu = None

        self.thresholds.update(predicted_cpu)
        upper_thresh, lower_thresh = self.thresholds.get_thresholds()
        self.last_thresholds = self.thresholds.describe()
        self.last_thresholds.update({
            "anomaly_flag": bool(anomaly_flag),
            "current_cpu": None if current_cpu is None else float(current_cpu),
            "upper_bound": None if upper_bound is None else float(upper_bound),
        })

    # 1. Anomaly bypasses the risk branch and the cooldown -- but not the
    #    scale-up spacing: an emergency that lasts 4 minutes must not add a
    #    container every 30 s. Unset/0 disables the spacing check.
        if anomaly_flag and self.cfg.get("use_anomaly_bypass", True):
            min_interval = self.cfg.get("anomaly_min_interval_seconds", 0) or 0
            if not self.hysteresis.scale_up_interval_elapsed(min_interval):
                self.last_reason = "anomaly_interval"
                return "hold"
            return self._do(
                "scale_up",
                predicted_cpu,
                upper_bound,
                reason="anomaly",
                upper_thresh=upper_thresh,
            )

    # 2. Cooldown gates EVERY remaining branch (risk, high, low)
        if self.hysteresis.is_cooling_down():
            self.last_reason = "cooldown"
            return "hold"

    # 3. Risk-aware scale-up (mean safe, upper bound risky)
        if (upper_bound is not None and self.cfg.get("use_upper_bound_risk", True)
                and upper_bound > upper_thresh):
            return self._do(
                "scale_up",
                predicted_cpu,
                upper_bound,
                reason="upper_bound_risk",
                upper_thresh=upper_thresh,
            )

    # 4. Mean above upper bound
        if predicted_cpu > upper_thresh:
            return self._do(
                "scale_up",
                predicted_cpu,
                upper_bound,
                reason="cpu_high",
                upper_thresh=upper_thresh,
            )

    # 4b. Reactive floor: CPU is ALREADY above the threshold, whatever the
    #     forecast says, so scaling up is never later than a reactive scaler
    #     (a forecaster that misses a spike shape it was not trained on would
    #     otherwise leave the spike unhandled). Off unless set.
        if (self.cfg.get("scale_up_on_current_cpu", False) and current_cpu is not None
                and current_cpu > upper_thresh):
            return self._do(
                "scale_up",
                predicted_cpu,
                upper_bound,
                reason="current_cpu_high",
                upper_thresh=upper_thresh,
            )

    # 5. Mean below lower bound -- unless CPU is still high right now: a
    #    forecaster that sees a spike's end coming would otherwise remove
    #    capacity while the spike is still running.
        if predicted_cpu < lower_thresh:
            guard = self.cfg.get("scale_down_max_current_cpu")
            if guard is not None and current_cpu is not None and current_cpu > guard:
                self.last_reason = "scale_down_guard"
                return "hold"
            if guard is not None and reading_invalid:
                self.last_reason = "scale_down_guard_no_reading"
                return "hold"
            return self._do(
                "scale_down",
                predicted_cpu,
                upper_bound,
                reason="cpu_low",
                lower_thresh=lower_thresh,
         )

    # 6. Inside band
        return "hold"


    def _do(self, action, predicted_cpu, upper_bound, reason, **extra):
        """
         Execute one actuator action. Log + arm cooldown ONLY on actual success.
         Returns "scale_up"/"scale_down" on real scaling, "hold" otherwise.
        """
        if self.actuator is None:
            self.last_reason = f"{reason}_no_actuator"
            return "hold"

        try:
            if action == "scale_up":
                ok = self.actuator.scale_up()
            elif action == "scale_down":
                ok = self.actuator.scale_down()
            else:
                ok = False
        except Exception:
            logger.exception("Actuator %s raised — treating as hold", action)
            self.last_reason = f"{reason}_error"
            return "hold"

        if not ok:
            # Recovery fix R3: a Docker failure that the actuator reports by
            # returning False (create/remove failed, last_error set) is an
            # error, not the capacity guard. Only a False WITHOUT an error is
            # max_reached / min_reached.
            error = getattr(self.actuator, "last_error", None)
            if isinstance(error, str) and error:      # a real message, not a mock attribute
                self.last_reason = f"{reason}_error"
            else:
                self.last_reason = (
                    "max_reached" if action == "scale_up" else "min_reached"
                )
            return "hold"

    # -------- success path only --------
        self.hysteresis.record_action(action)
        self.last_reason = reason

        log_scaling_event({
            "action": action,
            "timestamp": time.time(),
            "predicted_cpu": predicted_cpu,
            "upper_bound": upper_bound,
            "reason": reason,
            "expires_after_steps": (
                self.cfg.get("cooldown_seconds", 180)
                // self.cfg.get("tick_seconds", 3)
            ),
            **extra,
        })

        return action