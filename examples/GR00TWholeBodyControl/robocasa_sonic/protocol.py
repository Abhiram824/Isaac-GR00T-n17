"""Hand a band-supported SONIC robot safely to a VLA policy.

Startup is the normal SONIC ``k -> i -> p`` workflow. Each transition is
acknowledged in C++ debug state and the DDS command stream before the startup
band is released.
"""

from dataclasses import dataclass
import time

import numpy as np

from gear_sonic.utils.data_collection.zmq_state_subscriber import ZMQStateSubscriber
from gear_sonic.utils.inference.initial_poses import LATENT_INITIAL_MOTION_TOKEN


@dataclass(frozen=True)
class ProtocolConfig:
    control_timestep: float
    timeout_sec: float = 30.0
    init_ramp_sec: float = 3.5
    initial_pose_hold_sec: float = 1.0
    policy_hold_sec: float = 2.0
    policy_min_command_hz: float = 20.0
    policy_max_command_gap_sec: float = 0.1
    initial_pose_repeat_sec: float = 1.25
    state_host: str = "localhost"
    state_port: int = 5557
    state_topic: str = "g1_debug"


@dataclass
class BridgeStep:
    action: np.ndarray | None
    gains: dict | None
    fresh_body_command: bool


@dataclass
class Engagement:
    action: np.ndarray
    gains: dict
    metrics: dict


class ProtocolError(RuntimeError):
    def __init__(self, reason: str, metrics: dict):
        super().__init__(reason)
        self.reason = reason
        self.metrics = dict(metrics)


def _state_index(message) -> int | None:
    if not message or "index" not in message:
        return None
    return int(np.asarray(message["index"]).reshape(-1)[0])


def _motion_token(message) -> np.ndarray | None:
    if not message or "token_state" not in message:
        return None
    token = np.asarray(message["token_state"], dtype=np.float32).reshape(-1)
    return token if token.size else None


def _tokens_equal(left, right) -> bool:
    if left is None or right is None:
        return False
    left = np.asarray(left, dtype=np.float32).reshape(-1)
    right = np.asarray(right, dtype=np.float32).reshape(-1)
    return left.shape == right.shape and np.array_equal(left, right)


def _is_new_state(index, baseline) -> bool:
    return index is not None and (baseline is None or index > baseline)


def _is_fresh_command(step: BridgeStep) -> bool:
    return step.fresh_body_command and step.action is not None and step.gains is not None


def valid_body_targets(action) -> bool:
    if action is None:
        return False
    targets = np.asarray(action, dtype=np.float32).reshape(-1)[:29]
    return targets.size == 29 and np.all(np.isfinite(targets)) and np.linalg.norm(targets) > 0.5


class _CommandAck:
    """Require several fresh DDS commands spanning a hold interval."""

    def __init__(self, hold_sec, min_count=5, max_gap_sec=None, validate_body=False):
        self.hold_sec = hold_sec
        self.min_count = min_count
        self.max_gap_sec = max_gap_sec
        self.validate_body = validate_body
        self.started = None
        self.last = None
        self.count = 0

    def observe(self, step, now):
        if not _is_fresh_command(step):
            if self.last is not None and self.max_gap_sec is not None and now - self.last > self.max_gap_sec:
                self.started = self.last = None
                self.count = 0
            return False
        if self.validate_body and not valid_body_targets(step.action):
            self.started = self.last = None
            self.count = 0
            return False
        if self.last is None or (self.max_gap_sec is not None and now - self.last > self.max_gap_sec):
            self.started = now
            self.count = 0
        self.last = now
        self.count += 1
        return self.count >= self.min_count and now - self.started >= self.hold_sec


class _ProtocolMonitor:
    """Read C++ debug states without blocking."""

    def __init__(self, config):
        self.debug_state = ZMQStateSubscriber(
            config.state_host, config.state_port, config.state_topic
        )
        self.last_debug_index = None

    def poll_state(self):
        state = self.debug_state.get_msg()
        index = _state_index(state)
        if index is not None:
            self.last_debug_index = index
        return state

    def drain_states(self):
        while self.poll_state() is not None:
            pass
        return self.last_debug_index

    def close(self):
        self.debug_state.close()


class SonicVLAProtocol:
    """Run the SONIC startup handshake while continuing to step MuJoCo."""

    def __init__(
        self,
        config,
        keyboard,
        step,
        reset_body_command,
        release_band,
        monitor=None,
    ):
        self.config = config
        self.keyboard = keyboard
        self.step = step
        self.reset_body_command = reset_body_command
        self.release_band = release_band
        self.monitor = monitor or _ProtocolMonitor(config)
        self.metrics = {"protocol": "sonic_policy_command_ack_v1"}
        self._next_tick = time.perf_counter()

    def engage(self) -> Engagement:
        started = time.perf_counter()
        self._wait_for_default_stand()
        self._enter_planner_control()
        self._establish_standing_token()
        policy_step = self._start_policy()

        self.release_band()
        self.metrics["band_released"] = True

        self.metrics.update(engage_sec=time.perf_counter() - started, phase="engaged")
        return Engagement(np.asarray(policy_step.action).copy(), policy_step.gains, dict(self.metrics))

    def close(self):
        self.monitor.close()

    def _wait_for_default_stand(self):
        """Wait for C++'s default-standing LowCmd ramp before pressing any key."""
        self.metrics["phase"] = "controller_init"
        self.reset_body_command()
        started = time.perf_counter()
        commands = _CommandAck(self.config.init_ramp_sec)

        while time.perf_counter() - started < self.config.timeout_sec:
            step = self._tick()
            now = time.perf_counter()
            if commands.observe(step, now):
                self.metrics["controller_init_sec"] = now - started
                print("[sonic-eval] C++ default-standing ramp complete", flush=True)
                return
        self._fail("controller_init_timeout")

    def _enter_planner_control(self):
        """Press k, then require a new C++ state and a newer DDS command."""
        self.metrics["phase"] = "planner_control"
        baseline = self.monitor.drain_states()
        self.reset_body_command()
        self._send_key("k")
        self.metrics["cpp_start_sent"] = True
        started = time.perf_counter()
        control_state = None

        while time.perf_counter() - started < self.config.timeout_sec:
            step = self._tick()
            index = _state_index(self.monitor.poll_state())
            if control_state is None and _is_new_state(index, baseline):
                control_state = index
                self.reset_body_command()
                continue
            if control_state is not None and _is_fresh_command(step):
                self.metrics.update(
                    planner_state_index=control_state,
                    planner_control_sec=time.perf_counter() - started,
                )
                print("[sonic-eval] C++ CONTROL acknowledged in PLANNER mode", flush=True)
                return
        self._fail("planner_control_timeout")

    def _establish_standing_token(self):
        """Repeat i until C++ uses the standing token for sustained LowCmd."""
        self.metrics["phase"] = "initial_pose"
        baseline = self.monitor.drain_states()
        self.reset_body_command()
        started = time.perf_counter()
        next_send = 0.0
        sends = 0
        token_state = command_state = None
        commands = _CommandAck(self.config.initial_pose_hold_sec)

        while time.perf_counter() - started < self.config.timeout_sec:
            now = time.perf_counter()
            if token_state is None and now >= next_send:
                self._send_key("i")
                sends += 1
                self.metrics["initial_pose_key_sends"] = sends
                next_send = now + self.config.initial_pose_repeat_sec

            step = self._tick()
            state = self.monitor.poll_state()
            index = _state_index(state)
            if token_state is None:
                if _is_new_state(index, baseline) and _tokens_equal(
                    _motion_token(state), LATENT_INITIAL_MOTION_TOKEN
                ):
                    token_state = index
                continue
            if command_state is None and index is not None and index > token_state:
                command_state = index
                self.reset_body_command()
                continue

            if command_state is not None:
                now = time.perf_counter()
                if commands.observe(step, now):
                    self.metrics.update(
                        initial_token_state_index=token_state,
                        initial_command_state_index=command_state,
                        initial_pose_sec=now - started,
                    )
                    print("[sonic-eval] standing token is controlling the body", flush=True)
                    return step
        self._fail("initial_pose_ack_timeout")

    def _start_policy(self):
        """Resume VLA and hold the band until its commands reach MuJoCo."""
        self.metrics["phase"] = "policy_start"
        baseline = self.monitor.drain_states()
        self.reset_body_command()
        self._send_key("p")
        self.metrics["policy_resume_sent"] = True
        started = time.perf_counter()
        policy_state = None
        commands = _CommandAck(
            self.config.policy_hold_sec,
            min_count=int(self.config.policy_hold_sec * self.config.policy_min_command_hz),
            max_gap_sec=self.config.policy_max_command_gap_sec,
            validate_body=True,
        )

        while time.perf_counter() - started < self.config.timeout_sec:
            step = self._tick()
            now = time.perf_counter()
            state = self.monitor.poll_state()
            index = _state_index(state)
            if policy_state is None:
                token = _motion_token(state)
                if (
                    _is_new_state(index, baseline)
                    and token is not None
                    and not _tokens_equal(token, LATENT_INITIAL_MOTION_TOKEN)
                ):
                    policy_state = index
                    self.reset_body_command()
                continue

            if commands.observe(step, now):
                self.metrics.update(
                    policy_token_state_index=policy_state,
                    policy_command_sec=now - started,
                    policy_command_count=commands.count,
                )
                print("[sonic-eval] policy commands are controlling the body", flush=True)
                return step
        self._fail("policy_command_ack_timeout")

    def _tick(self) -> BridgeStep:
        try:
            result = self.step()
        except Exception as error:
            self._fail(f"protocol_simulator_step:{error}")
        self._next_tick += self.config.control_timestep
        sleep_sec = self._next_tick - time.perf_counter()
        if sleep_sec > 0:
            time.sleep(sleep_sec)
        return result

    def _send_key(self, key: str):
        self.keyboard.send(key)
        print(f"[sonic-eval] sent SONIC protocol key: {key}", flush=True)

    def _fail(self, reason: str):
        self.metrics["failed_phase"] = self.metrics.get("phase")
        raise ProtocolError(reason, self.metrics)
