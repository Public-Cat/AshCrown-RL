"""Asynchronous fleet of headless AshCrown environment processes (one Python process)."""

from __future__ import annotations

import atexit
import logging
import os
import selectors
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..env import AshCrownEnv
from ..protocol import MSG_RESPONSE, GodotError, ProtocolError, ResetResult, StepResult
from ..spaces import Layout

log = logging.getLogger(__name__)
FRAME_SKIP = 4
HASH_EVERY_TICKS = 100_000


@dataclass
class FleetEvent:
    env: int
    kind: str  # reset | step | error | ready
    obs: np.ndarray | None = None
    info: dict[str, Any] = field(default_factory=dict)
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    error: str = ""

    def reset_result(self) -> ResetResult:
        assert self.obs is not None
        return ResetResult(obs=self.obs, info=self.info)

    def step_result(self) -> StepResult:
        assert self.obs is not None
        return StepResult(self.obs, self.reward, self.terminated, self.truncated, self.info)


@dataclass
class _Slot:
    env: AshCrownEnv | None = None
    client: Any = None
    state: str = "idle"  # idle | inflight | launching | closed
    kind: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    sent_at: float = 0.0
    generation: int = 0
    future: Any = None
    retry_at: float = 0.0
    seed: int = 0
    steps: int = 0
    total_return: float = 0.0


class Fleet:
    """Owns N Godot environments and multiplexes their protocol sockets."""

    def __init__(
        self,
        num_envs: int,
        *,
        mode: str = "level",
        character: str = "warrior",
        godot_bin: str | None = None,
        project: str | None = None,
        timeout: float = 60.0,
        startup_timeout: float = 120.0,
        request_timeout: float = 60.0,
        install_signals: bool = True,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.num_envs = int(num_envs)
        self.mode, self.character = str(mode), str(character)
        self.godot_bin, self.project = godot_bin, project
        self.timeout, self.startup_timeout = float(timeout), float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self._closed = False
        self._selector = selectors.DefaultSelector()
        self._slots = [_Slot() for _ in range(self.num_envs)]
        self._workers = min(max(self.num_envs, 1), 32)
        self._executor = ThreadPoolExecutor(max_workers=self._workers)
        self._signal_handlers: dict[int, Any] = {}
        self._errors: list[FleetEvent] = []
        self._install_signals = bool(install_signals)
        self._launch_all()
        if self._install_signals:
            self._setup_signals()
        atexit.register(self.close)

    def _build_env(self, _idx: int) -> AshCrownEnv:
        return AshCrownEnv(
            mode=self.mode, level=1, character=self.character, frame_skip=FRAME_SKIP,
            obs_grid=False, obs_compass=True, hash_every_ticks=HASH_EVERY_TICKS,
            reward_profile="none", godot_bin=self.godot_bin, project=self.project,
            timeout=self.timeout, startup_timeout=self.startup_timeout,
        )

    def _launch_all(self) -> None:
        futures = [self._executor.submit(self._build_env, i) for i in range(self.num_envs)]
        built: list[AshCrownEnv] = []
        try:
            for i, future in enumerate(futures):
                env = future.result()
                built.append(env)
                self._attach_env(i, env)
        except BaseException:
            for env in built:
                self._safe_close(env)
            for future in futures:
                if not future.done():
                    future.cancel()
                elif future.exception() is None:
                    self._safe_close(future.result())
            self._selector.close()
            self._executor.shutdown(wait=False, cancel_futures=True)
            raise

    def _attach_env(self, idx: int, env: AshCrownEnv) -> None:
        slot = self._slots[idx]
        slot.env, slot.client, slot.state = env, env._client, "idle"
        slot.kind, slot.payload = "", {}
        sock = slot.client._socket
        if sock is not None:
            try:
                self._selector.register(sock, selectors.EVENT_READ, data=idx)
            except KeyError:
                pass
        if not hasattr(self, "layout"):
            self.layout: Layout = env.layout
            self.hello = dict(env.hello)
            self.layout_hash = env.layout_hash
            self.obs_len = env.obs_len
            self.protocol = int(env.hello.get("protocol", 0))
            self.obs_schema = str(env.hello.get("obs_schema", ""))

    def _unregister(self, slot: _Slot) -> None:
        sock = slot.client._socket if slot.client is not None else None
        if sock is not None:
            try:
                self._selector.unregister(sock)
            except (KeyError, ValueError):
                pass

    def _schedule_relaunch(self, idx: int, old_env: AshCrownEnv | None) -> None:
        slot = self._slots[idx]
        self._unregister(slot)
        slot.client = slot.env = None
        slot.state, slot.kind, slot.payload = "launching", "", {}
        slot.generation += 1
        gen = slot.generation

        def _close_and_build() -> AshCrownEnv | None:
            if old_env is not None:
                self._safe_close(old_env)
            if self._closed:
                return None
            try:
                env = self._build_env(idx)
            except Exception as exc:
                log.error("fleet env %d relaunch failed: %s", idx, exc)
                return None
            if self._closed or self._slots[idx].generation != gen:
                self._safe_close(env)
                return None
            return env

        try:
            slot.future = self._executor.submit(_close_and_build)
        except RuntimeError:
            slot.future = None

    @staticmethod
    def _safe_close(env: AshCrownEnv | None) -> None:
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                log.debug("closing env failed: %s", exc)

    # -- request API -------------------------------------------------------- #
    def is_idle(self, idx: int) -> bool:
        return not self._closed and self._slots[idx].state == "idle"

    def env_state(self, idx: int) -> str:
        return self._slots[idx].state

    def _reset_payload(self, idx: int, **kw: Any) -> dict[str, Any]:
        slot = self._slots[idx]
        assert slot.client is not None
        hello = slot.client.hello
        pub = hello.get("observation_config") or {}
        payload: dict[str, Any] = {
            "cmd": "reset", "mode": self.mode, "level": int(kw["level"]),
            "character": kw.get("character") or self.character, "frame_skip": FRAME_SKIP,
            "obs_grid": bool(pub.get("obs_grid", False)),
            "obs_grid_radius": int(pub.get("obs_grid_radius", 10)),
            "perception_px": float(pub.get("perception_px", 900.0)),
            "expose_portal": bool(pub.get("expose_portal", True)),
            "obs_blocked": bool(pub.get("obs_blocked", False)),
            "obs_compass": bool(pub.get("obs_compass", True)),
            "enemy_limit": int(kw.get("enemy_limit", -1)),
            "enemy_select": str(kw.get("enemy_select") or "near"),
            "merchant_policy": str(kw.get("merchant_policy") or "none"),
            "reward_profile": "none",
            "reward_overrides": {}, "hash_every_ticks": HASH_EVERY_TICKS,
            "seed": int(kw["seed"]) if kw.get("seed") is not None else -1,
        }
        if kw.get("max_ticks") is not None:
            payload["max_ticks"] = int(kw["max_ticks"])
        return payload

    def reset(self, idx: int, *, seed: int | None = None, level: int = 1,
              character: str | None = None, max_ticks: int | None = None,
              enemy_limit: int = -1, enemy_select: str | None = None,
              merchant_policy: str | None = None) -> None:
        slot = self._require_idle(idx)
        payload = self._reset_payload(
            idx, seed=seed, level=level, character=character, max_ticks=max_ticks,
            enemy_limit=enemy_limit, enemy_select=enemy_select,
            merchant_policy=merchant_policy)
        slot.seed = int(seed) if seed is not None else 0
        slot.steps, slot.total_return = 0, 0.0
        self._send(idx, payload, "reset")

    def step(self, idx: int, move: int, attack: int, interact: int = 0) -> None:
        self._require_idle(idx)
        self._send(idx, {"cmd": "step", "move": int(move), "attack": int(attack),
                         "interact": int(interact)}, "step")

    def _require_idle(self, idx: int) -> _Slot:
        slot = self._slots[idx]
        if self._closed:
            raise RuntimeError("fleet is closed")
        if slot.state != "idle":
            raise RuntimeError(f"env {idx} is {slot.state}, not idle")
        return slot

    def _send(self, idx: int, payload: dict[str, Any], kind: str) -> None:
        slot = self._slots[idx]
        assert slot.client is not None
        try:
            slot.client._send(payload)
        except (ProtocolError, OSError) as exc:
            self._fail_env(idx, f"send failed: {exc}")
            return
        slot.state, slot.kind, slot.payload = "inflight", kind, payload
        slot.sent_at = time.monotonic()

    # -- polling ------------------------------------------------------------ #
    def poll(self, timeout: float = 0.0, grace: float = 0.0) -> list[FleetEvent]:
        if self._closed:
            return []
        events: list[FleetEvent] = list(self._errors)
        self._errors.clear()
        self._check_futures(events)
        for idx in range(self.num_envs):
            self._drain_pending(idx, events)
        now0 = time.monotonic()
        deadline, grace = now0 + max(0.0, float(timeout)), max(0.0, float(grace))
        grace_deadline: float | None = None
        has_launching = any(s.state == "launching" for s in self._slots)
        while True:
            now = time.monotonic()
            if events:
                if grace <= 0.0:
                    break
                if grace_deadline is None:
                    grace_deadline = min(deadline, now + grace)
                if now >= grace_deadline:
                    break
                wait = grace_deadline - now
            else:
                remaining = deadline - now
                if remaining <= 0.0:
                    break
                wait = min(remaining, 0.02) if has_launching else remaining
            if self._selector.get_map():
                ready = self._selector.select(timeout=wait)
            else:
                if wait > 0:
                    time.sleep(wait)
                ready = []
            for key, _ in ready:
                self._on_readable(int(key.data), events)
            self._check_futures(events)
            self._check_timeouts_and_dead(events)
            if events and grace_deadline is None:
                if grace <= 0.0:
                    break
                grace_deadline = min(deadline, time.monotonic() + grace)
            if not ready and time.monotonic() >= deadline:
                break
        for idx in range(self.num_envs):
            self._drain_pending(idx, events)
        self._check_timeouts_and_dead(events)
        if self._errors:
            events.extend(self._errors)
            self._errors.clear()
        return events

    def _drain_pending(self, idx: int, events: list[FleetEvent]) -> None:
        slot = self._slots[idx]
        client = slot.client
        if client is None or slot.state == "launching":
            return
        while client._pending:
            frame = client._pending[0]
            if slot.state != "inflight":
                self._fail_env(idx, "unexpected reply frame without an in-flight request")
                return
            client._pending.pop(0)
            self._handle_frame(idx, frame, events)
            if self._slots[idx].client is not client:
                return

    def _handle_frame(self, idx: int, frame: Any, events: list[FleetEvent]) -> None:
        slot = self._slots[idx]
        client = slot.client
        assert client is not None
        kind = slot.kind
        try:
            if frame.msg_type != MSG_RESPONSE:
                raise ProtocolError(f"expected a response frame, got type {frame.msg_type}")
            body = frame.payload
            if body.get("ok") is not True:
                raise GodotError(str(body.get("code", "UNKNOWN")), str(body.get("message", "")))
            if body.get("cmd") != kind:
                raise ProtocolError(f"expected a {kind!r} response, got {body.get('cmd')!r}")
            client._check_observation(frame)
        except (ProtocolError, GodotError) as exc:
            self._fail_env(idx, f"bad reply: {exc}")
            return
        env = slot.env
        if env is None:
            self._fail_env(idx, "env disappeared")
            return
        info = env._enrich(dict(body.get("info", {})))
        obs = frame.binary
        slot.state, slot.kind, slot.payload = "idle", "", {}
        if kind == "reset":
            slot.seed = int(info.get("seed", slot.seed) or slot.seed)
            slot.steps, slot.total_return = 0, 0.0
            info.update(episode_seed=slot.seed, episode_steps=0, episode_return=0.0)
            events.append(FleetEvent(idx, "reset", obs=obs, info=info))
            return
        reward, terminated = float(body["reward"]), bool(body.get("terminated", False))
        truncated = bool(body.get("truncated", False))
        slot.steps += 1
        slot.total_return += reward
        info.update(episode_seed=slot.seed, episode_steps=slot.steps,
                    episode_return=slot.total_return)
        events.append(FleetEvent(idx, "step", obs=obs, info=info, reward=reward,
                                 terminated=terminated, truncated=truncated))

    def _on_readable(self, idx: int, events: list[FleetEvent]) -> None:
        slot = self._slots[idx]
        client = slot.client
        if client is None or client._socket is None or slot.state == "launching":
            return
        try:
            chunk = client._socket.recv(65536)
        except (BlockingIOError, InterruptedError):
            return
        except OSError as exc:
            self._fail_env(idx, f"receive failed: {exc}")
            return
        if not chunk:
            self._fail_env(idx, "engine closed the connection")
            return
        try:
            frames = client._decoder.feed(chunk)
        except ProtocolError as exc:
            self._fail_env(idx, f"frame decode failed: {exc}")
            return
        client._pending.extend(frames)
        self._drain_pending(idx, events)

    def _check_futures(self, events: list[FleetEvent]) -> None:
        now = time.monotonic()
        for idx, slot in enumerate(self._slots):
            if slot.state != "launching":
                continue
            if slot.future is not None and slot.future.done():
                future, slot.future = slot.future, None
                try:
                    env = future.result()
                except Exception as exc:
                    log.error("fleet env %d relaunch error: %s", idx, exc)
                    env = None
                if env is None:
                    slot.retry_at = now + 1.0
                    continue
                if self._closed:
                    self._safe_close(env)
                    slot.state = "closed"
                    continue
                self._attach_env(idx, env)
                events.append(FleetEvent(idx, "ready"))
            elif slot.future is None and now >= slot.retry_at:
                self._schedule_relaunch(idx, None)

    def _check_timeouts_and_dead(self, events: list[FleetEvent]) -> None:
        del events
        now = time.monotonic()
        for idx, slot in enumerate(self._slots):
            if slot.state in ("launching", "closed"):
                continue
            proc = slot.env.process if slot.env is not None else None
            if proc is not None and proc.returncode is not None:
                self._fail_env(idx, f"engine exited with code {proc.returncode}")
            elif slot.state == "inflight" and now - slot.sent_at > self.request_timeout:
                self._fail_env(idx, f"request timed out after {self.request_timeout:.1f}s")

    def _fail_env(self, idx: int, reason: str) -> None:
        slot = self._slots[idx]
        if self._closed or slot.state in ("launching", "closed"):
            return
        log.warning("fleet env %d failed (%s); relaunching", idx, reason)
        old_env, kind = slot.env, slot.kind
        slot.kind, slot.payload, slot.state = "", {}, "launching"
        self._schedule_relaunch(idx, old_env)
        self._errors.append(FleetEvent(idx, "error", error=reason, info={"inflight_kind": kind}))

    # -- shutdown ----------------------------------------------------------- #
    def _setup_signals(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._signal_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle_signal)

    def _handle_signal(self, signum: int, frame: Any) -> None:
        prev = self._signal_handlers.get(signum, signal.SIG_DFL)
        self.close()
        try:
            signal.signal(signum, prev)
        except (ValueError, OSError):
            prev = signal.SIG_DFL
        if callable(prev):
            prev(signum, frame)
            return
        if prev == signal.SIG_IGN:
            return
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        os.kill(os.getpid(), signum)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        if self._install_signals:
            for sig, prev in self._signal_handlers.items():
                try:
                    if signal.getsignal(sig) == self._handle_signal:
                        signal.signal(sig, prev)
                except (ValueError, OSError):
                    pass
            self._signal_handlers.clear()
        try:
            self._selector.close()
        except Exception:
            pass
        envs: list[AshCrownEnv] = []
        futures: list[Any] = []
        for slot in self._slots:
            self._unregister(slot)
            if slot.env is not None:
                envs.append(slot.env)
                slot.env = None
            slot.client = None
            if slot.future is not None:
                futures.append(slot.future)
            slot.future = None
        for future in futures:
            if not future.done():
                future.cancel()
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
        for future in futures:
            if not future.cancelled():
                try:
                    result = future.result()
                except Exception:
                    result = None
                if result is not None:
                    envs.append(result)
        if envs:
            workers = min(max(len(envs), 1), 32)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(self._safe_close, envs))
        for slot in self._slots:
            slot.state = "closed"
        self._errors.clear()

    def __enter__(self) -> Fleet:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = ["FRAME_SKIP", "HASH_EVERY_TICKS", "Fleet", "FleetEvent"]
