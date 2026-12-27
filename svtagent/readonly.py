"""Continuous tool loop for a host-provided versioned read plan."""

from typing import Protocol


class Host(Protocol):
    def load(self) -> dict: ...
    def commit(self, state: dict, event: str, **changes) -> None: ...
    def invoke(self, state: dict) -> dict: ...
    def collect(self, state: dict) -> dict | None: ...
    def validate(self, state: dict) -> bool: ...


async def stages(phase, handlers, result=None):
    """Both adapters acknowledge a transition only after completing its work."""
    edges = {
        "ready": ("ready", "model"),
        "model": ("ready", "batch", "finalize"),
        "batch": ("batch", "ready"),
        "finalize": ("ready",),
    }
    while phase != "stopped":
        if phase not in edges:
            raise ValueError("unsupported checkpoint")
        outcome = await handlers[phase]()
        if not isinstance(outcome, str):
            return outcome
        target = outcome
        if target != "stopped" and target not in edges[phase]:
            raise ValueError("illegal transition")
        phase = target
    return result


def drive(host: Host):
    state = host.load()

    async def advance():
        nonlocal state
        phase = state["phase"]
        plan = state["plan"]
        index = plan["steps"].index(state["step_id"])
        if phase == "ready":
            if any("error" in fact for fact in state["facts"]):
                host.commit(state, "TaskFinished", status="failed")
            elif state["facts"] and index < len(plan["steps"]) - 1:
                goal = plan["steps"][index + 1]
                if state["mode"] == "auto" and state["proposal"] != goal:
                    raise ValueError("missing goal proposal")
                host.commit(state, "StepAdvanced", step_id=goal)
            elif state["rounds"] >= state["limit"]:
                host.commit(state, "TaskFinished", status="failed")
            else:
                frame = {k: state[k] for k in ("mode", "facts", "repair", "input")}
                frame["step"] = state["step_id"]
                frame["steps"] = plan["steps"]
                host.commit(state, "CheckpointCommitted", phase="model", frame=frame)
        elif phase == "model":
            response = host.invoke(state)
            changes = {"rounds": state["rounds"] + 1, "frame": None}
            if "calls" in response:
                calls = response["calls"]
                if (
                    index == len(plan["steps"]) - 1
                    or len(calls) != plan["width"]
                    or len({c["call_id"] for c in calls}) != plan["width"]
                    or any(
                        c["ordinal"] != i or c["slot"] != plan["read"]
                        for i, c in enumerate(calls)
                    )
                ):
                    raise ValueError("invalid read batch")
                host.commit(
                    state,
                    "ResponseSelected",
                    phase="batch",
                    calls=calls,
                    proposal=response.get("proposal"),
                    **changes,
                )
            else:
                host.commit(
                    state,
                    "ResponseSelected",
                    phase="finalize",
                    candidate=response,
                    **changes,
                )
        elif phase == "batch":
            if len(state["reports"]) != len(state["calls"]):
                if directive := host.collect(state):
                    return directive
            else:
                facts = [state["reports"][c["call_id"]] for c in state["calls"]]
                host.commit(state, "ActionMerged", facts=facts, phase="ready")
        elif phase == "finalize":
            if host.validate(state):
                host.commit(state, "TaskFinished", status="succeeded")
            elif state["rounds"] < state["limit"]:
                host.commit(state, "OutputRejected", phase="ready", repair=True)
            else:
                host.commit(state, "TaskFinished", status="failed")
        state = host.load()
        return state["result"] if state["phase"] == "stopped" else state["phase"]

    # The embedded adapter is entirely synchronous, including inside an event loop.
    handlers = dict.fromkeys(("model", "batch", "finalize", "ready"), advance)
    job = stages(state["phase"], handlers, state.get("result"))
    try:
        job.send(None)
    except StopIteration as done:
        return done.value
    finally:
        job.close()
    raise RuntimeError("unexpected asynchronous host")


class ExecutionState:
    """Decode a committed position using a scoped, digest-checking resolver."""

    @staticmethod
    def restore(core, owner, history, resolve):
        if core["format"] != "svtagent.state/1" or core["compaction_ref"] is not None:
            raise ValueError("unsupported checkpoint")
        work = resolve(core["working_ref"])
        if (
            work["owner"] != owner
            or work["history"] != history
            or len(history) != core["history_revision"]
            or work["header"] != {k: v for k, v in core.items() if k != "working_ref"}
        ):
            raise ValueError("checkpoint mismatch")
        state = {k: resolve(ref) for k, ref in work["fields"].items()}
        if resolve(core["position_ref"]) != [owner, state["step_id"]]:
            raise ValueError("wrong position")
        for key in ("model_ref", "frame_ref", "final_ref"):
            if core[key] is not None:
                resolve(core[key])
        if core["batch"]:
            calls = resolve(core["batch"]["decision_ref"])
            if calls != state["calls"]:
                raise ValueError("wrong decision")
            for item in core["batch"]["items"]:
                resolve(item["input_ref"])
                if item["result_ref"]:
                    resolve(item["result_ref"])
        return dict(
            state,
            seq=core["revision"],
            history=len(history),
            phase=core["phase"],
            rounds=core["turn"],
            limit=core["turn_limit"],
        )
