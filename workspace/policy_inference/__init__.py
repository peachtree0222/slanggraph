"""Least-privilege policy inference for slangGraph tools.

The engine infers what authority a tool needs by experiment. It runs the tool
on benign examples, denies one resource operation at a time, and reads the
manifest off the outcomes: an operation whose denial breaks the call is a
`need`, one whose denial only changes the result is a `want`, and one whose
denial changes nothing is left out. The same in-process monitor that performs
the denials then enforces the authorized grant at runtime.

Typical use:

    from policy_inference import Runner, infer, render, monitored_cedar_security

    runner = Runner(case)
    report = infer(case, runner=runner)
    print(render(report))
    security = monitored_cedar_security(
        runner.tool,
        manifest=report.manifest_body(),
        classes=report.classes_text(),
        policy=reviewed_cedar_policy,
        probes=runner.probes,
    )
"""

from .enforcement import (
    ExecutionRecord,
    MonitoredDispatcher,
    MonitorEnforcer,
    execution_records,
    monitored_cedar_security,
)
from .engine import InferenceOptions, InferenceReport, infer
from .environment import (
    CompositeEnvironment,
    DirectoryEnvironment,
    Environment,
    snapshot_rewind,
)
from .flow import FlowDirections, FlowGuard, LabelRule, ResourceLabels
from .model import (
    Example,
    FidelityCase,
    Finding,
    InferredLine,
    Necessity,
    ResourceOp,
)
from .monitor import GrantViolation, Mode, MonitorSession, monitoring
from .probes import (
    ClassSpec,
    FsProbe,
    IpcProbe,
    JsonLineDeviceProbe,
    NetProbe,
    ProbeSet,
    ProcProbe,
    SqliteProbe,
    default_probes,
)
from .report import render, to_json, write_artifacts
from .runner import Runner, ToolCase
from .sandbox import SandboxError, SandboxPolicy
from .session import BoundTool, RoutingExecutor, session_security
from .static_analysis import StaticReport, analyze

__all__ = (
    "BoundTool",
    "ClassSpec",
    "CompositeEnvironment",
    "DirectoryEnvironment",
    "Environment",
    "Example",
    "ExecutionRecord",
    "FidelityCase",
    "Finding",
    "FlowDirections",
    "FlowGuard",
    "FsProbe",
    "GrantViolation",
    "InferenceOptions",
    "InferenceReport",
    "InferredLine",
    "IpcProbe",
    "JsonLineDeviceProbe",
    "LabelRule",
    "Mode",
    "SandboxError",
    "SandboxPolicy",
    "MonitorEnforcer",
    "MonitorSession",
    "MonitoredDispatcher",
    "Necessity",
    "NetProbe",
    "ProbeSet",
    "ProcProbe",
    "ResourceLabels",
    "ResourceOp",
    "RoutingExecutor",
    "Runner",
    "SqliteProbe",
    "StaticReport",
    "ToolCase",
    "analyze",
    "default_probes",
    "execution_records",
    "infer",
    "monitored_cedar_security",
    "monitoring",
    "render",
    "session_security",
    "snapshot_rewind",
    "to_json",
    "write_artifacts",
)
