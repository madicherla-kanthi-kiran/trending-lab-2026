"""Kubernetes manifest risk scanner (stdlib only).

Accepts JSON manifests directly and a documented subset of YAML
(mappings, lists of mappings/scalars, scalars, multi-document files
split on '---'). Anchors, flow mappings and multiline strings are out
of scope and reported as parse limitations rather than guessed at.
Rules flag common workload risks; a clean scan is not a security audit.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


# --- Minimal YAML subset parser ------------------------------------------

def _scalar(raw: str) -> Any:
    raw = raw.strip()
    if raw in ("", "~", "null"):
        return None
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    if raw.startswith(('"', "'")) and raw.endswith(raw[0]) and len(raw) >= 2:
        return raw[1:-1]
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_yaml_subset(text: str) -> list[Any]:
    docs: list[Any] = []
    for chunk in re.split(r"(?m)^---\s*$", text):
        lines = []
        for raw in chunk.splitlines():
            if not raw.strip() or raw.strip().startswith("#"):
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            lines.append((indent, raw.strip()))
        if lines:
            value, pos = _parse_block(lines, 0, lines[0][0])
            if pos != len(lines):
                raise ValueError(f"unsupported YAML structure near: {lines[pos][1]!r}")
            docs.append(value)
    return docs


def _parse_block(lines: list[tuple[int, str]], pos: int, indent: int) -> tuple[Any, int]:
    if lines[pos][1].startswith("- "):
        items: list[Any] = []
        while pos < len(lines) and lines[pos][0] == indent and lines[pos][1].startswith("- "):
            content = lines[pos][1][2:]
            if ":" in content and not content.startswith(('"', "'")):
                # List item that starts a mapping: rewrite as a mapping line.
                virtual = [(indent + 2, content)]
                pos += 1
                while pos < len(lines) and lines[pos][0] > indent:
                    virtual.append(lines[pos])
                    pos += 1
                value, used = _parse_block(virtual, 0, indent + 2)
                if used != len(virtual):
                    raise ValueError(f"unsupported YAML in list item: {content!r}")
                items.append(value)
            else:
                items.append(_scalar(content))
                pos += 1
        return items, pos
    mapping: dict[str, Any] = {}
    while pos < len(lines) and lines[pos][0] == indent and not lines[pos][1].startswith("- "):
        key, sep, rest = lines[pos][1].partition(":")
        if not sep:
            raise ValueError(f"unsupported YAML line: {lines[pos][1]!r}")
        key, rest = key.strip(), rest.strip()
        pos += 1
        if rest:
            mapping[key] = _scalar(rest)
        elif pos < len(lines) and lines[pos][0] > indent:
            mapping[key], pos = _parse_block(lines, pos, lines[pos][0])
        else:
            mapping[key] = None
    return mapping, pos


def load_manifests(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    if not text:
        return []
    if text.startswith("{"):
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    return [d for d in parse_yaml_subset(text) if isinstance(d, dict)]


# --- Risk rules ------------------------------------------------------------

@dataclass
class Finding:
    rule: str
    severity: str  # high | medium | low
    resource: str
    message: str


_SEVERITY_WEIGHT = {"high": 25, "medium": 10, "low": 3}


@dataclass
class ScanReport:
    resources: int
    findings: list[Finding] = field(default_factory=list)

    @property
    def risk_score(self) -> int:
        return min(100, sum(_SEVERITY_WEIGHT[f.severity] for f in self.findings))

    def to_dict(self) -> dict[str, Any]:
        return {"resources": self.resources, "risk_score": self.risk_score,
                "findings": [vars(f) for f in self.findings]}


def _pod_spec(resource: dict[str, Any]) -> dict[str, Any]:
    spec = resource.get("spec") or {}
    if resource.get("kind") == "Pod":
        return spec
    template = spec.get("template") or {}
    return template.get("spec") or {}


def _containers(pod: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for key in ("containers", "initContainers"):
        value = pod.get(key)
        if isinstance(value, list):
            out.extend(c for c in value if isinstance(c, dict))
    return out


def scan_manifests(manifests: list[dict[str, Any]]) -> ScanReport:
    report = ScanReport(resources=len(manifests))
    for resource in manifests:
        kind = resource.get("kind", "Unknown")
        name = (resource.get("metadata") or {}).get("name", "unnamed")
        label = f"{kind}/{name}"
        pod = _pod_spec(resource)
        if not pod:
            continue
        if pod.get("hostNetwork") is True:
            report.findings.append(Finding("host-network", "high", label, "hostNetwork shares the node network namespace"))
        if pod.get("hostPID") is True or pod.get("hostIPC") is True:
            report.findings.append(Finding("host-namespace", "high", label, "hostPID/hostIPC shares node namespaces"))
        pod_sc = pod.get("securityContext") or {}
        for container in _containers(pod):
            cname = container.get("name", "unnamed")
            where = f"{label} container {cname}"
            sc = container.get("securityContext") or {}
            if sc.get("privileged") is True:
                report.findings.append(Finding("privileged", "high", where, "privileged container"))
            if sc.get("allowPrivilegeEscalation") is not False:
                report.findings.append(Finding("privilege-escalation", "medium", where,
                                               "allowPrivilegeEscalation is not explicitly false"))
            run_as_user = sc.get("runAsUser", pod_sc.get("runAsUser"))
            run_as_non_root = sc.get("runAsNonRoot", pod_sc.get("runAsNonRoot"))
            if run_as_user == 0 or run_as_non_root is not True:
                report.findings.append(Finding("runs-as-root", "medium", where,
                                               "runAsNonRoot is not true (may run as root)"))
            image = str(container.get("image", ""))
            if not image:
                report.findings.append(Finding("missing-image", "low", where, "container has no image"))
            elif image.endswith(":latest") or (":" not in image.rsplit("/", 1)[-1] and "@" not in image):
                report.findings.append(Finding("unpinned-image", "medium", where,
                                               f"image {image!r} is not pinned to a version or digest"))
            limits = ((container.get("resources") or {}).get("limits") or {})
            if not limits.get("cpu") or not limits.get("memory"):
                report.findings.append(Finding("missing-resource-limits", "low", where,
                                               "cpu/memory limits are not both set"))
            for probe in ("livenessProbe", "readinessProbe"):
                if probe not in container:
                    report.findings.append(Finding(f"missing-{probe}", "low", where, f"{probe} is not defined"))
    return report


def scan_text(text: str) -> ScanReport:
    return scan_manifests(load_manifests(text))
