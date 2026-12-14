"""Scenario profiles ("PPT 演讲" / "科学实验" / "纯演示") and automatic switching.

A profile bundles three switches that used to be implicit:

* ``system_control`` — may the standalone PC controller inject OS key/mouse events?
* ``semantic``       — may semantic actions be broadcast to web scenes?
* ``blocked_actions`` — explicit deny list (supports ``ppt_*`` style wildcards),
  applied by every consumer so a science experiment can never page a slide deck.

``auto_rules`` match the foreground process / window title that the PC controller
reports once per second, which is how "切回 PPT 后无缝恢复翻页" is achieved without
asking the user to touch a switch.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Profile:
    id: str
    name: str
    description: str = ""
    system_control: bool = True
    semantic: bool = True
    blocked_actions: tuple[str, ...] = ()
    auto_rules: tuple[dict[str, Any], ...] = ()
    control: dict[str, Any] = field(default_factory=dict)

    @property
    def blocks_everything(self) -> bool:
        return "*" in self.blocked_actions

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "system_control": self.system_control,
            "semantic": self.semantic,
            "blocked_actions": list(self.blocked_actions),
            "auto_rules": [dict(rule) for rule in self.auto_rules],
            "control": dict(self.control),
        }


def _parse_profile(raw: dict[str, Any]) -> Profile:
    pid = str(raw.get("id") or raw.get("name") or "").strip()
    if not pid:
        raise ValueError("profile requires a non-empty 'id'")
    blocked = raw.get("blocked_actions") or ()
    if isinstance(blocked, str):
        blocked = (blocked,)
    rules = raw.get("auto_rules") or ()
    return Profile(
        id=pid,
        name=str(raw.get("name") or pid),
        description=str(raw.get("description") or ""),
        system_control=bool(raw.get("system_control", True)),
        semantic=bool(raw.get("semantic", True)),
        blocked_actions=tuple(str(item) for item in blocked),
        auto_rules=tuple(dict(rule) for rule in rules if isinstance(rule, dict)),
        control=dict(raw.get("control") or {}),
    )


class ProfileManager:
    """Loads, resolves and exposes scenario profiles (no heavy dependencies)."""

    def __init__(self, profiles: list[Profile], active_id: str | None = None) -> None:
        if not profiles:
            raise ValueError("at least one profile is required")
        self._profiles: list[Profile] = list(profiles)
        self._by_id = {p.id: p for p in self._profiles}
        self._active_id = active_id if active_id in self._by_id else self._profiles[0].id

    # -- construction -----------------------------------------------------
    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ProfileManager:
        raw_profiles = payload.get("profiles") or []
        profiles = [_parse_profile(item) for item in raw_profiles]
        return cls(profiles, active_id=payload.get("active"))

    @classmethod
    def from_file(cls, path: str | Path) -> ProfileManager:
        import yaml  # imported lazily so the module stays dependency-free for tests

        with Path(path).open("r", encoding="utf-8") as fh:
            payload = yaml.safe_load(fh) or {}
        return cls.from_dict(payload)

    @classmethod
    def default(cls) -> ProfileManager:
        return cls(
            [
                Profile(
                    id="ppt",
                    name="PPT 演讲",
                    description="翻页、缩放与放映控制全部开启",
                    control={"enabled": True},
                ),
                Profile(
                    id="science",
                    name="科学实验",
                    description="只驱动网页实验，屏蔽系统快捷键",
                    system_control=False,
                    blocked_actions=("ppt_*", "zoom_*", "volume_*", "media_*"),
                    control={"enabled": True},
                ),
                Profile(
                    id="idle",
                    name="纯演示",
                    description="暂停所有手势触发",
                    system_control=False,
                    semantic=False,
                    blocked_actions=("*",),
                    control={"enabled": False},
                ),
            ]
        )

    # -- queries ----------------------------------------------------------
    @property
    def active_id(self) -> str:
        return self._active_id

    @property
    def active(self) -> Profile:
        return self._by_id[self._active_id]

    def get(self, profile_id: str) -> Profile | None:
        return self._by_id.get(profile_id)

    def list(self) -> list[Profile]:
        return list(self._profiles)

    # -- mutations --------------------------------------------------------
    def activate(self, profile_id: str) -> Profile:
        if profile_id not in self._by_id:
            raise KeyError(profile_id)
        self._active_id = profile_id
        return self._by_id[profile_id]

    def resolve_auto(self, process: str | None, title: str | None) -> str | None:
        """Return the first profile whose auto rules match the foreground app."""
        proc = (process or "").strip().lower()
        win = (title or "").strip().lower()
        for profile in self._profiles:
            for rule in profile.auto_rules:
                procs = [str(p) for p in (rule.get("process") or [])]
                titles = [str(t) for t in (rule.get("title") or [])]
                if not procs and not titles:
                    continue
                if procs and not any(re.search(p, proc, re.IGNORECASE) for p in procs):
                    continue
                if titles and not any(re.search(t, win, re.IGNORECASE) for t in titles):
                    continue
                return profile.id
        return None

    def allows_action(self, action: str, profile_id: str | None = None) -> bool:
        profile = self._by_id.get(profile_id or self._active_id)
        if profile is None:
            return True
        for pattern in profile.blocked_actions:
            if pattern == "*" or fnmatch.fnmatchcase(action, pattern):
                return False
        return True

    def snapshot(self) -> dict[str, Any]:
        active = self.active
        return {
            "active": active.id,
            "active_profile": active.to_dict(),
            "profiles": [p.to_dict() for p in self._profiles],
        }
