"""Skill specification loader and registry supporting progressive disclosure."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

_BUILTIN_SKILLS_DIR = Path(__file__).resolve().parent / "builtin"


class SkillSpec(BaseModel):
    """Parsed skill definition loaded from a Markdown SKILL.md file."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    instructions: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    path: str = ""


def _parse_frontmatter(raw_text: str, *, fallback_name: str) -> tuple[dict[str, str], str]:
    """Parse optional YAML-like `--- ... ---` frontmatter without external deps."""
    text = raw_text.lstrip("\ufeff")
    if not text.startswith("---"):
        return {"name": fallback_name, "description": fallback_name}, text.strip()

    lines = text.splitlines()
    end_idx = -1
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx == -1:
        return {"name": fallback_name, "description": fallback_name}, text.strip()

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        meta[key.strip().lower()] = val.strip().strip('"').strip("'")

    body = "\n".join(lines[end_idx + 1 :]).strip()
    meta.setdefault("name", fallback_name)
    meta.setdefault("description", meta["name"])
    return meta, body


def _parse_tags(raw_tags: str | None) -> list[str]:
    if not raw_tags:
        return []
    cleaned = raw_tags.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return [t.strip().strip('"').strip("'") for t in cleaned.split(",") if t.strip()]


class SkillRegistry:
    """Loads and serves SKILL.md definitions for agent progressive disclosure."""

    def __init__(self, extra_dirs: list[Path] | None = None) -> None:
        self._skills: dict[str, SkillSpec] = {}
        self.load_directory(_BUILTIN_SKILLS_DIR)
        if extra_dirs:
            for directory in extra_dirs:
                if directory.exists():
                    self.load_directory(directory)

    def load_directory(self, directory: Path) -> None:
        """Load all `<skill_name>/SKILL.md` or `*.md` skill definitions in `directory`."""
        root = Path(directory)
        if not root.exists():
            return

        candidates = sorted(root.glob("*/SKILL.md"))
        if not candidates:
            candidates = sorted(p for p in root.glob("*.md") if p.is_file())

        for path in candidates:
            fallback_name = (
                path.parent.name if path.name.upper() == "SKILL.MD" else path.stem
            )
            raw_text = path.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw_text, fallback_name=fallback_name)
            if not body:
                continue
            spec = SkillSpec(
                name=meta["name"],
                description=meta["description"],
                instructions=body,
                tags=_parse_tags(meta.get("tags")),
                path=str(path),
            )
            self._skills[spec.name] = spec

    def register(self, spec: SkillSpec) -> None:
        """Register or replace a SkillSpec programmatically."""
        self._skills[spec.name] = spec

    def has(self, name: str) -> bool:
        """Return True if a skill with `name` is registered."""
        return name in self._skills

    def get(self, name: str) -> SkillSpec:
        """Return a registered SkillSpec or raise KeyError."""
        if name not in self._skills:
            raise KeyError(
                f"Unknown skill {name!r}; available={self.names()}"
            )
        return self._skills[name]

    def names(self) -> list[str]:
        """Return ordered skill names."""
        return list(self._skills.keys())

    def list_skills(self) -> list[SkillSpec]:
        """Return all registered SkillSpec items."""
        return list(self._skills.values())

    def catalog_prompt(self) -> str:
        """Return a compact skill catalog (name + 1-line description) for prompts."""
        if not self._skills:
            return "(no skills available)"
        return "\n".join(
            f"- `{skill.name}`: {skill.description}"
            for skill in self._skills.values()
        )
