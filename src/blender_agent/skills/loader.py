from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass(slots=True)
class Skill:
    """A markdown knowledge file under skills/.

    Optional YAML-ish frontmatter:
    ---
    name: cycles night lighting
    keywords: night, neon, cyberpunk
    ---
    Without frontmatter the filename stem is used as name and keyword source.
    """

    name: str
    keywords: list[str]
    content: str
    path: Path = field(compare=False, default=Path())

    def matches(self, text: str) -> bool:
        lowered = text.lower()
        return any(keyword in lowered for keyword in self.keywords)


class SkillLoader:
    def __init__(self, skills_dir: Path, max_injected: int = 3) -> None:
        self.skills_dir = skills_dir
        self.max_injected = max_injected
        self._skills: list[Skill] | None = None

    def load(self) -> list[Skill]:
        if self._skills is None:
            self._skills = []
            if self.skills_dir.is_dir():
                for path in sorted(self.skills_dir.glob("*.md")):
                    self._skills.append(_parse_skill(path))
        return self._skills

    def match(self, text: str) -> list[Skill]:
        return [skill for skill in self.load() if skill.matches(text)][: self.max_injected]

    def augment_prompt(self, task_text: str, prompt: str) -> str:
        matched = self.match(task_text)
        if not matched:
            return prompt
        sections = "\n\n".join(
            f"### Skill: {skill.name}\n{skill.content}" for skill in matched
        )
        return (
            f"{prompt}\n\n"
            "## Relevant team knowledge (follow when applicable)\n"
            f"{sections}"
        )


def _parse_skill(path: Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    name = path.stem.replace("_", " ").replace("-", " ")
    keywords: list[str] = []

    match = _FRONTMATTER.match(text)
    if match:
        for line in match.group(1).splitlines():
            key, _, value = line.partition(":")
            key = key.strip().lower()
            if key == "name" and value.strip():
                name = value.strip()
            elif key == "keywords":
                keywords = [k.strip().lower() for k in value.split(",") if k.strip()]
        text = text[match.end():]

    if not keywords:
        keywords = [word for word in name.lower().split() if len(word) > 2]

    return Skill(name=name, keywords=keywords, content=text.strip(), path=path)
