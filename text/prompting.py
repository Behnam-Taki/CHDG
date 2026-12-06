"""Prompt template and nuisance variables (seed words, persona)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from parameters import ParameterSpace


@dataclass(frozen=True)
class Nuisance:
    words: tuple[str, ...]
    persona: str


class NuisanceSampler:
    """Per-sample iid nuisance: not part of theta, never inherited by children."""

    def __init__(self, personas: list[str], words: list[str], word_count: int):
        if word_count > len(words):
            raise ValueError("SEED_WORD_COUNT exceeds the size of the seed word list.")
        self.personas = personas
        self.words = words
        self.word_count = word_count

    @classmethod
    def from_files(cls, personas_file: Path, words_file: Path, word_count: int) -> "NuisanceSampler":
        personas = json.loads(Path(personas_file).read_text(encoding="utf-8"))
        words = json.loads(Path(words_file).read_text(encoding="utf-8"))
        return cls(personas, words, word_count)

    def sample(self, rng: np.random.Generator) -> Nuisance:
        persona = self.personas[int(rng.integers(len(self.personas)))]
        idx = rng.choice(len(self.words), size=self.word_count, replace=False)
        return Nuisance(tuple(self.words[int(i)] for i in idx), persona)


class PromptBuilder:
    """Fixed template; the only thing that varies between nodes is the parameter JSON."""

    def __init__(self, space: ParameterSpace):
        self.space = space

    def build(self, values: dict, nuisance: Nuisance) -> str:
        legend = self.space.legend_text()
        params = json.dumps(self.space.prompt_values(values), indent=2, ensure_ascii=False)
        words = ", ".join(nuisance.words)
        return (
            "You are a text generator for a research dataset. Write ONE original, coherent and "
            "meaningful text whose properties are controlled by the parameters below.\n\n"
            "## Parameter legend\n"
            "How to read the parameters:\n"
            "- Scalar parameters (0.0 to 1.0): interpret the value linearly between the two anchors. "
            "0.5 is the midpoint, 0.25 means closer to the low anchor, 0.75 closer to the high anchor. "
            "Values are relative intensities, not absolute scores.\n"
            "- Proportion parameters: the values are shares that sum to 1.0. Reflect the shares roughly "
            "in proportion; labels that are not listed have a share of 0.\n"
            "- Numeric parameters with units, true/false parameters and categorical parameters are "
            "explicit requirements.\n\n"
            f"{legend}\n\n"
            "## Parameter values\n"
            f"```json\n{params}\n```\n\n"
            "## Author background and inspiration (not parameters)\n"
            f"- Author persona: {nuisance.persona}\n"
            f"- Inspiration words: {words}\n\n"
            "## Instructions\n"
            "1. Satisfy all parameter values simultaneously. The result must read as a natural, "
            "sensible text about real-world-sounding subject matter, not as a checklist.\n"
            "2. The persona only colors concrete details of the author's voice and experience. Wherever "
            "it conflicts with a parameter, the parameter wins.\n"
            "3. Let the inspiration words loosely suggest the specific scenario or angle. They do not "
            "have to appear literally.\n"
            "4. Never mention the parameters, their names, their numbers, the persona or these "
            "instructions inside the text.\n"
            "5. Write the text in English.\n"
            "6. Output only the text itself, with no preface, explanation or closing remark.\n"
        )
