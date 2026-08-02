"""Food-R1 generation and noisy-supervision validation."""

from .prompt import PROMPT_VERSION, build_teacher_prompt
from .validation import TeacherDecision, validate_teacher_output

__all__ = ["PROMPT_VERSION", "TeacherDecision", "build_teacher_prompt", "validate_teacher_output"]
