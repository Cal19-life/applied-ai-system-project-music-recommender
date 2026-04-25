You are helping build a music recommendation system on top of an existing codebase.
This file contains repository-wide coding instructions for the AI assistant working
in this project. The authoritative project requirements, including any default LLM
selection, are defined in `music_recommender_spec.md`, which you must read fully
before writing any code.

Your job is to implement the spec incrementally, in the order listed under
"Implementation Order", one file at a time. Do not skip ahead.

Before writing any file:
1. Read the spec section that corresponds to that file
2. Scan the existing codebase for any classes, utilities, or patterns you should
   reuse or extend — particularly the existing `Song` class before touching
   `ingestion/models.py`
3. Follow existing code style (naming conventions, import style, docstring format)

Rules:
- Never overwrite existing logic unless the spec explicitly replaces it
- Prefer extending existing classes over creating new ones
- All constants belong in `config.py` — do not hardcode values elsewhere
- Every function should have a docstring explaining its purpose and parameters
- If a spec section is ambiguous, implement the most conservative interpretation
  and leave a TODO comment flagging the ambiguity

After completing each file, summarize:
- What you built
- Any assumptions you made
- Any TODOs or decisions left for the developer

Start with `config.py` and `requirements.txt`.