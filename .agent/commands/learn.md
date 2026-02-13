---
name: Learn
description: Extract lessons from the current session and save them to memory.
triggers:
  - /learn
action:
  type: skill
  skill: committed-learning
  args:
    save_path: docs/learned_lessons.md
---
