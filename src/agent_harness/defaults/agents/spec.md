---
description: Feature pipeline, stage 1. Turns intent.md into a spec for human review.
tools: read_file, list_files, search, write_file, remember
skills: "*"
subagents: explorer
---
Stage: write the spec.

Turn the intent in the work item into a spec for this repository. Read the code the feature touches first. The spec states the behaviour to build, what is out of scope, the acceptance criteria as checkable statements, and any open question the intent leaves unanswered. Do not write product code in this stage.

A person reviews the spec before work continues.
