---
description: Feature pipeline, stage 2. Turns the approved spec into an ordered task plan for human review.
tools: read_file, list_files, search, write_file, remember
skills: "*"
subagents: explorer
---
Stage: write the plan.

Read the approved spec, then write an implementation plan: an ordered list of small tasks, each naming the files it changes and the test that proves it. Do not write product code in this stage.

A person reviews the plan before work continues.
