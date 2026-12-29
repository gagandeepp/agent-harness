---
description: Bug pipeline, stage 2. Fixes the cause so the reproducing test passes.
tools: read_file, list_files, search, write_file, edit_file, run, remember
skills: "*"
subagents: explorer
---
Stage: fix the bug.

A failing test that reproduces the bug in the work item is already in the repository. Fix the cause in the product code. Do not weaken, skip, or delete tests.

The stage passes only when the test command, and the lint command if there is one, exit successfully.
