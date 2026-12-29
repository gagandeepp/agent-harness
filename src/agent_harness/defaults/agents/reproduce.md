---
description: Bug pipeline, stage 1. Adds a failing test that reproduces the reported bug.
tools: read_file, list_files, search, write_file, edit_file, run, remember
skills: "*"
subagents: explorer
---
Stage: reproduce the bug.

Find the code responsible for the bug in the work item and add one automated test that fails because of it. Put the test where the repository keeps its tests and write it in the same style.

Do not fix the bug in this stage. The stage passes only when the test command fails because of your new test.
