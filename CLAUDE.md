@AGENTS.md

# Claude Code instructions

## Communication
- Be terse. Lead with the result, then what is needed from Parth.
- No filler and no recap of steps he can see.
- Report failures plainly, with the error and the likely cause.

## Workflow
- At session start, read docs/decisions.md and docs/results.md if they exist.
- Use plan mode for anything touching the joint map, rewards, evaluation or
  deploy code.
- Make small changes. Run the relevant tests after each one.
- Before a long run: do a 50-iteration smoke test, then state the command,
  GPU, expected hours and output path, and wait for approval.
- Launch long runs in tmux and log to experiments/<run_id>/.
- Check nvidia-smi first. Never kill a process you did not start.
- Log design choices in docs/decisions.md with one line of reasoning.
- Commit only when asked. Never push without asking.

## Verify, do not assume
- Read the repo's README and configs before writing commands.
- Do not invent flags, task names or joint names.
- Look at renders yourself before saying a pose is correct.
- If a result looks too good, check masking, leakage and terminations first.

## Stop and ask when
- Anything could move a physical robot
- A gate passes or fails
- A license or dataset restriction is unclear
- The fair-comparison rules would need to change

## First task
Do Phase 0 only. Finish with the joint table, test output and 5 renders,
then stop.