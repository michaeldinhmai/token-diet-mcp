"""Claude Code hooks: token-diet working in the background, without naming tools.

`python -m tokendiet install-hooks` writes these into ~/.claude/settings.json:

    SessionStart       -> saved rules/architecture/state for this repo become context
    PreToolUse  Read   -> a whole-file read of a big code file gets an outline first
    PreToolUse  Bash   -> test/build commands you already allow run through `tokendiet wrap`
    PostToolUse Bash   -> long successful build/test output is replaced by its distilled form

Every handler fails open: any error means "do nothing", so a broken token-diet
never blocks Claude Code.
"""
