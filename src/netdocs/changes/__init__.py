"""Change-to-docs agent.

Turns a config commit into a reviewed change note:

1. ``reader``     — which config blocks a commit changed (plain code, git + parser)
2. ``doc_finder`` — which runbooks and design docs mention them (plain code)
3. ``drafter``    — one short ``claude -p`` call writes the note as JSON
4. ``style``      — Vale checks the note; one optional revision call
5. ``workflow``   — you approve, edit or reject; the decision is logged

Only step 3 (and the optional revision) uses Claude, so every other step is
free, fast and testable without touching your Claude usage.
"""
