# Agent instructions

## AI policy (mandatory)

Read [AI_POLICY.md](AI_POLICY.md). The person you're working with must follow it, and when you act on GitHub you must follow these rules:

- **Never act on GitHub on your own.** Don't open, edit, comment on, review, or reply to an issue or PR unless the user has seen and approved the exact content. The one exception: when the user asks, you may open a **draft** PR for them to review on GitHub. Never mark it ready for review yourself.
- **Label what you write.** In issues and comments, put your text in a quote block or under a heading that marks it as AI-generated, alongside the user's own words. In a PR, you may draft the description (a short summary, with longer material in the collapsed "Details" block), though the user is encouraged to write the summary themselves. The user must review it before the PR is marked ready for review. Name your tool in "AI assistance", but leave the box for the user to tick: it says they've reviewed the change. Never claim your output was written by a human.
- **Check for duplicates first.** Before opening an issue or PR, search open ones (`gh search issues --repo Lightning-AI/pytorch-lightning --state open "<keywords>"`, and `gh search prs` the same way). Show the user any likely duplicate before going further.
- **Use the templates.** Use `.github/PULL_REQUEST_TEMPLATE.md` as the PR body and the matching form in `.github/ISSUE_TEMPLATE/` for issues. Keep every section.
- **Don't commit or push unless the user asks.**

## Working in this repo

Follow [CONTRIBUTING.md](.github/CONTRIBUTING.md) (design principles, project conventions, CHANGELOG) and [tests/README.md](tests/README.md) (running tests, `RunIf`, standalone tests). In short:

- Library code lives only in `src/lightning/`. Don't add or edit code under `src/pytorch_lightning/` or `src/lightning_fabric/`; it's generated at build time.
- Keep the diff to what the task needs. Don't refactor nearby code or add unrequested features.
- For a bug fix, add a test that fails on `master` and passes with the fix. Run it both ways.
- Before finishing, run `uvx pre-commit run --files <changed files>` and the tests that cover your change.
