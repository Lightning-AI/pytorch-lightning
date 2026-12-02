# AI Policy

AI tools are welcome in Lightning! Use them to explore the codebase, draft a fix, or write a test. Whatever tool you use, a human who understands the work stays responsible for it. This policy applies to every issue, pull request, review, and comment in this repository.

## You own your contribution

Our design principles ask for [simple internal code](.github/CONTRIBUTING.md#simple-internal-code) and changes that [gain user trust](.github/CONTRIBUTING.md#gain-user-trust). That holds no matter who, or what, wrote the first draft.

- **Understand every line.** If you can't explain why your change is correct, it isn't ready for review.
- **Keep it small and simple.** AI-generated code is often verbose and touches unrelated code. Before asking for review, remove anything the fix doesn't need.
- **Verify it yourself.** Run the tests that cover your change. For a bug fix, check that your new test fails on `master` and passes with the fix.
- **Keep your PR in draft until it's ready.** Mark it "Ready for review" only after you've gone through the code and the description yourself.

We don't accept contributions made by fully autonomous agents. The core team may close, without detailed review, PRs and issues that look like they were produced without meaningful human involvement: unreviewed code, generic descriptions, or many near-identical PRs. The same goes for PRs marked ready for review that leave the "AI assistance" section blank or misstate it.

## Label AI-generated text

In issues and comments, put AI-generated text in a quote block or under a heading that says so, and add a sentence of your own on why it matters. For example:

```markdown
> AI-generated (<tool>): <output>

I reproduced this on master, and I think it explains the issue because …
```

In a PR, we recommend writing the "What does this PR do?" summary yourself. It's the quickest way to show reviewers you understand the change. If AI drafted it, review it carefully and make sure it says what you'd say. Keep the summary short and put longer material (root cause, design notes, test output) in the template's collapsed "Details" block. Say which tools you used in the "AI assistance" section.

When someone asks you a question in a review, they want your understanding and your judgment. Please don't answer with raw or lightly edited AI output. That leaves the checking to the reviewer.

## Before opening an issue or PR

- Search open issues and PRs first, so you don't open a duplicate.
- For anything other than typos and docs, discuss the approach in an issue first. See [CONTRIBUTING.md](.github/CONTRIBUTING.md#pull-request).
- Fill in the issue and PR templates. Please don't replace them with a generated summary.

Not sure whether something is ready? Ask us on [Discord](https://discord.gg/VptPCZkGNa). We're happy to help!

Rules for coding agents are in [AGENTS.md](AGENTS.md).
