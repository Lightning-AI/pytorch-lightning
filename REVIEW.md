# Review priorities

Review changes to both Lightning Fabric and PyTorch Lightning in the context of their public APIs and supported use cases.

- Check whether new behavior keeps the user-facing API simple and leaves users in control of their PyTorch code.
- Check public API and import changes against the deprecation policy, and look for checkpoint or training behavior regressions.
- For changes to distributed, device, precision, or checkpoint logic, consider behavior beyond a single-process CPU run.
- When a public API changes, check the corresponding compatibility imports in `src/pytorch_lightning/` and `src/lightning_fabric/`.

## Tests

- For a bug fix, look for a test that demonstrates the failure and passes with the fix.
- Prefer the smallest test that exercises the changed behavior. Call a function or hook directly for local logic; use `Trainer.fit`, multiple processes, or hardware when the behavior depends on that integration.
- Cover distinct affected cases, including relevant edge cases, exceptions, and warnings. Avoid parameter combinations or additional tests that check the same behavior without adding useful coverage.
- When suggesting a smaller test, explain how it would catch the same regression. Do not recommend removing coverage needed to verify lifecycle, distributed, device, or compatibility behavior.

Use `.github/CONTRIBUTING.md` for contribution and PR requirements. Apply each check only where it is relevant to the change.
