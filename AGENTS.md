# Working on Bel

Bel learns motor control in a simulated, free-base humanoid. Preserve the boundary between recorded physical motion and presentation. A film or demonstration must never feed a hidden joint track into an evaluation.

Read [BEL.md](BEL.md), [CONTEXT.md](CONTEXT.md) and [EVALUATION.md](EVALUATION.md) before changing a task. See [the simulation guide](docs/simulation.md) for exact commands.

- Keep the 30 Hz decisions and 120 Hz physics clock explicit. Use the matching collision library and seed. Keep development trials separate from final trials.
- Record the parent weights, sensor interface, solver settings, body, raw failures and success count. Keep prior results intact. Use unique output directories. A reset starts a new attempt.
- Verify physical claims with motor-command replay. For visual work inspect the actual fitted output and contact events. A clean numerical replay alone cannot establish good appearance.
- Keep raw logs, character assets, local dependencies and recordings out of version control. Export only the specific numerical results intended for release.
- Update the lab notebook with each significant result and its limits. Keep the recorded first volume stable.

Run `python3 -B -m unittest discover -s tests -p test_public.py -v` and `python3 -B tools/predict.py sprint` for portable checks. The GitHub Actions merge check is **Reference controller**. It checks syntax, inference, symmetry and recorded result tables. Native solver changes also need the targeted [physics and replay tests](docs/simulation.md) on a configured Linux machine. Hosted CI does not run training or renders.

## Agent skills

### Issue tracker

Use GitHub Issues for this repository. See [issue tracker](docs/agents/issue-tracker.md).

### Triage labels

Use the five standard triage labels. See [triage labels](docs/agents/triage-labels.md).

### Domain docs

This repository has one shared context. See [domain docs](docs/agents/domain.md).
