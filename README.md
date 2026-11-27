# CSCI-441-541_Project

## Contributing

Keep `main` in a working, reviewable state. Make changes on a short-lived
feature branch and merge them through a pull request.

```bash
git switch main
git pull
git switch -c feature/short-description
# Make and test your changes
git add <files>
git commit -m "Add a specific change"
git push -u origin feature/short-description
```

Open a pull request against `main`, request a teammate's review, and delete
the feature branch after it is merged.

### Commit messages

Use an imperative, specific summary (around 50 characters is a useful target),
such as `Add chronological data split`. For changes that need context, add a
blank line and explain why the change was made. Keep each commit focused on one
logical change.

### Merge conflicts

Run `git status` to identify conflicted files. Edit each file to choose or
combine the changes, remove the `<<<<<<<`, `=======`, and `>>>>>>>` markers,
then stage the resolved files. Finish with `git merge --continue` (or
`git rebase --continue` during a rebase). To cancel, use `git merge --abort`
or `git rebase --abort`, as appropriate.

### Releases

Create a GitHub release from a version tag, for example `v1.0.0`, and attach
the intended downloadable files as release assets. With GitHub CLI:

```bash
gh release create v1.0.0 <asset-path> --title "1.0.0" --notes "Release notes"
```

Review the assets and release notes before publishing.

## Reproducing the bike-demand experiments

Download `hour.csv` from the [UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing), then install the analysis dependencies and run:

```bash
python -m pip install -r requirements.txt
python experiments/compare_models.py path/to/hour.csv
```

The script compares Linear Regression, Random Forest, and a two-hidden-layer
MLP on calendar-only and calendar-plus-weather features. It uses chronological
training, validation, and test periods and writes the metrics to
`results/model_comparison.csv`.