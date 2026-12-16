# Publishing to PyPI

Graphiti Memory is published as [`sorenai.graphiti-memory`](https://pypi.org/project/sorenai.graphiti-memory/). Releases go out through `.github/workflows/publish.yml` using PyPI's trusted publishing: GitHub proves its identity to PyPI with a short-lived OIDC token, so there's no API token to store or rotate.

The package used to be `montesmakes.graphiti-memory`. PyPI can't rename projects, so that project stays where it is and new releases go to `sorenai.graphiti-memory`.

## How the workflow runs

| Trigger | What happens |
|---|---|
| A GitHub release is published | Lint, type-check and test; check that the release tag is `v<version>` from `pyproject.toml`; build; upload to **PyPI**. |
| Run the workflow by hand (Actions → Publish → Run workflow) | The same checks and build, then upload to **TestPyPI**. Use it as a dry run before a release. |

Pushes to `main` publish nothing. CI (`ci.yml`) covers those.

## One-time setup

### 1. Register the publishers

The project doesn't exist on PyPI until its first upload, so register a *pending* publisher from your account: **Account settings → Publishing → Add a new pending publisher**.

| Field | Value |
|---|---|
| PyPI project name | `sorenai.graphiti-memory` |
| Owner | `mandelbro` |
| Repository name | `graphiti-memory` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

Do the same on [TestPyPI](https://test.pypi.org/manage/account/publishing/) with the environment name `testpypi`.

A pending publisher doesn't reserve the name. If someone else registers `sorenai.graphiti-memory` first, the pending publisher is invalidated. Publish soon after setting it up.

### 2. Create the GitHub environments

In the repository, go to **Settings → Environments** and create `pypi` and `testpypi`.

- **`pypi`:** under **Deployment branches and tags**, choose *Selected branches and tags* and add a **tag** rule for `v*`. A release runs on its tag (`refs/tags/v0.4.4`), not on a branch, so a `main` branch rule alone blocks every release. Add yourself as a required reviewer, and leave *Prevent self-review* off if you're the only maintainer, or you can't approve your own releases. A release then waits for your approval before it uploads.
- **`testpypi`:** a manual run deploys from the branch you pick, so allow `main`, or no restriction if you want dry runs from feature branches. A required reviewer here is optional.

## Cutting a release

```bash
scripts/prepare-release.sh          # bumps the version, commits, tags v<version>
git push origin main --tags
```

Then create a GitHub release from that tag. The workflow refuses to publish if the tag and the `pyproject.toml` version disagree.

To check a release candidate first, run the workflow by hand. Then install it from TestPyPI:

```bash
uvx --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ \
  sorenai.graphiti-memory --help
```

TestPyPI rejects a version it already has. Bump the version before each manual run that should upload something new.

## When publishing fails

- **`invalid-publisher`:** the publisher on PyPI doesn't match the run. Check that the owner, repository, workflow file name (`publish.yml`) and environment name are exact.
- **`403` or a missing OIDC token:** the publish job needs `permissions: id-token: write`. It's set per job in `publish.yml`.
- **`File already exists`:** that version is already on the index. Bump it.
