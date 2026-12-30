"""Fail closed on public repositories, path collisions and failed readback."""

from pathlib import Path
from tempfile import TemporaryDirectory


def private_head(api, repo, owner):
    if repo.split("/")[0] != owner or repo.count("/") != 1:
        raise ValueError("A dataset in the billing user's namespace is required")
    info = api.repo_info(repo, repo_type="dataset")
    if info.private is not True or info.id != repo or not info.sha:
        raise ValueError("Expected an existing, explicitly private dataset")
    return info.sha


def readback(api, repo, path, revision):
    # A new cache prevents even an old local Hub download from masking upload failure.
    with TemporaryDirectory() as cache:
        file = api.hf_hub_download(
            repo,
            path,
            repo_type="dataset",
            revision=revision,
            cache_dir=cache,
            force_download=True,
        )
        return Path(file).read_bytes()


def persist(api, repo, owner, path, data):
    parent = private_head(api, repo, owner)
    if api.get_paths_info(repo, [path], repo_type="dataset", revision=parent):
        if readback(api, repo, path, parent) == data:
            return parent
        raise FileExistsError("Refusing to replace a different artifact")
    commit = api.upload_file(
        repo_id=repo,
        repo_type="dataset",
        path_in_repo=path,
        path_or_fileobj=data,
        parent_commit=parent,
        commit_message=f"Save {path}",
    )
    if readback(api, repo, path, commit.oid) != data:
        raise RuntimeError("Private Hub readback failed")
    return commit.oid
