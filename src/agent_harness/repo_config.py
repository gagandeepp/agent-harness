"""How to set up and test the target repo: read from its .agent-harness.toml, else guessed from the stack."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from agent_harness import HarnessError


@dataclass(frozen=True)
class RepoConfig:
    test: str
    setup: str | None = None
    lint: str | None = None
    image: str | None = None


# (marker file glob, setup, test, image). Tests run with the network cut, so setup fetches everything.
GUESSES = [
    ("pyproject.toml", "pip install -q -e . pytest", "python -m pytest -q", "python:3.12"),
    ("requirements.txt", "pip install -q -r requirements.txt pytest", "python -m pytest -q", "python:3.12"),
    ("package.json", "npm ci", "npm test", "node:22"),
    ("*.sln", "dotnet restore", "dotnet test --no-restore", "mcr.microsoft.com/dotnet/sdk:8.0"),
    ("go.mod", "go mod download", "go test ./...", "golang:1.23"),
    ("Cargo.toml", "cargo fetch", "cargo test --offline", "rust:1"),
    ("pom.xml", "mvn -q -DskipTests dependency:go-offline", "mvn -q -o test", "maven:3-eclipse-temurin-21"),
]


def load_repo_config(root: Path) -> RepoConfig:
    path = root / ".agent-harness.toml"
    if path.is_file():
        data = tomllib.loads(path.read_text())
        commands = data.get("commands", {})
        if "test" not in commands:
            raise HarnessError(".agent-harness.toml needs a [commands] test entry")
        return RepoConfig(
            test=commands["test"],
            setup=commands.get("setup"),
            lint=commands.get("lint"),
            image=data.get("sandbox", {}).get("image"),
        )
    for marker, setup, test, image in GUESSES:
        if any(root.glob(marker)):
            return RepoConfig(test=test, setup=setup, image=image)
    raise HarnessError(
        "could not tell how to test this repository; add a .agent-harness.toml with a [commands] test entry"
    )
