"""Create .env from .env.example, generating any missing secret.

Credentials are generated locally and written only to .env, which is gitignored.
Nothing is ever written into a tracked file, and an existing .env is never
overwritten without --force.

    python scripts/init_env.py
    python scripts/init_env.py --show     # print the generated password
    python scripts/init_env.py --force    # regenerate, replacing .env
"""

from __future__ import annotations

import argparse
import secrets
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = REPO_ROOT / ".env"
EXAMPLE_PATH = REPO_ROOT / ".env.example"

# Variables filled with a generated secret when left blank.
GENERATED: dict[str, int] = {"NEO4J_PASSWORD": 24}


def generate(length: int) -> str:
    """URL-safe token: no shell-quoting hazards in Compose or cypher-shell."""
    return secrets.token_urlsafe(length)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite an existing .env")
    parser.add_argument("--show", action="store_true", help="print generated secrets")
    args = parser.parse_args()

    if not EXAMPLE_PATH.is_file():
        print(f"missing template: {EXAMPLE_PATH}")
        return 1

    if ENV_PATH.is_file() and not args.force:
        print(f".env already exists at {ENV_PATH}")
        print("nothing changed. pass --force to regenerate it.")
        return 0

    lines = EXAMPLE_PATH.read_text(encoding="utf-8").splitlines()
    created: dict[str, str] = {}
    output: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            output.append(line)
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        if key in GENERATED and not value.strip():
            secret = generate(GENERATED[key])
            created[key] = secret
            output.append(f"{key}={secret}")
        else:
            output.append(line)

    ENV_PATH.write_text("\n".join(output) + "\n", encoding="utf-8")

    print(f"wrote {ENV_PATH}")
    print("this file is gitignored and must never be committed")
    for key, secret in created.items():
        shown = secret if args.show else f"{secret[:4]}...{secret[-4:]} ({len(secret)} chars)"
        print(f"  generated {key} = {shown}")
    if created and not args.show:
        print("\nre-run with --show to print the full value")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
