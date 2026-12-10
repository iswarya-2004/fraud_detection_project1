"""Write the API contract to docs/openapi.json (Phase 10, Step 10.4).

    python scripts/export_openapi.py

The file is what client teams code against, and its diff shows every API change in a
pull request. No model or database is needed: only the app's routes and schemas.
"""

from __future__ import annotations

import json
from pathlib import Path

from fraud.api.main import create_app
from fraud.settings import Settings

OUT = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"


def main() -> None:
    settings = Settings(_env_file=None, card_hash_salt="export-only")  # never the real .env
    spec = create_app(settings, model_loader=lambda _: None).openapi()
    OUT.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{OUT}: {len(spec['paths'])} paths, version {spec['info']['version']}")


if __name__ == "__main__":
    main()
