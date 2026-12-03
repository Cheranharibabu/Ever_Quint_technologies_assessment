"""CLI script to ingest all supported documents from data/raw into persistent indexes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.container import get_container
from src.logging_config import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into persistent RAG indexes.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Directory containing documents (defaults to RAW_DOCS_DIR).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-indexing even if document SHA-256 already exists.",
    )
    args = parser.parse_args()

    configure_logging()
    container = get_container()
    target_dir = args.dir.resolve() if args.dir else container.settings.raw_docs_path
    supported = set(container.settings.supported_extensions)
    files = sorted(
        p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in supported
    )
    if not files:
        print(f"No supported documents found in {target_dir}")
        sys.exit(1)

    print(f"Ingesting {len(files)} document(s) from {target_dir}...")
    resp = container.ingestion_pipeline.ingest_files(files, force_reindex=args.force)
    print(
        f"Complete in {resp.elapsed_ms:.1f} ms | "
        f"Indexed: {resp.indexed_count} | Skipped duplicates: {resp.skipped_count} | "
        f"Failed: {resp.failed_count} | Chunks added: {resp.total_chunks_added}"
    )
    for item in resp.items:
        print(
            f"  - [{item.status}] {item.file_name} | chunks={item.chunks_created} | "
            f"pages={item.page_count} | {item.message}"
        )


if __name__ == "__main__":
    main()
