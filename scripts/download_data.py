import json
import sys
import time
from pathlib import Path

import httpx

PDF_MAGIC = b"%PDF-"


def _is_pdf(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(len(PDF_MAGIC)) == PDF_MAGIC


def download_transcripts() -> list[str]:
    """Download every manifest entry; return the filenames that failed."""
    transcript_dir = Path("data/raw/transcripts")
    transcript_dir.mkdir(parents=True, exist_ok=True)

    # Standard browser headers to bypass 403/406 errors
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/pdf,application/xhtml+xml,xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://www.google.com/"
    }

    with open("manifest.json", "r") as f:
        data = json.load(f)

    transcripts = data.get("transcripts", [])
    failed: list[str] = []

    with httpx.Client(
            follow_redirects=True, headers=HEADERS, max_redirects=20, timeout=30.0
            ) as client:
        for entry in transcripts:
            filename = f"{entry['company']}_{entry['fy']}_{entry['quarter']}.pdf"
            filepath = transcript_dir / filename

            if filepath.exists():
                if _is_pdf(filepath):
                    print(f"Skipping {filename}, already exists.")
                    continue
                print(f"⚠️  {filename} exists but is not a PDF, re-downloading.")

            print(f"Downloading {filename}...")
            try:
                response = client.get(entry["url"])
                response.raise_for_status()

                # Sites often answer a moved or blocked file with a 200 HTML page.
                if not response.content.startswith(PDF_MAGIC):
                    content_type = response.headers.get("content-type", "unknown")
                    print(
                        f"❌ Failed {filename}: response is not a PDF "
                        f"({content_type}) at {entry['url']}"
                        )
                    failed.append(filename)
                    continue

                filepath.write_bytes(response.content)
                print(f"✅ Saved to {filepath}")

                # Polite delay to avoid rate limiting
                time.sleep(1)

            except httpx.HTTPStatusError as e:
                print(
                    f"❌ Failed to download {filename}: {e.response.status_code} at {entry['url']}"
                    )
                failed.append(filename)
            except httpx.TooManyRedirects:
                print(
                    f"❌ Failed {filename}: Too many redirects. Check URL or session requirements."
                    )
                failed.append(filename)
            except Exception as e:
                print(f"❌ Unexpected error for {filename}: {str(e)}")
                failed.append(filename)

    return failed


if __name__ == "__main__":
    failures = download_transcripts()
    if failures:
        print(f"\n{len(failures)} of the manifest's files failed: {', '.join(failures)}")
        sys.exit(1)
