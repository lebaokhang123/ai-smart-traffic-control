"""Fetch selective reference documentation/metadata into ai/references/.

Records the exact Git commit SHA of each third-party repository without cloning
full repository histories or adding third-party code into the team's Git repo.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

USER_AGENT = "SmartTraffic-D01-D02/1.0"

REPOS = [
    ("ultralytics", "ultralytics/ultralytics", ["README.md", "LICENSE", "pyproject.toml"]),
    ("damo-yolo", "tinyvision/damo-yolo", ["README.md", "LICENSE", "requirements.txt"]),
    ("RT-DETR", "lyuwenyu/RT-DETR", ["README.md", "LICENSE", "rtdetrv2_pytorch/requirements.txt"]),
    ("ByteTrack", "FoundationVision/ByteTrack", ["README.md", "LICENSE", "requirements.txt"]),
    ("aic-hcmc-2020", "hcmcaic/ai-challenge-2020", ["README.md"]),
]

ARXIV_ID = "2511.02563"


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def main() -> int:
    ref_root = Path("ai/dataset/references")
    ref_root.mkdir(parents=True, exist_ok=True)
    summary = {"repos": {}, "arxiv": {}}

    for local_name, slug, files in REPOS:
        repo_dir = ref_root / local_name
        repo_dir.mkdir(parents=True, exist_ok=True)
        info = fetch_json(f"https://api.github.com/repos/{slug}")
        default_branch = info["default_branch"]
        commit_info = fetch_json(f"https://api.github.com/repos/{slug}/commits/{default_branch}")
        sha = commit_info["sha"]
        lic = (info.get("license") or {}).get("spdx_id")
        entry = {
            "repo": slug,
            "url": f"https://github.com/{slug}",
            "default_branch": default_branch,
            "revision": sha,
            "license": lic,
            "files": [],
        }
        for rel in files:
            raw_url = f"https://raw.githubusercontent.com/{slug}/{sha}/{rel}"
            dest = repo_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                data = fetch_bytes(raw_url)
                dest.write_bytes(data)
                entry["files"].append({"path": rel, "bytes": len(data), "status": "ok"})
            except urllib.error.HTTPError as exc:
                entry["files"].append({"path": rel, "status": f"http_{exc.code}"})
        summary["repos"][local_name] = entry
        print(f"[ref] {slug} @ {sha[:12]} (license={lic})", flush=True)

    # Fetch arXiv metadata (XML API)
    arxiv_url = f"https://export.arxiv.org/api/query?id_list={ARXIV_ID}"
    arxiv_dir = ref_root / "arxiv_2511_02563"
    arxiv_dir.mkdir(parents=True, exist_ok=True)
    try:
        xml_bytes = fetch_bytes(arxiv_url)
        (arxiv_dir / "metadata.xml").write_bytes(xml_bytes)
        summary["arxiv"] = {
            "id": ARXIV_ID,
            "abs_url": f"https://arxiv.org/abs/{ARXIV_ID}",
            "html_url": f"https://arxiv.org/html/{ARXIV_ID}v1",
            "metadata_file": str(arxiv_dir / "metadata.xml"),
            "status": "ok",
        }
        print(f"[ref] arXiv {ARXIV_ID} metadata saved ({len(xml_bytes)} bytes)", flush=True)
    except Exception as exc:
        summary["arxiv"] = {"id": ARXIV_ID, "status": f"error: {exc}"}
        print(f"[ref] arXiv {ARXIV_ID} failed: {exc}", flush=True)

    manifest_path = ref_root / "references_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
