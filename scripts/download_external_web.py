"""Download additional openly-licensed Nepali and foreign banknote images for evaluation.

Sources:
- Wikimedia Commons categories for foreign banknotes (hard negatives).
- English Wikipedia ``Nepalese rupee`` page images (NPR 1000 obverse/reverse).
- Nepal Rastra Bank official specimen images (already fetched separately).

The script is polite (sequential, delays, retries) and writes a JSON manifest.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "web"
UA = {"User-Agent": "NepaliBanknoteResearch/1.0 (open-source dataset tooling)"}
API = "https://commons.wikimedia.org/w/api.php"

FOREIGN_CATEGORIES = [
    "Category:Banknotes of India",
    "Category:Banknotes of Bangladesh",
    "Category:Banknotes of Pakistan",
    "Category:Banknotes of Sri Lanka",
    "Category:Banknotes of Bhutan",
    "Category:Banknotes of China",
    "Category:Banknotes of Japan",
    "Category:Banknotes of Thailand",
    "Category:Banknotes of Malaysia",
    "Category:Banknotes of Indonesia",
    "Category:Banknotes of the Philippines",
    "Category:Banknotes of Vietnam",
    "Category:Banknotes of South Korea",
    "Category:Banknotes of the United States",
    "Category:Banknotes of the eurozone",
    "Category:Banknotes of the United Kingdom",
    "Category:Banknotes of Canada",
    "Category:Banknotes of Australia",
    "Category:Banknotes of Russia",
    "Category:Banknotes of Brazil",
    "Category:Banknotes of Turkey",
    "Category:Banknotes of Myanmar",
    "Category:Banknotes of Cambodia",
    "Category:Banknotes of Laos",
    "Category:Banknotes of Mongolia",
    "Category:Banknotes of the Maldives",
    "Category:Banknotes of Iran",
    "Category:Banknotes of Saudi Arabia",
    "Category:Banknotes of the United Arab Emirates",
    "Category:Banknotes of Egypt",
    "Category:Banknotes of Kenya",
    "Category:Banknotes of South Africa",
    "Category:Banknotes of Nigeria",
    "Category:Banknotes of Mexico",
    "Category:Banknotes of Argentina",
    "Category:Banknotes of Switzerland",
    "Category:Banknotes of Sweden",
    "Category:Banknotes of Norway",
    "Category:Banknotes of Poland",
    "Category:Banknotes of the Czech Republic",
    "Category:Banknotes of Hungary",
    "Category:Banknotes of Romania",
    "Category:Banknotes of Israel",
    "Category:Banknotes of Singapore",
    "Category:Banknotes of Brunei",
    "Category:Banknotes of Taiwan",
    "Category:Banknotes of Hong Kong",
]


def get(params: dict, tries: int = 4, delay: float = 1.5) -> dict:
    params = dict(params, format="json")
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"  retry {attempt + 1}: {exc}", flush=True)
            time.sleep(delay * (attempt + 2))
    return {}


def category_files(category: str, limit: int = 14) -> list[str]:
    files: list[str] = []
    continuation: dict = {}
    while len(files) < limit:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmlimit": "100",
            "cmtype": "file",
        }
        params.update(continuation)
        data = get(params)
        members = data.get("query", {}).get("categorymembers", [])
        if not members:
            break
        for member in members:
            title = member["title"]
            if title.lower().endswith((".jpg", ".jpeg", ".png")) and not re.search(
                r"(logo|icon|map|flag|locator|coin|stamp|signature)", title, re.I
            ):
                files.append(title)
                if len(files) >= limit:
                    break
        if "continue" not in data:
            break
        continuation = data["continue"]
        time.sleep(0.8)
    return files


def image_infos(titles: list[str], width: int = 1280) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(titles), 25):
        chunk = titles[i : i + 25]
        data = get(
            {
                "action": "query",
                "titles": "|".join(chunk),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": width,
            }
        )
        for page in data.get("query", {}).get("pages", {}).values():
            info = page.get("imageinfo")
            if not info:
                continue
            meta = info[0].get("extmetadata", {})
            out[page["title"]] = {
                "url": info[0].get("thumburl") or info[0]["url"],
                "original": info[0]["url"],
                "width": info[0].get("width"),
                "height": info[0].get("height"),
                "mime": info[0].get("mime"),
                "license": (meta.get("LicenseShortName") or {}).get("value"),
                "artist": re.sub(r"<[^>]+>", "", (meta.get("Artist") or {}).get("value", ""))[:120],
                "descriptionurl": info[0].get("descriptionurl"),
            }
        time.sleep(1.0)
    return out


def download(url: str, dest: Path, tries: int = 3) -> bool:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=45) as response:
                dest.write_bytes(response.read())
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"  download retry {attempt + 1}: {exc}", flush=True)
            time.sleep(2 + 2 * attempt)
    return False


def safe_name(title: str) -> str:
    base = title.split(":", 1)[-1]
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_")
    return base[:120]


def collect(titles: list[str], subdir: str, manifest: dict, limit: int) -> None:
    dest_dir = OUT / subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    infos = image_infos(titles[:limit])
    saved = 0
    for title, info in infos.items():
        if not info.get("url"):
            continue
        name = safe_name(title)
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            name += ".jpg"
        dest = dest_dir / name
        if dest.exists() and dest.stat().st_size > 1000:
            saved += 1
            continue
        ok = download(info["url"], dest)
        print(f"  {'OK ' if ok else 'ERR'} {name}", flush=True)
        if ok and dest.stat().st_size > 1000:
            manifest[subdir].append({"file": f"{subdir}/{name}", "title": title, **{k: info.get(k) for k in ("width", "height", "license", "artist", "descriptionurl")}})
            saved += 1
        time.sleep(0.6)
    print(f"{subdir}: {saved}/{len(infos)} files", flush=True)


def main() -> None:
    manifest_path = OUT / "manifest.json"
    manifest = {"nepal_wikipedia": [], "foreign": []}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("nepal_wikipedia", [])
        manifest.setdefault("foreign", [])

    # 1) English Wikipedia page images for Nepalese rupee.
    req = urllib.request.Request(
        "https://en.wikipedia.org/w/api.php?action=query&titles=Nepalese_rupee&prop=images&imlimit=max&format=json&redirects=1",
        headers=UA,
    )
    data = json.loads(urllib.request.urlopen(req, timeout=45).read().decode("utf-8"))
    nep_titles = []
    for page in data["query"]["pages"].values():
        for image in page.get("images", []):
            title = image["title"]
            if re.search(r"\.(jpg|jpeg|png)$", title, re.I):
                nep_titles.append(title)
    print("nepal wikipedia:", nep_titles, flush=True)
    collect(nep_titles, "nepal_wikipedia", manifest, limit=20)

    # 2) Foreign banknote categories on Wikimedia Commons.
    all_foreign: list[str] = []
    for category in FOREIGN_CATEGORIES:
        files = category_files(category, limit=10)
        print(category, "->", len(files), "files", flush=True)
        all_foreign.extend(files)
        time.sleep(1.0)
    # de-duplicate, keep order
    seen: set[str] = set()
    unique_foreign = []
    for title in all_foreign:
        if title not in seen:
            seen.add(title)
            unique_foreign.append(title)
    print("unique foreign candidates:", len(unique_foreign), flush=True)
    collect(unique_foreign, "foreign", manifest, limit=600)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("manifest written", manifest_path)


if __name__ == "__main__":
    main()
