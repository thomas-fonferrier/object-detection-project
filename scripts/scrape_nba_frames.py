#!/usr/bin/env python3
"""
Extrait des images (frames) à partir de vidéos YouTube de la chaîne NBA.

Dépendances :
  pip install yt-dlp opencv-python tqdm
  ffmpeg doit être installé sur le système (brew install ffmpeg).

Exemples :
  python scripts/scrape_nba_frames.py --max-videos 5 --every-sec 5
  python scripts/scrape_nba_frames.py --query "NBA highlights" --max-videos 10
  python scripts/scrape_nba_frames.py --url "https://www.youtube.com/watch?v=XXXX"
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
from tqdm import tqdm

# Chaîne officielle NBA
NBA_CHANNEL = "https://www.youtube.com/@NBA/videos"
DEFAULT_OUT = Path("data/raw/images")


def check_deps() -> None:
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg introuvable. Installe-le (ex. : brew install ffmpeg).")
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        sys.exit("yt-dlp manquant. Installe-le : pip install yt-dlp")


def list_video_urls(channel_url: str, max_videos: int, query: str | None) -> list[str]:
    """Récupère des URLs de vidéos sur la chaîne NBA (optionnellement filtrées)."""
    import yt_dlp

    ydl_opts = {
        "quiet": True,
        "extract_flat": True,
        "skip_download": True,
        "playlistend": max_videos * 3 if query else max_videos,
    }

    target = f"ytsearch{max_videos * 3}:{query} site:youtube.com/@NBA" if query else channel_url

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(target, download=False)

    entries = info.get("entries") or []
    urls: list[str] = []
    for entry in entries:
        if not entry:
            continue
        vid = entry.get("id") or entry.get("url")
        if not vid:
            continue
        if vid.startswith("http"):
            urls.append(vid)
        else:
            urls.append(f"https://www.youtube.com/watch?v={vid}")
        if len(urls) >= max_videos:
            break
    return urls


def download_video(url: str, tmp_dir: Path) -> Path | None:
    """Télécharge une vidéo en mp4 basse résolution dans tmp_dir."""
    import yt_dlp

    outtmpl = str(tmp_dir / "%(id)s.%(ext)s")
    ydl_opts = {
        # vidéo seule (le son est inutile, YouTube ne le fournit plus dans le même fichier), H.264 pour OpenCV
        "format": "bestvideo[height<=720][vcodec^=avc1]/bestvideo[height<=720]/best[height<=720]/best",
        "outtmpl": outtmpl,
        "quiet": True,
        "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = Path(ydl.prepare_filename(info))
            if not path.exists():
                # parfois l'extension réelle diffère
                candidates = list(tmp_dir.glob(f"{info['id']}.*"))
                path = candidates[0] if candidates else path
            return path if path.exists() else None
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] téléchargement échoué ({url}) : {exc}")
        return None


def extract_frames(video_path: Path, out_dir: Path, every_sec: float, max_frames: int) -> int:
    """Sauve une frame toutes les `every_sec` secondes."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [skip] ouverture impossible : {video_path}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(fps * every_sec), 1)
    video_id = video_path.stem
    # garde un id safe pour les noms de fichiers
    video_id = re.sub(r"[^A-Za-z0-9_-]", "", video_id)[:32] or "vid"

    saved = 0
    idx = 0
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            name = f"nba_{video_id}_{saved:04d}.jpg"
            cv2.imwrite(str(out_dir / name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            saved += 1
        idx += 1

    cap.release()
    return saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scrape de frames depuis la chaîne YouTube NBA.")
    p.add_argument("--channel", default=NBA_CHANNEL, help="URL de la chaîne / onglet vidéos")
    p.add_argument("--url", default=None, help="URL d'une seule vidéo (ignore le listing)")
    p.add_argument("--query", default=None, help="Filtre de recherche optionnel (ex. highlights)")
    p.add_argument("--max-videos", type=int, default=5, help="Nombre de vidéos à traiter")
    p.add_argument("--every-sec", type=float, default=5.0, help="Intervalle entre deux frames (s)")
    p.add_argument("--max-frames", type=int, default=40, help="Frames max par vidéo")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Dossier de sortie des images")
    return p.parse_args()


def main() -> None:
    check_deps()
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.url:
        urls = [args.url]
    else:
        print(f"Listing des vidéos ({args.channel})…")
        urls = list_video_urls(args.channel, args.max_videos, args.query)
        if not urls:
            sys.exit("Aucune vidéo trouvée.")
        print(f"{len(urls)} vidéo(s) sélectionnée(s).")

    total = 0
    with tempfile.TemporaryDirectory(prefix="nba_yt_") as tmp:
        tmp_dir = Path(tmp)
        for url in tqdm(urls, desc="Vidéos"):
            print(f"\n→ {url}")
            video = download_video(url, tmp_dir)
            if video is None:
                continue
            n = extract_frames(video, args.out, args.every_sec, args.max_frames)
            print(f"  {n} frame(s) extraites")
            total += n
            # libère l'espace disque au fil de l'eau
            video.unlink(missing_ok=True)

    print(f"\nTerminé : {total} image(s) dans {args.out.resolve()}")


if __name__ == "__main__":
    main()
