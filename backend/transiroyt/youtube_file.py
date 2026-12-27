"""Download one YouTube or Bilibili video for offline dubbing.

A video without original-language captions is downloaded alone; the file job
then transcribes its speech.

Extraction runs in a child process so cancellation also stops network work.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx

from .captions import CaptionError, _youtube_options, parse_json3, select_track
from .download_progress import run_download, worker_args, write_progress
from .errors import FileDubbingError
from .process import ProcessError
from .subtitle_files import format_srt
from .youtube_access import FALLBACK_CLIENT, SIGN_IN_MESSAGE, needs_sign_in

GENERIC_MESSAGE = "動画・字幕を取得できませんでした。時間をおいて再試行してください。"
RATE_LIMIT_MESSAGE = (
    "動画サイトが取得を制限しています（HTTP 429）。"
    "時間をおいて再試行してください。制限が続く場合は、動画ファイルとSRT字幕を指定してください。"
)
BILIBILI_VIDEO = "https://www.bilibili.com/video/"
BILIBILI_SHORT = "https://b23.tv/"


def youtube_video_id(url: str) -> str:
    try:
        parsed = urlparse(url.strip())
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in {"https", "http"} or parsed.username or parsed.password or parsed.port:
            raise ValueError
        if host in {"youtu.be", "www.youtu.be"}:
            video_id = parsed.path.removeprefix("/")
        elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
            if parsed.path == "/watch":
                video_id = parse_qs(parsed.query).get("v", [""])[0]
            else:
                match = re.fullmatch(r"/(?:shorts|embed|live)/([A-Za-z0-9_-]{11})/?", parsed.path)
                video_id = match[1] if match else ""
        else:
            raise ValueError
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            raise ValueError
        return video_id
    except ValueError as exc:
        raise FileDubbingError("YouTubeの動画URLを指定してください。") from exc


def normalize_video_url(text: str) -> str:
    urls = re.findall(r"https?://[^\s<>【】]+", text, flags=re.IGNORECASE)
    try:
        url, = urls
        parsed = urlparse(url)
        if parsed.username or parsed.password or parsed.port:
            raise ValueError
        if parsed.hostname == "b23.tv" and re.fullmatch(r"/[A-Za-z0-9]+/?", parsed.path):
            return BILIBILI_SHORT + parsed.path.strip("/")
        if parsed.hostname in {"bilibili.com", "www.bilibili.com", "m.bilibili.com"}:
            match = re.fullmatch(r"/video/(BV[A-Za-z0-9]{10}|av[0-9]+)/?", parsed.path)
            if match:
                part = parse_qs(parsed.query).get("p", [""])[-1]
                suffix = f"?p={part}" if re.fullmatch(r"[1-9][0-9]*", part) else ""
                return BILIBILI_VIDEO + match[1] + suffix
        return f"https://www.youtube.com/watch?v={youtube_video_id(url)}"
    except (ValueError, FileDubbingError) as exc:
        raise FileDubbingError("YouTubeまたはBilibiliの動画URLを1件指定してください。") from exc


def resolve_bilibili_short_url(url: str) -> str:
    try:
        with httpx.stream("GET", url, timeout=15, follow_redirects=False) as response:
            if response.status_code == 429:
                raise FileDubbingError(RATE_LIMIT_MESSAGE)
            location = response.headers.get("location") if response.is_redirect else None
    except httpx.RequestError:
        location = None
    if location:
        try:
            target = normalize_video_url(location)
        except FileDubbingError:
            target = ""
        if target.startswith(BILIBILI_VIDEO):
            return target
    raise FileDubbingError("Bilibiliの短縮リンクを開けませんでした。動画URLを確認してください。")


class _QuietLogger:
    # yt-dlp errors can contain signed media URLs; the worker reports safe errors.
    def debug(self, message):
        pass

    info = debug
    warning = debug
    error = debug


class VideoDownloadProgress:
    def __init__(self, path):
        self.path = path
        self.downloaded, self.totals = {}, {}
        self.last_report = 0.0
        self.speed = None

    def report(self, state, *, force=False):
        import time
        if not force and time.monotonic() - self.last_report < 0.2:
            return
        total = sum(self.totals.values()) if self.totals and all(self.totals.values()) else None
        write_progress(self.path, {"resource": "youtube", "state": state,
                       "downloaded": sum(self.downloaded.values()), "total": total,
                       "speed": self.speed if state == "downloading" else None,
                       "eta": max(0, total - sum(self.downloaded.values())) / self.speed
                       if total and self.speed and state == "downloading" else None})
        self.last_report = time.monotonic()

    def formats(self, info):
        for item in info.get("requested_formats") or [info]:
            key = item.get("format_id", "media")
            self.totals[key] = item.get("filesize") or item.get("filesize_approx")
            self.downloaded[key] = 0
        self.report("downloading", force=True)

    def hook(self, status):
        self.speed = status.get("speed")
        key = status.get("info_dict", {}).get("format_id", "media")
        self.downloaded[key] = status.get("downloaded_bytes", 0)
        self.totals[key] = status.get("total_bytes") or status.get("total_bytes_estimate") or self.totals.get(key)
        if status["status"] == "finished" and self.downloaded[key]:
            self.totals[key] = self.downloaded[key]
        self.report("downloading", force=status["status"] == "finished")


YOUTUBE_QUALITIES = ("best", "2160", "1440", "1080", "720", "480", "360")


def video_format(quality, *, bilibili=False):
    if quality not in YOUTUBE_QUALITIES:
        raise FileDubbingError("ダウンロード画質を選び直してください。")
    if quality == "best":
        return "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"
    limit = f"[height<={quality}]"
    if bilibili:
        # Bilibili labels portrait formats by width (e.g. 360x640 is 360p).
        width = f"[width<={quality}]"
        return f"(bv*{limit}/bv*{width})+ba/b{limit}/b{width}"
    # Apply the ceiling to every video fallback; audio quality is independent.
    return f"bv*{limit}+ba/b{limit}"


def download_once(settings, url, directory, language, client=None, *, quality="best"):
    import yt_dlp

    progress = VideoDownloadProgress(directory / "download-progress.json")
    progress.report("checking", force=True)
    options = _youtube_options(settings, client)
    is_bilibili = url.startswith(BILIBILI_VIDEO)
    options.update({"skip_download": False, "format": video_format(quality, bilibili=is_bilibili),
                    "merge_output_format": "mp4", "logger": _QuietLogger(), "progress_hooks": [progress.hook], "outtmpl": str(directory / "source.%(ext)s"),
                    "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}]})
    if is_bilibili:
        # Some Bilibili CDNs reject requests without an explicit byte range.
        options["http_chunk_size"] = 4 * 1024 * 1024
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)
        if info.get("is_live") or info.get("live_status") in {"is_live", "is_upcoming", "post_live"}:
            raise CaptionError("生配信には未対応です。字幕が確定した通常動画を指定してください。")
        lang, cues = (None, None) if is_bilibili else youtube_captions(ydl, info, language)
        # Fetch captions before downloading a potentially large video.
        progress.formats(info)
        ydl.process_info(info)
        progress.report("processing", force=True)
        video = directory / "source.mp4"
        if not video.is_file():
            raise FileDubbingError("動画をMP4として保存できませんでした。")
        if cues:
            (directory / "source.srt").write_text(format_srt(cues), encoding="utf-8")
        progress.report("complete", force=True)
        return {"language": lang and lang.removesuffix("-orig"), "subtitles": cues is not None,
                "title": info.get("title") or info.get("id"),
                "uploader": info.get("channel") or info.get("uploader"),
                "thumbnail_url": info.get("thumbnail")}


def youtube_captions(ydl, info, language):
    try:
        lang, url, _ = select_track(info, language)
    except CaptionError:
        return None, None
    with ydl.urlopen(url) as response:
        raw = response.read(20 * 1024 * 1024)
    try:
        cues = parse_json3(json.loads(raw))
    except (ValueError, TypeError, KeyError) as exc:
        raise CaptionError("YouTubeの字幕データを読み取れませんでした。") from exc
    if not cues:
        raise CaptionError("YouTubeから空の字幕が返されました。")
    return lang, cues


async def download_video(settings, url, directory, language="auto", *, quality="best", progress=None):
    video_format(quality)
    directory.mkdir(parents=True, exist_ok=True)
    args = worker_args("transiroyt.youtube_file", url, directory,
                       language, settings.root, settings.cookies_browser or "", quality)
    try:
        await run_download(args, directory / "download-progress.json", progress)
    except ProcessError as exc:
        # Worker only writes a user-facing error on stderr; never expose signed URLs.
        raise FileDubbingError(str(exc)) from exc
    except TimeoutError as exc:
        raise FileDubbingError("動画の取得が制限時間を超えました。再試行してください。") from exc
    return json.loads((directory / "metadata.json").read_text())


def main():
    import yt_dlp
    from yt_dlp.networking.exceptions import HTTPError

    from .config import Settings

    url, directory, language, root, cookies, quality = sys.argv[1:]
    settings = Settings(root=Path(root), cookies_browser=cookies or None)
    try:
        url = normalize_video_url(url)
        if url.startswith(BILIBILI_SHORT):
            url = resolve_bilibili_short_url(url)
        is_youtube = not url.startswith(BILIBILI_VIDEO)
        try:
            metadata = download_once(settings, url, Path(directory), language, quality=quality)
        except yt_dlp.utils.YoutubeDLError as exc:
            if not is_youtube or not needs_sign_in(exc):
                raise FileDubbingError(_download_error_message(exc, is_youtube)) from exc
            try:
                metadata = download_once(settings, url, Path(directory), language, FALLBACK_CLIENT, quality=quality)
            except yt_dlp.utils.YoutubeDLError as fallback:
                raise FileDubbingError(_download_error_message(fallback, is_youtube)) from fallback
        (Path(directory) / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False))
    except (FileDubbingError, CaptionError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except HTTPError as exc:
        print(RATE_LIMIT_MESSAGE if exc.status == 429 else GENERIC_MESSAGE, file=sys.stderr)
        return 1
    except Exception:
        print(GENERIC_MESSAGE, file=sys.stderr)
        return 1
    return 0


def _download_error_message(error, is_youtube):
    # yt-dlp wraps media download HTTP failures in DownloadError; caption
    # requests made through urlopen raise HTTPError directly instead.
    if re.search(r"\bHTTP Error 429\b", str(error)):
        return RATE_LIMIT_MESSAGE
    return SIGN_IN_MESSAGE if is_youtube and needs_sign_in(error) else GENERIC_MESSAGE


if __name__ == "__main__":
    sys.exit(main())
