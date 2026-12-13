
from yt_dlp import YoutubeDL


def get_yt_video_link(query, limit=5):

    options = {
        "quiet": True,
        "extract_flat": True,
        "skip_download": True,
        "noplaylist": True
    }

    with YoutubeDL(options) as ydl:
        results = ydl.extract_info(
            f"ytsearch{limit}:{query}",
            download=False
        )

    videos = results.get("entries", [])

    video_titles = []
    video_links = []

    for video in videos:
        if not video or not video.get("id"):
            continue

        video_titles.append(
            video.get("title", "Untitled video")
        )

        video_links.append(
            f"https://www.youtube.com/watch?v={video['id']}"
        )

    return video_titles, video_links
