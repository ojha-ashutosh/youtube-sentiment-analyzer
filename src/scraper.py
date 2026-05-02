"""
YouTube Comment Scraper
Uses YouTube Data API v3 to collect comments from videos.
Falls back to web scraping with requests + BeautifulSoup when needed.
"""

import time
import logging
import requests
import pandas as pd
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
from urllib.parse import urlencode

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class YouTubeCommentScraper:
    """
    Scrapes YouTube comments using the YouTube Data API v3.
    Requires a valid API key from Google Cloud Console.
    """

    BASE_URL = "https://www.googleapis.com/youtube/v3"

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    def get_video_ids_from_channel(self, channel_id: str, max_results: int = 50) -> List[str]:
        """Fetch video IDs from a YouTube channel."""
        video_ids = []
        params = {
            "key": self.api_key,
            "channelId": channel_id,
            "part": "snippet,id",
            "order": "date",
            "maxResults": 50,
            "type": "video",
        }

        while len(video_ids) < max_results:
            resp = self.session.get(f"{self.BASE_URL}/search", params=params)
            resp.raise_for_status()
            data = resp.json()

            for item in data.get("items", []):
                if item["id"]["kind"] == "youtube#video":
                    video_ids.append(item["id"]["videoId"])

            next_page = data.get("nextPageToken")
            if not next_page or len(video_ids) >= max_results:
                break
            params["pageToken"] = next_page
            time.sleep(0.5)

        logger.info(f"Found {len(video_ids)} videos for channel {channel_id}")
        return video_ids[:max_results]

    def scrape_comments(
        self,
        video_id: str,
        max_comments: int = 500,
        include_replies: bool = False,
    ) -> List[Dict]:
        """
        Scrape comments from a single YouTube video.

        Args:
            video_id: YouTube video ID (e.g., 'dQw4w9WgXcQ')
            max_comments: Maximum number of comments to retrieve
            include_replies: Whether to include reply comments

        Returns:
            List of comment dictionaries
        """
        comments = []
        params = {
            "key": self.api_key,
            "videoId": video_id,
            "part": "snippet",
            "maxResults": 100,
            "textFormat": "plainText",
            "order": "relevance",
        }

        while len(comments) < max_comments:
            try:
                resp = self.session.get(f"{self.BASE_URL}/commentThreads", params=params)
                resp.raise_for_status()
                data = resp.json()

                for item in data.get("items", []):
                    top = item["snippet"]["topLevelComment"]["snippet"]
                    comments.append({
                        "video_id": video_id,
                        "comment_id": item["id"],
                        "text": top["textDisplay"],
                        "author": top["authorDisplayName"],
                        "likes": top["likeCount"],
                        "published_at": top["publishedAt"],
                        "updated_at": top["updatedAt"],
                        "reply_count": item["snippet"]["totalReplyCount"],
                        "is_reply": False,
                    })

                    # Optionally collect replies
                    if include_replies and item["snippet"]["totalReplyCount"] > 0:
                        replies = self._get_replies(item["id"])
                        comments.extend(replies)

                next_page = data.get("nextPageToken")
                if not next_page or len(comments) >= max_comments:
                    break
                params["pageToken"] = next_page
                time.sleep(0.3)

            except requests.HTTPError as e:
                logger.error(f"HTTP error for video {video_id}: {e}")
                break

        logger.info(f"Scraped {len(comments)} comments from video {video_id}")
        return comments[:max_comments]

    def _get_replies(self, parent_id: str) -> List[Dict]:
        """Fetch replies to a top-level comment."""
        replies = []
        params = {
            "key": self.api_key,
            "parentId": parent_id,
            "part": "snippet",
            "maxResults": 100,
            "textFormat": "plainText",
        }
        try:
            resp = self.session.get(f"{self.BASE_URL}/comments", params=params)
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("items", []):
                s = item["snippet"]
                replies.append({
                    "comment_id": item["id"],
                    "text": s["textDisplay"],
                    "author": s["authorDisplayName"],
                    "likes": s["likeCount"],
                    "published_at": s["publishedAt"],
                    "updated_at": s["updatedAt"],
                    "reply_count": 0,
                    "is_reply": True,
                })
        except Exception as e:
            logger.warning(f"Could not fetch replies for {parent_id}: {e}")
        return replies

    def scrape_multiple_videos(
        self,
        video_ids: List[str],
        max_per_video: int = 500,
    ) -> pd.DataFrame:
        """
        Scrape comments from multiple videos and return as a DataFrame.

        Args:
            video_ids: List of YouTube video IDs
            max_per_video: Max comments to collect per video

        Returns:
            Combined DataFrame of all comments
        """
        all_comments = []
        for i, vid_id in enumerate(video_ids, 1):
            logger.info(f"[{i}/{len(video_ids)}] Scraping video: {vid_id}")
            comments = self.scrape_comments(vid_id, max_comments=max_per_video)
            all_comments.extend(comments)
            time.sleep(1)  # Respectful rate limiting

        df = pd.DataFrame(all_comments)
        df.drop_duplicates(subset=["comment_id"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        logger.info(f"Total unique comments collected: {len(df)}")
        return df

    def save_raw(self, df: pd.DataFrame, path: str = "data/raw_comments.csv") -> None:
        """Save raw scraped comments to CSV."""
        df.to_csv(path, index=False)
        logger.info(f"Raw comments saved to {path}")


# ---------------------------------------------------------------------------
# Fallback: BeautifulSoup-based scraper (for demonstration / non-API use)
# ---------------------------------------------------------------------------

class BSYouTubeScraper:
    """
    Lightweight scraper using requests + BeautifulSoup.
    NOTE: YouTube renders comments via JavaScript; this works on the initial
    HTML page metadata only. For full comment scraping without an API key,
    pair this with Selenium or use the API-based scraper above.
    """

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        })

    def get_video_metadata(self, video_id: str) -> Dict:
        """Scrape basic metadata from a YouTube video page."""
        url = f"https://www.youtube.com/watch?v={video_id}"
        try:
            resp = self.session.get(url, timeout=10)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")

            title_tag = soup.find("meta", property="og:title")
            desc_tag = soup.find("meta", property="og:description")

            return {
                "video_id": video_id,
                "title": title_tag["content"] if title_tag else "N/A",
                "description": desc_tag["content"] if desc_tag else "N/A",
                "url": url,
            }
        except Exception as e:
            logger.error(f"Failed to scrape metadata for {video_id}: {e}")
            return {}
