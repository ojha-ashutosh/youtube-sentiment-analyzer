"""
generate_demo_data.py
Generates a synthetic dataset of 30,000+ YouTube-style comments
so the project can be run without a YouTube API key.

Run: python generate_demo_data.py
"""

import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)
np.random.seed(42)

# -----------------------------------------------------------------------
# Comment templates by sentiment
# -----------------------------------------------------------------------
POSITIVE = [
    "This is absolutely amazing content, keep it up!",
    "Hands down the best video I've seen this year.",
    "You explain things so clearly, subscribed immediately!",
    "This helped me so much, thank you for making this!",
    "Been watching for years and the quality just keeps improving.",
    "Legitimately one of the most informative channels out there.",
    "Wow I learned something new today, appreciate the effort!",
    "Great video! The editing is super clean and the pacing is perfect.",
    "This deserves way more views, criminally underrated channel.",
    "Already shared this with my whole team, so useful!",
    "You're a legend for putting this together for free.",
    "Exactly what I was looking for, saved me hours of research!",
    "The production quality on this channel is top tier.",
    "This channel consistently delivers quality — never disappoints.",
    "This video genuinely changed my perspective, thank you.",
    "Perfect explanation, finally makes sense after your breakdown.",
    "I cannot stress enough how helpful this content is for beginners.",
    "Keep doing what you're doing, this is genuinely valuable.",
    "Been struggling with this concept for months and you nailed it!",
    "The examples you used made it so much easier to understand.",
    "Love the no-nonsense approach, straight to the point!",
    "This went way beyond my expectations. Fantastic work.",
    "Such a refreshing perspective, really enjoyed this one.",
    "Clear, concise, and comprehensive — exactly what I needed.",
    "You deserve every subscriber you have, quality content!",
]

NEGATIVE = [
    "This is completely wrong, stop spreading misinformation.",
    "I've never wasted 15 minutes of my life like this before.",
    "The audio quality is terrible and it's impossible to follow.",
    "Clickbait title with absolutely no substance in the video.",
    "This is literally the worst tutorial I have ever seen.",
    "Nothing you said matches what actually happens in practice.",
    "You clearly don't understand the topic you're talking about.",
    "Disliked and reported. This is just straight up misinformation.",
    "I followed these steps exactly and it completely broke my setup.",
    "Why would anyone upload something this poorly researched?",
    "The editing gives me a headache and the pacing is terrible.",
    "Total waste of time. Skip this and find a better resource.",
    "You've been saying the same thing for 20 minutes with zero progress.",
    "All style, no substance. Disappointed after all the hype.",
    "This advice is dangerously misleading for beginners.",
    "Couldn't even make it past the intro, so painfully boring.",
    "I can't believe this has so many views, quality is awful.",
    "Stop recycling the same content from 3 years ago.",
    "The constant self-promotion ruins what little value this had.",
    "Felt condescending and oversimplified. Not helpful at all.",
]

NEUTRAL = [
    "First time watching this channel, still figuring out if I like it.",
    "Interesting take, I see it differently but I get your point.",
    "Is there a follow-up video planned for the advanced topics?",
    "What software do you use for the animations?",
    "I've seen similar videos but this one covers a different angle.",
    "Came here from another channel, decent content overall.",
    "The topic is alright, nothing I haven't heard before though.",
    "Not sure I agree with everything but some good points were made.",
    "Can someone point me to the dataset mentioned in the video?",
    "Watched at 1.5x speed, got the gist of it.",
    "Average video. Does what it says in the title, nothing more.",
    "I'm on the fence about this approach, need to try it myself.",
    "What's the difference between this and the previous method?",
    "Been seeing a lot of content on this lately, seems popular.",
    "Nice overview but I wish there were more practical examples.",
    "Could you do a video comparing this to alternative approaches?",
    "Decent introduction. Might revisit when I'm further along.",
    "Watched half of it, pausing to try it out myself.",
    "Some parts were clear, others left me more confused than before.",
    "The information is fine but the delivery is a bit dry.",
]

VIDEO_IDS = [f"vid_{i:04d}" for i in range(50)]
CHANNEL_IDS = [f"channel_{i:02d}" for i in range(5)]
AUTHORS = [f"user_{i:05d}" for i in range(2000)]


def _random_date() -> str:
    base = datetime(2024, 1, 1)
    delta = timedelta(days=random.randint(0, 365), hours=random.randint(0, 23))
    return (base + delta).isoformat() + "Z"


def _generate_comment(sentiment: str) -> str:
    templates = {"positive": POSITIVE, "negative": NEGATIVE, "neutral": NEUTRAL}[sentiment]
    text = random.choice(templates)
    # Occasionally add filler or emoji-like tokens to make it more realistic
    if random.random() < 0.15:
        text = text + " " + random.choice(["!!!", "lol", "omg", "tbh", "ngl", "fr fr"])
    if random.random() < 0.08:
        text = text * random.randint(2, 3)  # Repeated comments (real pattern)
    return text


def generate_dataset(n_samples: int = 32_000) -> pd.DataFrame:
    # Realistic class imbalance: ~60% positive, ~20% negative, ~20% neutral
    sentiments = random.choices(
        ["positive", "negative", "neutral"],
        weights=[0.60, 0.20, 0.20],
        k=n_samples,
    )

    rows = []
    for i, sentiment in enumerate(sentiments):
        video_id = random.choice(VIDEO_IDS)
        rows.append({
            "comment_id": f"cmt_{i:06d}",
            "video_id": video_id,
            "author": random.choice(AUTHORS),
            "text": _generate_comment(sentiment),
            "likes": int(np.random.exponential(scale=10)),
            "reply_count": int(np.random.exponential(scale=2)),
            "published_at": _random_date(),
            "is_reply": random.random() < 0.3,
            "label": sentiment,
        })

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    print("Generating synthetic dataset...")
    df = generate_dataset(n_samples=32_000)
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/raw_comments.csv", index=False)
    print(f"Dataset saved: data/raw_comments.csv")
    print(f"Shape: {df.shape}")
    print(f"\nLabel distribution:")
    print(df["label"].value_counts())
    print(f"\nSample comments:")
    for label in ["positive", "negative", "neutral"]:
        sample = df[df["label"] == label].sample(1)["text"].iloc[0]
        print(f"  [{label}] {sample}")
