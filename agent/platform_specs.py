"""Per-platform browser specs for the BrowserClaw v09 autonomous loop.

Each platform entry owns the selectors and behavior the supervisor needs:
  - `url`      : home page to open when no tab exists yet
  - `triggers` : controls that open the composer (feed -> compose view)
  - `composer` : the editable textbox to type into
  - `post`     : the button that publishes
  - `closed`   : a selector proving the composer closed after publishing
    - `media`    : attachment trigger and hidden image input
    - `comment`  : first-comment triggers, editor, submit and verification hooks

Selectors are ordered candidate lists because these UIs change often; the
supervisor walks them in order and uses the first one that exists.
"""

from typing import Any, Dict, List

FACEBOOK: Dict[str, Any] = {
    "url": "https://www.facebook.com/",
    "max_chars": 5000,
    # `div[aria-label="Create a post"]` is only a `role="region"` heading wrapper;
    # pressing it does nothing. The real trigger is the profile-agnostic
    # "What's on your mind, <name>?" box, matched by text in `trigger_text`.
    "triggers": [
        'div[role="button"][aria-label*="on your mind" i]',
    ],
    "trigger_text": "on your mind",
    "composer": [
        'div[role="dialog"] div[role="textbox"][contenteditable="true"]',
        'div[role="textbox"][contenteditable="true"]',
        'div[contenteditable="true"][role="textbox"]',
    ],
    "post": [
        'div[aria-label="Post"]',
        'div[role="button"][aria-label="Post"]',
        'span[aria-label="Post"]',
    ],
    "closed": 'div[role="dialog"]:has(div[role="textbox"][contenteditable="true"])',
    "url_hint": "facebook.com",
    "media": {
        "triggers": ['div[aria-label*="Photo/video" i]', '[aria-label*="Add photos" i]'],
        "file_input": 'input[type="file"][accept*="image" i]',
    },
    "comment": {
        "triggers": ['div[aria-label="Comment"]', '[aria-label="Comment"][role="button"]'],
        "box": ['div[role="textbox"][aria-label*="comment" i]'],
        "submit": ['div[aria-label="Comment"][role="button"]', 'div[aria-label="Comment"]'],
        "submit_text": "Comment",
        "verify": ['div[role="article"]'],
    },
    "permalink": ['a[href*="/posts/"]', 'a[href*="/permalink/"]', 'a[href*="/videos/"]'],
    "post_container": ['div[role="article"]'],
}

X: Dict[str, Any] = {
    "url": "https://x.com/compose/post",
    # X rejects anything past 280 characters, so keep a safety margin and cut
    # the idea to a post length that always fits.
    "max_chars": 270,
    "triggers": [
        '[data-testid="SideNav_NewTweetButton"]',
        'a[href="/compose/post"]',
        '[data-testid="tweetTextarea_0"]',
        'div[role="textbox"][contenteditable="true"]',
    ],
    "composer": [
        '[data-testid="tweetTextarea_0"]',
        'div[role="textbox"][contenteditable="true"]',
        'div[contenteditable="true"][role="textbox"]',
    ],
    "post": [
        '[data-testid="tweetButton"]',
        '[data-testid="tweetButtonInline"]',
        'div[role="button"][data-testid="tweetButton"]',
        'span[data-testid="tweetButton"]',
    ],
    "closed": '[data-testid="tweetTextarea_0"]',
    "url_hint": "x.com",
    "media": {
        "triggers": ['[data-testid="attachments"]', 'button[aria-label*="Add photos" i]'],
        "file_input": 'input[type="file"][accept*="image" i], input[data-testid="fileInput"]',
    },
    "comment": {
        "triggers": ['div[role="button"][data-testid="reply"]', '[data-testid="reply"]'],
        "box": ['div[role="textbox"][data-testid="tweetTextarea_0"]', '[data-testid="tweetTextarea_0"]', 'div[role="textbox"]'],
        "submit": ['[data-testid="tweetButton"]', '[data-testid="tweetButtonInline"]'],
        "submit_text": "",
        "verify": ['article[data-testid="tweet"]'],
    },
    "permalink": ['a[href*="/status/"]'],
    "post_container": ['article[data-testid="tweet"]'],
}

LINKEDIN: Dict[str, Any] = {
    # The share/compose route mounts the editor directly. The /feed/ page is a
    # far heavier hydration whose main thread rarely goes idle, which starves
    # CDP evaluation, so the cycle goes straight to the composer.
    "url": "https://www.linkedin.com/sharing/compose",
    "alt_url": "https://www.linkedin.com/feed/",
    "max_chars": 1300,
    # LinkedIn renders its editor with hashed class names, so the ProseMirror
    # role/class pair and the label-text "Post" button are the stable hooks.
    "triggers": [
        'div.share-art-feed__trigger',
        '[aria-label*="Start a post" i]',
    ],
    "composer": [
        'div[role="textbox"].tiptap.ProseMirror[contenteditable="true"]',
        'div.tiptap.ProseMirror[contenteditable="true"]',
        'div[role="textbox"].ProseMirror[contenteditable="true"]',
        'div[contenteditable="true"][role="textbox"]',
    ],
    "post": [
        'button.share-actions__primary-action',
        'button[aria-label="Post"]',
        'div.share-box-v2__actions button',
    ],
    "next_post": ['button.share-actions__primary-action', 'button[aria-label="Next"]'],
    "next_post_text": "Next",
    "post_text": "Post",
    "trigger_text": "Start a post",
    "closed": 'div.tiptap.ProseMirror[contenteditable="true"]',
    "url_hint": "linkedin.com",
    "media": {
        "triggers": ['button[aria-label*="Add media" i]', 'button[aria-label*="Add a photo" i]'],
        "file_input": 'input[type="file"][accept*="image" i]',
    },
    "comment": {
        "triggers": ['button[aria-label*="Comment" i]', 'button.comment-button'],
        "box": ['div.comments-comment-box div[role="textbox"]'],
        "submit": ['button.comment-post-submit', 'button[type="submit"]'],
        "submit_text": "Comment",
        "verify": ['div.comments-comment-item', 'div.comments-comment-list__comment-item'],
    },
    "permalink": ['a[href*="/feed/update/"]', 'a[href*="/posts/"]'],
    "post_container": ['div.feed-shared-update-v2'],
}

PLATFORMS: Dict[str, Dict[str, Any]] = {
    "facebook": FACEBOOK,
    "x": X,
    "linkedin": LINKEDIN,
}


def get_spec(platform: str) -> Dict[str, Any]:
    """Return the spec for a platform, or the Facebook spec as a safe default."""
    return PLATFORMS.get(str(platform).lower(), FACEBOOK)


def get_comment_spec(platform: str) -> Dict[str, Any]:
    """Return a platform's comment hooks from its registry entry."""
    return get_spec(platform).get("comment", {})


def get_permalink_selectors(platform: str) -> List[str]:
    """Return permalink hooks from the platform's registry entry."""
    return get_spec(platform).get("permalink", [])


def fit_text(text: str, platform: str) -> str:
    """Trim text to the platform's character budget on a word boundary.

    X hard-fails past 280 characters, and posting over a limit wastes a whole
    cycle, so every caption is fitted before it reaches a composer. Cutting at
    the last space avoids publishing a half-word.
    """
    limit = int(get_spec(platform).get("max_chars", 5000))
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    clipped = clean[:limit]
    if " " in clipped:
        clipped = clipped[: clipped.rfind(" ")]
    logger_cut = f"[{platform}] trimmed {len(clean)} -> {len(clipped)} chars"
    print(logger_cut)
    return clipped.strip()


def first_present(candidates: List[str]) -> str:
    return candidates[0] if candidates else ""
