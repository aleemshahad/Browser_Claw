"""X (Twitter) post playbook: pre-mapped intents, zero LLM decision tokens."""

from skills.playbook import Playbook, PlaybookStep

PLAYBOOK = Playbook(
    skill_id="x.post",
    platform="x",
    name="Publish an X post",
    description=(
        "Compose a verified X post. The publish step excludes Schedule controls "
        "so a draft can never be silently queued instead of posted."
    ),
    url="https://x.com/home",
    mode="contract",
    risk_level="high",
    inputs=("caption", "image_path"),
    outputs=("post_url",),
    steps=(
        PlaybookStep(action="OPEN_COMPOSER", intent="OPEN_COMPOSER"),
        PlaybookStep(action="WAIT_UNTIL", intent="WAIT_UNTIL",
                     condition="COMPOSER_READY", timeout_sec=30.0),
        PlaybookStep(action="ATTACH_MEDIA", intent="ATTACH_MEDIA",
                     text_key="image_path"),
        PlaybookStep(action="TYPE_CAPTION", intent="TYPE_CAPTION",
                     text_key="caption"),
        PlaybookStep(action="SUBMIT_POST", intent="SUBMIT_POST"),
        PlaybookStep(action="WAIT_UNTIL", intent="WAIT_UNTIL",
                     condition="POST_MOUNTED", timeout_sec=60.0),
        PlaybookStep(action="POST_FIRST_COMMENT", intent="POST_FIRST_COMMENT",
                     text_key="comment"),
    ),
)
