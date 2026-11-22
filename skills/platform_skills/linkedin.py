"""LinkedIn post playbook: pre-mapped intents, zero LLM decision tokens."""

from skills.playbook import Playbook, PlaybookStep

PLAYBOOK = Playbook(
    skill_id="linkedin.post",
    platform="linkedin",
    name="Publish a LinkedIn post",
    description=(
        "Compose a verified LinkedIn post. The contract runner handles the "
        "Next -> Post transition and verifies the mounted post."
    ),
    url="https://www.linkedin.com/feed/",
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
