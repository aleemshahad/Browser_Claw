"""Facebook post playbook: pre-mapped intents, zero LLM decision tokens."""

from skills.playbook import Playbook, PlaybookStep

PLAYBOOK = Playbook(
    skill_id="facebook.post",
    platform="facebook",
    name="Publish a Facebook post",
    description=(
        "Compose a verified Facebook post from a prepared caption and optional "
        "banner. Uses the verified contract runner and manual login session."
    ),
    url="https://www.facebook.com/",
    mode="contract",
    risk_level="high",
    inputs=("caption", "image_path"),
    outputs=("post_url",),
    steps=(
        PlaybookStep(action="OPEN_COMPOSER", intent="OPEN_COMPOSER",
                     note="Semantic composer discovery; no hardcoded trigger."),
        PlaybookStep(action="WAIT_UNTIL", intent="WAIT_UNTIL",
                     condition="COMPOSER_READY", timeout_sec=30.0),
        PlaybookStep(action="ATTACH_MEDIA", intent="ATTACH_MEDIA",
                     text_key="image_path",
                     note="Optional: omitted automatically when no artwork exists."),
        PlaybookStep(action="TYPE_CAPTION", intent="TYPE_CAPTION",
                     text_key="caption"),
        PlaybookStep(action="SUBMIT_POST", intent="SUBMIT_POST"),
        PlaybookStep(action="WAIT_UNTIL", intent="WAIT_UNTIL",
                     condition="POST_MOUNTED", timeout_sec=60.0,
                     note="Mandatory proof before any success is reported."),
        PlaybookStep(action="POST_FIRST_COMMENT", intent="POST_FIRST_COMMENT",
                     text_key="comment"),
    ),
)
