"""Gemini web UI playbook: draft text through the operator's logged-in tab."""

from skills.playbook import Playbook, PlaybookStep

RESPONSE_JS = """(() => {
  const nodes = Array.from(document.querySelectorAll(
    '.markdown, [data-testid="response-container"] .markdown, .response-content-text'));
  if (!nodes.length) return '';
  return (nodes[nodes.length - 1].innerText || '').trim();
})()"""

PLAYBOOK = Playbook(
    skill_id="gemini.draft",
    platform="gemini",
    name="Draft content in Gemini web UI",
    description=(
        "Use the operator's existing Gemini tab to draft a caption. The prompt "
        "comes from the local strategy/persona; no selector guessing at runtime."
    ),
    url="https://gemini.google.com/app",
    mode="direct",
    risk_level="low",
    inputs=("prompt",),
    outputs=("draft.txt",),
    steps=(
        PlaybookStep(action="NAVIGATE"),
        PlaybookStep(
            action="WAIT_UNTIL", selector="div[contenteditable='true'][role='textbox']",
            fallback_selectors=("textarea", "div[contenteditable='true']"),
            timeout_sec=25.0,
        ),
        PlaybookStep(action="TYPE", text_key="prompt",
                     selector="div[contenteditable='true'][role='textbox']",
                     fallback_selectors=("textarea", "div[contenteditable='true']")),
        PlaybookStep(action="CLICK", selector="button[aria-label*='Send' i], button[data-testid='send-button']",
                     fallback_selectors=("button[aria-label*='submit' i]",),
                     critical=False),
        PlaybookStep(action="WAIT_UNTIL", condition="GEMINI_RESPONSE",
                     js=RESPONSE_JS + " ? true : false", timeout_sec=120.0),
        PlaybookStep(action="EXTRACT", js=RESPONSE_JS, text_key="draft.txt"),
    ),
)
