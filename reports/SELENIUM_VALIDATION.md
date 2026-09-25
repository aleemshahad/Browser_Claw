# SELENIUM VALIDATION

- generated_at: 2026-09-22T09:01:47.598580+00:00
- execution layer: Selenium (attach-first port 9222, else auto-launch provisioned Chrome profile)
- dry_run: true (real navigation + observation, no consequential actions)

## Outcome labels
- **REAL VERIFIED**: real browser evidence proves the outcome.
- **NOT VERIFIED**: outcome not provable (auth wall / missing authenticated session / approval gate).
- **BLOCKED**: genuine blocker requiring a human.
- **FAILED**: real execution did not reach the target.

## Task results
- observe-facebook :: observe_platform_page [FAILED] evidence=0 — Browser navigation failed: Message: timeout: Timed out receiving message from renderer: 23.201
  (Session info: chrome=153.0.8010.52)
Stacktrace:
	chromedriver!GetHandleVerifier [0x7ff7b61f1035+5a95]

- inspect-facebook :: inspect_platform_state [BLOCKED] evidence=0 — 
- observe-linkedin :: observe_platform_page [FAILED] evidence=0 — Browser navigation failed: Message: timeout: Timed out receiving message from renderer: 25.137
  (Session info: chrome=153.0.8010.52)
Stacktrace:
	chromedriver!GetHandleVerifier [0x7ff7b61f1035+5a95]

- inspect-linkedin :: inspect_platform_state [BLOCKED] evidence=0 — 
- observe-instagram :: observe_platform_page [REAL VERIFIED] evidence=2 — Real page observed: platform=instagram url=https://www.instagram.com/ title=Instagram readyState=complete
- inspect-instagram :: inspect_platform_state [NOT VERIFIED] evidence=2 — Account inspection blocked by authentication wall for instagram: login markers in page text: ['password', 'forgot password']
- social_media_manager-research_content_topics :: research_content_topics [BLOCKED] evidence=0 — 
- social_media_manager-monitor_engagement :: monitor_engagement [BLOCKED] evidence=0 — 
- social_media_manager-create_content_plan :: create_content_plan [BLOCKED] evidence=0 — 
- social_media_manager-create_content_batch :: create_content_batch [BLOCKED] evidence=0 — 
- social_media_manager-analyze_social_performance :: analyze_social_performance [BLOCKED] evidence=0 — 
- social_media_manager-generate_social_report :: generate_social_report [BLOCKED] evidence=0 — 
- social_media_manager-schedule_social_post :: schedule_social_post [BLOCKED] evidence=0 — 
- inspect-instagram-followup-b7d0de :: authenticate_platform [BLOCKED] evidence=0 — 

## Classification
- REAL VERIFIED: 1
- NOT VERIFIED: 1
- BLOCKED: 10

## Verdict: mixed outcome — honest NOT VERIFIED / BLOCKED recorded