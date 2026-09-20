"""Role-to-skill mappings kept separate from planner logic."""

ROLE_SKILLS = {
    "social_media_manager": [
        "research_content_topics", "create_content_plan", "create_content_batch",
        "schedule_social_post", "monitor_engagement", "analyze_social_performance",
        "generate_social_report",
    ],
    "seo_specialist": ["research_content_topics", "analyze_social_performance", "generate_social_report"],
    "guest_post_outreach": ["research_content_topics", "create_content_batch", "generate_social_report"],
    "lead_generation_specialist": ["research_content_topics", "generate_social_report"],
    "data_researcher": ["research_content_topics", "generate_social_report"],
    "trading_researcher": ["research_content_topics", "analyze_social_performance", "generate_social_report"],
}
