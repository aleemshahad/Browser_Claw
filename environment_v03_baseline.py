"""
NEXUS Tiny AI Automation Brain V0.3 - Realistic Environment
==============================================================

Phase C: Design realistic environment with overlapping and ambiguous scenarios.

This environment replaces the trivial V0.2 dataset with realistic scenarios
that have overlapping feature ranges and genuine ambiguity.
"""

import random
from typing import Dict, List, Tuple, Optional


ACTIONS = [
    "WAIT",
    "SEARCH_TEXT",
    "SEARCH_ARIA",
    "SCROLL",
    "REFIND_ELEMENT",
]

FEATURE_NAMES = [
    "page_loaded",
    "element_visible",
    "text_similarity",
    "aria_similarity",
    "element_count",
    "page_changed",
    "stale_error",
    "not_clickable",
]


class RealisticEnvironment:
    """
    Realistic automation environment with overlapping feature ranges.
    
    Unlike V0.2, this environment has:
    - Overlapping feature ranges between actions
    - Ambiguous scenarios with competing signals
    - No trivial single-feature classification rules
    - Reward-based feedback instead of correct_action labels
    """
    
    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
    
    def reset(self) -> Dict:
        """
        Reset environment and return initial state.
        
        Returns:
            Dictionary with current state features
        """
        scenario = self._create_scenario()
        state = self._scenario_to_state(scenario)
        return {
            "state": state,
            "scenario": scenario,
        }
    
    def step(self, action: str, scenario: Dict) -> Tuple[float, bool, Dict]:
        """
        Execute action and return reward.
        
        Args:
            action: Selected action
            scenario: Current scenario information
            
        Returns:
            (reward, done, info) tuple
            - reward: +1.0 for correct, -0.5 for clearly wrong, 0.0 for neutral
            - done: Always True (single-step decisions)
            - info: Additional information
        """
        reward = self._compute_reward(action, scenario)
        done = True
        info = {"action": action, "scenario_type": scenario.get("scenario_type", "unknown")}
        
        return reward, done, info
    
    def _create_scenario(self) -> Dict:
        """
        Create a realistic scenario with overlapping feature ranges.
        
        Scenarios are designed to have:
        - Overlapping feature distributions
        - Competing signals
        - No single perfect discriminator
        """
        # Choose scenario type with realistic probabilities
        scenario_type = random.choice(ACTIONS)
        
        # Create overlapping feature ranges
        if scenario_type == "WAIT":
            return self._create_wait_scenario()
        elif scenario_type == "SEARCH_TEXT":
            return self._create_search_text_scenario()
        elif scenario_type == "SEARCH_ARIA":
            return self._create_search_aria_scenario()
        elif scenario_type == "SCROLL":
            return self._create_scroll_scenario()
        else:  # REFIND_ELEMENT
            return self._create_refind_scenario()
    
    def _create_wait_scenario(self) -> Dict:
        """
        WAIT scenario: Page is still loading or content is delayed.
        
        Overlapping ranges with other actions to create ambiguity.
        """
        return {
            "scenario_type": "WAIT",
            "page_loaded": random.uniform(0.0, 0.85),  # Overlaps with others
            "element_visible": random.uniform(0.0, 0.6),  # Overlaps with SCROLL
            "text_similarity": random.uniform(0.0, 0.7),  # Overlaps with SEARCH_TEXT
            "aria_similarity": random.uniform(0.0, 0.7),  # Overlaps with SEARCH_ARIA
            "element_count": random.uniform(0.0, 0.5),  # Overlaps with others
            "page_changed": random.uniform(0.4, 1.0),  # Overlaps with REFIND
            "stale_error": random.uniform(0.0, 0.3),  # Low but not zero
            "not_clickable": random.uniform(0.0, 0.5),  # Overlaps with others
        }
    
    def _create_search_text_scenario(self) -> Dict:
        """
        SEARCH_TEXT scenario: Strong text similarity exists.
        
        Overlaps with SEARCH_ARIA to create ambiguity.
        """
        return {
            "scenario_type": "SEARCH_TEXT",
            "page_loaded": random.uniform(0.5, 1.0),  # Overlaps with WAIT
            "element_visible": random.uniform(0.4, 1.0),  # Overlaps with others
            "text_similarity": random.uniform(0.6, 1.0),  # High but overlaps
            "aria_similarity": random.uniform(0.2, 0.8),  # Can overlap with SEARCH_ARIA
            "element_count": random.uniform(0.1, 1.0),  # Overlaps with others
            "page_changed": random.uniform(0.0, 0.6),  # Overlaps with WAIT
            "stale_error": random.uniform(0.0, 0.3),  # Low
            "not_clickable": random.uniform(0.0, 0.5),  # Overlaps with others
        }
    
    def _create_search_aria_scenario(self) -> Dict:
        """
        SEARCH_ARIA scenario: Strong ARIA similarity exists.
        
        Overlaps with SEARCH_TEXT to create ambiguity.
        """
        return {
            "scenario_type": "SEARCH_ARIA",
            "page_loaded": random.uniform(0.5, 1.0),  # Overlaps with WAIT
            "element_visible": random.uniform(0.4, 1.0),  # Overlaps with others
            "text_similarity": random.uniform(0.2, 0.8),  # Can overlap with SEARCH_TEXT
            "aria_similarity": random.uniform(0.6, 1.0),  # High but overlaps
            "element_count": random.uniform(0.1, 1.0),  # Overlaps with others
            "page_changed": random.uniform(0.0, 0.6),  # Overlaps with WAIT
            "stale_error": random.uniform(0.0, 0.3),  # Low
            "not_clickable": random.uniform(0.0, 0.5),  # Overlaps with others
        }
    
    def _create_scroll_scenario(self) -> Dict:
        """
        SCROLL scenario: Element likely below viewport.
        
        Overlaps with other actions to create ambiguity.
        """
        return {
            "scenario_type": "SCROLL",
            "page_loaded": random.uniform(0.6, 1.0),  # Overlaps with others
            "element_visible": random.uniform(0.0, 0.5),  # Low but overlaps with WAIT
            "text_similarity": random.uniform(0.4, 1.0),  # Can be high
            "aria_similarity": random.uniform(0.4, 1.0),  # Can be high
            "element_count": random.uniform(0.2, 1.0),  # Overlaps with others
            "page_changed": random.uniform(0.0, 0.5),  # Overlaps with others
            "stale_error": random.uniform(0.0, 0.3),  # Low
            "not_clickable": random.uniform(0.5, 1.0),  # High but overlaps
        }
    
    def _create_refind_scenario(self) -> Dict:
        """
        REFIND_ELEMENT scenario: Stale element reference detected.
        
        Overlaps with other actions to create ambiguity.
        """
        return {
            "scenario_type": "REFIND_ELEMENT",
            "page_loaded": random.uniform(0.5, 1.0),  # Overlaps with others
            "element_visible": random.uniform(0.3, 1.0),  # Overlaps with others
            "text_similarity": random.uniform(0.3, 1.0),  # Can be high
            "aria_similarity": random.uniform(0.3, 1.0),  # Can be high
            "element_count": random.uniform(0.2, 1.0),  # Overlaps with others
            "page_changed": random.uniform(0.3, 1.0),  # Overlaps with others
            "stale_error": random.uniform(0.5, 1.0),  # High but not perfect
            "not_clickable": random.uniform(0.0, 0.6),  # Overlaps with SCROLL
        }
    
    def _create_ambiguous_scenario(self) -> Dict:
        """
        Create an ambiguous scenario with competing signals.
        
        These scenarios have no single correct answer and test
        the agent's ability to handle uncertainty.
        """
        scenario_type = random.choice([
            "HIGH_TEXT_ARIA_CONFLICT",
            "PAGE_LOADED_STALE_CONFLICT",
            "MEDIUM_ALL_FEATURES",
            "SCROLL_WAIT_CONFLICT",
        ])
        
        if scenario_type == "HIGH_TEXT_ARIA_CONFLICT":
            return {
                "scenario_type": "HIGH_TEXT_ARIA_CONFLICT",
                "page_loaded": random.uniform(0.8, 1.0),
                "element_visible": random.uniform(0.7, 1.0),
                "text_similarity": random.uniform(0.85, 1.0),  # Very high
                "aria_similarity": random.uniform(0.85, 1.0),  # Also very high
                "element_count": random.uniform(0.3, 1.0),
                "page_changed": random.uniform(0.0, 0.4),
                "stale_error": 0.0,
                "not_clickable": random.uniform(0.0, 0.3),
            }
        
        elif scenario_type == "PAGE_LOADED_STALE_CONFLICT":
            return {
                "scenario_type": "PAGE_LOADED_STALE_CONFLICT",
                "page_loaded": random.uniform(0.9, 1.0),  # High
                "element_visible": random.uniform(0.8, 1.0),
                "text_similarity": random.uniform(0.7, 1.0),
                "aria_similarity": random.uniform(0.7, 1.0),
                "element_count": random.uniform(0.5, 1.0),
                "page_changed": random.uniform(0.8, 1.0),  # High
                "stale_error": random.uniform(0.7, 0.9),  # Also high
                "not_clickable": random.uniform(0.6, 0.8),
            }
        
        elif scenario_type == "MEDIUM_ALL_FEATURES":
            return {
                "scenario_type": "MEDIUM_ALL_FEATURES",
                "page_loaded": random.uniform(0.4, 0.6),  # Medium
                "element_visible": random.uniform(0.4, 0.6),  # Medium
                "text_similarity": random.uniform(0.4, 0.6),  # Medium
                "aria_similarity": random.uniform(0.4, 0.6),  # Medium
                "element_count": random.uniform(0.4, 0.6),  # Medium
                "page_changed": random.uniform(0.4, 0.6),  # Medium
                "stale_error": random.uniform(0.4, 0.6),  # Medium
                "not_clickable": random.uniform(0.4, 0.6),  # Medium
            }
        
        else:  # SCROLL_WAIT_CONFLICT
            return {
                "scenario_type": "SCROLL_WAIT_CONFLICT",
                "page_loaded": random.uniform(0.5, 0.7),  # Medium
                "element_visible": random.uniform(0.2, 0.4),  # Low-ish
                "text_similarity": random.uniform(0.6, 0.8),
                "aria_similarity": random.uniform(0.6, 0.8),
                "element_count": random.uniform(0.4, 0.6),
                "page_changed": random.uniform(0.6, 0.8),  # High-ish
                "stale_error": random.uniform(0.0, 0.2),
                "not_clickable": random.uniform(0.6, 0.8),  # High-ish
            }
    
    def _scenario_to_state(self, scenario: Dict) -> List[float]:
        """Convert scenario to normalized state vector."""
        return [
            scenario["page_loaded"],
            scenario["element_visible"],
            scenario["text_similarity"],
            scenario["aria_similarity"],
            scenario["element_count"],
            scenario["page_changed"],
            scenario["stale_error"],
            scenario["not_clickable"],
        ]
    
    def _compute_reward(self, action: str, scenario: Dict) -> float:
        """
        Compute reward based on action appropriateness.
        
        Reward structure:
        +1.0: Action perfectly matches scenario type
        -0.5: Action is clearly wrong for this scenario
        0.0: Action is neutral or partially correct
        
        For ambiguous scenarios, multiple actions may receive partial rewards.
        """
        scenario_type = scenario.get("scenario_type", "unknown")
        
        # Direct match
        if action == scenario_type:
            return 1.0
        
        # Clearly wrong actions
        clearly_wrong = self._get_clearly_wrong_actions(scenario_type)
        if action in clearly_wrong:
            return -0.5
        
        # Neutral actions
        return 0.0
    
    def _get_clearly_wrong_actions(self, scenario_type: str) -> List[str]:
        """
        Get actions that are clearly wrong for a given scenario type.
        """
        wrong_actions = {
            "WAIT": ["SEARCH_TEXT", "SEARCH_ARIA", "SCROLL", "REFIND_ELEMENT"],
            "SEARCH_TEXT": ["WAIT", "SCROLL", "REFIND_ELEMENT"],
            "SEARCH_ARIA": ["WAIT", "SCROLL", "REFIND_ELEMENT"],
            "SCROLL": ["WAIT", "REFIND_ELEMENT"],
            "REFIND_ELEMENT": ["WAIT"],
        }
        
        # For ambiguous scenarios, fewer actions are clearly wrong
        ambiguous_wrong = {
            "HIGH_TEXT_ARIA_CONFLICT": ["WAIT", "SCROLL", "REFIND_ELEMENT"],
            "PAGE_LOADED_STALE_CONFLICT": ["SEARCH_TEXT", "SEARCH_ARIA"],
            "MEDIUM_ALL_FEATURES": [],  # No clearly wrong actions
            "SCROLL_WAIT_CONFLICT": ["SEARCH_TEXT", "SEARCH_ARIA", "REFIND_ELEMENT"],
        }
        
        if scenario_type in ambiguous_wrong:
            return ambiguous_wrong[scenario_type]
        elif scenario_type in wrong_actions:
            return wrong_actions[scenario_type]
        else:
            return []


class EnvironmentSplit:
    """
    Manage train/validation/test splits for the environment.
    
    Ensures no data leakage between splits by using fixed random seeds.
    """
    
    def __init__(self, split: str = "train", seed: int = 42):
        """
        Initialize environment with specific split.
        
        Args:
            split: One of "train", "val", "test"
            seed: Base random seed for reproducibility
        """
        self.split = split
        self.seed = seed
        
        # Different seeds for different splits
        if split == "train":
            self.env_seed = seed
        elif split == "val":
            self.env_seed = seed + 1000
        else:  # test
            self.env_seed = seed + 2000
        
        self.env = RealisticEnvironment(seed=self.env_seed)
    
    def reset(self) -> Dict:
        """Reset environment and return initial state."""
        return self.env.reset()
    
    def step(self, action: str, scenario: Dict) -> Tuple[float, bool, Dict]:
        """Execute action and return reward."""
        return self.env.step(action, scenario)


def verify_overlap():
    """
    Verify that the new environment has overlapping feature ranges.
    """
    print("=" * 80)
    print("VERIFYING FEATURE OVERLAP IN V0.3 ENVIRONMENT")
    print("=" * 80)
    
    env = RealisticEnvironment(seed=42)
    
    # Collect samples for each action
    samples = {action: [] for action in ACTIONS}
    
    for _ in range(5000):
        scenario = env._create_scenario()
        action = scenario["scenario_type"]
        samples[action].append(scenario)
    
    # Compute overlap statistics
    feature_names = FEATURE_NAMES
    
    print("\nFeature Range Overlap Analysis:")
    print("-" * 80)
    
    for feature_name in feature_names:
        print(f"\n{feature_name}:")
        
        ranges = {}
        for action in ACTIONS:
            values = [s[feature_name] for s in samples[action]]
            ranges[action] = (min(values), max(values))
        
        # Check overlaps
        for action1 in ACTIONS:
            for action2 in ACTIONS:
                if action1 >= action2:
                    continue
                
                range1 = ranges[action1]
                range2 = ranges[action2]
                
                overlap_start = max(range1[0], range2[0])
                overlap_end = min(range1[1], range2[1])
                overlap = max(0.0, overlap_end - overlap_start)
                
                range1_width = range1[1] - range1[0]
                range2_width = range2[1] - range2[0]
                avg_width = (range1_width + range2_width) / 2
                
                if avg_width > 0:
                    overlap_ratio = overlap / avg_width
                else:
                    overlap_ratio = 0.0
                
                if overlap_ratio > 0.3:  # Significant overlap
                    print(f"  {action1} vs {action2}: overlap_ratio = {overlap_ratio:.3f}")


if __name__ == "__main__":
    verify_overlap()
