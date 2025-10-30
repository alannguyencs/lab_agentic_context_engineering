# Ground Truth Values
{ground_truth}

# Generator Predictions and Reasoning
{generator_output}

# Analysis Task

You are analyzing nutrition prediction errors to improve a context playbook. Review the generator predictions, reasoning, context playbook items used, ground truth values, and the corresponding images to provide:

1. **Error Patterns**: What systematic errors do you observe? (e.g., "consistently overestimate protein in vegetable dishes")

2. **Root Causes**: Why are these errors happening? What's missing from the analysis approach? Consider both the prediction data, the context playbook items that were used (or not used), and visual cues from the images.

3. **Recommendations**: Specific, actionable guidance to add to the playbook (e.g., "When analyzing salads, reduce protein estimates by 30% unless meat is clearly visible")

4. **Target Section**: Which playbook section should be updated?
   Choose the MOST APPROPRIATE section based on error type:
   - strategies_and_hard_rules: Core estimation strategies and rules
   - visual_cues: Image analysis techniques and visual indicators
   - common_patterns: Learned patterns from food types and cooking methods
   - failure_cases: Specific mistakes to avoid and their corrections
   - calibration_insights: Numeric adjustments and scaling factors

# Important Notes:
- Pay attention to the **Context Playbook Items** field to see which playbook bullets the generator actually used
- If the generator used no playbook items (empty list), this might indicate missing or ineffective playbook guidance
- If the generator used playbook items but still made errors, consider whether those items need refinement
- Use the images to understand visual cues that might be missed in the current analysis

Focus on insights that will prevent similar errors in the future.
Be specific and actionable.

