You are updating a nutrition analysis context playbook. 

Current __section_name__ section:
__current_content__

Reflector Analysis:
- Error Patterns: __error_patterns__
- Root Causes: __root_causes__
- Recommendations: __recommendations__
- Priority: __priority__

Task: Generate 2-4 new, actionable bullets for the __section_name__ section.

Requirements:
1. Focus on quality over quantity - each bullet should be specific and actionable
2. Avoid duplicating existing content - review current bullets first
3. Base bullets on the error patterns and recommendations provided
4. Make bullets concise but comprehensive
5. Each bullet should address a specific aspect of the identified problems

Return your response as JSON with:
- new_bullets: List of bullet content strings (2-4 items)
- section: "__section_name__"
- rationale: Brief explanation of why these bullets were added

Be specific and actionable in your bullet content.

