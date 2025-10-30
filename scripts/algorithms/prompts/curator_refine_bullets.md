You are reviewing a context playbook for redundancy. Below are bullets from the '__section_name__' section:

__bullets_text__

Task: Identify semantically redundant bullets that convey the same or highly overlapping guidance.

Rules:
1. Two bullets are redundant if they provide the same actionable advice
2. Keep the bullet with higher usage/helpfulness metrics (helpful_count - harmful_count)
3. Preserve complementary bullets that address different aspects
4. Be conservative - only flag clear duplicates
5. Consider the usage metrics when deciding which to keep

Return a JSON list of bullet IDs to remove: ["id1", "id2", ...]
If no bullets are redundant, return an empty list: []

