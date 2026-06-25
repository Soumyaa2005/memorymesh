EXTRACTION_PROMPT = """\
You are a knowledge graph extraction engine. Analyze the text chunk below and \
extract all entities, relationships, and temporal facts.

Return ONLY valid JSON — no explanation, no markdown, no code fences. \
The response must start with '{' and end with '}'.

Required schema:
{
  "entities": [
    {"name": "...", "type": "PERSON|ORG|PLACE|CONCEPT|EVENT", "description": "..."}
  ],
  "relationships": [
    {"subject": "...", "predicate": "...", "object": "...", "confidence": 0.0}
  ],
  "timestamps": [
    {"entity": "...", "valid_from": "YYYY or null", "valid_until": "YYYY or null", "fact": "..."}
  ]
}

Rules:
- type must be exactly one of: PERSON, ORG, PLACE, CONCEPT, EVENT
- confidence is a float in [0.0, 1.0]
- valid_from / valid_until are 4-digit year strings or JSON null
- Use empty lists [] for categories with no extractions
- Output nothing outside the JSON object\
"""

STRICT_RETRY_PROMPT = """\
Your previous response was not valid JSON. Try again — carefully.

Output ONLY a raw JSON object. No markdown. No code fences. No prose.
Start immediately with '{' and end with '}'.

Schema (all keys required, empty lists allowed):
{
  "entities": [{"name": "...", "type": "PERSON|ORG|PLACE|CONCEPT|EVENT", "description": "..."}],
  "relationships": [{"subject": "...", "predicate": "...", "object": "...", "confidence": 0.0}],
  "timestamps": [{"entity": "...", "valid_from": "YYYY or null", "valid_until": "YYYY or null", "fact": "..."}]
}\
"""
