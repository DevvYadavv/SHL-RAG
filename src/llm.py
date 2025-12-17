from src.groq_client import client
import json

def generate_recommendation(query, documents):
    """
    Generate structured assessment recommendations with actionable details
    """
    
    # Format documents for better readability
    formatted_docs = "\n\n---\n\n".join([
        f"DOCUMENT {i+1}:\n{doc}" 
        for i, doc in enumerate(documents)
    ])
    
    prompt = f"""You are an expert HR assessment recommendation system. Analyze the job requirement and recommend the TOP 3 most relevant assessments.

JOB REQUIREMENT:
{query}

AVAILABLE ASSESSMENTS:
{formatted_docs}

INSTRUCTIONS:
1. Select exactly 3 assessments ranked by relevance (1 = best match, 2 = second best, 3 = third best)
2. For each recommendation, extract:
   - Assessment ID (from the document)
   - Role/Title
   - Match percentage (0-100%)
   - Specific matching skills/requirements
   - Assessment URL
   - Why it's a good fit

3. Return your response in this EXACT JSON format (no markdown, no extra text):

{{
  "recommendations": [
    {{
      "rank": 1,
      "assessment_id": "SHL-XXX",
      "role": "Exact role from document",
      "match_score": 95,
      "matching_skills": ["skill1", "skill2", "skill3"],
      "why_recommended": "Brief explanation of why this is the best match",
      "assessment_url": "URL from document",
      "call_to_action": "Start this 60-minute assessment to evaluate your Python and ML skills"
    }},
    {{
      "rank": 2,
      "assessment_id": "SHL-XXX",
      "role": "...",
      "match_score": 85,
      "matching_skills": ["..."],
      "why_recommended": "...",
      "assessment_url": "...",
      "call_to_action": "..."
    }},
    {{
      "rank": 3,
      "assessment_id": "SHL-XXX",
      "role": "...",
      "match_score": 78,
      "matching_skills": ["..."],
      "why_recommended": "...",
      "assessment_url": "...",
      "call_to_action": "..."
    }}
  ],
  "not_recommended": [
    {{
      "role": "Role name",
      "reason": "Why not suitable (e.g., 'Requires 5+ years, job needs 2 years')"
    }}
  ]
}}

IMPORTANT: 
- Return ONLY valid JSON, nothing else
- Extract the ASSESSMENT ID and URL from each document
- Be specific about matching skills
- Give concrete match scores based on overlap"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=2000
    )
    
    return response.choices[0].message.content


def parse_recommendation(llm_response: str) -> dict:
    """
    Parse LLM response and handle potential formatting issues
    """
    try:
        # Remove markdown code blocks if present
        cleaned = llm_response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        
        cleaned = cleaned.strip()
        
        # Parse JSON
        result = json.loads(cleaned)
        return result
    except json.JSONDecodeError as e:
        print(f"JSON Parse Error: {e}")
        print(f"Raw response: {llm_response}")
        # Return fallback structure
        return {
            "recommendations": [],
            "error": "Failed to parse recommendations. Please try again.",
            "raw_response": llm_response
        }
