# report_generator.py
import os

# Try to use OpenAI LLM (optional)
try:
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    USE_LLM = True
except Exception:
    USE_LLM = False


def generate_report(pred_class, prob):
    """
    pred_class : "disease" or "normal"
    prob       : float probability
    """

    fallback_report = (
        f"AI Prediction: {pred_class} (confidence {prob:.2f}). "
        "This is an automated preliminary analysis. "
        "A radiologist should perform the final interpretation."
    )

    # If no API key, return fallback
    if not USE_LLM:
        return fallback_report

    # Prompt for OpenAI LLM
    prompt = f"""
You are a radiology assistant.

Write a short radiology report (3–5 sentences) based on the following:
Prediction: {pred_class}
Confidence: {prob:.2f}

Guidelines:
- Use clinical tone
- No mention of AI, probability, or prediction
- Describe possible findings clearly
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message["content"]

    except Exception:
        return fallback_report
