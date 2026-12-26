"""Cloud AI models offered in the app. The first in each list is the default.

Providers retire models a few times a year. If an AI mode starts failing with "model not found", check:
  Groq    https://console.groq.com/docs/deprecations
  Gemini  https://ai.google.dev/gemini-api/docs/deprecations
"""

GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]
