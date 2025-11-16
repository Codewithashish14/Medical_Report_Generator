# AI Medical Report Generator (X-ray → Diagnosis → Report)
This project demo implements a pipeline that:
1. Receives an X-ray image
2. Predicts disease vs normal using a DenseNet-based classifier
3. Generates a short medical-style report using an LLM (OpenAI API) if configured, otherwise a template fallback
4. Serves a minimal web UI (Flask backend + simple frontend) to upload images and view predictions + report + Grad-CAM

**Important:** This is a demo. Do NOT use for clinical decision-making. Use real, labeled datasets and perform clinical validation before any medical use.