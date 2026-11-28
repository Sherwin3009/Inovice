import io
import json
import os
import fitz  # PyMuPDF
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from pydantic import ValidationError

from database import SessionLocal, ConfigRule, VendorMemory
from schemas import ExtractedPO

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash-lite")
VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash")


def get_db_context():
    """Fetch dynamic tender rules and vendor memory from PostgreSQL (zero hardcoded rules)."""
    db = SessionLocal()
    try:
        rule = db.query(ConfigRule).filter_by(rule_type="tender_mapping").first()
        tender_rules = rule.rule_payload if rule else {}
        memories = db.query(VendorMemory).all()
        vendor_examples = {m.vendor_name: m.few_shot_example for m in memories}
        return tender_rules, vendor_examples
    finally:
        db.close()


def extract_pdf_text(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    text = "\n".join(page.get_text("text") for page in doc).strip()
    doc.close()
    return text


def render_pdf_to_images(pdf_path: str, max_pages: int = 3) -> list[Image.Image]:
    doc = fitz.open(pdf_path)
    images = []
    for i, page in enumerate(doc):
        if i >= max_pages:
            break
        pix = page.get_pixmap(dpi=150)
        images.append(Image.open(io.BytesIO(pix.tobytes("png"))))
    doc.close()
    return images


def build_base_prompt(tender_rules: dict, vendor_examples: dict) -> str:
    return (
        "You are an enterprise Purchase Order extraction engine. "
        "Extract all PO details strictly matching the required JSON schema. "
        "Clean any OCR spacing issues (e.g., '600 082' -> '600082'). "
        f"\n\nTender Classification Rules (from DB):\n{json.dumps(tender_rules, indent=2)}"
        f"\n\nKnown Vendor Examples:\n{json.dumps(vendor_examples, indent=2)}"
    )


def call_gemini_json(model: str, contents: list) -> str:
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExtractedPO,
            temperature=0.0,
        ),
    )
    return response.text


def extract_with_auto_heal(pdf_path: str) -> dict:
    """
    3-Tier Auto-AI Healing Loop:
      Tier 1: PyMuPDF text + Fast Model
      Tier 2: Error-guided self-correction retry
      Tier 3: Vision escalation on rendered PDF images
    """
    tender_rules, vendor_examples = get_db_context()
    base_prompt = build_base_prompt(tender_rules, vendor_examples)
    raw_text = extract_pdf_text(pdf_path)

    last_raw_json = ""
    last_error = ""

    # --- TIER 1: Digital Fast-Path ---
    if len(raw_text) > 50:
        try:
            last_raw_json = call_gemini_json(
                FAST_MODEL, [base_prompt, f"PO Document Text:\n{raw_text}"]
            )
            po = ExtractedPO.model_validate_json(last_raw_json)
            if po.confidence_score >= 0.95:
                return {"status": "SUCCESS", "tier": 1, "data": po.model_dump(), "error": None}
            last_error = f"Low confidence score: {po.confidence_score}"
        except ValidationError as e:
            last_error = str(e)

        # --- TIER 2: Error-Guided Self-Healing Retry ---
        try:
            heal_prompt = (
                f"{base_prompt}\n\n"
                f"Your previous extraction failed validation with this exact error:\n{last_error}\n\n"
                f"Previous broken JSON:\n{last_raw_json}\n\n"
                "Re-read the source PO text carefully and return the corrected JSON."
            )
            last_raw_json = call_gemini_json(
                FAST_MODEL, [heal_prompt, f"PO Document Text:\n{raw_text}"]
            )
            po = ExtractedPO.model_validate_json(last_raw_json)
            if po.confidence_score >= 0.95:
                return {"status": "SUCCESS", "tier": 2, "data": po.model_dump(), "error": None}
            last_error = f"Low confidence after Tier 2: {po.confidence_score}"
        except ValidationError as e:
            last_error = str(e)

    # --- TIER 3: Vision Model Escalation (Scanned PDFs or Scrambled Tables) ---
    try:
        images = render_pdf_to_images(pdf_path)
        vision_prompt = (
            f"{base_prompt}\n\n"
            f"Text extraction failed or was scanned. Previous error: {last_error}\n"
            "Inspect the attached PO page images visually and return the exact, math-verified JSON."
        )
        last_raw_json = call_gemini_json(VISION_MODEL, [vision_prompt, *images])
        po = ExtractedPO.model_validate_json(last_raw_json)
        if po.confidence_score >= 0.95:
            return {"status": "SUCCESS", "tier": 3, "data": po.model_dump(), "error": None}
        last_error = f"Low confidence after Tier 3 Vision: {po.confidence_score}"
    except ValidationError as e:
        last_error = str(e)

    # --- FINAL SAFETY NET: Route to HITL Portal ---
    return {
        "status": "NEEDS_REVIEW",
        "tier": 3,
        "data": json.loads(last_raw_json) if last_raw_json else None,
        "error": last_error,
    }