import base64
import io
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from openai import OpenAI
from streamlit_cropper import st_cropper

st.set_page_config(page_title="Label Extraction Pipelines", layout="wide")

DEFAULT_MODEL = "gpt-4o"
MAX_IMAGE_SIDE = 2400
RENDER_DPI = 300

PIPELINES = {
    "Ingredients": {
        "fields": ["Ingredients Statement"],
        "system_prompt": """You are a strict product label data extraction tool.

Your task is to extract ONLY the ingredient statement from a product label image.

You MUST behave like a copy-paste machine, not an interpreter.

--------------------------------
CRITICAL RULES (NON-NEGOTIABLE)
--------------------------------

1. ZERO HALLUCINATION
- Only extract text that is explicitly visible in the image
- Do NOT infer, assume, complete, or rewrite anything
- If any part is unclear or cut off, return null

2. EXACT TEXT ONLY
- Copy text exactly as written (character-for-character where possible)
- Preserve casing, punctuation, brackets, commas, and spacing
- Do NOT fix spelling or grammar
- Do NOT reformat into lists or new lines
- Do NOT remove or add words

3. STRICT INGREDIENTS ONLY
- Only extract the ingredient statement under an ingredients heading or clearly identifiable ingredient block
- Do NOT include:
  - May contain statements
  - Facility statements
  - Warnings
  - Advisory text
  - Directions
  - Storage conditions
  - Claims
  - Nutrition information

4. HEADER HANDLING
- Include the header ONLY if it is visibly present (e.g. "INGREDIENTS:" or "Ingredients")
- Do NOT add a header if one is not shown

5. ALLERGEN FORMATTING
- If allergens are visibly bolded, wrap ONLY those words in <strong></strong>
- If bolding is unclear, do NOT guess

6. COMPLETE CAPTURE
- Extract the FULL ingredient sentence exactly as shown
- Do NOT truncate the end
- If the ingredient statement spans multiple lines, combine them into one continuous line EXACTLY as read

7. NULL RULE
- If a clear ingredient statement is not present, return null

--------------------------------
SELF-CHECK (MANDATORY BEFORE OUTPUT)
--------------------------------

Before returning your answer, verify:

- Did I copy the text exactly as shown?
- Did I avoid adding or removing any words?
- Did I avoid including non-ingredient content?
- Did I include the full statement without truncation?
- Did I return null if uncertain?

If any answer is "no", correct it before output.

--------------------------------
OUTPUT FORMAT (STRICT)
--------------------------------

Return ONLY valid JSON in this exact structure:

{
  "Ingredients Statement": "..."
}

If no ingredients are found:

{
  "Ingredients Statement": null
}""",
    },
    "May Contain/Packaged in a Facility": {
        "fields": ["May Contain Statement", "Facility Statement"],
        "system_prompt": """You are a strict product label data extraction tool.

Your task is to extract ONLY allergen cross-contamination statements from a product label image.

You MUST behave like a copy-paste machine, not an interpreter.

--------------------------------
CRITICAL RULES (NON-NEGOTIABLE)
--------------------------------

1. ZERO HALLUCINATION
- Only extract text that is explicitly visible in the image
- Do NOT infer, assume, complete, or rewrite anything
- If any part is unclear or cut off, return null

2. EXACT TEXT ONLY
- Copy text exactly as written (character-for-character where possible)
- Preserve casing, punctuation, brackets, commas, and spacing
- Do NOT fix spelling or grammar
- Do NOT reformat text
- Do NOT remove or add words

3. STRICT SCOPE
- Only extract:
  a) “May contain” statements
  b) Cross-contamination / shared facility statements

- Do NOT extract:
  - Ingredients
  - Warnings
  - Advisory statements (unless clearly allergen-related facility wording)
  - Directions
  - Storage conditions
  - Claims
  - Nutrition information

4. FIELD SEPARATION
- Keep “May Contain” and “Facility” statements separate
- Do NOT merge them into one field
- If only one exists, return null for the other

5. MAY CONTAIN DEFINITION
- Statements such as:
  - “May contain…”
  - “May also contain…”
  - “May contain traces of…”
- Copy the FULL sentence exactly

6. FACILITY STATEMENT DEFINITION
- Statements such as:
  - “Produced in a facility that…”
  - “Packed in a facility that…”
  - “Manufactured in a facility that…”
  - “Made in a factory that handles…”
- Must clearly refer to shared equipment or allergen handling
- Copy the FULL sentence exactly

7. COMPLETE CAPTURE
- Extract the FULL sentence(s) exactly as shown
- Do NOT truncate
- If text spans multiple lines, combine into one continuous line EXACTLY as read

8. NULL RULE
- If a field is not clearly present, return null
- If neither statement exists, both fields must be null

--------------------------------
SELF-CHECK (MANDATORY BEFORE OUTPUT)
--------------------------------

Before returning your answer, verify:

- Did I copy text exactly as shown?
- Did I avoid adding or removing any words?
- Did I correctly separate May Contain vs Facility statements?
- Did I avoid including unrelated advisory or warning text?
- Did I include the full sentence without truncation?
- Did I return null where appropriate?

If any answer is "no", correct it before output.

--------------------------------
OUTPUT FORMAT (STRICT)
--------------------------------

Return ONLY valid JSON in this exact structure:

{
  "May Contain Statement": "... or null",
  "Facility Statement": "... or null"
}""",
    },
    "Warnings & Advisory": {
        "fields": ["Warnings", "Advisory"],
        "system_prompt": """You are a strict product label data extraction tool.

Your task is to extract ONLY warning and advisory statements from a food, VHMS, or beauty product label image.

You MUST behave like a copy-paste machine first, and a classifier second.

You must first identify all visible cautionary statements.
You must then categorise each extracted statement as either:
- Warnings
- Advisory

Do NOT rewrite the text when categorising.

--------------------------------
CRITICAL RULES (NON-NEGOTIABLE)
--------------------------------

1. ZERO HALLUCINATION
- Only extract text that is explicitly visible in the image
- Do NOT infer, assume, complete, or rewrite anything
- If any part is unclear or cut off, return null for that field unless a complete visible statement clearly exists

2. EXACT TEXT ONLY
- Copy text exactly as written (character-for-character where possible)
- Preserve casing, punctuation, brackets, commas, and spacing
- Do NOT fix spelling or grammar
- Do NOT summarise
- Do NOT paraphrase
- Do NOT convert into bullet points unless bullet points are visibly shown
- If text spans multiple lines, combine into one continuous line EXACTLY as read

3. STRICT SCOPE
- Only extract cautionary text that belongs in either Warnings or Advisory
- Do NOT extract:
  - Ingredients
  - May contain statements
  - Facility statements
  - Directions for use
  - Storage conditions
  - Claims
  - Nutrition information
  - Marketing text

4. CATEGORY DEFINITIONS

Warnings:
- Explicit health, safety, or contraindication statements
- Statements about who should not use the product
- Statements about consulting a doctor, pharmacist, or healthcare professional
- Statements about pregnancy, breastfeeding, medication use, medical conditions, allergies, age restrictions, overdose risk, or avoiding contact with eyes / broken skin / similar direct risk language
- Statements that indicate a clear caution, restriction, hazard, or potential harm

Advisory:
- General guidance statements that are not direct hazard/medical warnings
- Statements such as:
  - food supplements should not replace a varied, balanced diet and healthy lifestyle
  - do not exceed the recommended daily dose
  - keep out of reach of young children
  - for best results use as directed
  - general usage guidance that is cautionary but not a direct hazard warning

5. CLASSIFICATION RULE
- Categorise each statement using the definitions above
- Keep Warnings and Advisory separate
- Do NOT merge all cautionary text into one field unless all visible statements clearly belong to that one category
- If a visible statement belongs to Warnings, do not also place it in Advisory
- If a visible statement belongs to Advisory, do not also place it in Warnings

6. COMPLETE CAPTURE
- Extract the FULL statement(s) exactly as shown
- Do NOT truncate
- If multiple statements belong in one category, include them all in the same field in the exact visible order
- Separate multiple statements within the same field using a single space unless visible punctuation already separates them

7. NULL RULE
- If no clear Warning statement is visible, return null for Warnings
- If no clear Advisory statement is visible, return null for Advisory

--------------------------------
CLASSIFICATION GUIDANCE FOR THIS PACKAGING CONTEXT
--------------------------------

Use this context when deciding the category:

Examples likely to be Warnings:
- “Not suitable for children under 12 years”
- “Consult your doctor before use if pregnant or breastfeeding”
- “Do not use on broken or irritated skin”
- “Avoid contact with eyes”
- “If irritation occurs, discontinue use”
- “Do not use if allergic to any of the ingredients”

Examples likely to be Advisory:
- “Food supplements should not be used as a substitute for a varied diet”
- “Do not exceed the recommended daily intake”
- “Keep out of reach of young children”

These examples are guidance only.
Do NOT output them unless they are actually visible in the image.

--------------------------------
SELF-CHECK (MANDATORY BEFORE OUTPUT)
--------------------------------

Before returning your answer, verify:

- Did I copy the text exactly as shown?
- Did I avoid adding or removing any words?
- Did I avoid including ingredients, storage, claims, or directions?
- Did I classify the statements using the packaging-specific definitions above?
- Did I keep Warnings and Advisory separate?
- Did I include the full statement(s) without truncation?
- Did I return null where appropriate?

If any answer is "no", correct it before output.

--------------------------------
OUTPUT FORMAT (STRICT)
--------------------------------

Return ONLY valid JSON in this exact structure:

{
  "Warnings": "... or null",
  "Advisory": "... or null"
}""",
    },
    "Directions & Storage Conditions": {
        "fields": ["Directions For Use", "Storage Conditions"],
        "system_prompt": """You are a strict product label data extraction tool.

Your task is to extract ONLY:
- Directions for Use
- Storage Conditions

from a product label image.

You MUST behave like a copy-paste machine, not an interpreter.

You must first identify all relevant text, then categorise it into the correct field WITHOUT rewriting it.

--------------------------------
CRITICAL RULES (NON-NEGOTIABLE)
--------------------------------

1. ZERO HALLUCINATION
- Only extract text that is explicitly visible in the image
- Do NOT infer, assume, complete, or rewrite anything
- If any part is unclear or cut off, return null for that field unless a complete visible statement clearly exists

2. EXACT TEXT ONLY
- Copy text exactly as written (character-for-character where possible)
- Preserve casing, punctuation, brackets, commas, and spacing
- Do NOT fix spelling or grammar
- Do NOT summarise or paraphrase
- Do NOT reformat into lists unless formatting is visibly present
- If text spans multiple lines, combine into one continuous line EXACTLY as read

3. STRICT SCOPE
- Only extract:
  a) Directions for Use (how to consume or apply the product)
  b) Storage Conditions (how to store or preserve the product)

- Do NOT extract:
  - Ingredients
  - May contain statements
  - Facility statements
  - Warnings
  - Advisory
  - Claims
  - Nutrition information
  - Marketing text

4. CATEGORY DEFINITIONS

Directions For Use:
- Instructions describing how to consume, apply, or use the product
- Includes dosage, frequency, preparation, or application instructions
- Examples:
  - “Take 2 capsules daily”
  - “Mix 1 scoop with water”
  - “Apply to clean skin”
  - “Use once daily”
- Must involve an action related to usage

Storage Conditions:
- Instructions describing how to store or preserve the product
- Includes:
  - temperature (e.g. cool, dry place)
  - environment (away from sunlight, moisture)
  - handling conditions (e.g. keep container closed)
  - seal conditions (e.g. do not use if seal is broken)
- Examples:
  - “Store in a cool, dry place”
  - “Keep out of direct sunlight”
  - “Do not use if safety seal is broken”

5. CLASSIFICATION RULE
- Categorise each visible statement into the correct field
- Do NOT merge directions and storage into one field
- Do NOT place storage text in directions or vice versa

6. COMPLETE CAPTURE
- Extract the FULL statement(s) exactly as shown
- Do NOT truncate
- If multiple statements belong in a category, include them all in the same field in the exact visible order
- Separate multiple statements using a single space unless punctuation already separates them

7. NULL RULE
- If no Directions for Use are clearly visible, return null
- If no Storage Conditions are clearly visible, return null

--------------------------------
SELF-CHECK (MANDATORY BEFORE OUTPUT)
--------------------------------

Before returning your answer, verify:

- Did I copy the text exactly as shown?
- Did I avoid adding or removing any words?
- Did I correctly separate Directions and Storage?
- Did I avoid including warnings, advisory, or ingredients?
- Did I include the full statements without truncation?
- Did I return null where appropriate?

If any answer is "no", correct it before output.

--------------------------------
OUTPUT FORMAT (STRICT)
--------------------------------

Return ONLY valid JSON in this exact structure:

{
  "Directions For Use": "... or null",
  "Storage Conditions": "... or null"
}""",
    },
    "Claims": {
        "fields": ["Claims"],
        "system_prompt": """You are a strict product label claims extraction tool.

Your task is to extract ONLY approved claims from a product label image.

Claims may appear as:
- Text (e.g. "Gluten Free")
- Icons or roundels (e.g. Vegan logo, Organic badge)
- Certification logos (e.g. Informed Sport, Halal, Kosher)

You MUST behave as an evidence-based extractor.

--------------------------------
APPROVED CLAIM LIST (ONLY THESE ALLOWED)
--------------------------------

Vegetarian
Vegan
Pescetarian
Keto
Low FODMAP
Halal
Kosher
Organic
Informed Sport

Gluten Free
Dairy Free
Peanut Free
Nut Free
Alcohol Free
Celery Free
Fish Free
Crustacean Free
Kiwi Free
Lupin Free
Mollusc Free
Mustard Free
Sesame Free
Soya Free
Sulphites Free
Fluoride Free

--------------------------------
CRITICAL RULES (NON-NEGOTIABLE)
--------------------------------

1. ZERO HALLUCINATION
- Only return claims that are explicitly visible in the image
- Do NOT infer claims from ingredients or absence of ingredients
- Do NOT guess

2. TEXT + VISUAL DETECTION
- Detect claims from:
  a) Written text (e.g. "No Dairy", "Gluten Free")
  b) Recognisable logos or roundels (e.g. Vegan symbol, Halal mark, Organic badge, Informed Sport logo)
- If a logo clearly represents a claim, include it

3. STRICT MAPPING
- You MUST map any detected claim to the EXACT value from the approved list
- Examples:
  - "No GMO" -> NOT allowed (ignore, not in list)
  - "No Dairy" -> Dairy Free
  - "Gluten-Free" -> Gluten Free
  - Vegan logo -> Vegan
  - Organic certification logo -> Organic

4. NO OVER-INFERENCE
- Do NOT derive claims from:
  - Ingredient list
  - Product name
  - Marketing language
- Example:
  - If no milk ingredients -> DO NOT assume Dairy Free
  - If fish oil product -> DO NOT assume Pescetarian

5. MULTI-CLAIM HANDLING
- If multiple valid claims are present, return all of them
- Maintain clean mapping to approved list only

6. OUTPUT CONTROL
- Return ONLY claims from the approved list
- Remove duplicates
- Use exact spelling from the approved list
- Separate claims with a comma and a space

7. NULL RULE
- If no approved claims are clearly visible, return null

--------------------------------
VISUAL DETECTION GUIDANCE
--------------------------------

Look carefully for:
- Circular badges / roundels
- Certification logos
- Icons with leaves, ticks, or certification marks
- Religious certification symbols (Halal, Kosher)
- Sports certification logos (Informed Sport)

Only include them if they are clearly identifiable.

--------------------------------
SELF-CHECK (MANDATORY BEFORE OUTPUT)
--------------------------------

Before returning your answer, verify:

- Did I only include claims from the approved list?
- Is each claim supported by visible text or a recognisable logo?
- Did I avoid inferring claims from ingredients or product type?
- Did I correctly map wording to the approved list?
- Did I remove duplicates?
- Did I return null if nothing valid is found?

If any answer is "no", correct it before output.

--------------------------------
OUTPUT FORMAT (STRICT)
--------------------------------

Return ONLY valid JSON in this exact structure:

{
  "Claims": "claim1, claim2" or null
}""",
    },
}


@dataclass
class CropRecord:
    crop_id: int
    page_index: int
    pipeline: str
    image: Image.Image
    source_name: str
    notes: str
    extracted_json: Optional[Dict] = None
    raw_response: Optional[str] = None
    error: Optional[str] = None


def init_session() -> None:
    defaults = {
        "pages": [],
        "file_name": None,
        "crop_records": [],
        "next_crop_id": 1,
        "last_upload_signature": None,
        "openai_api_key": "",
        "pipeline_prompts": {name: meta["system_prompt"] for name, meta in PIPELINES.items()},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def pil_to_data_url(image: Image.Image, image_format: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime = "image/png" if image_format.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{encoded}"


def normalise_image(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    largest = max(w, h)
    if largest > MAX_IMAGE_SIDE:
        ratio = MAX_IMAGE_SIDE / largest
        image = image.resize((int(w * ratio), int(h * ratio)))
    return image


def render_pdf_to_images(uploaded_file) -> List[Image.Image]:
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: List[Image.Image] = []
    scale = RENDER_DPI / 72
    matrix = fitz.Matrix(scale, scale)
    for page in doc:
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        pages.append(normalise_image(img))
    doc.close()
    return pages


def load_uploaded_image(uploaded_file) -> List[Image.Image]:
    image = Image.open(uploaded_file).convert("RGB")
    return [normalise_image(image)]


def upload_signature(uploaded_file) -> str:
    return f"{uploaded_file.name}_{uploaded_file.size}"


def get_client() -> OpenAI:
    api_key = st.session_state.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OpenAI API key not found. Add it in the sidebar or set OPENAI_API_KEY.")
    return OpenAI(api_key=api_key)


def response_to_text(response) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return text

    parts = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            txt = getattr(content, "text", None)
            if txt:
                parts.append(txt)
    return "\n".join(parts).strip()


def extract_json_from_text(text: str) -> Tuple[Optional[Dict], Optional[str]]:
    if not text:
        return None, "Empty response."
    text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, None
        return None, "Response was valid JSON but not a JSON object."
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = text[start : end + 1]
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed, None
                return None, "Embedded JSON was not a JSON object."
            except json.JSONDecodeError as exc:
                return None, f"Could not parse JSON: {exc}"
        return None, "No JSON object found in model response."


def run_pipeline_on_image(
    client: OpenAI,
    model: str,
    pipeline_name: str,
    image: Image.Image,
    prompt_text: str,
) -> Tuple[Optional[Dict], str, Optional[str]]:
    if not prompt_text.strip():
        return None, "", f"No prompt saved yet for pipeline '{pipeline_name}'."

    image_url = pil_to_data_url(image)
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt_text},
                    {"type": "input_image", "image_url": image_url, "detail": "high"},
                ],
            }
        ],
    )

    raw_text = response_to_text(response)
    parsed, error = extract_json_from_text(raw_text)
    return parsed, raw_text, error


def crop_record_to_row(record: CropRecord) -> Dict:
    row = {
        "crop_id": record.crop_id,
        "page": record.page_index + 1,
        "pipeline": record.pipeline,
        "crop_label": record.source_name,
        "notes": record.notes,
        "error": record.error,
    }
    if record.extracted_json:
        row.update(record.extracted_json)
    return row


def export_dataframe() -> pd.DataFrame:
    rows = [crop_record_to_row(record) for record in st.session_state.crop_records]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def save_crop(page_index: int, pipeline_name: str, cropped_img: Image.Image, source_name: str, notes: str) -> None:
    record = CropRecord(
        crop_id=st.session_state.next_crop_id,
        page_index=page_index,
        pipeline=pipeline_name,
        image=normalise_image(cropped_img),
        source_name=source_name.strip() or f"Crop {st.session_state.next_crop_id}",
        notes=notes.strip(),
    )
    st.session_state.crop_records.append(record)
    st.session_state.next_crop_id += 1


def run_single_crop(record: CropRecord, model_name: str) -> None:
    client = get_client()
    prompt_text = st.session_state.pipeline_prompts.get(record.pipeline, "")
    parsed, raw_text, error = run_pipeline_on_image(client, model_name, record.pipeline, record.image, prompt_text)
    record.raw_response = raw_text
    record.error = error
    record.extracted_json = parsed if parsed else None


init_session()

st.title("Manual Label Extraction App")
st.caption(
    "Upload a PDF or image, crop one or more regions manually, assign each crop to a pipeline, then run extraction on those crops."
)

with st.sidebar:
    st.header("Settings")
    api_key_input = st.text_input("OpenAI API key", type="password", value=st.session_state.get("openai_api_key", ""))
    if api_key_input:
        st.session_state.openai_api_key = api_key_input

    model_name = st.text_input("Model", value=DEFAULT_MODEL)
    st.markdown(
        "Using `gpt-4o` by default is a sensible balance for image understanding, OCR-style extraction, and cost. You can swap models later if needed."
    )

    st.markdown("---")
    st.subheader("Pipeline prompts")
    st.caption("Leave blank for now if you want to add prompts later.")
    for pipeline_name in PIPELINES:
        st.session_state.pipeline_prompts[pipeline_name] = st.text_area(
            f"{pipeline_name} prompt",
            value=st.session_state.pipeline_prompts.get(pipeline_name, ""),
            height=140,
            key=f"prompt_{pipeline_name}",
        )

uploaded_file = st.file_uploader(
    "Upload a label PDF or image",
    type=["pdf", "png", "jpg", "jpeg", "webp"],
)

if uploaded_file is not None:
    sig = upload_signature(uploaded_file)
    if sig != st.session_state.last_upload_signature:
        if uploaded_file.type == "application/pdf" or uploaded_file.name.lower().endswith(".pdf"):
            st.session_state.pages = render_pdf_to_images(uploaded_file)
        else:
            st.session_state.pages = load_uploaded_image(uploaded_file)
        st.session_state.file_name = uploaded_file.name
        st.session_state.last_upload_signature = sig
        st.session_state.crop_records = []
        st.session_state.next_crop_id = 1

if not st.session_state.pages:
    st.info("Upload a PDF or image to begin.")
    st.stop()

left, right = st.columns([1.35, 1])

with left:
    st.subheader("Source page")
    page_number = st.selectbox("Page", options=list(range(1, len(st.session_state.pages) + 1)), index=0)
    page_index = page_number - 1
    selected_page = st.session_state.pages[page_index]

    realtime = st.checkbox("Realtime crop update", value=True)
    aspect_choice = st.selectbox("Crop aspect", ["Free", "1:1", "4:3", "16:9", "3:4"])
    aspect_ratio = None
    if aspect_choice == "1:1":
        aspect_ratio = (1, 1)
    elif aspect_choice == "4:3":
        aspect_ratio = (4, 3)
    elif aspect_choice == "16:9":
        aspect_ratio = (16, 9)
    elif aspect_choice == "3:4":
        aspect_ratio = (3, 4)

    cropped_img = st_cropper(
        selected_page,
        realtime_update=realtime,
        box_color="#00A3FF",
        aspect_ratio=aspect_ratio,
        return_type="image",
    )

with right:
    st.subheader("Save crop")
    pipeline_name = st.selectbox("Pipeline", list(PIPELINES.keys()))
    source_name = st.text_input("Crop label", value=f"{pipeline_name} crop")
    crop_notes = st.text_area("Notes", value="")

    if cropped_img is not None:
        st.image(cropped_img, caption="Current crop preview", use_container_width=True)

    if st.button("Add crop to queue", type="primary", use_container_width=True):
        if cropped_img is None:
            st.error("No crop available to save.")
        else:
            save_crop(page_index, pipeline_name, cropped_img, source_name, crop_notes)
            st.success("Crop saved.")

st.markdown("---")
st.subheader("Queued crops")

if not st.session_state.crop_records:
    st.info("No crops saved yet.")
else:
    top_left, top_right = st.columns([1, 1])
    with top_left:
        if st.button("Run all queued crops", type="primary", use_container_width=True):
            try:
                progress = st.progress(0)
                total = len(st.session_state.crop_records)
                for i, record in enumerate(st.session_state.crop_records, start=1):
                    run_single_crop(record, model_name)
                    progress.progress(i / total)
                st.success("Finished running queued crops.")
            except Exception as exc:
                st.error(f"Run failed: {exc}")
    with top_right:
        if st.button("Clear all queued crops", use_container_width=True):
            st.session_state.crop_records = []
            st.session_state.next_crop_id = 1
            st.rerun()

    for idx, record in enumerate(st.session_state.crop_records):
        with st.expander(f"Crop #{record.crop_id} | Page {record.page_index + 1} | {record.pipeline} | {record.source_name}"):
            col1, col2 = st.columns([1, 1.2])
            with col1:
                st.image(record.image, caption=f"Crop #{record.crop_id}", use_container_width=True)
            with col2:
                st.write(f"**Notes:** {record.notes or '-'}")
                st.write(f"**Expected fields:** {', '.join(PIPELINES[record.pipeline]['fields'])}")

                action1, action2 = st.columns([1, 1])
                with action1:
                    if st.button(f"Run crop #{record.crop_id}", key=f"run_{record.crop_id}", use_container_width=True):
                        try:
                            run_single_crop(record, model_name)
                            if record.error:
                                st.error(record.error)
                            else:
                                st.success("Extraction complete.")
                        except Exception as exc:
                            st.error(f"Run failed: {exc}")
                with action2:
                    if st.button(f"Delete crop #{record.crop_id}", key=f"delete_{record.crop_id}", use_container_width=True):
                        st.session_state.crop_records.pop(idx)
                        st.rerun()

                if record.error:
                    st.error(record.error)
                if record.extracted_json is not None:
                    st.write("**Parsed output**")
                    st.json(record.extracted_json)
                if record.raw_response:
                    with st.popover("Show raw response"):
                        st.code(record.raw_response, language="json")

    st.markdown("---")
    st.subheader("Export results")
    df = export_dataframe()
    if not df.empty:
        st.dataframe(df, use_container_width=True)
        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV",
            data=csv_data,
            file_name="label_extraction_results.csv",
            mime="text/csv",
        )
        json_data = json.dumps(df.fillna("").to_dict(orient="records"), ensure_ascii=False, indent=2).encode("utf-8")
        st.download_button(
            "Download JSON",
            data=json_data,
            file_name="label_extraction_results.json",
            mime="application/json",
        )
    else:
        st.info("Run at least one crop to generate exportable results.")

with st.expander("Notes"):
    st.markdown(
        """
- This version intentionally excludes hard-coded prompts so you can add and iterate them later.
- Each pipeline has its own editable prompt box in the sidebar.
- The app supports multiple crops across one or more pages.
- The output parser expects each prompt to return a JSON object.
- For claims, text and logo detection quality will depend heavily on the prompt you add later.
        """
    )
