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
        "system_prompt": "",
    },
    "May Contain/Packaged in a Facility": {
        "fields": ["May Contain Statement", "Facility Statement"],
        "system_prompt": "",
    },
    "Warnings & Advisory": {
        "fields": ["Warnings", "Advisory"],
        "system_prompt": "",
    },
    "Directions & Storage Conditions": {
        "fields": ["Directions For Use", "Storage Conditions"],
        "system_prompt": "",
    },
    "Claims": {
        "fields": ["Claims"],
        "system_prompt": "",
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
