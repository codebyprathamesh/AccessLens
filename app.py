from io import BytesIO
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from PIL import Image
import requests
import streamlit as st
import torch
from transformers import BlipForConditionalGeneration, BlipProcessor

# Page Configuration
st.set_page_config(page_title="AI Web Accessibility Auditor", layout="wide")

# Realistic Chrome browser headers to avoid basic bot blocks
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML,"
        " like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
}


# Load BLIP model once and cache it in memory
@st.cache_resource(show_spinner="Loading BLIP Vision-Language Model...")
def load_blip_model():
  model_id = "Salesforce/blip-image-captioning-base"
  processor = BlipProcessor.from_pretrained(model_id)
  model = BlipForConditionalGeneration.from_pretrained(model_id)
  model.eval()
  return processor, model


# Pre-load model when the app starts
processor, model = load_blip_model()


def audit_website(url):
  session = requests.Session()
  session.headers.update(BROWSER_HEADERS)
  response = session.get(url, timeout=10)
  response.raise_for_status()
  soup = BeautifulSoup(response.text, "html.parser")

  # 1. Audit Images for Missing Alt Text
  all_imgs = soup.find_all("img")
  missing_alt_urls = []
  for img in all_imgs:
    alt = img.get("alt")
    src = img.get("src")
    if src and not src.lower().endswith(".svg"):
      if alt is None or alt.strip() == "":
        full_url = urljoin(url, src)
        if full_url not in missing_alt_urls:
          missing_alt_urls.append(full_url)

  # 2. Audit Skip Link (checks top 3 anchor tags for in-page jump links)
  top_links = soup.find_all("a", limit=3)
  has_skip_link = any(
      link.get("href", "").startswith("#") and len(link.get("href", "")) > 1
      for link in top_links
  )

  # 3. Audit Unlabeled Interactive Controls
  unlabeled_controls = []
  for el in soup.find_all(["button", "a"]):
    visible_text = el.get_text(strip=True)
    aria_label = el.get("aria-label")
    title_attr = el.get("title")
    child_img = el.find("img")
    img_alt = child_img.get("alt", "").strip() if child_img else ""

    if not any([visible_text, aria_label, title_attr, img_alt]):
      unlabeled_controls.append(str(el)[:120])

  return {
      "total_images": len(all_imgs),
      "missing_alt_urls": missing_alt_urls,
      "has_skip_link": has_skip_link,
      "unlabeled_controls": unlabeled_controls,
  }


def generate_alt_text(img_url, processor, model):
  try:
    response = requests.get(img_url, headers=BROWSER_HEADERS, timeout=4)
    response.raise_for_status()
    raw_image = Image.open(BytesIO(response.content)).convert("RGB")

    # Skip tiny tracking pixels or spacer icons (< 50x50 px)
    if raw_image.width < 50 or raw_image.height < 50:
      return None

    # Resize image to speed up CPU processing
    raw_image.thumbnail((384, 384))

    inputs = processor(raw_image, return_tensors="pt")
    with torch.no_grad():
      output = model.generate(**inputs, max_new_tokens=20, num_beams=1)

    caption = processor.decode(output[0], skip_special_tokens=True)
    return caption
  except Exception:
    return None


# --- Streamlit UI ---
st.title("AI Web Accessibility Auditor")
st.caption(
    "Automated Alt-Text Generation & Keyboard Navigation Audit for Screen"
    " Reader Users"
)

url_input = st.text_input(
    "Enter Website URL to Audit",
    value="https://www.w3.org/WAI/demos/bad/before/home.html",
)

if st.button("Run Accessibility Audit", type="primary"):
  if not url_input.startswith(("http://", "https://")):
    st.error("Please enter a valid URL starting with http:// or https://")
  else:
    with st.spinner("Scanning webpage structure..."):
      try:
        results = audit_website(url_input)
      except Exception as e:
        st.error(f"Could not fetch webpage: {e}")
        st.stop()

    st.divider()

    # Audit Summary Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Images", results["total_images"])
    col2.metric("Missing Alt Text", len(results["missing_alt_urls"]))
    col3.metric(
        "Skip Link Detected", "Yes" if results["has_skip_link"] else "No"
    )
    col4.metric("Unlabeled Controls", len(results["unlabeled_controls"]))

    # Keyboard Navigation & Control Feedback
    st.subheader("1. Keyboard & Screen Reader Navigation Audit")
    if not results["has_skip_link"]:
      st.markdown(
          ":red[**Critical Issue:**] No skip-to-content link (`<a"
          " href='#main'>`) found at the top of the page. Keyboard-only users"
          " must tab through the entire header menu."
      )
    else:
      st.markdown(
          ":green[**Passed:**] Skip navigation link detected at the top of the"
          " page."
      )

    if results["unlabeled_controls"]:
      st.markdown(
          f":orange[**Warning:**] Found **{len(results['unlabeled_controls'])}**"
          " interactive buttons or links without visible text or `aria-label`."
      )
      with st.expander("View sample unlabeled HTML elements"):
        for snippet in results["unlabeled_controls"][:5]:
          st.code(snippet, language="html")
    else:
      st.markdown(
          ":green[**Passed:**] All scanned buttons and links have accessible"
          " labels."
      )

    st.divider()

    # AI Alt-Text Generation Section
    st.subheader("2. AI-Generated Alt Text Fixes (BLIP Model)")
    missing_urls = results["missing_alt_urls"]

    if not missing_urls:
      st.markdown(
          ":green[**Passed:**] Every image on this page already has an `alt`"
          " attribute."
      )
    else:
      st.write(
          f"Found **{len(missing_urls)}** images missing `alt` attributes."
          " Generating descriptions for the first 3 valid images..."
      )

      progress_bar = st.progress(0)
      processed_count = 0
      max_images = 3

      for img_url in missing_urls:
        if processed_count >= max_images:
          break

        caption = generate_alt_text(img_url, processor, model)
        if caption:
          processed_count += 1
          progress_bar.progress(processed_count / max_images)

          img_col, fix_col = st.columns([1, 2])
          with img_col:
            st.image(img_url, width=180)
          with fix_col:
            st.markdown(f"**Image Source:** `{img_url}`")
            st.markdown(f":green[**Suggested Alt Text:**] `{caption}`")
            st.code(f'<img src="{img_url}" alt="{caption}">', language="html")
          st.markdown("---")

      progress_bar.empty()
      if processed_count == 0:
        st.info(
            "Found missing alt tags, but the images were either tiny spacer"
            " icons (<50px) or blocked external downloads."
        )
