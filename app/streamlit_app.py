"""Streamlit front end for nudibranch identification.

Design decisions worth noting:

-   Confidence shown to the user is temperature-calibrated, not the raw
    softmax, which would be systematically overconfident.
-   Below the abstain threshold the app says it does not know instead of
    presenting its best guess as an answer.
-   The limitations are stated on the page rather than buried in a README,
    because the people most likely to use this are the least likely to
    read the repository.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from nudibranch.config import ConfigError, load_config  # noqa: E402
from nudibranch.modelling.predict import Predictor  # noqa: E402

CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"
MAX_UPLOAD_PIXELS = 6000


@st.cache_resource(show_spinner="Loading model...")
def load_predictor() -> tuple[Predictor | None, str | None]:
    """Load the model once per session, returning an error message on failure."""
    try:
        config = load_config(CONFIG_PATH)
    except ConfigError as exc:
        return None, f"Configuration error: {exc}"

    checkpoint = REPO_ROOT / config.paths.artifacts_dir / "model.pt"
    try:
        predictor = Predictor(
            checkpoint,
            abstain_threshold=config.evaluation.abstain_threshold,
            top_k=config.evaluation.top_k,
        )
    except (FileNotFoundError, ValueError) as exc:
        return None, str(exc)

    return predictor, None


def render_sidebar(predictor: Predictor) -> None:
    metadata = predictor.metadata
    with st.sidebar:
        st.header("About this model")
        st.metric("Species recognised", metadata.num_classes)
        st.metric("Validation accuracy", f"{metadata.val_accuracy:.1%}")
        st.caption(
            f"Backbone: {metadata.backbone}. Confidence is calibrated with a "
            f"temperature of {metadata.temperature:.2f} fitted on held-out data, "
            "so the percentages below mean roughly what they say."
        )

        st.divider()
        st.subheader("What it cannot do")
        st.markdown(
            "- It only knows the species it was trained on. Anything else "
            "will be forced into the closest match it has seen.\n"
            "- It is trained on Australian observations, so it will do worse "
            "elsewhere.\n"
            "- Several nudibranch species are genuinely hard to separate from "
            "a photograph. Treat low-confidence results as a shortlist, not "
            "an answer."
        )

        st.divider()
        with st.expander(f"All {metadata.num_classes} species"):
            for name in sorted(predictor.species):
                st.write(f"- *{name}*")


def render_prediction(image: Image.Image, predictor: Predictor) -> None:
    left, right = st.columns([1, 1])

    with left:
        st.image(image, caption="Your photo", use_container_width=True)

    with right:
        with st.spinner("Identifying..."):
            prediction = predictor.predict(image)

        if prediction.abstained:
            st.warning(prediction.summary)
        else:
            st.success(prediction.summary)

        st.subheader("Candidates")
        for position, candidate in enumerate(prediction.candidates, start=1):
            st.write(f"**{position}. *{candidate.species}***")
            st.progress(
                min(candidate.probability, 1.0),
                text=f"{candidate.percentage:.1f} percent",
            )

        st.caption(
            "Percentages are calibrated probabilities across the species this "
            "model knows. They do not account for species it has never seen."
        )


def main() -> None:
    st.set_page_config(page_title="Nudibranch ID", page_icon=None, layout="wide")

    st.title("Nudibranch species identification")
    st.write(
        "Upload a photograph of a nudibranch and this will suggest the most "
        "likely species. Trained on research-grade observations from "
        "iNaturalist, contributed by citizen scientists across Australia."
    )

    predictor, error = load_predictor()

    if predictor is None:
        st.error(error)
        st.info(
            "To build the model, run the following from the repository root:\n\n"
            "```bash\n"
            "python scripts/fetch_data.py\n"
            "python scripts/train.py\n"
            "```"
        )
        return

    render_sidebar(predictor)

    uploaded = st.file_uploader(
        "Choose a photo", type=["jpg", "jpeg", "png"], accept_multiple_files=False
    )

    if uploaded is None:
        st.info("Upload a photo to get started. A clear, close shot works best.")
        return

    try:
        image = Image.open(uploaded)
        image.load()
    except (UnidentifiedImageError, OSError):
        st.error("That file could not be read as an image. Try a JPEG or PNG.")
        return

    if max(image.size) > MAX_UPLOAD_PIXELS:
        st.error(
            f"That image is {image.size[0]} by {image.size[1]} pixels, which is "
            f"larger than the {MAX_UPLOAD_PIXELS} pixel limit. Resize it and try again."
        )
        return

    render_prediction(image, predictor)

    st.divider()
    st.caption(
        "Training photographs come from iNaturalist contributors under Creative "
        "Commons licences and remain the property of their photographers. This "
        "project redistributes the manifest, not the images."
    )


if __name__ == "__main__":
    main()
