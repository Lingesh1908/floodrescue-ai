import streamlit as st
import pandas as pd
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from ultralytics import YOLO
import tempfile

st.set_page_config(
    page_title="FloodRescue AI",
    page_icon="🌊",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "visdrone_person_960_best.pt"


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


st.title("🌊 FloodRescue AI")
st.caption("AI-assisted aerial person detection for disaster response")
st.warning(
    "Decision-support only: detections may be missed, incorrect, or duplicated. "
    "Verify results before making rescue decisions."
)

if not MODEL_PATH.exists():
    st.error(
        "Model file missing. Upload `visdrone_person_960_best.pt` into the "
        "same GitHub repository as `app.py`."
    )
    st.stop()

model = load_model()

uploaded = st.file_uploader(
    "Upload a flood-area photo or video",
    type=["jpg", "jpeg", "png", "mp4", "mov", "avi", "m4v"],
)

confidence = st.slider(
    "Detection confidence threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.40,
    step=0.05,
)

if uploaded is not None:
    suffix = Path(uploaded.name).suffix.lower()
    is_video = suffix in {".mp4", ".mov", ".avi", ".m4v"}

    if not is_video:
        try:
            image = Image.open(uploaded).convert("RGB")
        except Exception:
            st.error("Could not read this image. Try a JPG or PNG file.")
            st.stop()

        st.image(image, caption="Uploaded image", use_container_width=True)

        if st.button("Analyze image", type="primary"):
            with st.spinner("Detecting people..."):
                result = model.predict(
                    source=np.array(image),
                    imgsz=960,
                    conf=confidence,
                    verbose=False,
                )[0]

                annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
                detections = []
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                    detections.append({
                        "class": model.names[int(box.cls[0])],
                        "confidence": float(box.conf[0]),
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                    })

            st.subheader("Image analysis results")
            st.metric("Candidate people detected", len(detections))
            st.image(annotated, caption="AI detection output", use_container_width=True)
            df = pd.DataFrame(
                detections,
                columns=["class", "confidence", "x1", "y1", "x2", "y2"],
            )
            st.download_button(
                "Download detections CSV",
                df.to_csv(index=False).encode("utf-8"),
                file_name="person_detections.csv",
                mime="text/csv",
            )

    else:
        st.video(uploaded)
        frame_step = st.select_slider(
            "Video sampling interval",
            options=[5, 10, 15, 30],
            value=10,
            help="Analyze every Nth frame. Larger intervals run faster.",
        )

        if st.button("Analyze video", type="primary"):
            temp_path = None
            cap = None
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=suffix or ".mp4", delete=False
                ) as temp:
                    temp.write(uploaded.getvalue())
                    temp_path = temp.name

                cap = cv2.VideoCapture(temp_path)
                if not cap.isOpened():
                    st.error("Could not open this video file. Try MP4 format.")
                    st.stop()

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 0
                sampled_results = []
                preview_frames = []
                progress = st.progress(0)
                frame_index = 0

                with st.spinner("Analyzing sampled video frames..."):
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break

                        if frame_index % frame_step == 0:
                            prediction = model.predict(
                                source=frame,
                                imgsz=960,
                                conf=confidence,
                                verbose=False,
                            )[0]
                            timestamp = frame_index / fps if fps > 0 else float(frame_index)
                            sampled_results.append({
                                "frame": frame_index,
                                "time_seconds": round(timestamp, 2),
                                "candidate_detections": len(prediction.boxes),
                            })

                            if len(preview_frames) < 4:
                                preview = cv2.cvtColor(
                                    prediction.plot(), cv2.COLOR_BGR2RGB
                                )
                                preview_frames.append((timestamp, preview, len(prediction.boxes)))

                        frame_index += 1
                        if total_frames > 0:
                            progress.progress(min(frame_index / total_frames, 1.0))

                progress.empty()
                df = pd.DataFrame(sampled_results)
                if df.empty:
                    st.warning("No frames could be analyzed.")
                else:
                    st.subheader("Video analysis summary")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Frames analyzed", len(df))
                    c2.metric(
                        "Peak detections in one sampled frame",
                        int(df["candidate_detections"].max()),
                    )
                    c3.metric(
                        "Average detections per sampled frame",
                        round(float(df["candidate_detections"].mean()), 1),
                    )
                    st.caption(
                        "Counts are per sampled frame, not unique people across the video."
                    )
                    st.line_chart(df.set_index("time_seconds")["candidate_detections"])

                    st.subheader("Annotated frame previews")
                    for timestamp, frame, count in preview_frames:
                        st.write(f"Time: {timestamp:.2f}s · Candidate detections: {count}")
                        st.image(frame, use_container_width=True)

                    st.download_button(
                        "Download video analysis CSV",
                        df.to_csv(index=False).encode("utf-8"),
                        file_name="video_analysis.csv",
                        mime="text/csv",
                    )
            finally:
                if cap is not None:
                    cap.release()
                if temp_path and Path(temp_path).exists():
                    Path(temp_path).unlink()

st.divider()
st.subheader("Rescue planning")
st.info(
    "Use a verified headcount and local incident information to plan water, "
    "food, first aid, boats, and rescue teams. This model does not detect "
    "injuries, drowning, flood depth, or supply shortages."
)
