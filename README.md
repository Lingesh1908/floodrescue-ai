# FloodRescue AI

Streamlit starter app for person detection in uploaded aerial photos and videos.

## Files to add
- `app.py`
- `requirements.txt`
- `visdrone_person_960_best.pt` (your trained model file)

The model file is not included in this ZIP because it must be copied from your Google Drive/Colab project.

## Run locally
1. Install Python 3.10 or 3.11.
2. Install dependencies: `pip install -r requirements.txt`
3. Put `visdrone_person_960_best.pt` next to `app.py`.
4. Run: `streamlit run app.py`

## Deploy on Streamlit Community Cloud
1. Upload the files to a GitHub repository.
2. Include `visdrone_person_960_best.pt` in the repository root.
3. In Streamlit Community Cloud, create an app from the repository and select `app.py`.

## Important limitations
- Detection counts are candidates, not guaranteed headcounts.
- Video counts are per sampled frame, not unique people across the whole video.
- This model is trained on general aerial imagery, not specifically flood scenes.
- Verify detections before making rescue decisions. It does not infer injuries, drowning, flood depth, or supply shortages.
