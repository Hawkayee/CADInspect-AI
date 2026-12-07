# Streamlit deployment

1. Clone this repository and verify that the confidential `data/`, `profiles/`, `outputs/` and assessment-derived imagery are absent. The generated synthetic example is safe for the public repository.
2. Install Python 3.12 and the pinned `requirements.txt`, then run `python -m streamlit run app.py`.
3. In Streamlit Community Cloud, connect the intended repository, select branch `main`, entry point `app.py`, and Python 3.12. See https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy.
4. After deployment, test the synthetic example, isolated sessions, custom uploads, calibration controls, status filters and all downloads. Do not add a deployment URL until the actual app has been verified.

Only Windows setup has been tested. Explicit profile saves may be lost on ephemeral hosted storage and may contain user images. Keep credentials and assessment material private.
