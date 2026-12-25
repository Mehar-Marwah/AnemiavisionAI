# AnemiaVisionAI Streamlit
Research prototype. Not clinically validated. Models are copied from the supplied Flask project.

## Local run (Python 3.11)
Create a virtual environment, install requirements.txt, then run
`streamlit run streamlit_app.py`.

## Streamlit Community Cloud
Create a GitHub repository and upload the contents of this folder including models/.
Connect the repository at https://share.streamlit.io/, choose Create app,
select streamlit_app.py and Python 3.11 in advanced settings, then deploy.
Check the deployment logs for dependency or memory errors. Large model loading
may exceed available resources. Verify predictions locally and on the host
before presenting. Confirm model sharing rights before making a public repo.
Do not upload patient images, datasets, or your .venv.
