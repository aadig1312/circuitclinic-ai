# Deployment guide

**Status (version 0.5):** runs locally on Linux (verified). Not yet deployed online. Windows and Mac start files have not been tried.

## Run on your computer
1. Install Python 3.12 or newer from https://www.python.org/downloads/. On Windows, tick **Add Python to PATH**.
2. Unzip the project folder.
3. Windows: double-click `run_windows.bat`. Mac or Linux: open a terminal in the folder and run `sh run_mac_linux.sh`.
4. The browser opens at http://localhost:8501. The first start takes a few minutes because it downloads free libraries. After that the app works without internet.

## Put it online for free (Streamlit Community Cloud)
You need free accounts on GitHub and Streamlit.
1. Create a new repository on https://github.com/new named `circuitclinic-ai`.
2. On the repository page choose **uploading an existing file**, drag in everything inside the project folder, including the `.streamlit` folder, and press **Commit changes**.
3. Go to https://share.streamlit.io, sign in with GitHub and choose **Create app**.
4. Select the repository, branch `main`, main file `app.py`, then **Deploy**. Under advanced settings, choose Python 3.12 or newer.
5. Open the address you receive, open **Find the fault**, run the teaching case, and check that it ends with “Proven: Bad joint + aged capacitor”.

## Limits of free hosting
Free apps can go to sleep when unused and have limited memory and processor time. Open the link a few minutes before judging. Always have the local
version ready as a backup. Check the current limits on Streamlit's site, as they can change.

## Optional ngspice check
Only needed to repeat the simulator comparison. Linux: `sudo apt install ngspice`. Without it, those tests are skipped and the app is unaffected.
