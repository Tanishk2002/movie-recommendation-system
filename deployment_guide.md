TASK 7: GitHub Setup
git init
git add .
git commit -m "Assignment 20"
git branch -M main
git remote add origin <repo_url>
git push -u origin main

TASK 8: Render Deployment
Build Command:
pip install -r requirements.txt

Start Command:
streamlit run app.py --server.port $PORT --server.address 0.0.0.0

TASK 9:
Verify recommendations and submit ZIP.
