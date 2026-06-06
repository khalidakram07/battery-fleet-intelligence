"""
One-command build: generate data -> run ETL pipeline -> train & score model.
After this, start the app with:  uvicorn src.app:app --reload

Run:  python build.py
"""
from src import generate_data, pipeline, ml_model

if __name__ == "__main__":
    print(">> Step 1/3  Generating synthetic enterprise data …")
    generate_data.main()
    print(">> Step 2/3  Running ETL pipeline + data-quality checks …")
    pipeline.run()
    print(">> Step 3/3  Training failure-risk model + scoring fleet …")
    ml_model.train_and_score()
    print(">> Done. Start the dashboard:  uvicorn src.app:app --reload")
