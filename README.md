# The Athlete In You: Increasing Engagement For The Olympic Games

![](TAY.png)
<p align="center">
 <a href="https://the-athlete-in-you-22f286d82587.herokuapp.com/" target="_blank">Find Out More About The Athlete In You Now!</a>
</p>

# Introduction

The Olympics is one of those sports shows that has grown in viewership in recent years. Moreover, this newfound growth needs constant work to continue to improve. To that end, an effective way to keep and increase viewership is through increasing engagement. A website that can tell one’s ability to play in any of the Olympic sports can increase engagement by up to 52.6% <a href="https://www.forbes.com/sites/forbescontentmarketing/2024/06/20/engage-your-audience-with-interactive-content/" target="_blank">(Barreto)</a>.
 
**Concepts applied:**
- Classification Modeling: Naive Bayes, Decision Trees, Random Forest
- Model Deployment: Heroku, FastAPI, HTML

## Run locally

Install the dependencies and start the FastAPI app from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

The training script defaults to `training files/athlete_events.csv` and writes
the decision-tree model to `models/model_dt.pkl`. Override either path with
`--data` or `--model-output`:

```bash
python "training files/train.py" --data "training files/athlete_events.csv"
```

Run the application tests with:

```bash
python -m unittest discover -s tests
```

----
## Problem Statement
- How to increase the Olympic’s engagement?
- How can Olympic viewers be more invested in the sport?
- How to bring more awareness to the different sports and teams?
 
 ---- 
## Data Collection and Cleaning
- Data Collection
    - The dataset used for this project was originally created and posted on Kaggle by Randi Griffin. The dataset is a compilation of 120 years of Olympic history. It contains 15 features and 271116 rows. Some of the features include weight, height, age, sport, placement, and so on. The file of this dataset can be found at: https://www.kaggle.com/datasets/heesoo37/120-years-of-olympic-history-athletes-and-results
- Raw Data Snapshot
    -  ![](athdata.png)
- Data Cleaning
    - Data points are evaluated for correctness, datatypes, and overall uniformity
    - Outliers are dropped from the dataset
    - Null values are imputed and dropped when needed

----
## Data Modeling:
- Pre-Modeling
    - The Sport class is selected as the target class
    - Sport class is balanced for 18 categories with 4000 observations each
    - Non-numeric datatypes are converted to numeric (float)
    - Correlation among the features is evaluated
    - Data is split into 75% and 25% for training and testing, respectively
- Modeling
    - A Naive Bayes, Decision Tree, and Random Forest algorithms are created
    - Models Evaluation
        - Confusion Matrix
            ![](Confusion.png)
        - Other Performance Metrics
            ![](algoper.png)
- Model Results
    - Random forest is the best algorithm out of the three. This is gleaned from the confusion matrix comparison and its precision, sensitivity, and F1-score results. In the confusion matrix comparison, random forest shows better classification performance compared to decision trees and random forest. This is shown in its uniform diagonal line where most of the observations fall in their right category. This is not the case for algorithms like naive Bayes where most of the observations are scattered outside of this diagonal line, showing lack of overall correctness. This is also observed in naive Bayes’ precision, sensitivity, and F1-score results where it shows the lowest score by a significant margin when compared to the random forest and decision tree. Speaking of decision trees, this algorithm performs similarly to random forest in most measures. It only shows a small drop in performance across the board when compared to random forest.
- Model Deployment
    - HTML Index file is created with a form and graphics UI
    - The ML model is saved as a pickle file
    - ProcFile for Heroku is created and setup
    - Heroku is set to show HTML index and embed ML Model

----    
## Conclusion and Recommendations 
- Small to medium ML models are critical for effective deployment on the web
- The Decision Tree Algorithm is the best algorithm to deploy on the web. It performs very similarly to the best algorithms on this project while being a fraction of the size
- Two components make for an ideal web model: reliability and size. These two are embodied by the decision tree, making it the best option for web deployment
- Having The Athlete In You Model as part of an advertising campaign can effectively increase engagement up to 52.6% 






