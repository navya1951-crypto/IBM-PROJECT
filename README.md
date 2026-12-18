# P30 · Sleep and lifestyle: what helps people sleep well?

**Question:** How are stress, activity and occupation linked to sleep duration and quality?

**Data:** [Sleep Health and Lifestyle (Kaggle)](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset) - 374 rows x 13 columns, synthetic teaching data.

**App link:** _add your Streamlit link here after deploying_

## Insights
1. Stress and sleep quality are very strongly linked (r = -0.90).
2. Stress and sleep duration are also very strongly linked (r = -0.81).
3. Salespeople average 6.40 h of sleep, engineers 7.99 h.
4. Sleep quality averages 7.64 for Normal BMI and 6.90 for Overweight.
5. Physical activity is only weakly linked with sleep quality (r = 0.19).

These are associations, not proof of cause.

## Files
| File | What it is |
|---|---|
| `analysis.ipynb` | All analysis steps, explained |
| `app.py` | Streamlit app |
| `DEMO_NOTES.md` | Speaking notes for the demo |
| `data/` | Raw and cleaned data, cleaning log, profile reports |

## How to run
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

To re-run the notebook, install `requirements-notebook.txt` instead.
