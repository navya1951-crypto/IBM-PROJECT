# 5-minute demo notes (P30)

**0:00 - Question (30 s)**
"How are stress, activity and occupation linked to sleep duration and quality? I used 374 rows of synthetic sleep and lifestyle data."

**0:30 - Data and cleaning (1 min)** - pages 1 to 3
"One row is one person. I merged 'Normal Weight' into 'Normal', kept 'None' as a real category, and split blood pressure into two numbers. 242 rows repeat another row apart from the ID, so I checked results without them."

**1:30 - Main findings (2 min)** - pages 8 and 9
- "Stress and sleep quality have r = -0.90: higher stress goes with poorer sleep."
- "Stress and sleep duration have r = -0.81."
- "Salespeople sleep 6.40 hours on average, engineers 7.99."
- "Overweight people report lower quality than Normal BMI people: 6.90 against 7.64."
- "Activity has only a weak link, r = 0.19."

**3:30 - Show the app (1 min)**
Start on Home, open Compare groups (engineers and salespeople), then move the stress slider in What if.

**4:30 - Limits and recommendation (30 s)**
"This is a link, not proof of cause, and the data is synthetic. I would trial a stress programme and measure sleep before and after."

## Likely questions
- **What does r = -0.90 mean?** A very strong pattern: when stress is higher, quality is usually lower. -1 would be a perfect straight line.
- **What is a p-value?** How likely a result this large would be if there were really no difference.
- **What is a 95% confidence interval?** A range of plausible values for the true figure.
- **Why keep repeated rows?** They have different IDs, so they may be different people. Without them the stress result is still -0.88.
- **Why is activity not significant in the regression?** Activity and steps move together (r = 0.77), and once steps are included, activity adds little.
